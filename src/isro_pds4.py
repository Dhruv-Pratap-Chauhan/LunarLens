"""
Chandrayaan-2 PDS4 ingestion — OHRC / TMC-2 / IIRS products from ISRO PRADAN.

A PRADAN download is a directory tree, not a single file:

    <product>/
      data/calibrated/<date>/<product>.img     raw uncompressed array (can be >1 GB)
      data/calibrated/<date>/<product>.xml     PDS4 label: dimensions, dtype, offset
      browse/calibrated/<date>/<product>.png   downsampled quick-look of the same strip
      geometry/calibrated/<date>/<product>.csv Longitude,Latitude,Pixel,Scan control points
      miscellaneous/...                        orbit and attitude products

Two things make this worth a dedicated module rather than a plain image read:

1. **Size.** OHRC is a pushbroom instrument, so one acquisition is a long narrow
   strip — 101,075 lines by 12,000 samples in the reference product, 1.21 GB
   uncompressed. It is memory-mapped and read by patch, never loaded whole.

2. **Geometry.** The geometry CSV carries latitude and longitude on a grid of
   (Pixel, Scan) positions. That is what lets an OHRC patch be tied to a
   georeferenced basemap with a *known* transform, so registration accuracy can
   be measured against ground truth rather than merely eyeballed.

Near the poles — and the reference product sits at -85 degrees latitude, in the
Chandrayaan-2 target region — longitude converges hard, so a naive linear
lat/lon-to-pixel mapping is wrong. The ground-truth transform is therefore fitted
from explicit control-point correspondences instead of assumed in closed form.
"""

from __future__ import annotations

import csv
import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np

# PDS4 data_type -> numpy dtype. Extend as other payloads are ingested.
PDS4_DTYPES = {
    "UnsignedByte": np.uint8,
    "SignedByte": np.int8,
    "UnsignedLSB2": "<u2", "UnsignedMSB2": ">u2",
    "SignedLSB2": "<i2", "SignedMSB2": ">i2",
    "UnsignedLSB4": "<u4", "UnsignedMSB4": ">u4",
    "SignedLSB4": "<i4", "SignedMSB4": ">i4",
    "IEEE754LSBSingle": "<f4", "IEEE754MSBSingle": ">f4",
    "IEEE754LSBDouble": "<f8", "IEEE754MSBDouble": ">f8",
}


def _tag(el) -> str:
    return el.tag.split("}")[-1]


def parse_label(xml_path: str) -> dict:
    """
    Read a PDS4 label and return the array geometry needed to memory-map it.

    Returns {lines, samples, dtype, offset, file_name, bands}.
    """
    root = ET.parse(xml_path).getroot()
    info = {"lines": None, "samples": None, "bands": 1,
            "dtype": None, "offset": 0, "file_name": None}

    for el in root.iter():
        name = _tag(el)
        if name == "File":
            for c in el:
                if _tag(c) == "file_name" and c.text:
                    info["file_name"] = c.text.strip()
        elif name == "Axis_Array":
            axis = elements = None
            for c in el:
                if _tag(c) == "axis_name" and c.text:
                    axis = c.text.strip().lower()
                elif _tag(c) == "elements" and c.text:
                    elements = int(c.text.strip())
            if axis and elements:
                if axis.startswith("line"):
                    info["lines"] = elements
                elif axis.startswith("sample"):
                    info["samples"] = elements
                elif axis.startswith("band"):
                    info["bands"] = elements
        elif name == "Element_Array":
            for c in el:
                if _tag(c) == "data_type" and c.text:
                    info["dtype"] = c.text.strip()
        elif name in ("Array_2D_Image", "Array_3D_Image"):
            for c in el:
                if _tag(c) == "offset" and c.text:
                    try:
                        info["offset"] = int(c.text.strip())
                    except ValueError:
                        pass

    if not (info["lines"] and info["samples"] and info["dtype"]):
        raise ValueError(f"Could not read array geometry from {xml_path}")
    if info["dtype"] not in PDS4_DTYPES:
        raise ValueError(f"Unsupported PDS4 data type {info['dtype']!r}")
    return info


def find_product(product_dir: str) -> dict:
    """Locate the parts of a PRADAN product tree. Missing parts come back as None."""
    found = {"img": None, "label": None, "browse": None,
             "browse_label": None, "geometry": None, "root": product_dir}
    for dirpath, _dirs, files in os.walk(product_dir):
        low = dirpath.lower()
        for f in files:
            p = os.path.join(dirpath, f)
            fl = f.lower()
            if fl.endswith(".img") and "/data" in low.replace(os.sep, "/"):
                found["img"] = p
            elif fl.endswith(".xml") and "/data" in low.replace(os.sep, "/"):
                found["label"] = p
            elif fl.endswith((".png", ".jpg", ".jpeg")) and "browse" in low:
                found["browse"] = p
            elif fl.endswith(".xml") and "browse" in low:
                found["browse_label"] = p
            elif fl.endswith(".csv") and "geometry" in low:
                found["geometry"] = p
    return found


def open_array(img_path: str, label: dict) -> np.memmap:
    """Memory-map the raw array. Nothing is read until a slice is taken."""
    dtype = PDS4_DTYPES[label["dtype"]]
    shape = (label["lines"], label["samples"])
    return np.memmap(img_path, dtype=dtype, mode="r",
                     offset=label.get("offset", 0), shape=shape)


def read_patch(img_path: str, label: dict, line0: int, samp0: int,
               height: int, width: int) -> tuple[np.ndarray, tuple]:
    """
    Read one patch out of a multi-gigabyte strip.

    Returns (patch, (line0, samp0, height, width)) with the window clamped to
    the array bounds, so the caller learns what was actually read.
    """
    arr = open_array(img_path, label)
    l0 = int(np.clip(line0, 0, label["lines"] - 1))
    s0 = int(np.clip(samp0, 0, label["samples"] - 1))
    l1 = int(min(label["lines"], l0 + height))
    s1 = int(min(label["samples"], s0 + width))
    patch = np.array(arr[l0:l1, s0:s1])
    del arr
    return patch, (l0, s0, l1 - l0, s1 - s0)


class Geometry:
    """
    Latitude/longitude control points sampled over a product's pixel grid.

    The CSV gives Longitude, Latitude for a coarse grid of (Pixel, Scan)
    positions. `lonlat_at` interpolates within that grid, which is what ties a
    pixel window to ground coordinates.
    """

    def __init__(self, csv_path: str):
        pix, scan, lon, lat = [], [], [], []
        with open(csv_path, newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    lon.append(float(row["Longitude"])); lat.append(float(row["Latitude"]))
                    pix.append(float(row["Pixel"])); scan.append(float(row["Scan"]))
                except (KeyError, ValueError):
                    continue
        if not pix:
            raise ValueError(f"No usable rows in {csv_path}")
        self.pixel = np.asarray(pix)
        self.scan = np.asarray(scan)
        self.lon = np.asarray(lon)
        self.lat = np.asarray(lat)
        self.path = csv_path

    def __len__(self):
        return len(self.pixel)

    @property
    def bounds(self) -> dict:
        return {"lon_min": float(self.lon.min()), "lon_max": float(self.lon.max()),
                "lat_min": float(self.lat.min()), "lat_max": float(self.lat.max())}

    def in_window(self, line0: int, samp0: int, height: int, width: int):
        """Control points falling inside a pixel window, as (sample, line, lon, lat)."""
        m = ((self.scan >= line0) & (self.scan < line0 + height) &
             (self.pixel >= samp0) & (self.pixel < samp0 + width))
        return (self.pixel[m] - samp0, self.scan[m] - line0, self.lon[m], self.lat[m])

    def lonlat_at(self, sample: float, line: float) -> tuple[float, float]:
        """
        Ground coordinates of one pixel, by inverse-distance weighting the
        nearest control points.

        The control grid is sampled every ~100 pixels in both axes, so the four
        surrounding points bracket any query closely. That is ample for the job
        this serves -- centring a basemap fetch -- where the product's own
        georeferencing is uncertain by a far larger margin anyway. Fitting a
        surface would imply a precision the inputs do not have.
        """
        d2 = (self.pixel - sample) ** 2 + (self.scan - line) ** 2
        k = min(4, len(d2))
        idx = np.argpartition(d2, k - 1)[:k]
        if d2[idx].min() < 1e-9:          # sitting exactly on a control point
            j = idx[int(np.argmin(d2[idx]))]
            return float(self.lon[j]), float(self.lat[j])
        w = 1.0 / d2[idx]
        w /= w.sum()
        return float((self.lon[idx] * w).sum()), float((self.lat[idx] * w).sum())

    def window_centre_lonlat(self, line0: int, samp0: int,
                             height: int, width: int) -> tuple[float, float]:
        """Ground coordinates of a pixel window's centre."""
        return self.lonlat_at(samp0 + width / 2.0, line0 + height / 2.0)


def ground_truth_homography(geom: Geometry, window: tuple, patch_scale: float,
                            ref_bbox: dict, ref_size: tuple,
                            min_points: int = 12) -> np.ndarray | None:
    """
    Fit the transform taking patch pixels to reference pixels, using the
    product's own geometry as control points.

    `window` is (line0, samp0, height, width) in full-resolution pixels;
    `patch_scale` is the factor the patch was downsampled by afterwards.
    `ref_bbox` / `ref_size` describe an equirectangular reference tile.

    Fitting from correspondences rather than composing a closed-form mapping
    matters near the poles, where longitude converges and a linear lat/lon to
    pixel relation is a poor approximation of the source geometry.
    """
    line0, samp0, height, width = window
    sx, sy, lon, lat = geom.in_window(line0, samp0, height, width)
    if len(sx) < min_points:
        return None

    src = np.stack([sx / patch_scale, sy / patch_scale], axis=1).astype(np.float64)

    rw, rh = ref_size
    dlon = ref_bbox["lon_max"] - ref_bbox["lon_min"]
    dlat = ref_bbox["lat_max"] - ref_bbox["lat_min"]
    rx = (lon - ref_bbox["lon_min"]) / dlon * rw
    ry = (ref_bbox["lat_max"] - lat) / dlat * rh
    dst = np.stack([rx, ry], axis=1).astype(np.float64)

    keep = (rx > -rw) & (rx < 2 * rw) & (ry > -rh) & (ry < 2 * rh)
    if keep.sum() < min_points:
        return None

    H, _ = cv2.findHomography(src[keep].reshape(-1, 1, 2),
                              dst[keep].reshape(-1, 1, 2),
                              cv2.RANSAC, 2.0)
    return H


def summarise(product_dir: str) -> dict:
    """Describe a product tree without reading the bulk array."""
    parts = find_product(product_dir)
    out = {"parts": parts}
    if parts["label"]:
        out["label"] = parse_label(parts["label"])
    if parts["geometry"]:
        g = Geometry(parts["geometry"])
        out["geometry"] = {"points": len(g), **g.bounds}
    if parts["browse"]:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(parts["browse"]) as im:
            out["browse_size"] = im.size
    return out


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(description="Inspect a Chandrayaan-2 PDS4 product tree.")
    ap.add_argument("product_dir")
    a = ap.parse_args()
    print(json.dumps(summarise(a.product_dir), indent=2, default=str))


def _fit_lonlat_to_pixel(geom: Geometry, order: int = 2):
    """
    Fit lon/lat -> (sample, line) over a product's control points.

    A polynomial surface is used rather than an analytic inverse because the
    pushbroom geometry is not a closed-form projection: the mapping bends with
    spacecraft motion and, near the pole, with rapid longitude convergence. A
    quadratic in (lon, lat) fits a single strip to well under a pixel.

    Returns (predict, residual_px).
    """
    lon, lat = geom.lon, geom.lat
    lo0, la0 = float(lon.mean()), float(lat.mean())
    u, v = lon - lo0, lat - la0

    def design(u, v):
        cols = [np.ones_like(u), u, v]
        if order >= 2:
            cols += [u * u, u * v, v * v]
        if order >= 3:
            cols += [u ** 3, u * u * v, u * v * v, v ** 3]
        return np.stack(cols, axis=1)

    A = design(u, v)
    cx, *_ = np.linalg.lstsq(A, geom.pixel, rcond=None)
    cy, *_ = np.linalg.lstsq(A, geom.scan, rcond=None)
    resid = float(np.sqrt(np.mean((A @ cx - geom.pixel) ** 2 +
                                  (A @ cy - geom.scan) ** 2)))

    def predict(lon_q, lon_is_array=True, lat_q=None):
        raise RuntimeError  # replaced below

    def predict(lon_q, lat_q):  # noqa: F811
        uq = np.asarray(lon_q, dtype=np.float64) - lo0
        vq = np.asarray(lat_q, dtype=np.float64) - la0
        shp = uq.shape
        B = design(uq.ravel(), vq.ravel())
        return (B @ cx).reshape(shp), (B @ cy).reshape(shp)

    return predict, resid


def reproject_to_frame(img_path: str, label: dict, geom: Geometry,
                       frame: dict, source: np.ndarray | None = None,
                       source_scale: float = 1.0, verbose: bool = True):
    """
    Resample a Chandrayaan-2 product onto a local metric grid.

    This is what makes a polar strip comparable with a basemap. The product's
    own geometry defines lon/lat for every pixel; the frame defines lon/lat for
    every output cell; the two are composed and the image is remapped, leaving
    square ground pixels aligned to north.

    `source` may be a pre-loaded array (e.g. the browse image) with
    `source_scale` giving how many full-resolution pixels it represents, so the
    multi-gigabyte .img need not be touched.

    Returns (image, info).
    """
    from src.fetch_lunar_data import frame_px_to_lonlat

    predict, resid = _fit_lonlat_to_pixel(geom)

    W, H = frame["width"], frame["height"]
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float64)
    lon, lat = frame_px_to_lonlat(frame, gx, gy)
    sx_full, sy_full = predict(lon, lat)          # full-resolution pixel coords

    # Cap on any single window dimension. OpenCV's remap refuses source arrays
    # larger than SHRT_MAX (32767) per side; a generous but firm cap well
    # under that also protects memory regardless of the cause.
    MAX_WINDOW_PX = 20_000

    if source is None:
        # Read only the strip window the frame actually touches.
        #
        # The lon/lat -> pixel fit is a quadratic surface (see
        # _fit_lonlat_to_pixel) valid near the strip's own control points. A
        # square frame's corners routinely fall far outside a narrow strip's
        # actual footprint, and a quadratic extrapolates fast once outside the
        # region it was fit on -- a corner a little past the strip's real edge
        # can predict a line index in the millions. Percentiles rather than
        # min/max absorb that: the handful of corner pixels producing runaway
        # values are exactly the ones with no real data anyway, since they lie
        # outside the strip, so excluding them from the window costs nothing
        # genuine and keeps the read bounded.
        pad = 64
        ly0, ly1 = np.nanpercentile(sy_full, [0.5, 99.5])
        lx0, lx1 = np.nanpercentile(sx_full, [0.5, 99.5])
        l0 = int(max(0, np.floor(ly0) - pad))
        l1 = int(min(label["lines"], np.ceil(ly1) + pad))
        s0 = int(max(0, np.floor(lx0) - pad))
        s1 = int(min(label["samples"], np.ceil(lx1) + pad))
        # Hard cap as a second, unconditional line of defence.
        l1 = min(l1, l0 + MAX_WINDOW_PX)
        s1 = min(s1, s0 + MAX_WINDOW_PX)
        if l1 <= l0 or s1 <= s0:
            raise ValueError("Requested frame lies outside this product's coverage")
        source, window = read_patch(img_path, label, l0, s0, l1 - l0, s1 - s0)
        if verbose:
            print(f"  read strip window lines {l0}..{l1} samples {s0}..{s1} "
                  f"-> {source.shape[1]}x{source.shape[0]} px")
        map_x = (sx_full - s0).astype(np.float32)
        map_y = (sy_full - l0).astype(np.float32)
    else:
        window = (0, 0, label["lines"], label["samples"])
        map_x = (sx_full / source_scale).astype(np.float32)
        map_y = (sy_full / source_scale).astype(np.float32)

    out = cv2.remap(source, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    info = {"geometry_fit_residual_px": resid, "window": window,
            "frame": frame, "projection": "local_metric",
            "resolution_m_per_px": frame["gsd_m"],
            "size_px": [W, H], "source_scale": source_scale}
    if verbose:
        print(f"  reprojected onto {W}x{H} @ {frame['gsd_m']:g} m/px "
              f"(geometry fit residual {resid:.2f} px)")
    return out, info
