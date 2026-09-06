"""
Georeferenced I/O — GeoTIFF output and windowed reads of large planetary products.

Until now the pipeline consumed pixels and emitted pixels: PNG in, PNG overlay
out. That is enough to *show* a registration but not enough to *use* one. A
registered OHRC frame is only useful downstream if it carries the coordinate
reference system and affine transform that say where on the Moon each pixel
landed — which is what lets someone open it in QGIS, ArcGIS or Earth Engine and
have it fall on the right patch of ground.

This module adds two things, both optional:

  read_planetary()   Windowed reads of large PDS4 / ISIS products through GDAL.
                     The Chandrayaan-2 OHRC strip is 12000 x 101075 uint8
                     (1.21 GB); GDAL's PDS4 driver reads a window straight from
                     the label without materialising the array. src/isro_pds4.py
                     does the same with np.memmap and is kept as the dependency
                     -free path; this one additionally understands the label's
                     own geometry and works for ISIS3 cubes too.

  write_geotiff()    Writes an array plus a CRS and affine transform. Tiled and
                     internally overviewed, so a large product opens quickly in
                     a GIS rather than being read end to end.

rasterio is an optional dependency. Everything here degrades to a clear error
rather than an import failure, so a machine without it runs the rest of the
pipeline unchanged.
"""

from __future__ import annotations

import os

import numpy as np

try:
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.windows import Window
    HAVE_RASTERIO = True
    RASTERIO_ERROR = None
except Exception as exc:  # noqa: BLE001 — optional dependency, never fatal
    HAVE_RASTERIO = False
    RASTERIO_ERROR = f"{type(exc).__name__}: {exc}"

MOON_RADIUS_M = 1_737_400.0

# The two frames the project works in. Both are spherical (a == b), which is the
# IAU convention for the Moon — using an ellipsoid here would silently shift
# every coordinate by tens of metres.
CRS_POLAR_SOUTH = (
    f"+proj=stere +lat_0=-90 +lon_0=0 +k=1 +x_0=0 +y_0=0 "
    f"+a={MOON_RADIUS_M} +b={MOON_RADIUS_M} +units=m +no_defs"
)
CRS_EQUIRECTANGULAR = (
    f"+proj=eqc +lat_ts=0 +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 "
    f"+a={MOON_RADIUS_M} +b={MOON_RADIUS_M} +units=m +no_defs"
)


def _require():
    if not HAVE_RASTERIO:
        raise RuntimeError(
            "GeoTIFF support needs rasterio, which is not installed "
            f"({RASTERIO_ERROR}). Install it with `pip install rasterio` — it "
            "bundles GDAL, so there is no separate system dependency."
        )


# ── reading ──────────────────────────────────────────────────────────────

def probe(path: str) -> dict:
    """Shape, dtype and georeferencing of a raster, without reading pixels."""
    _require()
    with rasterio.open(path) as ds:
        return {
            "driver": ds.driver,
            "width": ds.width,
            "height": ds.height,
            "count": ds.count,
            "dtype": ds.dtypes[0],
            "crs": str(ds.crs) if ds.crs else None,
            "transform": tuple(ds.transform)[:6],
            "megapixels": round(ds.width * ds.height / 1e6, 1),
        }


def read_planetary(path: str, line0: int = 0, samp0: int = 0,
                   height: int | None = None, width: int | None = None,
                   band: int = 1) -> np.ndarray:
    """
    Read a window from a planetary product (PDS4 label, ISIS cube, GeoTIFF).

    Pass the PDS4 *label* (.xml), not the .img — the label is what carries the
    array shape, storage type and band layout, and GDAL's PDS4 driver follows it
    to the detached data file. Reading a window costs the window, not the file:
    a 1200 x 1200 patch out of a 1.21 GB strip touches ~1.4 MB.
    """
    _require()
    with rasterio.open(path) as ds:
        h = ds.height - line0 if height is None else height
        w = ds.width - samp0 if width is None else width
        window = Window(samp0, line0, w, h)
        return ds.read(band, window=window)


# ── writing ──────────────────────────────────────────────────────────────

def transform_from_grid(x0: float, y1: float, res_m: float) -> "Affine":
    """
    Affine transform from a top-left origin and a square pixel size.

    (x0, y1) is the projected coordinate of the *outer corner* of the top-left
    pixel, matching the geotransform convention used by src/fetch_quickmap.py.
    """
    _require()
    return Affine(res_m, 0.0, x0, 0.0, -res_m, y1)


def write_geotiff(path: str, array: np.ndarray, transform, crs: str,
                  nodata=None, overviews: bool = True,
                  description: str | None = None) -> str:
    """
    Write a single-band raster as a tiled GeoTIFF with internal overviews.

    Tiling and overviews are what make the file usable rather than merely
    correct: a GIS can then draw a zoomed-out view by reading a decimated level
    instead of streaming every pixel.
    """
    _require()
    array = np.asarray(array)
    if array.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {array.shape}")

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": array.shape[0],
        "width": array.shape[1],
        "count": 1,
        "dtype": array.dtype,
        "crs": CRS.from_proj4(crs),
        "transform": transform,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "deflate",
        "predictor": 2,
    }
    if nodata is not None:
        profile["nodata"] = nodata

    with rasterio.open(path, "w", **profile) as ds:
        ds.write(array, 1)
        if description:
            ds.set_band_description(1, description)
        if overviews and min(array.shape) >= 512:
            factors = [f for f in (2, 4, 8, 16) if min(array.shape) // f >= 128]
            if factors:
                ds.build_overviews(factors, Resampling.average)
                ds.update_tags(ns="rio_overview", resampling="average")
    return path


def write_registered(path: str, warped: np.ndarray, reference_patch: dict,
                     description: str = "LunarLens registered product") -> str:
    """
    Write a registered product using its reference patch's georeferencing.

    After `register_images`, the warped source lives in the reference's pixel
    frame — same size, same grid. So it inherits the reference's transform
    exactly, and that is what turns a warped array into a georeferenced product.

    `reference_patch` is a dict from src.fetch_quickmap.fetch_extent (polar) or
    any mapping carrying x0 / y1 / res_m plus an optional "crs".
    """
    _require()
    transform = transform_from_grid(reference_patch["x0"],
                                    reference_patch["y1"],
                                    reference_patch["res_m"])
    crs = reference_patch.get("crs", CRS_POLAR_SOUTH)
    return write_geotiff(path, warped, transform, crs,
                         nodata=0, description=description)


def status() -> str:
    """One-line summary for the UI and CLI."""
    if not HAVE_RASTERIO:
        return f"GeoTIFF output unavailable — {RASTERIO_ERROR}"
    return (f"GeoTIFF output ready — rasterio {rasterio.__version__}, "
            f"GDAL {rasterio.__gdal_version__}")


def equirect_grid(bbox_deg: dict, width_px: int, height_px: int) -> dict:
    """
    Grid descriptor for a Moon Trek patch, from its lat/lon bounding box.

    Trek serves on a simple equirectangular projection of the IAU Moon sphere,
    where projected metres are just angle times radius:  x = R*lon, y = R*lat.
    Returns the dict shape that write_registered() and the dashboard expect.
    """
    lon0 = np.radians(bbox_deg["lon_min"])
    lat1 = np.radians(bbox_deg["lat_max"])
    lon1 = np.radians(bbox_deg["lon_max"])
    x0, x1 = MOON_RADIUS_M * lon0, MOON_RADIUS_M * lon1
    return {
        "x0": x0,
        "y1": MOON_RADIUS_M * lat1,
        "res_m": (x1 - x0) / float(width_px),
        "width_px": int(width_px),
        "height_px": int(height_px),
        "crs": CRS_EQUIRECTANGULAR,
        "crs_label": "IAU Moon 2000 equirectangular",
    }


def polar_grid(patch: dict) -> dict:
    """Grid descriptor for a QuickMap south-polar patch (fetch_quickmap result)."""
    h, w = patch["array"].shape[:2]
    return {
        "x0": patch["x0"],
        "y1": patch["y1"],
        "res_m": patch["res_m"],
        "width_px": int(w),
        "height_px": int(h),
        "crs": CRS_POLAR_SOUTH,
        "crs_label": "IAU Moon south polar stereographic",
    }


def _sibling_geometry(label_path: str) -> str | None:
    """
    The geometry table belonging to a PRADAN product, if it is on disk.

    A bundle lays out as <root>/data/calibrated/<date>/x.xml alongside
    <root>/geometry/calibrated/<date>/x.csv, so walk up to the bundle root and
    look under geometry/. Returns None when the bundle shipped without one.
    """
    import glob as _glob
    import os as _os

    root = label_path
    for _ in range(4):                      # data/calibrated/<date>/file.xml
        root = _os.path.dirname(root)
        hits = _glob.glob(_os.path.join(root, "geometry", "**", "*.csv"),
                          recursive=True)
        if hits:
            return hits[0]
    return None


def discover_products(search_dirs, max_depth: int = 6) -> list[dict]:
    """
    Find PDS4 products under the given roots.

    A PDS4 product is a label plus a detached data file, so a bare .xml is only
    a product if its .img sits beside it — that check also keeps arbitrary XML
    on the machine out of the results. Walk order is bounded by `max_depth` so
    pointing this at a large tree stays cheap.

    Returns dicts with `label`, `data`, `name` and `size_bytes`, cheapest-first
    on the caller's side; nothing is opened here.
    """
    import os as _os

    found = []
    for root in search_dirs:
        root = _os.path.abspath(_os.path.expanduser(root))
        if not _os.path.isdir(root):
            continue
        base_depth = root.rstrip(_os.sep).count(_os.sep)
        for dirpath, dirnames, filenames in _os.walk(root):
            if dirpath.count(_os.sep) - base_depth >= max_depth:
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for fn in filenames:
                if not fn.lower().endswith(".xml"):
                    continue
                label = _os.path.join(dirpath, fn)
                # PDS4 detaches the data file from its label, and the extension
                # varies by instrument: OHRC and TMC-2 ship .img, IIRS ships a
                # spectral cube as .qub. Accept any of them, else an IIRS bundle
                # is silently invisible.
                data = next((label[:-4] + ext for ext in (".img", ".qub", ".cub", ".dat")
                             if _os.path.exists(label[:-4] + ext)), None)
                if data is None:
                    continue
                try:
                    size = _os.path.getsize(data)
                except OSError:
                    continue
                found.append({"label": label, "data": data,
                              "name": fn[:-4], "size_bytes": size,
                              "geometry": _sibling_geometry(label)})
    return sorted(found, key=lambda p: p["name"])
