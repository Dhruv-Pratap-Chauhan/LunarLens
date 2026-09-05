"""
Real lunar imagery acquisition from NASA Solar System Treks (Moon Trek).

Every product below is a genuine spacecraft data product — LRO NAC/WAC,
JAXA Kaguya Terrain Camera, Clementine UVVIS spectral maps — served as
georeferenced WMTS tiles on a common lunar equirectangular grid
(IAU Moon 2000, EPSG:104903). All are NASA/JAXA public-domain science data.

Because every tile is georeferenced, a patch cut at a known lat/lon box has
a *known* geographic footprint. Two patches of the same footprint are
therefore aligned by construction, and any warp we apply on top of that is
exactly known — which is what gives the pipeline a ground-truth error metric
on real imagery rather than only on synthetic pairs.

WMTS grid convention (equirectangular, "default028mm" tile matrix set):
    level z  ->  2^(z+1) columns x 2^z rows of 256 px tiles
    world    ->  512 * 2^z  by  256 * 2^z  pixels covering 360 x 180 degrees
    col = floor((lon + 180) / (180 / 2^z))
    row = floor((90  - lat) / (180 / 2^z))     # row 0 is the north edge

Usage:
    python -m src.fetch_lunar_data            # fetch the standard demo set
    python -m src.fetch_lunar_data --list     # show available products
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict

import numpy as np
from PIL import Image

from src.config import REAL_DIR

TREK_TILE_URL = (
    "https://trek.nasa.gov/tiles/Moon/EQ/{layer}/1.0.0/default/default028mm/"
    "{z}/{row}/{col}.{ext}"
)
TILE_PX = 256
MOON_RADIUS_M = 1_737_400.0
USER_AGENT = "LunarLens/1.0 (lunar image registration research; contact via repo)"

CACHE_DIR = os.path.join(REAL_DIR, ".tilecache")


@dataclass(frozen=True)
class Product:
    """A georeferenced lunar raster served by Moon Trek."""

    layer: str            # WMTS layer identifier
    ext: str              # tile format served by this layer
    max_zoom: int         # deepest zoom the service publishes
    instrument: str       # human-readable instrument name
    mission: str
    agency: str
    kind: str             # optical | spectral | topography
    native_res_m: float   # approximate native ground sample distance
    analog: str           # the Chandrayaan-2 sensor this stands in for
    note: str

    def deg_per_px(self, zoom: int) -> float:
        return 360.0 / (512.0 * (2 ** zoom))

    def res_m_per_px(self, zoom: int) -> float:
        """Ground sample distance at the equator for a given zoom."""
        return self.deg_per_px(zoom) * (math.pi / 180.0) * MOON_RADIUS_M


# ── Verified Moon Trek products ─────────────────────────────────────────
# Each entry was confirmed against its WMTSCapabilities document.
PRODUCTS: dict[str, Product] = {
    "nac_apollo11": Product(
        layer="LRO_NAC_Apollo11_Mosaic_p", ext="png", max_zoom=15,
        instrument="LROC Narrow Angle Camera", mission="Lunar Reconnaissance Orbiter",
        agency="NASA/ASU", kind="optical", native_res_m=0.5, analog="OHRC (0.25 m)",
        note="Controlled NAC mosaic of the Apollo 11 landing site (Mare Tranquillitatis).",
    ),
    "nac_south_pole": Product(
        layer="LRO_NAC_AvgMosaic_SPole855_1mp_EQ", ext="png", max_zoom=12,
        instrument="LROC Narrow Angle Camera", mission="Lunar Reconnaissance Orbiter",
        agency="NASA/ASU", kind="optical", native_res_m=1.0, analog="OHRC (0.25 m)",
        note="Averaged NAC mosaic of the lunar south pole — the Chandrayaan-2 target region.",
    ),
    "kaguya_tc": Product(
        layer="Kaguya_TCortho_Mosaic_Global_4096ppd", ext="png", max_zoom=10,
        instrument="Terrain Camera (TC)", mission="Kaguya / SELENE",
        agency="JAXA", kind="optical", native_res_m=7.4, analog="TMC-2 (5 m)",
        note="Global orthorectified Terrain Camera mosaic — a stereo mapping camera, like TMC-2.",
    ),
    "wac_basemap": Product(
        layer="LRO_WAC_Mosaic_Global_303ppd_v02", ext="jpg", max_zoom=8,
        instrument="LROC Wide Angle Camera", mission="Lunar Reconnaissance Orbiter",
        agency="NASA/ASU", kind="optical", native_res_m=100.0, analog="Reference basemap",
        note="Global monochrome morphology mosaic from >15,000 WAC frames.",
    ),
    "clementine_feo": Product(
        layer="Clem_UVVIS_FeO_Clr_Global_152ppd", ext="png", max_zoom=6,
        instrument="UVVIS multispectral camera", mission="Clementine",
        agency="NASA/USGS", kind="spectral", native_res_m=200.0, analog="IIRS (80 m)",
        note="Iron abundance (FeO wt%) derived from multispectral reflectance — a mineral map.",
    ),
    "clementine_tio2": Product(
        layer="Clem_UVVIS_TiO2_Clr_Global_152ppd", ext="png", max_zoom=6,
        instrument="UVVIS multispectral camera", mission="Clementine",
        agency="NASA/USGS", kind="spectral", native_res_m=200.0, analog="IIRS (80 m)",
        note="Titanium dioxide abundance (TiO2 wt%) from multispectral reflectance.",
    ),
    "lola_hillshade": Product(
        layer="LRO_LOLAKaguya_ClrHillshade_60N60S_512ppd", ext="png", max_zoom=10,
        instrument="LOLA + Kaguya TC merged DEM", mission="LRO / Kaguya",
        agency="NASA/JAXA", kind="topography", native_res_m=59.0, analog="Terrain context",
        note="Colourised hillshade of the merged laser-altimeter and stereo DEM. "
             "Laser topography vs optical imagery is a genuinely cross-modal pair.",
    ),
}


# ── Named lunar sites worth demoing ─────────────────────────────────────
@dataclass(frozen=True)
class Site:
    name: str
    lat: float
    lon: float           # east-positive, -180..180
    description: str


SITES: dict[str, Site] = {
    "copernicus": Site("Copernicus Crater", 9.62, -20.08,
                       "93 km impact crater with terraced walls and central peaks."),
    "tycho": Site("Tycho Crater", -43.31, -11.36,
                  "85 km young crater with the Moon's most prominent ray system."),
    "aristarchus": Site("Aristarchus Plateau", 23.73, -47.49,
                        "Brightest large feature on the Moon; volcanic plateau."),
    "apollo11": Site("Apollo 11 — Tranquility Base", 0.674, 23.473,
                     "First crewed landing site, Mare Tranquillitatis."),
    "south_pole": Site("Lunar South Pole", -89.0, 0.0,
                       "Permanently shadowed region; Chandrayaan-2/3 target."),
    "marius": Site("Marius Hills", 13.10, -56.50,
                   "Volcanic dome field — strong albedo and mineral contrast."),
}


# ── Tile math ───────────────────────────────────────────────────────────
def _world_px(zoom: int) -> tuple[int, int]:
    return 512 * (2 ** zoom), 256 * (2 ** zoom)


def _lonlat_to_px(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    w, h = _world_px(zoom)
    return (lon + 180.0) / 360.0 * w, (90.0 - lat) / 180.0 * h


def _fetch_tile(product: Product, z: int, row: int, col: int,
                retries: int = 3, timeout: int = 30) -> Image.Image | None:
    """Download one tile, with an on-disk cache. Returns None if unavailable."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{product.layer}_{z}_{row}_{col}.{product.ext}")
    if os.path.exists(cache_path):
        try:
            return Image.open(cache_path).convert("RGB")
        except Exception:
            os.remove(cache_path)

    url = TREK_TILE_URL.format(layer=product.layer, z=z, row=row, col=col, ext=product.ext)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            with open(cache_path, "wb") as fh:
                fh.write(raw)
            return img
        except urllib.error.HTTPError as e:
            if e.code in (404, 400):
                return None          # tile genuinely outside coverage
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None


def fetch_patch(product_key: str, lat: float, lon: float,
                span_deg: float | None = None, zoom: int | None = None,
                max_px: int = 1400, verbose: bool = True,
                span_lon: float | None = None,
                span_lat: float | None = None) -> tuple[np.ndarray, dict]:
    """
    Download a georeferenced patch centred on (lat, lon).

    `span_deg` requests a square box in degrees. Near the poles that is a poor
    request: longitude converges, so a square degree box covers a wildly
    non-square ground area. Pass `span_lon` and `span_lat` separately to ask
    for a specific geographic box instead — which is what a polar product such
    as a Chandrayaan-2 south-pole strip needs.

    Returns (image_rgb_uint8, metadata). The metadata records the exact
    geographic bounding box, which is what makes ground-truth registration
    error computable between any two patches.
    """
    product = PRODUCTS[product_key]
    if span_lon is None:
        span_lon = span_deg
    if span_lat is None:
        span_lat = span_deg
    if span_lon is None or span_lat is None:
        raise ValueError("provide span_deg, or both span_lon and span_lat")

    if zoom is None:
        zoom = product.max_zoom
    zoom = min(zoom, product.max_zoom)

    # Reduce zoom until the patch fits inside max_px, so we never assemble
    # thousands of tiles for a wide span.
    while zoom > 0 and (max(span_lon, span_lat) / product.deg_per_px(zoom)) > max_px:
        zoom -= 1

    lat_hi, lat_lo = lat + span_lat / 2.0, lat - span_lat / 2.0
    lon_lo, lon_hi = lon - span_lon / 2.0, lon + span_lon / 2.0

    x0, y0 = _lonlat_to_px(lon_lo, lat_hi, zoom)
    x1, y1 = _lonlat_to_px(lon_hi, lat_lo, zoom)
    col0, col1 = int(math.floor(x0 / TILE_PX)), int(math.ceil(x1 / TILE_PX))
    row0, row1 = int(math.floor(y0 / TILE_PX)), int(math.ceil(y1 / TILE_PX))

    n_tiles = (col1 - col0) * (row1 - row0)
    if verbose:
        print(f"  {product_key:16s} z={zoom:<2d} {n_tiles:3d} tiles "
              f"({product.res_m_per_px(zoom):7.2f} m/px)", end="", flush=True)

    canvas = Image.new("RGB", ((col1 - col0) * TILE_PX, (row1 - row0) * TILE_PX), (0, 0, 0))
    got = 0
    for r in range(row0, row1):
        for c in range(col0, col1):
            tile = _fetch_tile(product, zoom, r, c)
            if tile is not None:
                canvas.paste(tile, ((c - col0) * TILE_PX, (r - row0) * TILE_PX))
                got += 1

    if got == 0:
        raise RuntimeError(f"No tiles returned for {product_key} at {lat},{lon} — "
                           f"the site is probably outside this product's coverage.")

    crop = canvas.crop((int(round(x0 - col0 * TILE_PX)), int(round(y0 - row0 * TILE_PX)),
                        int(round(x1 - col0 * TILE_PX)), int(round(y1 - row0 * TILE_PX))))
    arr = np.array(crop)
    if verbose:
        print(f" -> {arr.shape[1]}x{arr.shape[0]} px  ({got}/{n_tiles} tiles)")

    meta = {
        "product_key": product_key,
        "layer": product.layer,
        "instrument": product.instrument,
        "mission": product.mission,
        "agency": product.agency,
        "kind": product.kind,
        "chandrayaan2_analog": product.analog,
        "note": product.note,
        "zoom": zoom,
        "resolution_m_per_px": round(product.res_m_per_px(zoom), 3),
        "bbox_deg": {"lon_min": lon_lo, "lon_max": lon_hi,
                     "lat_min": lat_lo, "lat_max": lat_hi},
        "center_deg": {"lat": lat, "lon": lon},
        "span_deg": span_deg,
        "span_lon_deg": span_lon,
        "span_lat_deg": span_lat,
        "size_px": [arr.shape[1], arr.shape[0]],
        "tiles_returned": f"{got}/{n_tiles}",
        "source_url_template": TREK_TILE_URL.format(
            layer=product.layer, z=zoom, row="{row}", col="{col}", ext=product.ext),
        "credit": f"{product.agency} — {product.mission} / {product.instrument}, "
                  f"via NASA Solar System Treks (public domain)",
    }
    return arr, meta


def list_products() -> None:
    print(f"{'key':16s} {'instrument':34s} {'mission':26s} {'kind':11s} "
          f"{'best res':>10s}  analog")
    print("-" * 118)
    for k, p in PRODUCTS.items():
        print(f"{k:16s} {p.instrument:34s} {p.mission:26s} {p.kind:11s} "
              f"{p.res_m_per_px(p.max_zoom):8.2f} m  {p.analog}")
    print()
    print(f"{'site':14s} {'lat':>9s} {'lon':>9s}  description")
    print("-" * 118)
    for k, s in SITES.items():
        print(f"{k:14s} {s.lat:9.3f} {s.lon:9.3f}  {s.description}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fetch real lunar imagery from NASA Moon Trek.")
    ap.add_argument("--list", action="store_true", help="list available products and sites")
    ap.add_argument("--product", default="wac_basemap")
    ap.add_argument("--site", default="copernicus")
    ap.add_argument("--span", type=float, default=1.0, help="patch width in degrees")
    ap.add_argument("--zoom", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.list:
        list_products()
        raise SystemExit(0)

    site = SITES[args.site]
    img, meta = fetch_patch(args.product, site.lat, site.lon, args.span, args.zoom)
    out = args.out or os.path.join(REAL_DIR, f"{args.site}_{args.product}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    Image.fromarray(img).save(out)
    with open(os.path.splitext(out)[0] + ".json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"saved {out}")


# ── Local metric projection ─────────────────────────────────────────────
#
# Equirectangular tiles are unusable near the poles. At -85 degrees latitude a
# degree of longitude is ~2.6 km while a degree of latitude is ~30.3 km, so a
# roughly square patch of ground spans a 13:1 box in degrees and the tile
# covering it is stretched 13:1. Local appearance no longer corresponds, and
# feature matching fails regardless of how good the matcher is.
#
# The Chandrayaan-2 south-pole products sit exactly there, so a patch is instead
# resampled onto a local tangent-plane grid in metres, where ground distances
# are isotropic and features look like themselves again.

def local_metric_frame(lat0: float, lon0: float, gsd_m: float,
                       width_px: int, height_px: int) -> dict:
    """
    Describe a north-up local grid in metres centred on (lat0, lon0).

    Returns a frame dict carrying everything needed to convert in either
    direction between grid pixels and lon/lat.
    """
    return {"kind": "local_metric", "lat0": float(lat0), "lon0": float(lon0),
            "gsd_m": float(gsd_m), "width": int(width_px), "height": int(height_px)}


def lonlat_to_frame_px(frame: dict, lon, lat):
    """Project lon/lat onto a local metric frame's pixel grid."""
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    k = math.pi / 180.0 * MOON_RADIUS_M
    x_m = (lon - frame["lon0"]) * math.cos(math.radians(frame["lat0"])) * k
    y_m = (lat - frame["lat0"]) * k
    return (frame["width"] / 2.0 + x_m / frame["gsd_m"],
            frame["height"] / 2.0 - y_m / frame["gsd_m"])


def frame_px_to_lonlat(frame: dict, x, y):
    """Inverse of lonlat_to_frame_px."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    k = math.pi / 180.0 * MOON_RADIUS_M
    x_m = (x - frame["width"] / 2.0) * frame["gsd_m"]
    y_m = (frame["height"] / 2.0 - y) * frame["gsd_m"]
    lon = frame["lon0"] + x_m / (math.cos(math.radians(frame["lat0"])) * k)
    lat = frame["lat0"] + y_m / k
    return lon, lat


def fetch_local_metric(product_key: str, lat0: float, lon0: float,
                       gsd_m: float, width_px: int, height_px: int,
                       zoom: int | None = None,
                       verbose: bool = True) -> tuple[np.ndarray, dict]:
    """
    Fetch a product and resample it onto a north-up local metric grid.

    This is the polar-safe counterpart to `fetch_patch`. The source tiles are
    still equirectangular; they are pulled at a zoom fine enough to sample the
    requested ground resolution in *both* directions, then remapped, so the
    result has square ground pixels and can be matched against another product
    placed on the same grid.
    """
    import cv2

    product = PRODUCTS[product_key]
    frame = local_metric_frame(lat0, lon0, gsd_m, width_px, height_px)

    # Corner lon/lat of the requested grid, with a margin for resampling.
    xs = np.array([0, width_px, 0, width_px], dtype=np.float64)
    ys = np.array([0, 0, height_px, height_px], dtype=np.float64)
    clon, clat = frame_px_to_lonlat(frame, xs, ys)
    span_lon = float(clon.max() - clon.min()) * 1.10
    span_lat = float(clat.max() - clat.min()) * 1.10
    clon0, clat0 = float(clon.mean()), float(clat.mean())

    # Choose a zoom whose latitude sampling is at least as fine as the target
    # ground resolution; longitude is automatically finer near the pole.
    if zoom is None:
        zoom = product.max_zoom
        while zoom > 0 and product.res_m_per_px(zoom) < gsd_m / 2.0:
            zoom -= 1
    zoom = min(zoom, product.max_zoom)

    src, meta = fetch_patch(product_key, clat0, clon0, zoom=zoom,
                            span_lon=span_lon, span_lat=span_lat,
                            max_px=4096, verbose=verbose)

    # Remap: for every output pixel, find its lon/lat, then its source pixel.
    gy, gx = np.mgrid[0:height_px, 0:width_px].astype(np.float64)
    lon, lat = frame_px_to_lonlat(frame, gx, gy)
    b = meta["bbox_deg"]
    sw, sh = meta["size_px"]
    map_x = ((lon - b["lon_min"]) / (b["lon_max"] - b["lon_min"]) * sw).astype(np.float32)
    map_y = ((b["lat_max"] - lat) / (b["lat_max"] - b["lat_min"]) * sh).astype(np.float32)
    out = cv2.remap(src, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    meta = dict(meta)
    meta.update(frame=frame, projection="local_metric",
                resolution_m_per_px=float(gsd_m), size_px=[width_px, height_px],
                source_zoom=zoom)
    if verbose:
        print(f"  {product_key:16s} -> local metric grid {width_px}x{height_px} "
              f"@ {gsd_m:g} m/px (from z{zoom})")
    return out, meta
