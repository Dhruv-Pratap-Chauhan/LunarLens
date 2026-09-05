"""
Polar lunar imagery and topography from LROC QuickMap.

The Moon Trek WMTS grid in src.fetch_lunar_data is equirectangular, which makes
it useless above about 80 degrees latitude: a square patch of ground spans a
wildly elongated box in degrees, and the products that matter at the pole are
simply not published on that grid. QuickMap serves the same region on a south
polar stereographic grid, which is the projection the polar products are
actually built in.

This is the only route in the project to:

  * LROC NAC 1 m Polar Average Controlled Mosaic ("lnpole_avg") — a USGS-
    controlled mosaic, the reference frame a Chandrayaan-2 polar strip has to be
    brought into.
  * LOLA-derived topography ("qts_demstack") — real elevations in metres, from
    which a hillshade can be rendered at any sun angle. Under grazing polar
    illumination the shared signal between an OHRC frame and a basemap is the
    terrain, not the albedo, so a synthetic hillshade is often a better
    reference than any real image.

Grid convention (lunar-steresp), derived from the service's own layer catalogue
and verified by reassembling QuickMap's on-screen view from tiles:

    projection   +proj=stere +lat_0=-90 +lon_0=0 +k=1 +a=1737400 +b=1737400
    grid extent  -GRID_HALF .. +GRID_HALF metres on both axes
    level z      2^z x 2^z tiles of 256 px
    resolution   2 * GRID_HALF / (2^z * 256) metres per pixel
    col = floor((x + GRID_HALF) / span)
    row = floor((GRID_HALF - y) / span)      # row 0 is the +y (grid north) edge

Tiles are served as ".flt": a 9-byte header (width and height as big-endian
uint32, then a type byte) followed by 256x256 little-endian float32. That gives
raw reflectance and raw elevation rather than a palette-rendered image, so no
display stretch is baked into the data.

Usage:
    python -m src.fetch_quickmap --lat -85.07 --lon 25.86 --size 4300 --zoom 12
    python -m src.fetch_quickmap --list
"""

from __future__ import annotations

import argparse
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from src.config import REAL_DIR

TILE_URL = (
    "https://lroc-tiles.quickmap.io/tiles/{layer}/lunar-steresp/{z}/{col}/{row}.flt"
    "?size=256"
)
TILE_PX = 256
GRID_HALF = 931_070.0          # half-span of the lunar-steresp grid, metres
MOON_RADIUS_M = 1_737_400.0
HEADER_BYTES = 9
USER_AGENT = "LunarLens/1.0 (lunar image registration research; contact via repo)"
MAX_WORKERS = 16

CACHE_DIR = os.path.join(REAL_DIR, ".quickmap_tiles")


@dataclass(frozen=True)
class PolarLayer:
    """A raster published on the QuickMap south polar stereographic grid."""

    path: str             # layer identifier in the tile URL
    label: str
    kind: str             # optical | topography
    native_res_m: float
    units: str
    note: str


LAYERS: dict[str, PolarLayer] = {
    "nac_polar": PolarLayer(
        path="lnpole_avg",
        label="LROC NAC Polar Average Controlled Mosaic",
        kind="optical",
        native_res_m=1.0,
        units="reflectance",
        note="Average pixel mosaic of polar NAC images, controlled by the USGS. "
             "Averaging over many illuminations leaves albedo but almost no "
             "shading, so it looks nothing like a single grazing-illumination "
             "frame — see docs/BENCHMARKS.md.",
    ),
    "lola_dem": PolarLayer(
        path="qts_demstack",
        label="LOLA / stacked terrain elevation",
        kind="topography",
        native_res_m=5.0,
        units="metres",
        note="Best available DEM at each location. Values are elevations in "
             "metres; render with hillshade() to obtain an image comparable to "
             "a sunlit frame.",
    ),
    "lola_slope": PolarLayer(
        path="qts_demstack_slope",
        label="LOLA / stacked terrain slope",
        kind="topography",
        native_res_m=5.0,
        units="degrees",
        note="Slope magnitude derived from the same DEM stack.",
    ),
}


# ── Grid geometry ────────────────────────────────────────────────────────

def tile_res(zoom: int) -> float:
    """Metres per pixel at a zoom level."""
    return (2.0 * GRID_HALF) / (2 ** zoom * TILE_PX)


def tile_span(zoom: int) -> float:
    """Metres covered by one tile at a zoom level."""
    return (2.0 * GRID_HALF) / 2 ** zoom


def zoom_for_resolution(res_m: float) -> int:
    """Shallowest zoom whose resolution is at least as fine as res_m."""
    z = 0
    while z < 20 and tile_res(z) > res_m:
        z += 1
    return z


def lonlat_to_stereo(lon_deg, lat_deg):
    """
    Longitude/latitude to south polar stereographic metres.

    Spherical form of +proj=stere with lat_0=-90, lon_0=0, k=1 on the IAU Moon
    sphere. Latitudes must be negative (southern hemisphere).
    """
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    rho = 2.0 * MOON_RADIUS_M * np.tan(np.pi / 4.0 + lat / 2.0)
    return rho * np.sin(lon), rho * np.cos(lon)


def stereo_to_lonlat(x, y):
    """Inverse of lonlat_to_stereo."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rho = np.hypot(x, y)
    lat = 2.0 * np.arctan(rho / (2.0 * MOON_RADIUS_M)) - np.pi / 2.0
    return np.degrees(np.arctan2(x, y)), np.degrees(lat)


# ── Tile access ──────────────────────────────────────────────────────────

def _fetch_tile(layer_path: str, z: int, col: int, row: int) -> np.ndarray | None:
    """
    One 256x256 float32 tile, or None where the mosaic publishes no data.

    Absent tiles are cached as an empty array so a sparse region is not
    re-requested on every call.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{layer_path}_{z}_{col}_{row}.npy")
    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        return None if cached.size == 0 else cached

    url = TILE_URL.format(layer=layer_path, z=z, col=col, row=row)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            buf = resp.read()
    except Exception:
        buf = b""

    if len(buf) != HEADER_BYTES + TILE_PX * TILE_PX * 4:
        np.save(cache_path, np.zeros(0, dtype=np.float32))
        return None

    tile = np.frombuffer(buf, dtype="<f4", offset=HEADER_BYTES)
    tile = tile.reshape(TILE_PX, TILE_PX).copy()
    np.save(cache_path, tile)
    return tile


def fetch_extent(layer_key: str, cx: float, cy: float, size_m: float,
                 zoom: int, verbose: bool = True) -> dict:
    """
    Fetch a square patch centred on a point in stereographic metres.

    Returns a dict with:
        array        (N, N) float32, NaN where the layer has no data
        x0, y1       projected coordinates of the top-left pixel's corner
        res_m        metres per pixel
        tiles        "with_data/requested"
        valid        fraction of pixels carrying data

    The (x0, y1, res_m) triple is a complete geotransform: a pixel (j, i) maps
    to (x0 + j * res_m, y1 - i * res_m).
    """
    layer = LAYERS[layer_key]
    res, span = tile_res(zoom), tile_span(zoom)
    x0, x1 = cx - size_m / 2.0, cx + size_m / 2.0
    y0, y1 = cy - size_m / 2.0, cy + size_m / 2.0

    c0 = int(np.floor((x0 + GRID_HALF) / span))
    c1 = int(np.floor((x1 + GRID_HALF) / span))
    r0 = int(np.floor((GRID_HALF - y1) / span))
    r1 = int(np.floor((GRID_HALF - y0) / span))

    keys = [(c, r) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
    if verbose:
        print(f"  QuickMap {layer.label}: {len(keys)} tiles at z={zoom} "
              f"({res:.3f} m/px)")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        fetched = list(pool.map(
            lambda k: _fetch_tile(layer.path, zoom, k[0], k[1]), keys))

    canvas = np.full(((r1 - r0 + 1) * TILE_PX, (c1 - c0 + 1) * TILE_PX),
                     np.nan, dtype=np.float32)
    with_data = 0
    for (c, r), tile in zip(keys, fetched):
        if tile is None:
            continue
        with_data += 1
        canvas[(r - r0) * TILE_PX:(r - r0 + 1) * TILE_PX,
               (c - c0) * TILE_PX:(c - c0 + 1) * TILE_PX] = tile

    # Crop the assembled tile mosaic down to the requested square.
    grid_x0 = c0 * span - GRID_HALF
    grid_y1 = GRID_HALF - r0 * span
    i0 = int(round((grid_y1 - y1) / res))
    j0 = int(round((x0 - grid_x0) / res))
    n = int(round(size_m / res))
    patch = canvas[i0:i0 + n, j0:j0 + n]

    valid = float(np.isfinite(patch).mean()) if patch.size else 0.0
    if verbose:
        print(f"    {with_data}/{len(keys)} tiles carried data, "
              f"{valid * 100:.1f}% of pixels valid")
    return {
        "array": patch,
        "x0": grid_x0 + j0 * res,
        "y1": grid_y1 - i0 * res,
        "res_m": res,
        "tiles": f"{with_data}/{len(keys)}",
        "valid": valid,
        "layer": layer_key,
        "layer_label": layer.label,
        "units": layer.units,
        "zoom": zoom,
    }


def fetch_at_lonlat(layer_key: str, lat: float, lon: float, size_m: float,
                    zoom: int = None, res_m: float = None,
                    verbose: bool = True) -> dict:
    """fetch_extent addressed by latitude/longitude. Southern hemisphere only."""
    if lat > -60.0:
        raise ValueError(f"latitude {lat} is outside the south polar grid "
                         f"(use src.fetch_lunar_data below 60 degrees south)")
    if zoom is None:
        zoom = zoom_for_resolution(res_m if res_m else LAYERS[layer_key].native_res_m)
    cx, cy = lonlat_to_stereo(lon, lat)
    out = fetch_extent(layer_key, float(cx), float(cy), size_m, zoom, verbose)
    out["centre_lonlat"] = (float(lon), float(lat))
    return out


# ── Rendering ────────────────────────────────────────────────────────────

def to_u8(array: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> np.ndarray:
    """Percentile stretch of a float raster to 8-bit, ignoring no-data."""
    finite = np.isfinite(array)
    if not finite.any():
        return np.zeros(array.shape, dtype=np.uint8)
    v0, v1 = np.percentile(array[finite], [lo, hi])
    out = np.clip((array - v0) / max(v1 - v0, 1e-9), 0.0, 1.0)
    out[~finite] = 0.0
    return (out * 255).astype(np.uint8)


def hillshade(dem: np.ndarray, res_m: float, azimuth_deg: float,
              altitude_deg: float) -> np.ndarray:
    """
    Lambertian shading of a DEM, as a float array in [0, 1].

    Azimuth is measured clockwise from grid north (the +y axis of the
    stereographic frame); altitude is the sun's elevation above the horizon.
    No-data is filled with the mean elevation so the gradient stays finite.
    """
    dem = np.asarray(dem, dtype=np.float32)
    if not np.isfinite(dem).all():
        dem = np.nan_to_num(dem, nan=float(np.nanmean(dem)))
    gy, gx = np.gradient(dem, res_m)

    az, alt = np.radians(azimuth_deg), np.radians(altitude_deg)
    sx = np.cos(alt) * np.sin(az)
    sy = np.cos(alt) * np.cos(az)
    sz = np.sin(alt)

    # Surface normal in image coordinates, where the row axis runs south.
    nx, ny, nz = -gx, gy, np.ones_like(gx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    return np.clip((nx * sx + ny * sy + nz * sz) / norm, 0.0, None)


def geotransform_of(patch: dict) -> tuple[float, float, float]:
    """(x0, y1, res_m) of a fetch_extent result."""
    return patch["x0"], patch["y1"], patch["res_m"]


def stereo_to_pixel(patch: dict, x, y):
    """Stereographic metres to pixel coordinates within a fetched patch."""
    x0, y1, res = geotransform_of(patch)
    return (np.asarray(x) - x0) / res, (y1 - np.asarray(y)) / res


def pixel_to_stereo(patch: dict, col, row):
    """Inverse of stereo_to_pixel."""
    x0, y1, res = geotransform_of(patch)
    return x0 + np.asarray(col) * res, y1 - np.asarray(row) * res


# ── CLI ──────────────────────────────────────────────────────────────────

def list_layers() -> None:
    print("\nQuickMap south polar layers\n")
    for key, layer in LAYERS.items():
        print(f"  {key:12s} {layer.label}")
        print(f"  {'':12s} {layer.kind}, ~{layer.native_res_m:g} m native, "
              f"units: {layer.units}")
        print(f"  {'':12s} {layer.note}\n")
    print("  zoom levels (metres per pixel)")
    for z in range(8, 15):
        print(f"    z={z:<3d} {tile_res(z):8.3f}")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--list", action="store_true", help="show available layers")
    ap.add_argument("--layer", default="nac_polar", choices=sorted(LAYERS))
    ap.add_argument("--lat", type=float, help="latitude, must be below -60")
    ap.add_argument("--lon", type=float)
    ap.add_argument("--size", type=float, default=4300.0, help="patch width in metres")
    ap.add_argument("--zoom", type=int, default=None)
    ap.add_argument("--sun-azimuth", type=float, default=0.0,
                    help="hillshade azimuth for topography layers")
    ap.add_argument("--sun-altitude", type=float, default=5.0,
                    help="hillshade sun elevation for topography layers")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.list or args.lat is None or args.lon is None:
        list_layers()
        return

    from PIL import Image

    patch = fetch_at_lonlat(args.layer, args.lat, args.lon, args.size, args.zoom)
    array = patch["array"]
    if LAYERS[args.layer].kind == "topography":
        array = hillshade(array, patch["res_m"], args.sun_azimuth, args.sun_altitude)
        array = (array * 255).astype(np.uint8)
    else:
        array = to_u8(array)

    out = args.out or os.path.join(
        REAL_DIR, f"quickmap_{args.layer}_{args.lat:.2f}_{args.lon:.2f}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    Image.fromarray(array).save(out)
    print(f"  wrote {out}  ({array.shape[1]}x{array.shape[0]} px at "
          f"{patch['res_m']:.3f} m/px)")


if __name__ == "__main__":
    main()
