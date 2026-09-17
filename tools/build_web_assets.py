"""
Bake the static assets for the web frontend (web/).

    python -m tools.build_web_assets            # build what is missing
    python -m tools.build_web_assets --force    # rebuild everything

Three kinds of output, all committed so the site runs offline:

  vendor   three.js and the Manrope variable font, pinned, with their licences.
  lunar    textures, a heightmap and story data for the landing page's 3D scene,
           baked from public NASA/JAXA data through the project's own tile
           clients: the LRO WAC global mosaic (Moon Trek) for the globe, and
           LOLA stacked elevation + the LROC NAC polar controlled mosaic
           (QuickMap) for the south-pole terrain.
  story    tie-points from a real engine run on that public NAC data, so the
           matching and verification chapters draw real correspondences.

No Chandrayaan-2 imagery is used. PRADAN terms forbid redistribution and these
files are committed; the story quotes the 1334 m correction measured on the real
OHRC product (docs/BENCHMARKS.md 10.8) but illustrates it with LRO data.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import sys
import urllib.request

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
WEB = os.path.join(ROOT, "web")
VENDOR = os.path.join(WEB, "vendor")
FONTS = os.path.join(WEB, "fonts")
LUNAR = os.path.join(WEB, "assets", "lunar")

THREE_VERSION = "0.170.0"
MANROPE_VERSION = "5.1.0"
DOWNLOADS = {
    os.path.join(VENDOR, "three.module.min.js"):
        f"https://cdn.jsdelivr.net/npm/three@{THREE_VERSION}/build/three.module.min.js",
    os.path.join(VENDOR, "THREE-LICENSE.txt"):
        f"https://cdn.jsdelivr.net/npm/three@{THREE_VERSION}/LICENSE",
    os.path.join(FONTS, "Manrope-Variable.woff2"):
        f"https://cdn.jsdelivr.net/npm/@fontsource-variable/manrope@{MANROPE_VERSION}/files/manrope-latin-wght-normal.woff2",
    os.path.join(FONTS, "Manrope-OFL.txt"):
        f"https://cdn.jsdelivr.net/npm/@fontsource-variable/manrope@{MANROPE_VERSION}/LICENSE",
    os.path.join(FONTS, "IBMPlexMono-400.woff2"):
        "https://cdn.jsdelivr.net/npm/@fontsource/ibm-plex-mono@5.1.0/files/ibm-plex-mono-latin-400-normal.woff2",
    os.path.join(FONTS, "IBMPlexMono-500.woff2"):
        "https://cdn.jsdelivr.net/npm/@fontsource/ibm-plex-mono@5.1.0/files/ibm-plex-mono-latin-500-normal.woff2",
    os.path.join(FONTS, "IBMPlexMono-OFL.txt"):
        "https://cdn.jsdelivr.net/npm/@fontsource/ibm-plex-mono@5.1.0/LICENSE",
}

# The OHRC window registered in docs/BENCHMARKS.md 10.8, at its corrected
# position, and the correction itself in south-polar stereographic metres.
TRUE_LONLAT = (25.9710, -85.1127)
CORRECTION_M = (-306.0, -1298.0)          # registered minus nominal (x, y)
STRIP_M = 1052.0                          # ground width of that window
REF_M = 2400.0                            # story matching extent at z12
SCENE_M = 6000.0                          # terrain box: holds both positions
HEIGHT_GRID = 257                         # vertices per side of the terrain mesh


def _say(msg: str) -> None:
    print(f"  {msg}", flush=True)


def _save_jpeg(img: np.ndarray, path: str, quality: int = 82) -> None:
    Image.fromarray(img).save(path, "JPEG", quality=quality, optimize=True, progressive=True)
    _say(f"{os.path.relpath(path, ROOT)}  {os.path.getsize(path) / 1024:.0f} KB")


def vendor(force: bool) -> None:
    for path, url in DOWNLOADS.items():
        if os.path.exists(path) and not force:
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "LunarLens asset build"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        with open(path, "wb") as fh:
            fh.write(data)
        _say(f"{os.path.relpath(path, ROOT)}  {len(data) / 1024:.0f} KB")


def globe(force: bool) -> None:
    """LRO WAC global mosaic, equirectangular, 2048 x 1024, plus a still poster."""
    out = os.path.join(LUNAR, "moon_wac_2048.jpg")
    if os.path.exists(out) and not force:
        return
    from src.fetch_lunar_data import PRODUCTS, _fetch_tile

    z = 2                                  # 8 x 4 tiles of 256 px -> 2048 x 1024
    product = PRODUCTS["wac_basemap"]
    canvas = np.zeros((256 * 2 ** z, 512 * 2 ** z, 3), np.uint8)
    for row in range(2 ** z):
        for col in range(2 ** (z + 1)):
            tile = _fetch_tile(product, z, row, col)
            if tile is None:
                raise RuntimeError(f"WAC tile z{z} r{row} c{col} unavailable")
            canvas[row * 256:(row + 1) * 256, col * 256:(col + 1) * 256] = np.asarray(tile)
    gray = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY)
    _save_jpeg(gray, out, quality=84)
    _poster_globe(gray)


def relief(force: bool) -> None:
    """
    Normal map for the globe from the LOLA + Kaguya merged DEM, 2048 x 1024.

    Trek serves this DEM as 8-bit grey (height) + alpha, and only between 60 N
    and 60 S. Relief is faded out before that edge so the poles, which the
    story turns toward the camera, carry no seam; the WAC texture's own shading
    carries them instead.
    """
    out = os.path.join(LUNAR, "moon_normal_2048.jpg")
    if os.path.exists(out) and not force:
        return
    from src.fetch_lunar_data import Product, _fetch_tile

    dem = Product(layer="LRO_LOLAKaguya_DEM_60N60S_512ppd", ext="png", max_zoom=10,
                  instrument="LOLA + Kaguya TC merged DEM", mission="LRO / Kaguya", agency="NASA/JAXA",
                  kind="topography", native_res_m=59.0, analog="", note="")
    z = 3                                  # 16 x 8 tiles of 256 px -> 4096 x 2048
    h = np.zeros((256 * 2 ** z, 512 * 2 ** z), np.float32)
    valid = np.zeros_like(h, dtype=np.uint8)
    for row in range(2 ** z):
        for col in range(2 ** (z + 1)):
            tile = _fetch_tile(dem, z, row, col)          # RGB-converted by the fetcher
            if tile is None:
                continue
            # The fetcher converts to RGB, which drops alpha; refetch the raw
            # tile from its cache path to keep the coverage mask.
            from src.fetch_lunar_data import CACHE_DIR
            raw = Image.open(os.path.join(CACHE_DIR, f"{dem.layer}_{z}_{row}_{col}.{dem.ext}"))
            la = np.asarray(raw.convert("LA"), dtype=np.float32)
            y0, x0 = row * 256, col * 256
            h[y0:y0 + 256, x0:x0 + 256] = la[..., 0]
            valid[y0:y0 + 256, x0:x0 + 256] = (la[..., 1] > 0).astype(np.uint8)

    # Fill outside coverage from the nearest valid heights so gradients at the
    # edge stay small, then work at the output resolution.
    h8 = np.clip(h, 0, 255).astype(np.uint8)
    h8 = cv2.inpaint(h8, (1 - valid) * 255, 5, cv2.INPAINT_TELEA) if valid.min() == 0 else h8
    height = cv2.resize(h8.astype(np.float32), (2048, 1024), interpolation=cv2.INTER_AREA)
    height = cv2.GaussianBlur(height, (0, 0), 1.2)

    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) / 8.0      # grey levels per pixel, east
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) / 8.0      # grey levels per pixel, south
    lat = np.linspace(90, -90, 1024, dtype=np.float32)[:, None]
    gx = gx / np.maximum(np.cos(np.radians(lat)), 0.2)           # pixels shrink eastward toward the poles
    band = np.abs(lat) < 50
    k = 0.35 / max(float(np.percentile(np.hypot(gx, gy)[np.broadcast_to(band, gx.shape)], 95)), 1e-3)
    fade = np.clip((59.0 - np.abs(lat)) / (59.0 - 52.0), 0.0, 1.0)
    fade = fade * fade * (3 - 2 * fade)
    # Tangent frame: x = east, y = north (image y points south, so north slope is +gy).
    nx, ny = -gx * k * fade, gy * k * fade
    nz = np.ones_like(nx)
    n = np.stack([nx, ny, nz], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    rgb = np.clip((n + 1.0) * 127.5, 0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(out, quality=90, optimize=True)
    _say(f"{os.path.relpath(out, ROOT)}  {os.path.getsize(out) / 1024:.0f} KB  (relief gain {k:.3f})")


def _poster_globe(eq: np.ndarray, size: int = 1400) -> None:
    """Orthographic render of the globe under a low sun, for no-WebGL fallback."""
    h, w = eq.shape
    ys, xs = np.mgrid[0:size, 0:size]
    nx = (xs - size / 2 + 0.5) / (size / 2 * 0.86)
    ny = -(ys - size / 2 + 0.5) / (size / 2 * 0.86)
    r2 = nx ** 2 + ny ** 2
    inside = r2 <= 1.0
    nz = np.sqrt(np.clip(1.0 - r2, 0, 1))
    tilt = math.radians(-28)               # tip the south pole towards the viewer
    y2 = ny * math.cos(tilt) - nz * math.sin(tilt)
    z2 = ny * math.sin(tilt) + nz * math.cos(tilt)
    lat = np.degrees(np.arcsin(np.clip(y2, -1, 1)))
    lon = np.degrees(np.arctan2(nx, z2)) + 20.0
    u = ((lon + 180.0) % 360.0) / 360.0 * (w - 1)
    v = (90.0 - lat) / 180.0 * (h - 1)
    tex = cv2.remap(eq.astype(np.float32), u.astype(np.float32), v.astype(np.float32),
                    cv2.INTER_LINEAR)
    sun = np.array([-0.62, 0.18, 0.76])
    lambert = np.clip(nx * sun[0] + ny * sun[1] + nz * sun[2], 0, 1) ** 0.85
    img = np.where(inside, tex * (0.06 + 0.94 * lambert), 0)
    img = np.clip(img * 1.08, 0, 255).astype(np.uint8)
    _save_jpeg(img, os.path.join(LUNAR, "poster_globe.jpg"), quality=80)


def pole(force: bool) -> dict:
    """LOLA heights + NAC mosaic around the corrected OHRC window."""
    meta_path = os.path.join(LUNAR, "pole_meta.json")
    if os.path.exists(meta_path) and not force:
        with open(meta_path) as fh:
            return json.load(fh)
    from src.fetch_quickmap import fetch_extent, hillshade, lonlat_to_stereo, to_u8

    tx, ty = [float(v) for v in lonlat_to_stereo(*TRUE_LONLAT)]
    nominal = (tx - CORRECTION_M[0], ty - CORRECTION_M[1])
    cx, cy = (tx + nominal[0]) / 2, (ty + nominal[1]) / 2      # box holds both

    nac = fetch_extent("nac_polar", cx, cy, SCENE_M, 11, verbose=False)
    dem = fetch_extent("lola_dem", cx, cy, SCENE_M, 11, verbose=False)
    tex = to_u8(nac["array"])
    heights = np.nan_to_num(dem["array"], nan=float(np.nanmean(dem["array"])))

    _save_jpeg(cv2.resize(tex, (1024, 1024), interpolation=cv2.INTER_AREA),
               os.path.join(LUNAR, "pole_nac_1024.jpg"), quality=82)

    small = cv2.resize(heights.astype(np.float32), (HEIGHT_GRID, HEIGHT_GRID),
                       interpolation=cv2.INTER_AREA)
    lo, hi = float(small.min()), float(small.max())
    q = np.round((small - lo) / max(hi - lo, 1e-6) * 65535).astype("<u2")
    hpath = os.path.join(LUNAR, "pole_height_257.u16")
    q.tofile(hpath)
    _say(f"{os.path.relpath(hpath, ROOT)}  {os.path.getsize(hpath) / 1024:.0f} KB")

    shade = hillshade(heights, nac["res_m"], azimuth_deg=0.0, altitude_deg=6.0)
    poster = np.clip(tex.astype(np.float32) * (0.18 + 0.95 * shade), 0, 255).astype(np.uint8)
    _save_jpeg(cv2.resize(poster, (1400, 1400), interpolation=cv2.INTER_AREA),
               os.path.join(LUNAR, "poster_pole.jpg"), quality=78)

    def to_uv(x, y):
        return [(x - (cx - SCENE_M / 2)) / SCENE_M, ((cy + SCENE_M / 2) - y) / SCENE_M]

    meta = {
        "source": "LOLA stacked elevation (qts_demstack) and LROC NAC Polar Average "
                  "Controlled Mosaic (lnpole_avg) via LROC QuickMap; public NASA data",
        "scene_m": SCENE_M, "grid": HEIGHT_GRID, "height_min_m": lo, "height_max_m": hi,
        "true_uv": to_uv(tx, ty), "nominal_uv": to_uv(*nominal),
        "strip_m": STRIP_M, "correction_m": math.hypot(*CORRECTION_M),
        "true_lonlat": TRUE_LONLAT,
    }
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    _say(os.path.relpath(meta_path, ROOT))
    return meta


def story(meta: dict, force: bool) -> None:
    """
    The strip, and its tie-points from a real engine run.

    The strip is the NAC mosaic at the true position. To give the matcher an
    honest problem rather than an identity, it is rotated, rescaled and relit
    before matching -- the run's own verification decides which tie-points hold.
    """
    out = os.path.join(LUNAR, "story_tiepoints.json")
    if os.path.exists(out) and not force:
        return
    from src.fetch_quickmap import fetch_extent, lonlat_to_stereo, to_u8
    from src.pipeline import LunarRegistrationPipeline

    # Match at z12 (1.8 m/px) around the true position, then express every
    # tie-point in the scene's texture coordinates. The 1024 px scene texture is
    # ~6 m/px -- too coarse to be an honest matching problem on its own.
    tx, ty = [float(v) for v in lonlat_to_stereo(*meta["true_lonlat"])]
    nac = fetch_extent("nac_polar", tx, ty, REF_M, 12, verbose=False)
    ref = to_u8(nac["array"])
    res_m = float(nac["res_m"])
    c = ref.shape[0] / 2.0
    half = int(round(meta["strip_m"] / res_m / 2))
    ci = ref.shape[0] // 2
    strip = ref[ci - half:ci + half, ci - half:ci + half]
    side = strip.shape[0]
    _save_jpeg(cv2.resize(strip, (384, 384), interpolation=cv2.INTER_AREA),
               os.path.join(LUNAR, "story_strip.jpg"), quality=84)

    rot = cv2.getRotationMatrix2D((side / 2, side / 2), 11.0, 0.94)
    src = cv2.warpAffine(strip, rot, (side, side), borderMode=cv2.BORDER_REFLECT)
    src = np.clip(255.0 * (src / 255.0) ** 1.7, 0, 255).astype(np.uint8)   # lower sun

    with contextlib.redirect_stdout(io.StringIO()):
        pipe = LunarRegistrationPipeline()
        res = pipe.run(src, ref, save_visuals=False, enable_mc_dropout=False)
    mr, vr, rep = res["match_result"], res["verify_result"], res["report"]
    sk = np.asarray(mr["source_keypoints"], float).reshape(-1, 2)
    rk = np.asarray(mr["reference_keypoints"], float).reshape(-1, 2)
    mask = vr.get("inlier_mask")
    mask = np.ones(len(sk), bool) if mask is None else np.asarray(mask, bool)

    rng = np.random.default_rng(7)
    inl, outl = np.flatnonzero(mask), np.flatnonzero(~mask)
    keep = np.concatenate([rng.choice(inl, min(len(inl), 120), replace=False) if len(inl) else [],
                           rng.choice(outl, min(len(outl), 30), replace=False) if len(outl) else []]).astype(int)

    # Source keypoints are in the rotated strip; undo the rotation so they sit
    # on the unrotated strip texture drawn in the scene.
    inv = cv2.invertAffineTransform(rot)
    sh, sw = res["source_raw"].shape[:2]
    rh, rw = res["reference_raw"].shape[:2]
    s_px = sk[keep] * [side / sw, side / sh]              # working res -> strip pixels
    s_unrot = np.c_[s_px, np.ones(len(keep))] @ inv.T
    r_px = rk[keep] * [ref.shape[1] / rw, ref.shape[0] / rh]
    su, sv = meta["true_uv"]
    terrain_uv = np.c_[su + (r_px[:, 0] - c) * res_m / meta["scene_m"],
                       sv + (r_px[:, 1] - c) * res_m / meta["scene_m"]]
    payload = {
        "run": {"estimator": rep.get("estimator"), "inliers": int(rep.get("inlier_match_count", 0)),
                "candidates": int(rep.get("total_matches", 0)),
                "rmse_px": float(rep["rmse"]) if np.isfinite(rep.get("rmse", np.inf)) else None,
                "note": "Real engine run on public LROC NAC data; the source strip was rotated "
                        "11 deg, scaled 0.94x and relit before matching."},
        "strip_uv": (s_unrot / side).round(4).tolist(),
        "terrain_uv": terrain_uv.round(4).tolist(),
        "inlier": mask[keep].tolist(),
    }
    with open(out, "w") as fh:
        json.dump(payload, fh)
    _say(f"{os.path.relpath(out, ROOT)}  {len(keep)} tie-points "
         f"({int(mask[keep].sum())} verified), run: {payload['run']['inliers']}/"
         f"{payload['run']['candidates']} inliers")


GALLERY = os.path.join(ROOT, "web", "assets", "gallery")


def gallery(force: bool) -> None:
    """
    Before/after composites from real engine runs on the bundled public example
    pairs (NASA LRO, JAXA Kaguya, Clementine). "Before" lays the source over the
    reference as delivered; "after" lays the registered source over it. Pairs
    from Chandrayaan-2 products are never used: PRADAN forbids redistribution.
    """
    out = os.path.join(GALLERY, "gallery.json")
    if os.path.exists(out) and not force:
        return
    import re

    from src import service
    from src.config import REAL_DIR
    from src.data_loader import load_image
    from src.pipeline import LunarRegistrationPipeline

    os.makedirs(GALLERY, exist_ok=True)
    catalogue = service.load_catalogue()
    real = catalogue.get("real") or {}
    by_name = {g["name"]: g for g in real.get("gallery", [])}
    isro_dir = os.path.join(REAL_DIR, "isro")
    with contextlib.redirect_stdout(io.StringIO()):
        pipe = LunarRegistrationPipeline()

    def blend(a, b):
        a = a.astype(np.float32); b = b.astype(np.float32)
        img = np.clip(0.5 * a + 0.5 * b, 0, 255).astype(np.uint8)
        h, w = img.shape[:2]
        k = min(1.0, 900 / max(h, w))
        return cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else img

    pairs = []
    for ex in catalogue["examples"]:
        if ex["badge"] == "Control" or str(ex["src"]).startswith(isro_dir) or str(ex["ref"]).startswith(isro_dir):
            continue
        src, ref = load_image(ex["src"]), load_image(ex["ref"])
        with contextlib.redirect_stdout(io.StringIO()):
            res = pipe.run(src, ref, save_visuals=False, enable_mc_dropout=False)
        service.attach_ground_truth(res, ex.get("gt"))
        rep = res["report"]
        if res.get("homography") is None or not rep.get("inlier_match_count"):
            _say(f"skip {ex['name']}: not registered ({res['verify_result'].get('rejection_reason')})")
            continue
        r = service.to_u8(res["reference_raw"])
        naive = cv2.resize(service.to_u8(res["source_raw"]), (r.shape[1], r.shape[0]), interpolation=cv2.INTER_LINEAR)
        warped = service.to_u8(res["warped_source"])
        slug = re.sub(r"[^a-z0-9]+", "-", ex["name"].split(" — ")[0].lower()).strip("-")
        _save_jpeg(blend(naive, r), os.path.join(GALLERY, f"{slug}_before.jpg"), quality=82)
        _save_jpeg(blend(warped, r), os.path.join(GALLERY, f"{slug}_after.jpg"), quality=82)
        g = by_name.get(ex["name"], {})
        pairs.append({
            "slug": slug, "name": ex["name"], "badge": ex["badge"], "desc": g.get("description", ex["desc"]),
            "source_instrument": g.get("source", {}).get("instrument", ""),
            "reference_instrument": g.get("reference", {}).get("instrument", ""),
            "before": f"{slug}_before.jpg", "after": f"{slug}_after.jpg",
            "inliers": int(rep["inlier_match_count"]), "candidates": int(rep["total_matches"]),
            "rmse_px": round(float(rep["rmse"]), 3),
            "gt_rmse": round(float(rep["gt_rmse"]), 3) if "gt_rmse" in rep else None,
        })
        _say(f"{slug}: {rep['inlier_match_count']}/{rep['total_matches']} inliers, "
             f"GT {rep.get('gt_rmse', float('nan')):.2f} px")
    with open(out, "w") as fh:
        json.dump({"source": "Real LunarLens runs on public NASA/JAXA example pairs (flat mode, no MC Dropout).",
                   "pairs": pairs}, fh, indent=2)
    _say(f"{os.path.relpath(out, ROOT)}  {len(pairs)} pairs")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--force", action="store_true", help="rebuild everything")
    args = ap.parse_args()
    os.makedirs(LUNAR, exist_ok=True)
    print("vendor"); vendor(args.force)
    print("globe"); globe(args.force)
    print("relief"); relief(args.force)
    print("pole"); meta = pole(args.force)
    print("story"); story(meta, args.force)
    print("gallery"); gallery(args.force)
    total = sum(os.path.getsize(os.path.join(LUNAR, f)) for f in os.listdir(LUNAR))
    print(f"lunar assets: {total / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
