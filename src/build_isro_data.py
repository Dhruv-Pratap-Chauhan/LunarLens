"""
Build LunarLens datasets from real Chandrayaan-2 products.

Reads a PRADAN download tree (see `src/isro_pds4.py`) and produces the image
pairs the dashboard uses, together with the ground-truth transform for each.

Licensing
---------
PRADAN's terms do not permit redistribution, so nothing produced here is
committed or deployed. The outputs land in `data/real/isro/`, which is
git-ignored, and are rebuilt locally from the user's own download. When no
Chandrayaan-2 product is present the application falls back to the public
NASA/JAXA datasets, so a clone still runs.

Product discovery
-----------------
Set `LUNARLENS_ISRO_DIR` to a directory holding one or more product trees.
Otherwise the usual download locations are scanned for `ch2_*` directories.

What gets built
---------------
`ohrc_scale` — an OHRC patch registered against a coarser version of the same
acquisition. The resolution gap is real (the browse product is a 10x decimation
of the strip ISRO ships alongside it), the transform is known exactly, and it
exercises the scale bridge on genuine Chandrayaan-2 imagery.

`ohrc_to_<sensor>` — cross-sensor pairs, built whenever a TMC-2 or IIRS product
covering the same ground is present. Both products are resampled onto one local
metric grid first, because near the pole an equirectangular frame stretches a
square patch of ground by more than tenfold and destroys correspondence.
"""

from __future__ import annotations

import glob
import json
import os

import cv2
import numpy as np
from PIL import Image

from src.config import REAL_DIR
from src.isro_pds4 import (Geometry, find_product, parse_label, read_patch,
                           reproject_to_frame)

Image.MAX_IMAGE_PIXELS = None

ISRO_DIR = os.path.join(REAL_DIR, "isro")
MANIFEST = os.path.join(ISRO_DIR, "manifest.json")

SEARCH_PATHS = [
    os.environ.get("LUNARLENS_ISRO_DIR"),
    os.path.expanduser("~/Downloads"),
    os.path.expanduser("~/Desktop"),
    os.path.expanduser("~/Documents"),
    os.path.join(REAL_DIR, "isro_products"),
]

PAYLOADS = {"ohr": "OHRC", "tmc": "TMC-2", "iir": "IIRS"}
PAYLOAD_GSD = {"OHRC": 0.25, "TMC-2": 5.0, "IIRS": 80.0}


def discover_products() -> dict[str, list[dict]]:
    """Find Chandrayaan-2 product trees, grouped by payload."""
    found: dict[str, list[dict]] = {}
    seen: set[str] = set()
    for base in SEARCH_PATHS:
        if not base or not os.path.isdir(base):
            continue
        for path in sorted(glob.glob(os.path.join(base, "ch2_*"))):
            if not os.path.isdir(path) or path in seen:
                continue
            seen.add(path)
            name = os.path.basename(path).lower()
            payload = next((v for k, v in PAYLOADS.items() if f"_{k}" in name), None)
            if payload is None:
                continue
            parts = find_product(path)
            if not (parts["label"] and parts["geometry"]):
                continue
            found.setdefault(payload, []).append({"dir": path, "parts": parts,
                                                  "payload": payload})
    return found


def _load(product: dict) -> tuple[dict, Geometry]:
    return parse_label(product["parts"]["label"]), Geometry(product["parts"]["geometry"])


def _save(img: np.ndarray, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(img).save(path, optimize=True)
    return path


def build_self_scale_pair(product: dict, payload: str, patch_px: int = 6000,
                          ratio: float = 10.0, rotation_deg: float = 9.0,
                          verbose: bool = True) -> dict | None:
    """
    Any single-band Chandrayaan-2 payload, at full resolution, against a
    decimated copy of the same acquisition.

    This needs no second product and no spatial matching: the reference is
    built from the source itself, so any one download is enough to produce a
    fully validated real-data result. It is how the original OHRC result was
    built, generalised to any 2D payload (OHRC, TMC-2 — not IIRS, whose .qub
    is a 3D spectral cube with a different on-disk layout and is not read by
    this function; see discover_products()/parse_label() before extending it).

    ISRO ships a browse image that is a ~10x decimation of the strip, so this
    ratio is the mission's own, not an invented one. Ground truth is the
    composition of that decimation with a documented rotation standing in for
    pointing error, and is therefore exact.
    """
    label, geom = _load(product)
    img_path = product["parts"]["img"]
    if not img_path or not os.path.exists(img_path):
        return None
    if label.get("bands", 1) > 1:
        if verbose:
            print(f"  {payload}: {label['bands']}-band cube, not a simple 2D raster — skipped "
                  f"(needs per-band handling not yet implemented)")
        return None

    line0 = max(0, label["lines"] // 2 - patch_px // 2)
    samp0 = max(0, label["samples"] // 2 - patch_px // 2)
    patch, window = read_patch(img_path, label, line0, samp0, patch_px, patch_px)
    if min(patch.shape[:2]) < 512:
        return None

    ref = cv2.resize(patch, (int(patch.shape[1] / ratio), int(patch.shape[0] / ratio)),
                     interpolation=cv2.INTER_AREA)
    M = cv2.getRotationMatrix2D((patch.shape[1] / 2, patch.shape[0] / 2), rotation_deg, 1.0)
    W = np.eye(3); W[:2] = M
    src = cv2.warpPerspective(patch, W, (patch.shape[1], patch.shape[0]))
    H_truth = np.diag([1.0 / ratio, 1.0 / ratio, 1.0]) @ np.linalg.inv(W)

    # Keep the stored source manageable; ground truth is rebased to match.
    store_scale = max(1.0, src.shape[1] / 2400.0)
    if store_scale > 1.0:
        src = cv2.resize(src, (int(src.shape[1] / store_scale), int(src.shape[0] / store_scale)),
                         interpolation=cv2.INTER_AREA)
        H_truth = H_truth @ np.diag([store_scale, store_scale, 1.0])

    sx, sy, lon, lat = geom.in_window(*window)
    slug = payload.lower().replace("-", "")
    sp = _save(src, os.path.join(ISRO_DIR, f"{slug}_scale_source.png"))
    rp = _save(ref, os.path.join(ISRO_DIR, f"{slug}_scale_reference.png"))
    gsd = PAYLOAD_GSD.get(payload, 1.0)

    if verbose:
        print(f"  {payload} scale pair: source {src.shape[1]}x{src.shape[0]} "
              f"-> reference {ref.shape[1]}x{ref.shape[0]}  ({ratio:g}x)")

    return {
        "key": f"{slug}_scale",
        "name": f"Chandrayaan-2 {payload} — {ratio:g}x resolution gap",
        "source_image": os.path.relpath(sp, REAL_DIR),
        "reference_image": os.path.relpath(rp, REAL_DIR),
        "source_size_px": [int(src.shape[1]), int(src.shape[0])],
        "reference_size_px": [int(ref.shape[1]), int(ref.shape[0])],
        "H_truth": H_truth.tolist(),
        "scale_ratio": float(ratio),
        "applied_warp": {"rotation_deg": rotation_deg, "scale": 1.0},
        "product": os.path.basename(product["dir"]),
        "payload": payload,
        "source_gsd_m": gsd * store_scale,
        "reference_gsd_m": gsd * ratio,
        "window": list(window),
        "center_deg": {"lat": float(np.mean(lat)) if len(lat) else None,
                       "lon": float(np.mean(lon)) if len(lon) else None},
        "description": (
            f"A patch of a real {payload} strip registered against a {ratio:g}x decimated copy "
            "of the same acquisition — the decimation ratio ISRO's own browse "
            "product uses. Real Chandrayaan-2 imagery, exact ground truth."
        ),
    }


def build_cross_sensor_pair(src_product: dict, ref_product: dict,
                            gsd_m: float = 2.0, size_px: int = 900,
                            verbose: bool = True) -> dict | None:
    """
    Two Chandrayaan-2 payloads over the same ground, on one local metric grid.

    Both are resampled into a north-up frame in metres before matching. Near the
    pole this is not optional: a square patch of ground spans a 13:1 box in
    degrees, and an equirectangular frame stretches it by that factor.
    """
    s_label, s_geom = _load(src_product)
    r_label, r_geom = _load(ref_product)

    sb, rb = s_geom.bounds, r_geom.bounds
    lat0 = (max(sb["lat_min"], rb["lat_min"]) + min(sb["lat_max"], rb["lat_max"])) / 2
    lon0 = (max(sb["lon_min"], rb["lon_min"]) + min(sb["lon_max"], rb["lon_max"])) / 2
    if not (sb["lat_min"] <= lat0 <= sb["lat_max"] and rb["lat_min"] <= lat0 <= rb["lat_max"]):
        if verbose:
            print(f"  {src_product['payload']} and {ref_product['payload']} do not overlap")
        return None

    from src.fetch_lunar_data import local_metric_frame
    frame = local_metric_frame(lat0, lon0, gsd_m, size_px, size_px)

    def render(prod, label, geom):
        browse = prod["parts"]["browse"]
        source = scale = None
        if browse and os.path.exists(browse):
            source = np.array(Image.open(browse).convert("L"))
            scale = label["lines"] / source.shape[0]
        img, info = reproject_to_frame(prod["parts"]["img"], label, geom, frame,
                                       source=source, source_scale=scale or 1.0,
                                       verbose=False)
        return img, info

    src_img, s_info = render(src_product, s_label, s_geom)
    ref_img, r_info = render(ref_product, r_label, r_geom)
    if src_img.std() < 2 or ref_img.std() < 2:
        if verbose:
            print("  one product rendered empty over the shared frame")
        return None

    key = f"{src_product['payload']}_to_{ref_product['payload']}".lower().replace("-", "")
    sp = _save(src_img, os.path.join(ISRO_DIR, f"{key}_source.png"))
    rp = _save(ref_img, os.path.join(ISRO_DIR, f"{key}_reference.png"))

    # Both sit on the same metric grid, so the truth is identity up to the
    # residual georeferencing disagreement between the two payloads — which is
    # exactly the quantity a co-registration tool exists to measure.
    if verbose:
        print(f"  {src_product['payload']} -> {ref_product['payload']} on a "
              f"{size_px}x{size_px} grid @ {gsd_m:g} m/px")

    return {
        "key": key,
        "name": f"Chandrayaan-2 {src_product['payload']} to {ref_product['payload']}",
        "source_image": os.path.relpath(sp, REAL_DIR),
        "reference_image": os.path.relpath(rp, REAL_DIR),
        "source_size_px": [size_px, size_px],
        "reference_size_px": [size_px, size_px],
        "H_truth": np.eye(3).tolist(),
        "truth_is_georeferenced": True,
        "source_gsd_m": gsd_m, "reference_gsd_m": gsd_m,
        "grid_gsd_m": gsd_m,
        "center_deg": {"lat": lat0, "lon": lon0},
        "payload": src_product["payload"],
        "reference_payload": ref_product["payload"],
        "geometry_fit_residual_px": {src_product["payload"]: s_info["geometry_fit_residual_px"],
                                     ref_product["payload"]: r_info["geometry_fit_residual_px"]},
        "description": (
            f"Real {src_product['payload']} and {ref_product['payload']} acquisitions over the "
            f"same ground, resampled onto one local metric grid. Residual error is the "
            f"georeferencing disagreement between the two payloads."
        ),
    }


def build_isro_to_basemap_pair(product: dict, payload: str,
                               basemap_key: str = "wac_basemap",
                               gsd_m: float = 4.0, size_px: int = 900,
                               verbose: bool = True) -> dict | None:
    """
    A real Chandrayaan-2 payload registered onto an independent reference
    basemap -- this is the actual task, not a self-consistency check.

    Earlier this module's headline "real data" result was a payload aligned to
    a decimated copy of *itself*: a useful pipeline benchmark (see
    build_self_scale_pair and docs/BENCHMARKS.md), but not the thing the app
    exists to do. Source and reference must be independent acquisitions. This
    function fetches an actual basemap -- a public, georeferenced NASA/JAXA
    product via fetch_lunar_data, since PRADAN does not (as far as this
    codebase has found) ship a standalone lunar basemap product of its own --
    and registers the real ISRO payload onto it.

    Both are resampled onto one local metric grid centred on the payload's own
    footprint, for the same reason as build_cross_sensor_pair: near the pole an
    equirectangular frame stretches a square patch of ground past recognition.
    """
    from src.fetch_lunar_data import fetch_local_metric, local_metric_frame

    label, geom = _load(product)
    bounds = geom.bounds
    lat0 = (bounds["lat_min"] + bounds["lat_max"]) / 2
    lon0 = (bounds["lon_min"] + bounds["lon_max"]) / 2

    frame = local_metric_frame(lat0, lon0, gsd_m, size_px, size_px)
    try:
        ref_img, ref_meta = fetch_local_metric(basemap_key, lat0, lon0, gsd_m=gsd_m,
                                               width_px=size_px, height_px=size_px,
                                               verbose=False)
    except Exception as e:  # noqa: BLE001 — network/coverage failure, not a bug to crash on
        if verbose:
            print(f"  {payload} -> {basemap_key}: could not fetch basemap tile "
                  f"({type(e).__name__}: {e})")
        return None
    if ref_img.std() < 2:
        if verbose:
            print(f"  {payload} -> {basemap_key}: basemap tile is empty at this location "
                  f"(no coverage)")
        return None

    src_img, s_info = reproject_to_frame(product["parts"]["img"], label, geom, frame,
                                         verbose=False)
    if src_img.std() < 2:
        if verbose:
            print(f"  {payload} -> {basemap_key}: source reprojection is empty")
        return None

    ref_gray = ref_img if ref_img.ndim == 2 else np.asarray(
        Image.fromarray(ref_img).convert("L"))

    slug = payload.lower().replace("-", "")
    sp = _save(src_img, os.path.join(ISRO_DIR, f"{slug}_to_basemap_source.png"))
    rp = _save(ref_gray, os.path.join(ISRO_DIR, f"{slug}_to_basemap_reference.png"))

    if verbose:
        print(f"  {payload} -> basemap ({basemap_key}): {size_px}x{size_px} "
              f"@ {gsd_m:g} m/px (source geometry-fit residual "
              f"{s_info['geometry_fit_residual_px']:.2f} px)")

    return {
        "key": f"{slug}_to_basemap",
        "name": f"Chandrayaan-2 {payload} onto a reference basemap",
        "source_image": os.path.relpath(sp, REAL_DIR),
        "reference_image": os.path.relpath(rp, REAL_DIR),
        "source_size_px": [size_px, size_px],
        "reference_size_px": [size_px, size_px],
        # Both sit on the frame's own metric grid by construction; the truth
        # transform is identity up to each side's own georeferencing residual
        # -- same convention as build_cross_sensor_pair.
        "H_truth": np.eye(3).tolist(),
        "truth_is_georeferenced": True,
        "source_gsd_m": gsd_m, "reference_gsd_m": gsd_m,
        "center_deg": {"lat": lat0, "lon": lon0},
        "payload": payload,
        "basemap": basemap_key,
        "basemap_credit": ref_meta.get("credit"),
        "geometry_fit_residual_px": s_info["geometry_fit_residual_px"],
        "description": (
            f"A real {payload} acquisition registered onto an independent reference "
            f"basemap ({ref_meta.get('instrument', basemap_key)}) -- source and reference "
            f"are two separate products, not a self-consistency check."
        ),
    }


def build(force: bool = False, verbose: bool = True) -> dict | None:
    """Build every Chandrayaan-2 dataset that the available products support."""
    if os.path.exists(MANIFEST) and not force:
        try:
            man = json.load(open(MANIFEST))
            if all(os.path.exists(os.path.join(REAL_DIR, p)) for p in man.get("_files", [])):
                return man
        except Exception:  # noqa: BLE001 — a damaged manifest just triggers a rebuild
            pass

    products = discover_products()
    if not products:
        return None
    if verbose:
        print("Chandrayaan-2 products found: " +
              ", ".join(f"{k} x{len(v)}" for k, v in products.items()))

    datasets, files = [], []

    # The actual task: each payload registered onto an independent reference
    # basemap. Tried first and preferred for anything UI-facing (see app.py) --
    # a self-consistency pair is a benchmark, not a demonstration of alignment.
    for payload in ("OHRC", "TMC-2", "IIRS"):
        if payload not in products:
            continue
        try:
            rec = build_isro_to_basemap_pair(products[payload][0], payload, verbose=verbose)
        except Exception as e:  # noqa: BLE001 — one payload's failure must not sink the rest
            if verbose:
                print(f"  {payload} -> basemap failed: {type(e).__name__}: {e}")
            rec = None
        if rec:
            datasets.append(rec)

    # A self-scale pair needs only one product and no spatial matching -- kept
    # as a pipeline benchmark (docs/BENCHMARKS.md), not surfaced as "the" demo.
    # IIRS's spectral cube is skipped inside the function until it has its own
    # reader; a failure there must not stop OHRC/TMC-2 from being built.
    for payload in ("OHRC", "TMC-2", "IIRS"):
        if payload not in products:
            continue
        try:
            rec = build_self_scale_pair(products[payload][0], payload, verbose=verbose)
        except Exception as e:  # noqa: BLE001 — one payload's failure must not sink the rest
            if verbose:
                print(f"  {payload} self-scale pair failed: {type(e).__name__}: {e}")
            rec = None
        if rec:
            datasets.append(rec)

    # Cross-sensor pairs need spatial overlap, which is not guaranteed —
    # attempted opportunistically, never required.
    pairs = [("OHRC", "TMC-2"), ("OHRC", "IIRS"), ("TMC-2", "IIRS")]
    for a, b in pairs:
        if a not in products or b not in products:
            continue
        try:
            rec = build_cross_sensor_pair(products[a][0], products[b][0], verbose=verbose)
        except Exception as e:  # noqa: BLE001 — an unmatched pair must not sink the build
            if verbose:
                print(f"  {a}->{b} cross-sensor pair failed: {type(e).__name__}: {e}")
            rec = None
        if rec:
            datasets.append(rec)

    if not datasets:
        return None
    for d in datasets:
        files += [d["source_image"], d["reference_image"]]

    manifest = {
        "_about": "Real Chandrayaan-2 products from ISRO PRADAN. Not redistributable — "
                  "built locally from the operator's own download and git-ignored.",
        "_source": "https://pradan.issdc.gov.in/ch2/",
        "_products": {k: [os.path.basename(p["dir"]) for p in v] for k, v in products.items()},
        "datasets": datasets,
        "_files": files,
    }
    os.makedirs(ISRO_DIR, exist_ok=True)
    json.dump(manifest, open(MANIFEST, "w"), indent=2)
    if verbose:
        print(f"  manifest -> {MANIFEST} ({len(datasets)} datasets)")
    return manifest


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    m = build(force=a.force)
    if m is None:
        print("No Chandrayaan-2 products found. Set LUNARLENS_ISRO_DIR to a "
              "directory containing PRADAN product trees.")
    else:
        for d in m["datasets"]:
            print(f"  {d['key']:24s} {d['name']}")
