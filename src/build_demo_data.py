"""
Build the LunarLens demo datasets from real spacecraft imagery.

Everything produced here comes from genuine lunar science data (LRO, Kaguya,
Clementine) served by NASA Solar System Treks. Nothing is procedurally drawn.

Ground truth
------------
Every Trek product is georeferenced to the same lunar equirectangular grid, so
a patch's geographic footprint is known exactly. That gives us a closed-form
transform between any two patches:

    source pixel -> lon/lat -> reference pixel

which is a pure scale+translation matrix `H_georef`. On top of that we apply a
documented geometric warp `W` (rotation, scale, shift, slight projective tilt)
that stands in for real spacecraft pointing and attitude error. The registration
the pipeline must recover is therefore

    H_truth = H_georef @ inv(W)

and it is known to machine precision — which is what lets the dashboard report a
threshold-independent ground-truth error on *real* imagery, not just on
synthetic pairs.

The source patch is deliberately a smaller, finer sub-region of the reference,
mirroring the actual ISRO problem: locate a narrow high-resolution strip inside
a coarse global basemap.

Run:
    python -m src.build_demo_data           # build everything (cached)
    python -m src.build_demo_data --force   # re-download and rebuild
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image

from src.config import REAL_DIR
from src.fetch_lunar_data import PRODUCTS, SITES, fetch_patch

MANIFEST_PATH = os.path.join(REAL_DIR, "manifest.json")


# ── Geometry ────────────────────────────────────────────────────────────
def georef_homography(src_meta: dict, ref_meta: dict) -> np.ndarray:
    """
    Closed-form transform mapping source-patch pixels to reference-patch
    pixels, derived purely from the two geographic bounding boxes.
    """
    s, r = src_meta["bbox_deg"], ref_meta["bbox_deg"]
    Ws, Hs = src_meta["size_px"]
    Wr, Hr = ref_meta["size_px"]

    dlon_s, dlat_s = s["lon_max"] - s["lon_min"], s["lat_max"] - s["lat_min"]
    dlon_r, dlat_r = r["lon_max"] - r["lon_min"], r["lat_max"] - r["lat_min"]

    sx = (dlon_s / Ws) * Wr / dlon_r
    sy = (dlat_s / Hs) * Hr / dlat_r
    tx = (s["lon_min"] - r["lon_min"]) * Wr / dlon_r
    ty = (r["lat_max"] - s["lat_max"]) * Hr / dlat_r

    return np.array([[sx, 0.0, tx],
                     [0.0, sy, ty],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def make_warp(w: int, h: int, rotation_deg: float, scale: float,
              shift_x: float, shift_y: float, tilt: float = 0.0) -> np.ndarray:
    """A documented pointing-error warp: rotate, scale, translate, slight tilt."""
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rotation_deg, scale)
    M[0, 2] += shift_x
    M[1, 2] += shift_y
    W = np.eye(3, dtype=np.float64)
    W[:2] = M
    if tilt:
        W[2, 0] = tilt / w
        W[2, 1] = tilt * 0.6 / h
    return W


def apply_warp(img: np.ndarray, W: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.warpPerspective(img, W, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def to_gray_u8(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img


def _save(img: np.ndarray, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(img).save(path, optimize=True)
    return path


# ── Dataset definitions ─────────────────────────────────────────────────
# Each source carries a documented warp standing in for spacecraft pointing
# error. Reference patches are never warped — they are the fixed basemap.
#
# Span/zoom choices are constrained by two things learned from testing against
# ground truth: a patch below roughly 400 px yields too few keypoints to verify,
# and a linear scale gap much beyond ~3x defeats sparse matching without the
# hierarchical bridge. Clementine in particular is only served to zoom 6, so its
# patches must cover a wide area to be large enough in pixels.
#
MODE1 = {
    "site": "tycho",
    "reference": {"product": "wac_basemap", "span": 3.2},
    "source": {"product": "kaguya_tc", "span": 2.3, "zoom": 8,
               "warp": dict(rotation_deg=-12.0, scale=0.95, shift_x=16.0,
                            shift_y=-11.0, tilt=0.25)},
}

MODE2 = {
    "site": "aristarchus",
    "span": 4.4,
    "basemap": {"product": "wac_basemap"},
    "sensors": [
        {"key": "ohrc", "product": "kaguya_tc", "zoom": 8, "span": 2.6,
         "label": "High-resolution optical", "analog": "OHRC (0.25 m)",
         "warp": dict(rotation_deg=10.0, scale=0.96, shift_x=-14.0, shift_y=9.0, tilt=0.2)},
        {"key": "tmc2", "product": "lola_hillshade", "zoom": 8, "span": 3.2,
         "label": "Terrain / topography", "analog": "TMC-2 (5 m)",
         "warp": dict(rotation_deg=-8.0, scale=1.03, shift_x=12.0, shift_y=13.0, tilt=0.0)},
        {"key": "iirs", "product": "clementine_feo", "span": 4.2,
         "label": "Spectral mineral map", "analog": "IIRS (80 m)",
         "warp": dict(rotation_deg=6.0, scale=0.97, shift_x=-8.0, shift_y=-6.0, tilt=0.0)},
    ],
}

GALLERY = [
    {"key": "copernicus_kaguya_wac", "site": "copernicus",
     "name": "Copernicus — Kaguya TC to LRO WAC",
     "src": {"product": "kaguya_tc", "span": 2.6, "zoom": 8},
     "ref": {"product": "wac_basemap", "span": 3.6},
     "warp": dict(rotation_deg=15.0, scale=0.94, shift_x=-16.0, shift_y=12.0, tilt=0.25),
     "desc": "93 km terraced crater. A JAXA Kaguya optical patch localised inside a NASA LRO global mosaic."},
    {"key": "apollo11_nac", "site": "apollo11",
     "name": "Apollo 11 — LROC NAC sub-metre mosaic",
     "src": {"product": "nac_apollo11", "span": 0.030, "zoom": 14},
     "ref": {"product": "nac_apollo11", "span": 0.042, "zoom": 14},
     "warp": dict(rotation_deg=-11.0, scale=0.95, shift_x=14.0, shift_y=-10.0, tilt=0.2),
     "desc": "Tranquility Base at 1.3 m/px — the closest available analogue to OHRC's 0.25 m detail."},
    {"key": "aristarchus_feo_wac", "site": "aristarchus",
     "name": "Aristarchus — Clementine iron map to LRO WAC",
     "src": {"product": "clementine_feo", "span": 4.2},
     "ref": {"product": "wac_basemap", "span": 5.0},
     "warp": dict(rotation_deg=10.0, scale=0.96, shift_x=9.0, shift_y=7.0, tilt=0.0),
     "desc": "The hardest modality gap: a false-colour FeO abundance map registered onto grey optical imagery."},
    {"key": "tycho_lola_wac", "site": "tycho",
     "name": "Tycho — LOLA topography to LRO WAC",
     "src": {"product": "lola_hillshade", "span": 1.8, "zoom": 9},
     "ref": {"product": "wac_basemap", "span": 2.6},
     "warp": dict(rotation_deg=-13.0, scale=1.02, shift_x=-11.0, shift_y=14.0, tilt=0.2),
     "desc": "Laser-altimeter shaded relief onto camera imagery — cross-modal in the strictest sense."},
    {"key": "marius_kaguya_wac", "site": "marius",
     "name": "Marius Hills — volcanic dome field",
     "src": {"product": "kaguya_tc", "span": 2.0, "zoom": 8},
     "ref": {"product": "wac_basemap", "span": 2.8},
     "warp": dict(rotation_deg=9.0, scale=0.97, shift_x=13.0, shift_y=-9.0, tilt=0.0),
     "desc": "Low-relief volcanic terrain — few sharp corners, a deliberately harder feature-matching case."},
]


def _fetch(spec: dict, site_key: str, default_span: float | None = None):
    site = SITES[site_key]
    return fetch_patch(spec["product"], site.lat, site.lon,
                       spec.get("span", default_span), spec.get("zoom"))


def _pair(src_spec, ref_spec, site_key, warp_kw, out_prefix, gray_src=True):
    """Fetch a source/reference pair, warp the source, return records."""
    ref_img, ref_meta = _fetch(ref_spec, site_key)
    src_img, src_meta = _fetch(src_spec, site_key)

    H_geo = georef_homography(src_meta, ref_meta)
    W = make_warp(src_meta["size_px"][0], src_meta["size_px"][1], **warp_kw)
    src_warped = apply_warp(src_img, W)
    H_truth = H_geo @ np.linalg.inv(W)

    src_out = to_gray_u8(src_warped) if gray_src and PRODUCTS[src_spec["product"]].kind == "optical" else src_warped
    ref_out = to_gray_u8(ref_img)

    src_path = _save(src_out, f"{out_prefix}_source.png")
    ref_path = _save(ref_out, f"{out_prefix}_reference.png")

    return {
        "source_image": os.path.relpath(src_path, REAL_DIR),
        "reference_image": os.path.relpath(ref_path, REAL_DIR),
        "source": src_meta, "reference": ref_meta,
        "applied_warp": warp_kw,
        "H_truth": H_truth.tolist(),
        "source_size_px": [int(src_out.shape[1]), int(src_out.shape[0])],
        "reference_size_px": [int(ref_out.shape[1]), int(ref_out.shape[0])],
        "scale_ratio": round(src_meta["resolution_m_per_px"] and
                             ref_meta["resolution_m_per_px"] / src_meta["resolution_m_per_px"], 2),
    }


def build(force: bool = False) -> dict:
    if os.path.exists(MANIFEST_PATH) and not force:
        with open(MANIFEST_PATH) as fh:
            man = json.load(fh)
        if all(os.path.exists(os.path.join(REAL_DIR, p)) for p in man.get("_files", [])):
            return man

    os.makedirs(REAL_DIR, exist_ok=True)
    manifest: dict = {
        "_about": "Real lunar imagery from NASA Solar System Treks (Moon Trek). "
                  "LRO NAC/WAC and Clementine are NASA public-domain products; "
                  "Kaguya Terrain Camera is JAXA. Ground-truth transforms are derived "
                  "from each patch's geographic footprint plus a documented warp.",
        "_source": "https://trek.nasa.gov/moon/",
        "_generated_by": "python -m src.build_demo_data",
    }

    print("Mode 1 — Tycho Crater")
    site = MODE1["site"]
    manifest["mode1"] = _pair(MODE1["source"], MODE1["reference"], site,
                              MODE1["source"]["warp"], os.path.join(REAL_DIR, f"mode1_{site}"))
    manifest["mode1"]["site"] = SITES[site].name
    manifest["mode1"]["site_description"] = SITES[site].description

    print("Mode 2 — Aristarchus Plateau, multi-sensor")
    site2 = MODE2["site"]
    base_img, base_meta = fetch_patch(MODE2["basemap"]["product"], SITES[site2].lat,
                                      SITES[site2].lon, MODE2["span"])
    base_path = _save(to_gray_u8(base_img), os.path.join(REAL_DIR, f"mode2_{site2}_basemap.png"))
    m2: dict = {"site": SITES[site2].name,
                "site_description": SITES[site2].description,
                "basemap_image": os.path.relpath(base_path, REAL_DIR),
                "basemap": base_meta, "sensors": {}}

    for sensor in MODE2["sensors"]:
        img, meta = fetch_patch(sensor["product"], SITES[site2].lat, SITES[site2].lon,
                                sensor["span"], sensor.get("zoom"))
        H_geo = georef_homography(meta, base_meta)
        W = make_warp(meta["size_px"][0], meta["size_px"][1], **sensor["warp"])
        warped = apply_warp(img, W)
        out = to_gray_u8(warped) if PRODUCTS[sensor["product"]].kind == "optical" else warped
        p = _save(out, os.path.join(REAL_DIR, f"mode2_{site2}_{sensor['key']}.png"))
        m2["sensors"][sensor["key"]] = {
            "image": os.path.relpath(p, REAL_DIR),
            "label": sensor["label"], "analog": sensor["analog"],
            "meta": meta, "applied_warp": sensor["warp"],
            "H_truth": (H_geo @ np.linalg.inv(W)).tolist(),
            "size_px": [int(out.shape[1]), int(out.shape[0])],
        }
    manifest["mode2"] = m2

    print("Gallery pairs")
    gallery = []
    for g in GALLERY:
        try:
            rec = _pair(g["src"], g["ref"], g["site"], g["warp"],
                        os.path.join(REAL_DIR, f"gallery_{g['key']}"))
            rec.update(key=g["key"], name=g["name"], description=g["desc"],
                       site=SITES[g["site"]].name)
            gallery.append(rec)
        except Exception as e:  # a single unavailable product must not kill the build
            print(f"  skipped {g['key']}: {type(e).__name__}: {e}")
    manifest["gallery"] = gallery

    files = [manifest["mode1"]["source_image"], manifest["mode1"]["reference_image"],
             m2["basemap_image"]] + [s["image"] for s in m2["sensors"].values()]
    for rec in gallery:
        files += [rec["source_image"], rec["reference_image"]]
    manifest["_files"] = files

    with open(MANIFEST_PATH, "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nmanifest -> {MANIFEST_PATH}  ({len(files)} images)")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    build(force=args.force)
