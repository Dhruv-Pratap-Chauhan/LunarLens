"""
Engine service layer — the registration workflow without a user interface.

The Streamlit dashboard (app.py) grew its workflow logic inline: upload
validation, ground-truth scoring, the scale-bridge rule, basemap fetching for
local products, GeoTIFF export. The web frontend needs exactly the same
behaviour, so it lives here as plain functions with no web-framework imports,
and server/ is a thin HTTP layer over it.

app.py keeps its own copies on purpose — it is not modified — and
tests/test_service.py runs both implementations on identical inputs, so a
change to one that is not made to the other fails the suite instead of
drifting silently.
"""

from __future__ import annotations

import io
import math
import os
import tempfile
from typing import Any

import cv2
import numpy as np
from PIL import Image

MIN_UPLOAD_DIM = 200
MAX_UPLOAD_DIM = 2048
MAX_UPLOAD_PIXELS = 60_000_000

# Streamlit's FAILURE_HINT, without the markdown emphasis.
FAILURE_HINT = ("Try: (1) enable Hierarchical coarse-to-fine, (2) raise CLAHE to 5.0 or "
                "more, (3) check both images cover the same lunar region.")

# Slider ranges exactly as the Streamlit sidebar defines them.
SETTING_RANGES = {
    "clahe_clip": {"min": 1.0, "max": 6.0, "step": 0.5, "default": 3.0},
    "ransac_thresh": {"min": 0.5, "max": 8.0, "step": 0.5, "default": 3.0},
}

# Georeferencing error measured on the bundled OHRC strip (docs/BENCHMARKS.md).
MEASURED_BIAS_M = 1340.0

WINDOW_SIZES = (1024, 2048, 4096, 8192)
BASEMAP_MARGINS = (2.0, 3.0, 4.0, 5.0)
BASEMAP_ZOOMS = (11, 12, 13)


# ── settings ────────────────────────────────────────────────────────────────

def default_settings(device: str) -> dict:
    """
    Sidebar defaults. MC Dropout roughly doubles a run; on CPU that was measured
    at 11.5 s -> 23.1 s for a confidence that reads 0.999 either way, so it
    defaults off there and on where the hardware absorbs it.
    """
    return {
        "clahe_clip": SETTING_RANGES["clahe_clip"]["default"],
        "ransac_thresh": SETTING_RANGES["ransac_thresh"]["default"],
        "enable_mc_dropout": str(device) != "cpu",
        "enable_hierarchical": False,
        "enable_dense_fallback": True,
    }


def _as_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"expected true or false, got {v!r}")


def normalise_settings(raw: dict | None, device: str) -> dict:
    """
    Settings from a client, clamped and snapped to the sidebar's slider grid so
    the web frontend can never run a configuration Streamlit could not.
    """
    out = default_settings(device)
    raw = raw or {}
    for key, r in SETTING_RANGES.items():
        if key in raw and raw[key] is not None:
            try:
                v = float(raw[key])
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be a number, got {raw[key]!r}") from None
            if not math.isfinite(v):
                raise ValueError(f"{key} must be finite")
            v = min(max(v, r["min"]), r["max"])
            out[key] = round(round((v - r["min"]) / r["step"]) * r["step"] + r["min"], 4)
    for key in ("enable_mc_dropout", "enable_hierarchical", "enable_dense_fallback"):
        if key in raw and raw[key] is not None:
            try:
                out[key] = _as_bool(raw[key])
            except ValueError as e:
                raise ValueError(f"{key}: {e}") from None
    return out


def effective_settings(settings: dict, gsd: dict | None) -> tuple[dict, float | None, bool]:
    """
    Settings with the scale bridge switched on when the dataset itself declares
    a resolution gap (ratio beyond 1.5x either way), as Streamlit does.

    Returns (settings, ratio, auto_enabled) — auto_enabled is True only when the
    rule turned the bridge on, so the interface can say it did.
    """
    out = dict(settings)
    ratio = None
    if gsd and gsd.get("source_gsd") and gsd.get("reference_gsd"):
        ratio = float(gsd["reference_gsd"]) / float(gsd["source_gsd"])
    if ratio is not None and (ratio > 1.5 or ratio < 1 / 1.5):
        out["enable_hierarchical"] = True
    auto = bool(out["enable_hierarchical"] and not settings.get("enable_hierarchical"))
    return out, ratio, auto


# ── uploads ─────────────────────────────────────────────────────────────────

def prep_upload(pil_or_np, label: str = "image") -> tuple[np.ndarray, list[str]]:
    """
    Validate and normalise an image so it survives the pipeline.
    Returns (uint8 array, warnings) or raises ValueError with a user-safe message.
    """
    img = np.array(pil_or_np) if not isinstance(pil_or_np, np.ndarray) else pil_or_np
    warnings: list[str] = []

    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    elif img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]

    if img.dtype == np.uint16:
        img = (img / 256).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    h, w = img.shape[:2]
    if min(h, w) < MIN_UPLOAD_DIM:
        raise ValueError(f"{label} is too small ({w}×{h}). Please upload at least {MIN_UPLOAD_DIM} px on the shortest side.")

    if max(h, w) > MAX_UPLOAD_DIM:
        scale = MAX_UPLOAD_DIM / max(h, w)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        warnings.append(f"{label} auto-resized from {w}×{h} to {new_w}×{new_h} for faster processing.")

    if float(img.mean()) < 15.0:
        warnings.append(f"{label} is very dark (mean brightness < 15/255) — feature matching may struggle.")

    return img, warnings


def decode_upload(data: bytes, label: str) -> tuple[np.ndarray, list[str]]:
    """
    Decode uploaded bytes and validate them, with the decompression-bomb guard.

    Pillow raises DecompressionBombError only past twice its own limit; the
    pixel count is checked here against the dashboard's 60 megapixels before
    any decode, so a crafted header cannot allocate first.
    """
    try:
        with Image.open(io.BytesIO(data)) as probe:
            w, h = probe.size
            if w * h > MAX_UPLOAD_PIXELS:
                raise ValueError("That image is too large to decode safely (over 60 megapixels). "
                                 "Please downscale it first.")
            probe.load()
            img = np.array(probe)
    except ValueError:
        raise
    except Image.DecompressionBombError:
        raise ValueError("That image is too large to decode safely (over 60 megapixels). "
                         "Please downscale it first.") from None
    except Exception as e:  # noqa: BLE001 — any decode failure becomes a readable message
        raise ValueError(f"Could not read the uploaded {label.lower()}: {type(e).__name__}.") from None
    return prep_upload(img, label=label)


def aspect_warning(src: np.ndarray, ref: np.ndarray) -> str | None:
    sh, sw = src.shape[:2]
    rh, rw = ref.shape[:2]
    ar_s, ar_r = sw / sh, rw / rh
    if max(ar_s, ar_r) / min(ar_s, ar_r) > 2.0:
        return (f"Aspect ratios differ a lot (source {ar_s:.2f} vs reference {ar_r:.2f}) — "
                f"matches may cluster or fail.")
    return None


# ── ground truth ────────────────────────────────────────────────────────────

def gt_from(entry: dict | None, src_key: str = "source_size_px",
            ref_key: str = "reference_size_px") -> dict | None:
    if not entry or "H_truth" not in entry:
        return None
    return {"H": np.asarray(entry["H_truth"], dtype=np.float64),
            "src_size": tuple(entry[src_key]), "ref_size": tuple(entry[ref_key])}


def ground_truth_error(H_est, H_gt, shape, n=25, margin=0.1):
    """
    Compare an estimated source->reference homography with the known one on a
    grid of source points. Independent of the RANSAC threshold, unlike the
    inlier RMSE. Returns (rmse_px, max_px).
    """
    h, w = shape[:2]
    xs, ys = np.meshgrid(np.linspace(w * margin, w * (1 - margin), n),
                         np.linspace(h * margin, h * (1 - margin), n))
    pts = np.stack([xs.ravel(), ys.ravel(), np.ones(n * n)], axis=1)

    def project(H):
        a = (H @ pts.T).T
        return a[:, :2] / a[:, 2:3]

    d = np.linalg.norm(project(H_est) - project(H_gt), axis=1)
    return float(np.sqrt(np.mean(d ** 2))), float(d.max())


def attach_ground_truth(results, gt):
    """
    Add ground-truth error to the report, rebasing the true matrix into the
    pipeline's working resolution first: H_working = S_ref . H_truth . S_source^-1.
    """
    if results is None or not gt or results.get("homography") is None:
        return results
    try:
        H_gt = np.asarray(gt["H"], dtype=np.float64)
        src_w, src_h = gt["src_size"]
        ref_w, ref_h = gt["ref_size"]
        sh, sw = results["source_raw"].shape[:2]
        rh, rw = results["reference_raw"].shape[:2]

        S_src = np.diag([src_w / sw, src_h / sh, 1.0])
        S_ref = np.diag([rw / ref_w, rh / ref_h, 1.0])
        H_working = S_ref @ H_gt @ S_src

        g_rmse, g_max = ground_truth_error(results["homography"], H_working, (sh, sw))
        if not (np.isfinite(g_rmse) and np.isfinite(g_max)):
            return results
        results["report"]["gt_rmse"] = g_rmse
        results["report"]["gt_max"] = g_max
    except Exception:  # noqa: BLE001 — a metric must never break the run
        pass
    return results


def rmse_tier(rmse: float) -> dict:
    if rmse < 0.5:
        return {"label": "Sub-pixel", "tier": "sub-pixel"}
    if rmse < 1.0:
        return {"label": "Pixel-accurate", "tier": "pixel-accurate"}
    return {"label": "Above 1 px", "tier": "above 1 px"}


# ── geography ───────────────────────────────────────────────────────────────

def product_search() -> dict:
    """
    Where the local product scan looks, written the way a person would say it:
    project-relative or under ~, never an absolute home path.
    """
    from src.config import PRODUCT_SCAN_MAX_DEPTH, PRODUCT_SEARCH_DIRS
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    home = os.path.expanduser("~")

    def show(path: str) -> str:
        path = os.path.abspath(os.path.expanduser(path))
        if path == root or path.startswith(root + os.sep):
            return os.path.relpath(path, root) + "/"
        if path == home or path.startswith(home + os.sep):
            return "~" + path[len(home):] + "/"
        return path + "/"

    return {"dirs": [show(d) for d in PRODUCT_SEARCH_DIRS], "max_depth": PRODUCT_SCAN_MAX_DEPTH}


PRODUCT_HELP = ("A product is a `.xml` label with its data file (`.img`, `.qub`, `.cub` or `.dat`) "
                "beside it — for example a Chandrayaan-2 OHRC, TMC-2 or IIRS bundle downloaded from "
                "PRADAN and unzipped into one of those folders.")


def reference_grid(ref_meta: dict | None, size_px) -> dict | None:
    """Equirectangular geotransform for a Trek patch that declares a bbox."""
    try:
        if not ref_meta or "bbox_deg" not in ref_meta or not size_px:
            return None
        from src.geotiff_io import equirect_grid
        return equirect_grid(ref_meta["bbox_deg"], size_px[0], size_px[1])
    except Exception:  # noqa: BLE001 — an optional export must never block a run
        return None


def product_footprint(geometry_csv: str, line0: int, samp0: int, size: int) -> float:
    """Ground width of a square product window, in projected metres."""
    from src.fetch_quickmap import lonlat_to_stereo
    from src.isro_pds4 import Geometry

    g = Geometry(geometry_csv)
    a = g.lonlat_at(samp0, line0)
    b = g.lonlat_at(samp0 + size, line0 + size)
    ax, ay = lonlat_to_stereo(*a)
    bx, by = lonlat_to_stereo(*b)
    return float(max(abs(bx - ax), abs(by - ay)))


def margin_advisory(footprint_m: float, margin: float,
                    bias_m: float = MEASURED_BIAS_M) -> dict:
    """
    What a footprint margin buys. Full containment needs error below
    footprint x (margin - 1) / 2, but matching only needs enough overlap: the
    fraction inside is (margin + 1) / 2 - error / footprint. Measured on the
    bundled strip, 23% overlap is rejected and 73% registers, so warn below 50%.
    """
    m = float(margin)
    overlap = max(0.0, min(1.0, (m + 1.0) / 2.0 - bias_m / footprint_m))
    return {
        "footprint_m": footprint_m,
        "basemap_km": footprint_m * m / 1000.0,
        "tolerance_m": footprint_m * (m - 1.0) / 2.0,
        "bias_m": bias_m,
        "overlap": overlap,
        "warn": overlap < 0.5,
    }


def fetch_basemap_for(geometry_csv, line0, samp0, size, margin, zoom):
    """Fetch the LROC NAC controlled basemap covering a product window."""
    from src.fetch_quickmap import fetch_extent, lonlat_to_stereo, to_u8
    from src.geotiff_io import polar_grid
    from src.isro_pds4 import Geometry

    geom = Geometry(geometry_csv)
    lon, lat = geom.window_centre_lonlat(line0, samp0, size, size)
    foot = product_footprint(geometry_csv, line0, samp0, size)
    cx, cy = [float(v) for v in lonlat_to_stereo(lon, lat)]
    patch = fetch_extent("nac_polar", cx, cy, foot * margin, zoom, verbose=False)
    img = to_u8(patch["array"])
    return img, {
        "lon": lon, "lat": lat, "footprint_m": foot,
        "res_m": patch["res_m"], "tiles": patch["tiles"],
        "valid": patch["valid"], "px": int(img.shape[0]),
        "gsd_source": foot / size,
        "grid": polar_grid(patch),
    }


# ── visuals ─────────────────────────────────────────────────────────────────

def to_u8(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.dtype == np.uint8:
        return a
    a = a.astype(np.float32)
    if a.size and float(np.nanmax(a)) <= 1.0 + 1e-6:
        a = a * 255.0
    return np.clip(a, 0, 255).astype(np.uint8)


def amber_ramp() -> np.ndarray:
    """Grey-to-amber lookup table (BGR, 256x1) for the web interface's heatmaps."""
    stops = [(0.0, (26, 26, 26)), (0.45, (107, 86, 52)), (0.8, (217, 164, 74)), (1.0, (255, 243, 220))]
    x = np.linspace(0.0, 1.0, 256)
    rgb = np.stack([np.interp(x, [p for p, _ in stops], [c[i] for _, c in stops]) for i in range(3)], axis=-1)
    return rgb[:, ::-1].astype(np.uint8).reshape(256, 1, 3)


def similarity_heatmap(sim_map, base_gray, colormap=cv2.COLORMAP_INFERNO):
    """DINOv2 per-patch similarity -> colour heatmap blended over the source."""
    h, w = base_gray.shape[:2]
    sim = cv2.resize(sim_map.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    lo, hi = float(sim.min()), float(sim.max())
    sim = (sim - lo) / (hi - lo) if hi - lo > 1e-6 else np.zeros_like(sim)
    heat = cv2.applyColorMap((sim * 255).astype(np.uint8), colormap)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    base = base_gray.astype(np.float32)
    if base.max() > 1.0:
        base = base / 255.0
    base_rgb = np.stack([base] * 3, axis=-1)
    return np.clip(0.42 * base_rgb + 0.58 * heat, 0, 1)


def png_bytes(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(to_u8(img)).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


# ── reporting ───────────────────────────────────────────────────────────────

def _clean(v):
    """JSON-safe copy: numpy to Python, non-finite floats to None."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if v is None or isinstance(v, (int, str)):
        return v
    return str(v)


def run_config(device: str) -> dict:
    from src.config import MODEL_SIZE, get_model_config
    cfg = get_model_config()
    return {
        "device": str(device), "model_size": MODEL_SIZE,
        "dinov2_variant": cfg["dinov2_variant"], "max_keypoints": cfg["max_keypoints"],
        "mc_dropout_passes": cfg["mc_dropout_passes"], "max_image_size": cfg["max_image_size"],
    }


def serialise_report(results: dict, device: str, extras: dict | None = None) -> dict:
    """Everything the results view shows, as JSON-safe data."""
    report = dict(results.get("report") or {})
    stages = report.pop("hierarchical_stages", None) or []
    n_in = int(report.get("inlier_match_count", 0) or 0)
    H = results.get("homography")
    ok = H is not None and n_in > 0
    rmse = report.get("rmse", float("inf"))
    unc = results.get("uncertainty_result") or {}
    conf = unc.get("per_point_confidence")
    grid = ((results.get("verify_result") or {}).get("distribution") or {}).get("grid")
    return _clean({
        "ok": ok,
        "metrics": report,
        "tier": rmse_tier(float(rmse) if rmse is not None else float("inf")),
        "homography": H,
        "stages": stages,
        "estimator": report.get("estimator"),
        "dense_used": "dense" in str(report.get("estimator") or ""),
        "uncertainty_not_applicable": report.get("uncertainty_not_applicable"),
        "rejection_reason": (results.get("verify_result") or {}).get("rejection_reason"),
        "confidence": conf if conf is not None and len(conf) else None,
        "coverage_grid": grid,
        "has_similarity_map": (results.get("match_result") or {}).get("dinov2_similarity_map") is not None,
        "run_config": run_config(device),
        **(extras or {}),
    })


def report_download(results: dict) -> dict:
    """The JSON report download, with the same content Streamlit exports."""
    report = results.get("report") or {}
    stages = report.get("hierarchical_stages") or []
    export = {k: v for k, v in report.items() if k != "hierarchical_stages"}
    export["homography"] = results.get("homography")
    export["hierarchical_stages"] = [dict(s) for s in stages]
    return _clean(export)


def geotiff_bytes(results: dict, grid: dict) -> bytes:
    """The registered product as GeoTIFF, georeferenced to the reference grid."""
    from src.geotiff_io import write_registered

    warped = to_u8(results["warped_source"])
    scale = grid["width_px"] / results["reference_raw"].shape[1]
    patch = {"x0": grid["x0"], "y1": grid["y1"],
             "res_m": grid["res_m"] * scale, "crs": grid["crs"]}
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "registered.tif")
        write_registered(path, warped, patch)
        with open(path, "rb") as fh:
            return fh.read()


# ── datasets ────────────────────────────────────────────────────────────────

MISSION_TAG = {"Lunar Reconnaissance Orbiter": "LRO", "Kaguya / SELENE": "Kaguya",
               "Clementine": "Clementine", "LRO / Kaguya": "LRO + Kaguya"}


def load_catalogue() -> dict:
    """
    The bundled datasets, shaped for an interface: quick demo, fusion, example
    pairs. Paths are absolute and stay server-side; clients get names.
    """
    from src.build_demo_data import build as build_demo_data
    from src.config import REAL_DIR
    from src.generate_sample_data import create_lunar_test_pair, load_demo_ground_truth

    cat: dict = {"real": None, "real_error": None, "mode1": None, "mode2": None, "examples": []}
    try:
        cat["real"] = build_demo_data(force=False)
    except Exception as e:  # noqa: BLE001 — must still start offline
        cat["real_error"] = f"{type(e).__name__}: {e}"
    real = cat["real"] or {}
    rp = lambda rel: os.path.join(REAL_DIR, rel)  # noqa: E731

    demo_src, demo_ref = create_lunar_test_pair()
    demo_gt = load_demo_ground_truth()
    synthetic_gt = ({"H": np.asarray(demo_gt[0], dtype=np.float64),
                     "src_size": (demo_gt[1][1], demo_gt[1][0]),
                     "ref_size": (demo_gt[1][1], demo_gt[1][0])} if demo_gt else None)

    m1 = real.get("mode1")
    if m1:
        s, r = m1["source"], m1["reference"]
        cat["mode1"] = {
            "label": f"{m1['site']} — {s['instrument']} to {r['instrument']}",
            "site": m1["site"], "site_description": m1["site_description"],
            "source": s, "reference": r, "applied_warp": m1["applied_warp"],
            "src": rp(m1["source_image"]), "ref": rp(m1["reference_image"]),
            "gt": gt_from(m1),
            "grid": reference_grid(r, m1.get("reference_size_px")),
            "synthetic": False,
        }
    else:
        cat["mode1"] = {"label": "Synthetic control pair", "synthetic": True,
                        "src": demo_src, "ref": demo_ref, "gt": synthetic_gt, "grid": None}

    m2 = real.get("mode2")
    if m2:
        base = m2["basemap"]
        order = [k for k in ("ohrc", "tmc2", "iirs") if k in m2["sensors"]]
        cat["mode2"] = {
            "site": m2["site"], "site_description": m2["site_description"],
            "basemap": base, "basemap_path": rp(m2["basemap_image"]),
            "grid": reference_grid(base, base.get("size_px")),
            "sensors": [{
                "key": k, "label": m2["sensors"][k]["label"], "analog": m2["sensors"][k]["analog"],
                "meta": m2["sensors"][k]["meta"], "path": rp(m2["sensors"][k]["image"]),
                "gt": {"H": np.asarray(m2["sensors"][k]["H_truth"], dtype=np.float64),
                       "src_size": tuple(m2["sensors"][k]["size_px"]),
                       "ref_size": tuple(base["size_px"])},
            } for k in order],
        }

    for g in real.get("gallery", []):
        s, r = g["source"], g["reference"]
        cat["examples"].append({
            "name": g["name"],
            "badge": MISSION_TAG.get(s["mission"], s["mission"].split(" /")[0]),
            "src": rp(g["source_image"]), "ref": rp(g["reference_image"]),
            "desc": f"{g['description']} {s['resolution_m_per_px']:.0f} m/px onto "
                    f"{r['resolution_m_per_px']:.0f} m/px.",
            "gt": gt_from(g),
            "grid": reference_grid(r, g.get("reference_size_px")),
        })
    cat["examples"].append({
        "name": "Synthetic control — Sun-angle and viewpoint change",
        "badge": "Control", "src": demo_src, "ref": demo_ref,
        "desc": "Procedurally generated: 18.5° rotation, 0.88x scale, projective tilt, 45° "
                "illumination shift. Exact known warp with no georeferencing error — the "
                "reference point for the pipeline's own accuracy.",
        "gt": synthetic_gt, "grid": None,
    })
    cat["examples"] = [p for p in cat["examples"]
                       if os.path.exists(p["src"]) and os.path.exists(p["ref"])]
    return cat
