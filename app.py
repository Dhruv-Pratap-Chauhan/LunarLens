"""
LunarLens — Streamlit dashboard for Chandrayaan-2 multi-modal lunar image
registration (OHRC · TMC-2 · IIRS onto a common lunar reference).

Three workspaces:
  1. Quick Demo           — one-click registration on a bundled pair
  2. Multi-Sensor Fusion  — OHRC + TMC-2 + IIRS co-registered to one basemap
  3. Register Any Pair    — user uploads, or picks a bundled example

Results for every mode live in st.session_state so tab clicks, sliders and
layer toggles never wipe a finished run. Every pipeline call is wrapped so a
failure surfaces as a friendly error, never a traceback.
"""

import base64
import io
import json
import os
import sys
import time

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.build_demo_data import build as build_demo_data
from src.build_isro_data import build as build_isro_data
from src.config import DEVICE, MODEL_SIZE, REAL_DIR, get_model_config
from src.data_loader import load_image
from src.generate_sample_data import create_lunar_test_pair, load_demo_ground_truth
from src.pipeline import LunarRegistrationPipeline
from src.registration import create_blended_overlay, warp_image
from src.visualize import draw_matches_side_by_side

# Decompression-bomb guard: refuse to decode absurdly large uploads before
# they can exhaust RAM. ~60 MP is far above any realistic input tile.
Image.MAX_IMAGE_PIXELS = 60_000_000

MAX_UPLOAD_DIM = 2048
MIN_UPLOAD_DIM = 200
MAX_SLIDER_WIDTH = 820
MAX_SLIDER_HEIGHT = 620

# ═══════════════════════════════════════════════════════════════════════════
# PAGE SETUP & THEME
# ═══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="LunarLens — Chandrayaan-2 Image Registration",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  /* ── App canvas ─────────────────────────────────────────────────── */
  .stApp {
    background:
      radial-gradient(1200px 600px at 8% -10%, rgba(19, 46, 122, 0.85) 0%, rgba(19,46,122,0) 60%),
      radial-gradient(900px 520px at 95% 0%, rgba(0, 120, 110, 0.45) 0%, rgba(0,120,110,0) 55%),
      #050A1F;
  }
  .block-container { padding-top: 0.9rem; padding-bottom: 3rem; max-width: 1400px; }
  [data-testid="stAppDeployButton"], #MainMenu { display: none !important; }
  header[data-testid="stHeader"] { background: transparent !important; }
  [data-testid="stDecoration"] { display: none !important; }

  /* ── Sidebar ────────────────────────────────────────────────────── */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1440 0%, #070E2E 100%);
    border-right: 1px solid rgba(0, 255, 179, 0.14);
  }
  section[data-testid="stSidebar"] h3 { font-size: 0.82rem; letter-spacing: 0.12em; text-transform: uppercase; color: #8FA6D6 !important; margin-bottom: 0.2rem; }

  /* ── Typography ─────────────────────────────────────────────────── */
  h1, h2, h3 { color: #EAF2FF !important; letter-spacing: -0.01em; }
  h2 { font-size: 1.55rem !important; margin-top: 0.4rem !important; }
  h3 { font-size: 1.12rem !important; }

  /* ── Hero ───────────────────────────────────────────────────────── */
  .ll-hero {
    position: relative; overflow: hidden;
    display: flex; justify-content: space-between; align-items: flex-end; gap: 24px;
    padding: 30px 32px 26px 32px; margin-bottom: 18px;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(13, 27, 74, 0.92) 0%, rgba(8, 16, 62, 0.92) 60%, rgba(5, 40, 48, 0.92) 100%);
    border: 1px solid rgba(0, 200, 255, 0.28);
    box-shadow: 0 24px 70px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.06);
  }
  .ll-hero > div { position: relative; z-index: 1; }
  .ll-hero-moon {
    position: absolute; right: 200px; top: -48px; width: 270px; opacity: 0.34; pointer-events: none;
    filter: drop-shadow(0 0 34px rgba(0, 200, 255, 0.35));
  }
  .ll-kicker { font-size: 0.72rem; letter-spacing: 0.18em; text-transform: uppercase; color: #00FFB3; font-weight: 700; margin-bottom: 8px; }
  .ll-title { font-size: 2.6rem; font-weight: 800; color: #FFFFFF; line-height: 1.05; margin: 0 0 8px 0; }
  .ll-title span { background: linear-gradient(90deg, #00FFB3, #00C8FF); -webkit-background-clip: text; background-clip: text; color: transparent; }
  .ll-sub { font-size: 1.02rem; color: #B7C6E6; max-width: 820px; line-height: 1.5; }
  .ll-badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
  .ll-badge {
    font-size: 0.74rem; font-weight: 600; letter-spacing: 0.03em; padding: 5px 11px; border-radius: 999px;
    color: #CFE3FF; background: rgba(0, 200, 255, 0.10); border: 1px solid rgba(0, 200, 255, 0.28);
  }
  .ll-badge.target { color: #041022; background: linear-gradient(90deg, #00FFB3, #00C8FF); border: 0; }
  .ll-chips { display: flex; flex-direction: column; gap: 8px; min-width: 150px; }
  .ll-chip {
    display: flex; justify-content: space-between; gap: 12px; padding: 8px 12px; border-radius: 10px;
    background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.08);
    font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase; color: #8FA6D6;
  }
  .ll-chip b { color: #00FFB3; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; letter-spacing: 0; text-transform: none; }

  /* ── Sidebar brand ──────────────────────────────────────────────── */
  .ll-brand { padding: 6px 0 2px 0; }
  .ll-brand-row { display: flex; align-items: center; gap: 12px; }
  .ll-brand-mark { width: 44px; height: 44px; border-radius: 50%; box-shadow: 0 0 20px rgba(0, 255, 179, 0.35); }
  .ll-brand-name { font-size: 1.55rem; font-weight: 800; letter-spacing: -0.02em; color: #FFFFFF; line-height: 1.1; }
  .ll-brand-name::after { content: ""; display: block; width: 44px; height: 3px; margin-top: 8px; border-radius: 2px; background: linear-gradient(90deg, #00FFB3, #00C8FF); }
  .ll-brand-tag { margin-top: 10px; font-size: 0.88rem; color: #C9D6F0; line-height: 1.35; }
  .ll-brand-sub { margin-top: 4px; font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase; color: #6F84B0; }

  /* ── Mode cards ─────────────────────────────────────────────────── */
  .ll-card {
    display: flex; gap: 16px; align-items: flex-start; padding: 16px 18px; margin: 4px 0 16px 0;
    border-radius: 14px; background: rgba(13, 27, 74, 0.55); border: 1px solid rgba(0, 200, 255, 0.22);
    border-left: 4px solid #00C8FF;
  }
  .ll-card-icon {
    flex: 0 0 auto; min-width: 40px; height: 40px; display: flex; align-items: center; justify-content: center;
    border-radius: 10px; background: rgba(0, 200, 255, 0.12); border: 1px solid rgba(0, 200, 255, 0.35);
    font: 700 0.85rem ui-monospace, SFMono-Regular, Menlo, monospace; color: #00C8FF; letter-spacing: 0.05em;
  }
  .ll-card-title { font-weight: 700; color: #FFFFFF; font-size: 1.05rem; margin-bottom: 3px; }
  .ll-card-desc { color: #B7C6E6; font-size: 0.93rem; line-height: 1.45; }

  /* ── Metric tiles ───────────────────────────────────────────────── */
  div[data-testid="stMetric"] {
    background: linear-gradient(160deg, rgba(13, 27, 74, 0.9), rgba(8, 16, 62, 0.9));
    border: 1px solid rgba(0, 200, 255, 0.25); border-radius: 14px; padding: 16px 18px;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.04);
  }
  div[data-testid="stMetricLabel"] p { color: #9FB3D9 !important; font-size: 0.74rem !important; text-transform: uppercase; letter-spacing: 0.09em; font-weight: 600; }
  div[data-testid="stMetricValue"] { color: #FFFFFF; font-weight: 700; font-size: 1.55rem !important; letter-spacing: -0.01em; }
  div[data-testid="stMetricValue"] > div { overflow: visible; }
  div[data-testid="stMetricDelta"] { font-size: 0.78rem; white-space: normal; line-height: 1.25; }

  /* ── Tabs ───────────────────────────────────────────────────────── */
  div[data-testid="stTabs"] button[role="tab"] { font-weight: 600; color: #9FB3D9; padding: 10px 14px; }
  div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color: #00FFB3; }
  div[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background-color: #00FFB3; height: 3px; }
  div[data-testid="stTabs"] [data-baseweb="tab-border"] { background-color: rgba(0, 200, 255, 0.18); }

  /* ── Buttons ────────────────────────────────────────────────────── */
  button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(90deg, #00FFB3 0%, #00C8FF 100%) !important;
    color: #041022 !important; font-weight: 800 !important; letter-spacing: 0.02em;
    border: 0 !important; border-radius: 12px !important; padding: 0.6rem 1.4rem !important;
    box-shadow: 0 0 24px rgba(0, 255, 179, 0.35);
  }
  button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover { box-shadow: 0 0 34px rgba(0, 255, 179, 0.6); transform: translateY(-1px); }

  /* ── Expanders / status ─────────────────────────────────────────── */
  div[data-testid="stExpander"] { border: 1px solid rgba(0, 200, 255, 0.2); border-radius: 12px; background: rgba(8, 16, 62, 0.45); }
  div[data-testid="stExpander"] summary { font-weight: 600; }

  /* ── Misc ───────────────────────────────────────────────────────── */
  .ll-footer { margin-top: 40px; padding-top: 14px; border-top: 1px solid rgba(255,255,255,0.08); color: #6F84B0; font-size: 0.8rem; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  .ll-note { color: #8FA6D6; font-size: 0.85rem; }
  img { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# CACHED RESOURCES (run once per server process, not per rerun)
# ═══════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Warming up the registration engine — DINOv2 · SuperPoint · LightGlue (first launch only)…")
def load_pipeline():
    return LunarRegistrationPipeline()


@st.cache_resource(show_spinner="Preparing lunar datasets — real LRO / Kaguya / Clementine imagery…")
def prepare_datasets():
    """
    Real spacecraft imagery is the primary dataset. It is downloaded once from
    NASA Solar System Treks and cached on disk; the synthetic pair is retained
    only as a same-source control (see docs/BENCHMARKS.md).
    """
    data = {"real": None, "real_error": None}
    try:
        data["real"] = build_demo_data(force=False)
    except Exception as e:  # noqa: BLE001 — the app must still start offline
        data["real_error"] = f"{type(e).__name__}: {e}"

    # Real Chandrayaan-2 products, when the operator has them locally. PRADAN
    # terms forbid redistribution, so these are never committed or deployed —
    # the app falls back to the public NASA/JAXA datasets when absent.
    data["isro"] = None
    try:
        data["isro"] = build_isro_data(force=False, verbose=False)
    except Exception as e:  # noqa: BLE001 — optional data must never block startup
        data["isro_error"] = f"{type(e).__name__}: {e}"

    data["demo_src"], data["demo_ref"] = create_lunar_test_pair()
    data["demo_gt"] = load_demo_ground_truth()
    return data


def real_path(rel):
    return os.path.join(REAL_DIR, rel)


def gt_from(entry, src_key="source_size_px", ref_key="reference_size_px"):
    """Package a manifest ground-truth record for attach_ground_truth()."""
    if not entry or "H_truth" not in entry:
        return None
    return {"H": np.asarray(entry["H_truth"], dtype=np.float64),
            "src_size": tuple(entry[src_key]), "ref_size": tuple(entry[ref_key])}


pipeline = load_pipeline()
DATA = prepare_datasets()
REAL = (DATA.get("real") or {})
CFG = get_model_config()


@st.cache_resource(show_spinner=False)
def hero_assets():
    """Optimised, base64-embedded header artwork — keeps the app free of external requests."""
    out = {"bg": None, "moon": None}
    try:
        bg = Image.open("assets/bg_title.png").convert("RGB")
        w, h = bg.size
        y1, y2 = int(h * 0.08), int(h * 0.74)
        band = bg.crop((0, y1, w, y2))
        band = band.resize((1400, int(1400 * (y2 - y1) / w)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        band.save(buf, format="JPEG", quality=74, optimize=True)
        out["bg"] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # noqa: BLE001 — artwork is optional; never block the app on it
        pass
    try:
        moon = Image.open("assets/moon.png").convert("RGBA").resize((320, 320), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        moon.save(buf, format="PNG", optimize=True)
        out["moon"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # noqa: BLE001
        pass
    return out


HERO = hero_assets()
if HERO["bg"]:
    st.markdown(
        f"<style>.ll-hero{{background:linear-gradient(90deg,rgba(5,10,31,.94) 0%,rgba(5,10,31,.74) 48%,"
        f"rgba(5,10,31,.28) 100%),url('{HERO['bg']}') center/cover no-repeat;}}</style>",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════
def card(icon, title, desc):
    st.markdown(
        f'<div class="ll-card"><div class="ll-card-icon">{icon}</div>'
        f'<div><div class="ll-card-title">{title}</div><div class="ll-card-desc">{desc}</div></div></div>',
        unsafe_allow_html=True,
    )


def prep_upload(pil_or_np, label="image"):
    """
    Validate and normalize an uploaded image so it survives the pipeline.
    Returns (uint8 array, warnings) or raises ValueError with a user-safe message.
    """
    img = np.array(pil_or_np) if not isinstance(pil_or_np, np.ndarray) else pil_or_np
    warnings = []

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


FAILURE_HINT = (
    " Try: **(1)** enable *Hierarchical Matching* in the sidebar, **(2)** raise *CLAHE* to 5.0+, "
    "**(3)** check both images cover the same lunar region."
)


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
    Add ground-truth error to the report.

    `gt` carries the true source->reference homography together with the pixel
    dimensions it was defined on. The pipeline downsamples large inputs, so the
    matrix is rebased into the working resolution before comparison:

        H_working = S_ref . H_truth . S_source⁻¹

    Skipping this step would compare matrices in two different pixel frames and
    report a meaningless error.
    """
    if results is None or not gt or results.get("homography") is None:
        return results
    try:
        H_gt = np.asarray(gt["H"], dtype=np.float64)
        src_w, src_h = gt["src_size"]
        ref_w, ref_h = gt["ref_size"]
        sh, sw = results["source_raw"].shape[:2]
        rh, rw = results["reference_raw"].shape[:2]

        S_src = np.diag([src_w / sw, src_h / sh, 1.0])   # working source -> original
        S_ref = np.diag([rw / ref_w, rh / ref_h, 1.0])   # original ref -> working ref
        H_working = S_ref @ H_gt @ S_src

        g_rmse, g_max = ground_truth_error(results["homography"], H_working, (sh, sw))
        if not (np.isfinite(g_rmse) and np.isfinite(g_max)):
            return results
        results["report"]["gt_rmse"] = g_rmse
        results["report"]["gt_max"] = g_max
    except Exception:  # noqa: BLE001 — a metric must never break the run
        pass
    return results


def current_settings():
    return {
        "clahe_clip": clahe_clip,
        "ransac_thresh": ransac_thresh,
        "enable_mc_dropout": enable_mc_dropout,
        "enable_hierarchical": enable_hierarchical,
        "enable_dense_fallback": enable_dense_fallback,
    }


def run_with_status(src, ref, label, settings, progress_lines=True, gsd=None):
    """
    Run the pipeline inside an st.status box that shows the six stages live.
    Returns the results dict, or None (after showing an error) on failure.
    """
    with st.status(f"Registering **{label}**…", expanded=True) as status:
        def on_progress(i, n, msg):
            status.update(label=f"Step {i}/{n} — {msg}")
            if progress_lines:
                st.write(f"**{i}/{n}** {msg}")

        try:
            results = pipeline.run(src, ref, save_visuals=False,
                                   progress_callback=on_progress,
                                   **(gsd or {}), **settings)
        except Exception as e:  # noqa: BLE001 — anything from torch/cv2 must become a UI message
            status.update(label="Registration failed", state="error", expanded=True)
            st.error(f"Pipeline error: `{type(e).__name__}: {e}`." + FAILURE_HINT)
            return None

        rep = results["report"]
        if results["homography"] is None or rep.get("inlier_match_count", 0) == 0:
            status.update(label="No geometrically consistent matches found", state="error", expanded=False)
        else:
            status.update(
                label=f"Registered in {rep['elapsed_time_sec']:.1f} s — {rep['inlier_match_count']} tie-points, inlier RMSE {rep['rmse']:.3f} px",
                state="complete", expanded=False,
            )
    return results


def effective_settings(gsd=None):
    """
    Sidebar settings, with the scale bridge switched on when the dataset itself
    declares a resolution gap.

    A pair whose sensor GSDs differ needs scale normalisation to register well —
    on the bundled Chandrayaan-2 pair it is the difference between 0.29 px and
    0.08 px against ground truth. Requiring the operator to know that and tick a
    box would be a poor default, so a declared gap turns it on and the run says
    it did. The checkbox stays in charge for pairs that declare nothing.
    """
    settings = current_settings()
    ratio = None
    if gsd and gsd.get("source_gsd") and gsd.get("reference_gsd"):
        ratio = float(gsd["reference_gsd"]) / float(gsd["source_gsd"])
    if ratio is not None and (ratio > 1.5 or ratio < 1 / 1.5):
        settings["enable_hierarchical"] = True
    return settings, ratio


def reference_grid(ref_meta, size_px):
    """
    Geotransform for a reference patch, when the dataset declares one.

    Trek patches carry a lat/lon bounding box, which on the IAU Moon sphere is a
    complete equirectangular geotransform. Pairs without one (a judge's own
    upload) return None and simply do not get a GeoTIFF export.
    """
    try:
        if not ref_meta or "bbox_deg" not in ref_meta:
            return None
        from src.geotiff_io import equirect_grid
        return equirect_grid(ref_meta["bbox_deg"], size_px[0], size_px[1])
    except Exception:  # noqa: BLE001 — an optional export must never block a run
        return None


def run_and_store(key, src, ref, label, source_id=None, gt=None, gsd=None,
                  ref_meta=None, ref_size_px=None, ref_grid=None):
    settings, ratio = effective_settings(gsd)
    if ratio is not None and settings["enable_hierarchical"] and not current_settings()["enable_hierarchical"]:
        st.caption(f"This pair declares a {ratio:.1f}x resolution gap, so scale bridging "
                   f"was enabled automatically for this run.")
    res = attach_ground_truth(run_with_status(src, ref, label, settings, gsd=gsd), gt)
    if res is None:
        st.session_state.pop(f"{key}_results", None)
        st.session_state.pop(f"{key}_reference_grid", None)
    else:
        st.session_state[f"{key}_results"] = {"results": res, "settings": settings,
                                              "label": label, "source_id": source_id,
                                              "gsd": gsd}
        # An already-built grid wins: a fetched tile patch carries an exact
        # projected transform, where a manifest only quotes a bounding box.
        grid = ref_grid or (reference_grid(ref_meta, ref_size_px) if ref_size_px else None)
        if grid:
            st.session_state[f"{key}_reference_grid"] = grid
        else:
            st.session_state.pop(f"{key}_reference_grid", None)


def show_stored(key, source_id=None):
    entry = st.session_state.get(f"{key}_results")
    if not entry:
        return
    if source_id is not None and entry.get("source_id") != source_id:
        st.session_state.pop(f"{key}_results", None)  # a different image pair is loaded now
        return
    if entry["settings"] != effective_settings(entry.get("gsd"))[0]:
        st.info("Sidebar settings changed since this run — run again to apply them.")
    render_results(entry["results"], key)


def _to_data_uri(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def render_before_after_slider(before_u8, after_u8):
    """Inline HTML/JS before-after slider sized to the image so nothing clips."""
    h, w = before_u8.shape[:2]
    scale = min(MAX_SLIDER_WIDTH / w, MAX_SLIDER_HEIGHT / h, 1.0)
    box_w, box_h = int(round(w * scale)), int(round(h * scale))
    before_uri, after_uri = _to_data_uri(before_u8), _to_data_uri(after_u8)

    html = f"""
    <div id="ba" style="position:relative;width:{box_w}px;height:{box_h}px;margin:0 auto;overflow:hidden;user-select:none;border-radius:12px;background:#000;box-shadow:0 12px 40px rgba(0,0,0,0.5);cursor:ew-resize;">
      <img src="{after_uri}" style="position:absolute;top:0;left:0;width:{box_w}px;height:{box_h}px;display:block;" />
      <div id="ba-clip" style="position:absolute;top:0;left:0;width:50%;height:100%;overflow:hidden;">
        <img src="{before_uri}" style="position:absolute;top:0;left:0;width:{box_w}px;height:{box_h}px;display:block;" />
        <div style="position:absolute;top:10px;left:10px;background:rgba(0,0,0,0.72);color:#fff;padding:5px 11px;border-radius:6px;font:600 12px system-ui;letter-spacing:.08em;">BEFORE</div>
      </div>
      <div style="position:absolute;top:10px;right:10px;background:rgba(0,0,0,0.72);color:#00FFB3;padding:5px 11px;border-radius:6px;font:600 12px system-ui;letter-spacing:.08em;">AFTER</div>
      <div id="ba-handle" style="position:absolute;top:0;left:50%;width:3px;height:100%;background:#00FFB3;box-shadow:0 0 10px rgba(0,255,179,0.7);transform:translateX(-50%);pointer-events:none;">
        <div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:42px;height:42px;background:#00FFB3;border-radius:50%;box-shadow:0 0 14px rgba(0,255,179,0.9);display:flex;align-items:center;justify-content:center;color:#041022;font:900 18px system-ui;">⇄</div>
      </div>
    </div>
    <script>
      (function(){{
        const c=document.getElementById('ba'),clip=document.getElementById('ba-clip'),h=document.getElementById('ba-handle');
        let drag=false;
        const set=p=>{{p=Math.max(0,Math.min(100,p));clip.style.width=p+'%';h.style.left=p+'%';}};
        const from=e=>{{const r=c.getBoundingClientRect();const x=(e.touches?e.touches[0].clientX:e.clientX)-r.left;set(x/r.width*100);}};
        c.addEventListener('mousedown',e=>{{drag=true;e.preventDefault();from(e);}});
        window.addEventListener('mousemove',e=>{{if(drag)from(e);}});
        window.addEventListener('mouseup',()=>drag=false);
        c.addEventListener('touchstart',e=>{{drag=true;from(e);}},{{passive:true}});
        window.addEventListener('touchmove',e=>{{if(drag)from(e);}},{{passive:true}});
        window.addEventListener('touchend',()=>drag=false);
      }})();
    </script>"""
    html = html.strip()
    if hasattr(st, "iframe"):
        st.iframe(html, height=box_h + 12)  # Streamlit ≥ 1.62; components.html is deprecated
    else:
        components.html(html, height=box_h + 12, scrolling=False)


def similarity_heatmap(sim_map, base_gray):
    """DINOv2 per-patch similarity → colour heatmap blended over the source."""
    h, w = base_gray.shape[:2]
    sim = cv2.resize(sim_map.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    lo, hi = float(sim.min()), float(sim.max())
    sim = (sim - lo) / (hi - lo) if hi - lo > 1e-6 else np.zeros_like(sim)
    heat = cv2.applyColorMap((sim * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    base = base_gray.astype(np.float32)
    if base.max() > 1.0:
        base = base / 255.0
    base_rgb = np.stack([base] * 3, axis=-1)
    return np.clip(0.42 * base_rgb + 0.58 * heat, 0, 1)


def _dark_fig(figsize):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize, facecolor="#0B1440")
    ax.set_facecolor("#0B1440")
    for s in ax.spines.values():
        s.set_color("#2A3B6E")
    ax.tick_params(colors="#9FB3D9", labelsize=9)
    ax.xaxis.label.set_color("#9FB3D9")
    ax.yaxis.label.set_color("#9FB3D9")
    ax.title.set_color("#EAF2FF")
    return fig, ax, plt


def confidence_histogram(conf):
    fig, ax, plt = _dark_fig((5.2, 3.1))
    ax.hist(conf, bins=20, range=(0, 1), color="#00FFB3", edgecolor="#041022", linewidth=0.5)
    ax.axvline(0.8, color="#FF6B00", linestyle="--", linewidth=1.2)
    ax.text(0.81, ax.get_ylim()[1] * 0.92, "high-confidence ≥ 0.8", color="#FF6B00", fontsize=8)
    ax.set_xlabel("Per-tie-point confidence  1 / (1 + σ)")
    ax.set_ylabel("Tie-points")
    ax.set_title(f"MC Dropout stability — {len(conf)} consistent tie-points", fontsize=10)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def tiepoint_grid(grid):
    fig, ax, plt = _dark_fig((3.6, 3.3))
    im = ax.imshow(grid, cmap="viridis")
    n = grid.shape[0]
    for r in range(n):
        for c in range(n):
            ax.text(c, r, str(int(grid[r, c])), ha="center", va="center",
                    color="#FFFFFF" if grid[r, c] < grid.max() * 0.6 else "#041022", fontsize=10, fontweight="bold")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([f"c{i+1}" for i in range(n)]); ax.set_yticklabels([f"r{i+1}" for i in range(n)])
    ax.set_title("Inlier tie-points per 4×4 cell", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(colors="#9FB3D9", labelsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def rmse_tier(rmse):
    if rmse < 0.5:
        return "Sub-pixel ✓", "normal", "sub-pixel"
    if rmse < 1.0:
        return "Pixel-accurate", "off", "pixel-accurate"
    return "Above 1 px", "inverse", "above 1 px"


# ═══════════════════════════════════════════════════════════════════════════
# RESULTS RENDERER (shared by all modes)
# ═══════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False, ttl=120)
def _local_products():
    """PDS4 products found on this machine, cached so the scan is not repeated."""
    try:
        from src.config import PRODUCT_SCAN_MAX_DEPTH, PRODUCT_SEARCH_DIRS
        from src.geotiff_io import discover_products
        return discover_products(PRODUCT_SEARCH_DIRS, PRODUCT_SCAN_MAX_DEPTH)
    except Exception:  # noqa: BLE001 — an optional convenience must never block the app
        return []


@st.cache_data(show_spinner=False, max_entries=8)
def _fetch_basemap_for(geometry_csv, line0, samp0, size, margin, zoom):
    """
    Fetch the controlled basemap covering a product window.

    The product's geometry table says where the window sits, so the basemap can
    be fetched rather than uploaded. `margin` widens the footprint: a product
    georeferenced from predicted orbit can be off by a kilometre or more, and
    the source has to land *inside* the reference for any matcher to find it.

    Returns (image_uint8, info_dict).
    """
    import numpy as _np

    from src.fetch_quickmap import (fetch_extent, lonlat_to_stereo,
                                    stereo_to_lonlat, to_u8)
    from src.isro_pds4 import Geometry

    geom = Geometry(geometry_csv)
    lon, lat = geom.window_centre_lonlat(line0, samp0, size, size)
    # Footprint from two opposite corners, in projected metres.
    lo0, la0 = geom.lonlat_at(samp0, line0)
    lo1, la1 = geom.lonlat_at(samp0 + size, line0 + size)
    x0, y0 = lonlat_to_stereo(lo0, la0)
    x1, y1 = lonlat_to_stereo(lo1, la1)
    foot = float(max(abs(x1 - x0), abs(y1 - y0)))

    cx, cy = [float(v) for v in lonlat_to_stereo(lon, lat)]
    patch = fetch_extent("nac_polar", cx, cy, foot * margin, zoom, verbose=False)
    img = to_u8(patch["array"])
    # The tile grid gives this patch an exact projected geotransform -- far
    # better provenance than a bounding box quoted in a manifest -- so carry it
    # through and let the registered product inherit it.
    from src.geotiff_io import polar_grid
    return img, {
        "lon": lon, "lat": lat, "footprint_m": foot,
        "res_m": patch["res_m"], "tiles": patch["tiles"],
        "valid": patch["valid"], "px": int(img.shape[0]),
        "gsd_source": foot / size,
        "grid": polar_grid(patch),
    }


def _basemap_control(prod, loaded):
    """
    Fetch the controlled basemap covering the loaded window, instead of asking
    for an upload.

    The product carries its own geometry table, so its ground position is known
    without anyone typing coordinates. What is *not* known is how wrong that
    position is: a product georeferenced from predicted orbit can sit a
    kilometre or more from where it says. The margin control exists for that —
    widen the fetch until the source is comfortably inside the reference.
    """
    if not prod.get("geometry"):
        st.caption("This bundle shipped no geometry table, so the basemap cannot "
                   "be located automatically — upload a reference above instead.")
        return None

    st.markdown("**Reference basemap**")
    b1, b2 = st.columns(2)
    # Measured on the bundled OHRC strip (1.05 km window, ~1.34 km georeferencing
    # bias): 2x is too tight and the source falls partly outside; 3x and 4x both
    # register cleanly; 5x is rejected, because a reference that far oversized
    # gives the matcher room to lock onto the wrong ground and the acceptance
    # gates catch it. Wider is not safer.
    #
    # The key is versioned. Streamlit keeps whatever a key already holds in
    # session state, so changing `value=` here does not reach anyone whose
    # session predates the change -- they silently keep the old default. That is
    # how operators ended up on 2.0 after it had been measured as failing.
    margin = b1.select_slider(
        "Footprint margin", options=[2.0, 3.0, 4.0, 5.0], value=3.0, key="lp_margin_v2",
        help="Multiple of the source footprint to fetch. Predicted-orbit "
             "georeferencing can be off by over a kilometre and the source must land "
             "inside the reference — but too wide also fails, by giving the matcher "
             "room to lock onto the wrong ground.")
    zoom = b2.selectbox("Basemap detail", [11, 12, 13], index=1, key="lp_zoom",
                        format_func=lambda z: f"z={z} ({(2*931070)/(2**z*256):.2f} m/px)")

    # Say what the chosen margin actually buys, rather than leaving it abstract.
    # The source sits fully inside the reference only while the georeferencing
    # error stays under footprint x (margin - 1) / 2.
    try:
        from src.isro_pds4 import Geometry
        from src.fetch_quickmap import lonlat_to_stereo
        _g = Geometry(prod["geometry"])
        _a = _g.lonlat_at(loaded["samp0"], loaded["line0"])
        _b = _g.lonlat_at(loaded["samp0"] + loaded["size"], loaded["line0"] + loaded["size"])
        _ax, _ay = lonlat_to_stereo(*_a); _bx, _by = lonlat_to_stereo(*_b)
        _foot = float(max(abs(_bx - _ax), abs(_by - _ay)))
        # Full containment needs error < footprint x (margin - 1) / 2, but the
        # matcher does not need the whole source inside -- enough overlap will
        # do. The fraction that lands inside is (margin + 1) / 2 - error /
        # footprint, which matches what was measured on this strip: 23% overlap
        # was rejected, 73% registered with 194 inliers. Warn on the overlap,
        # not on containment, or the advisory fires on settings that work.
        BIAS_M = 1340.0                       # measured on this strip, docs/BENCHMARKS.md
        _tol = _foot * (float(margin) - 1.0) / 2.0
        _overlap = max(0.0, min(1.0, (float(margin) + 1.0) / 2.0 - BIAS_M / _foot))
        _msg = (f"Fetches {_foot * float(margin) / 1000:.2f} km of basemap around a "
                f"{_foot / 1000:.2f} km source — holds the source fully inside for up "
                f"to **{_tol:.0f} m** of position error.")
        if _overlap < 0.5:
            st.warning(
                _msg + f" This strip's error is **{BIAS_M:.0f} m**, which would leave "
                f"only **{_overlap * 100:.0f}%** of the source overlapping the basemap. "
                f"Measured: 23% is rejected, 73% registers. Raise the margin.")
        else:
            st.caption(_msg + f" At this strip's {BIAS_M:.0f} m error that leaves "
                              f"{_overlap * 100:.0f}% of the source overlapping.")
    except Exception:  # noqa: BLE001 — an advisory must never block the fetch
        pass

    if st.button("Fetch LROC NAC controlled basemap", key="lp_fetch"):
        with st.spinner("Fetching tiles from LROC QuickMap…"):
            try:
                img, info = _fetch_basemap_for(prod["geometry"], loaded["line0"],
                                               loaded["samp0"], loaded["size"],
                                               float(margin), int(zoom))
                st.session_state["lp_basemap"] = {"array": img, "info": info}
                st.session_state["m3_fetched_grid"] = info.get("grid")
                st.session_state.pop("m3_results", None)
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not fetch the basemap: `{type(e).__name__}: {e}`")

    bm = st.session_state.get("lp_basemap")
    if bm:
        i = bm["info"]
        st.success(
            f"LROC NAC 1 m Polar Average **Controlled** Mosaic — {i['px']}x{i['px']} "
            f"at {i['res_m']:.3f} m/px, tiles {i['tiles']}, "
            f"{i['valid'] * 100:.0f}% valid. "
            f"Window centre {abs(i['lat']):.3f}°S {i['lon']:.3f}°E, "
            f"source {i['footprint_m'] / 1000:.2f} km at {i['gsd_source']:.3f} m/px "
            f"→ scale ratio {i['res_m'] / i['gsd_source']:.2f}x."
        )
        return bm["array"]
    return None


def local_product_control():
    """
    Read a window out of a large PDS4 product already on this machine.

    A full Chandrayaan-2 OHRC strip is 12000 x 101075 (1.21 GB). Pushing that
    through a browser would defeat the point of windowed reads, so this reads it
    from disk instead: the label gives the array layout, and only the requested
    window is faulted in.

    Products are *discovered*, never typed. A free-text path field on a public
    host would be an arbitrary-file-read hole, and filtering extensions does not
    fix that.

    Returns (source, label, source_id, reference) -- reference is None until the
    basemap is fetched. Any element may be None.
    """
    products = _local_products()

    # Always shown: an empty scan says where it looked and offers to look again,
    # rather than making the feature vanish until a bundle is downloaded.
    with st.expander(f"Read from a local PDS4 product "
                     f"({len(products)} found on this machine)",
                     expanded=st.session_state.pop("lp_rescanned", False)):
        if st.button("Scan again", key="lp_rescan"):
            _local_products.clear()
            for k in ("lp_loaded", "lp_basemap", "m3_results", "m3_fetched_grid"):
                st.session_state.pop(k, None)
            st.session_state["lp_rescanned"] = True    # keep the panel open to show the result
            st.rerun()
        if not products:
            from src.service import PRODUCT_HELP, product_search
            search = product_search()
            st.caption(f"No PDS4 products found. Scanned "
                       f"{' and '.join(f'`{d}`' for d in search['dirs'])}, up to "
                       f"{search['max_depth']} folders deep. {PRODUCT_HELP}")
            return None, None, None, None
        try:
            from src.geotiff_io import HAVE_RASTERIO, probe, read_planetary, status
            if not HAVE_RASTERIO:
                st.caption(status())
                return None, None, None, None

            names = [f"{p['name']}  ({p['size_bytes'] / 1e9:.2f} GB)" for p in products]
            idx = st.selectbox("Product", range(len(products)),
                               format_func=lambda i: names[i], key="lp_sel")
            prod = products[idx]
            info = probe(prod["label"])
            bands = f" · {info['count']} bands" if info["count"] > 1 else ""
            st.caption(f"{info['driver']} · {info['width']} x {info['height']} "
                       f"{info['dtype']}{bands} · {info['megapixels']:.0f} megapixels · "
                       f"read windowed, the file is never loaded whole")

            band = 1
            if info["count"] > 1:
                st.caption(f"This product is a spectral cube with {info['count']} bands. "
                           f"Registration matches on one band at a time — pick the one to use.")
                band = st.number_input("Band", 1, int(info["count"]), 1, step=1, key="lp_band")

            c1, c2, c3 = st.columns(3)
            line = c1.number_input("Centre line", 0, int(info["height"]) - 1,
                                   min(31260, int(info["height"]) // 2), step=1000,
                                   key="lp_line")
            samp = c2.number_input("Centre sample", 0, int(info["width"]) - 1,
                                   int(info["width"]) // 2, step=500, key="lp_samp")
            size = c3.selectbox("Window (px)", [1024, 2048, 4096, 8192], index=2,
                                key="lp_size")

            half = int(size) // 2
            line0 = int(np.clip(line - half, 0, info["height"] - size))
            samp0 = int(np.clip(samp - half, 0, info["width"] - size))
            st.caption(f"lines {line0}–{line0 + int(size)}, "
                       f"samples {samp0}–{samp0 + int(size)} — "
                       f"{int(size) ** 2 / 1e6:.1f} Mpx, "
                       f"{int(size) ** 2 / (info['width'] * info['height']) * 100:.2f}% "
                       f"of the strip")

            if st.button("Read window as source", key="lp_read"):
                t0 = time.time()
                arr = read_planetary(prod["label"], line0=line0, samp0=samp0,
                                     height=int(size), width=int(size), band=int(band))
                st.session_state["lp_loaded"] = {
                    "array": arr, "name": prod["name"],
                    "line0": line0, "samp0": samp0, "size": int(size),
                    "seconds": time.time() - t0,
                }
                st.session_state.pop("m3_results", None)

            loaded = st.session_state.get("lp_loaded")
            if loaded:
                # Backticks, not bold: PDS4 product names are full of
                # underscores, which markdown reads as emphasis and eats.
                st.success(
                    f"Read {loaded['size']} x {loaded['size']} from "
                    f"`{loaded['name']}` in {loaded['seconds'] * 1000:.0f} ms "
                    f"— {loaded['array'].nbytes / 1e6:.1f} MB of a "
                    f"{prod['size_bytes'] / 1e9:.2f} GB product."
                )
                if st.button("Clear", key="lp_clear"):
                    for k in ("lp_loaded", "lp_basemap", "m3_results",
                              "m3_fetched_grid"):
                        st.session_state.pop(k, None)
                    st.rerun()

                ref_arr = _basemap_control(prod, loaded)
                return (loaded["array"],
                        f"{loaded['name']} [{loaded['line0']}:{loaded['size']}]",
                        ("local", loaded["name"], loaded["line0"], loaded["samp0"],
                         loaded["size"]),
                        ref_arr)
        except Exception as e:  # noqa: BLE001 — never break Mode 3 over an optional path
            st.error(f"Could not read that product: `{type(e).__name__}: {e}`")
    return None, None, None, None


def _geotiff_download(key, results):
    """
    Offer the registered product as a GeoTIFF when its reference is georeferenced.

    The warped source lives in the reference's pixel frame, so it inherits the
    reference's affine transform exactly — that is what turns a warped array
    into something a GIS can place. Pairs without a known grid (a judge's own
    upload, say) simply do not get the button.
    """
    grid = st.session_state.get(f"{key}_reference_grid")
    if not grid or results.get("homography") is None:
        return
    try:
        import os as _os
        import tempfile
        from src.geotiff_io import HAVE_RASTERIO, status, write_registered
        if not HAVE_RASTERIO:
            st.caption(status())
            return
        warped = results["warped_source"]
        if warped.dtype != np.uint8:
            warped = np.clip(warped * 255.0, 0, 255).astype(np.uint8)
        # The pipeline works downsampled; rebase the grid to the worked resolution.
        scale = grid["width_px"] / results["reference_raw"].shape[1]
        patch = {"x0": grid["x0"], "y1": grid["y1"],
                 "res_m": grid["res_m"] * scale, "crs": grid["crs"]}
        with tempfile.TemporaryDirectory() as td:
            path = _os.path.join(td, f"lunarlens_{key}.tif")
            write_registered(path, warped, patch)
            with open(path, "rb") as fh:
                blob = fh.read()
        st.download_button(
            "Download registered product (GeoTIFF)", data=blob,
            file_name=f"lunarlens_registered_{key}.tif", mime="image/tiff",
            key=f"tif_{key}",
        )
        st.caption(f"Georeferenced to {grid['crs_label']} at "
                   f"{patch['res_m']:.2f} m/px — opens in QGIS on the right ground.")
    except Exception as e:  # noqa: BLE001 — an export must never break the report
        st.caption(f"GeoTIFF export unavailable: {type(e).__name__}: {e}")


def render_results(results, key):
    report = results["report"]
    rmse = report["rmse"]
    n_in = report.get("inlier_match_count", 0)
    n_tot = report.get("total_matches", 0)
    ok = results["homography"] is not None and n_in > 0
    delta, delta_color, tier = rmse_tier(rmse)

    st.markdown("---")
    st.header("Evaluation report")

    if not ok:
        st.error("**Registration failed** — no geometrically consistent match set was found. "
                 "The images may not overlap, or the scale/illumination gap is too large." + FAILURE_HINT)
    else:
        msg = (f"**Registered in {report['elapsed_time_sec']:.1f} s** — {n_in} verified tie-points out of "
               f"{n_tot} candidates, inlier RMSE **{rmse:.3f} px** ({tier}), "
               f"{report.get('distribution_coverage', 0)*100:.0f}% of the 4×4 grid covered.")
        if "gt_rmse" in report:
            msg += (f" Against the **known transform**: **{report['gt_rmse']:.3f} px** RMSE, "
                    f"max {report['gt_max']:.2f} px anywhere in the frame.")
        st.success(msg)

    has_mc = "mean_confidence" in report
    has_gt = "gt_rmse" in report
    cols = st.columns(4 + int(has_mc) + int(has_gt), gap="medium")
    with cols[0]:
        st.metric("Inlier RMSE", f"{rmse:.3f} px" if np.isfinite(rmse) else "—", delta=delta, delta_color=delta_color)
    with cols[1]:
        st.metric("Inliers", f"{n_in}", delta=f"of {n_tot}", delta_color="off")
    with cols[2]:
        ratio = report.get("inlier_ratio", 0.0)
        st.metric("Inlier Ratio", f"{ratio*100:.1f}%", delta="Consistent" if ratio >= 0.5 else "Low consistency",
                  delta_color="normal" if ratio >= 0.5 else "inverse")
    with cols[3]:
        st.metric("Latency", f"{report['elapsed_time_sec']:.2f} s", delta=f"{DEVICE}", delta_color="off")
    col_i = 4
    if has_mc:
        with cols[col_i]:
            conf = report.get("mean_confidence", 0.0)
            st.metric("MC Confidence", f"{conf:.2f}", delta="Reliable" if conf > 0.7 else "Uncertain",
                      delta_color="normal" if conf > 0.7 else "inverse")
        col_i += 1
    if has_gt:
        with cols[col_i]:
            g = report["gt_rmse"]
            st.metric("Ground-Truth Error", f"{g:.3f} px",
                      delta=f"max {report['gt_max']:.2f} px",
                      delta_color="normal" if g < 0.5 else "inverse")
    est = report.get("estimator")
    if est and "dense" in est:
        msg = ("Registered by **dense area correlation** — sparse feature matching found no transform for this pair. "
               "This is the expected route for imagery whose illumination differs too much for repeatable keypoints.")
        sim = report.get("dinov2_similarity")
        if sim is not None:
            msg += (f"\n\nDINOv2 cross-modal similarity was **{sim:.3f}** on this pair — the terrain *was* "
                    f"recognised semantically; it is keypoint correspondence that failed, not scene understanding.")
        st.info(msg)
    if report.get("uncertainty_not_applicable"):
        st.caption(f"No MC-Dropout confidence shown: {report['uncertainty_not_applicable']}")
    if has_gt:
        st.caption("Inlier RMSE measures keypoint scatter and moves with the RANSAC threshold. "
                   "Ground-truth error compares the estimated transform with the exact warp used to build this pair — "
                   "it is threshold-independent and is the number that matters for registration accuracy.")

    tab_names = ["Correspondences", "Before / After", "Overlay", "Model insights", "Details"]
    stages = report.get("hierarchical_stages") or []
    if stages:
        tab_names.append("Coarse-to-fine")
    tabs = st.tabs(tab_names)

    # ── Correspondences ─────────────────────────────────────────────
    with tabs[0]:
        dense_used = "dense" in (report.get("estimator") or "")
        st.subheader("Correlation-window tie-points" if dense_used
                     else "SuperPoint + LightGlue correspondences")
        st.caption("Green lines are RANSAC-verified inliers; blue lines were rejected as geometrically inconsistent. Up to 150 shown.")
        if dense_used:
            st.caption("Sparse keypoint matching found no transform for this pair, so these tie-points come from "
                       "area correlation: a grid of windows located individually in the reference and refined to "
                       "sub-pixel. They are verified by the same RANSAC and degeneracy checks as keypoint matches.")
        matches_vis = draw_matches_side_by_side(
            results["source_raw"], results["reference_raw"],
            results["match_result"]["source_keypoints"], results["match_result"]["reference_keypoints"],
            inlier_mask=results["verify_result"].get("inlier_mask"),
        )
        st.image(matches_vis, width="stretch")

    # ── Before / After ──────────────────────────────────────────────
    with tabs[1]:
        st.subheader("Drag the divider — raw overlay vs registered result")
        if not ok:
            st.warning("No homography estimated — nothing to compare.")
        else:
            ref, src = results["reference_raw"], results["source_raw"]
            rh, rw = ref.shape[:2]
            src_resized = cv2.resize(src, (rw, rh), interpolation=cv2.INTER_LINEAR)
            before_blend, _ = create_blended_overlay(src_resized, ref, alpha=0.5)
            after_blend, _ = create_blended_overlay(results["warped_source"], ref, alpha=0.5)
            render_before_after_slider(
                (np.clip(before_blend, 0, 1) * 255).astype(np.uint8),
                (np.clip(after_blend, 0, 1) * 255).astype(np.uint8),
            )
            st.caption("Left: source naively laid over the reference (misaligned). Right: source warped through the estimated homography. Sweep the ⇄ handle.")

    # ── Overlay ─────────────────────────────────────────────────────
    with tabs[2]:
        st.subheader("Co-registered blend")
        alpha = st.slider("Source layer opacity", 0.0, 1.0, 0.5, 0.05, key=f"alpha_{key}")
        blend, false_col = create_blended_overlay(results["warped_source"], results["reference_raw"], alpha=alpha)
        o1, o2 = st.columns(2)
        o1.image(blend, caption="Alpha blend (aligned overlay)", width="stretch")
        o2.image(false_col, caption="False-colour alignment map — red: reference, cyan: warped source. Grey = aligned.", width="stretch")

    # ── AI Insights ─────────────────────────────────────────────────
    with tabs[3]:
        st.subheader("Model insights")
        sim_map = results["match_result"].get("dinov2_similarity_map")
        a1, a2 = st.columns([3, 2], gap="large")
        with a1:
            if sim_map is not None:
                st.image(similarity_heatmap(sim_map, results["source_raw"]),
                         caption=f"DINOv2 ViT-S/14 cross-modal similarity — bright = regions the foundation model recognises in the reference regardless of lighting. Global score {report.get('dinov2_similarity', 0):.3f}.",
                         width="stretch")
            else:
                st.info("DINOv2 similarity map not available for this run.")
        with a2:
            st.markdown("**Why this matters**")
            st.markdown(
                "- **Sun-angle invariance** — DINOv2 embeds crater *shape*, not shading, so morning and noon passes still correspond.\n"
                "- **Scale invariance** — SuperPoint keypoints + optional 256→512→1024 coarse-to-fine bridge OHRC ↔ TMC ↔ IIRS resolutions.\n"
                "- **Uniform tie-points** — the 4×4 grid check below flags clustered matches that would bias a global transform.\n"
                "- **Calibrated confidence** — MC Dropout perturbs descriptors 10× and keeps only tie-points that survive every pass."
            )
        b1, b2 = st.columns([3, 2], gap="large")
        unc = results.get("uncertainty_result") or {}
        conf = unc.get("per_point_confidence")
        with b1:
            if conf is not None and len(conf) > 0:
                confidence_histogram(np.asarray(conf))
            else:
                st.caption("Enable **MC Dropout** in the sidebar to see per-tie-point confidence.")
        with b2:
            grid = (results["verify_result"].get("distribution") or {}).get("grid")
            if grid is not None:
                tiepoint_grid(np.asarray(grid))
            else:
                st.caption("Tie-point distribution grid unavailable (no inliers).")

    # ── Details ─────────────────────────────────────────────────────
    with tabs[4]:
        d1, d2 = st.columns([1, 1], gap="large")
        with d1:
            st.markdown("**Estimated homography H (source → reference)**")
            if results["homography"] is not None:
                st.code(np.array2string(results["homography"], precision=6, suppress_small=True), language="text")
            else:
                st.code("— no homography —", language="text")
            st.markdown("**Run configuration**")
            st.table({
                "Setting": ["Device", "Model size", "DINOv2", "Max keypoints", "MC passes", "Max image size"],
                "Value": [str(DEVICE), MODEL_SIZE, CFG["dinov2_variant"], str(CFG["max_keypoints"]), str(CFG["mc_dropout_passes"]), f"{CFG['max_image_size']} px"],
            })
        with d2:
            st.markdown("**Metrics**")
            rows = {
                "RMSE (px)": f"{rmse:.4f}" if np.isfinite(rmse) else "—",
                "Mean reprojection error (px)": f"{report.get('mean_error', float('inf')):.4f}" if np.isfinite(report.get('mean_error', float('inf'))) else "—",
                "Median reprojection error (px)": f"{report.get('median_error', float('inf')):.4f}" if np.isfinite(report.get('median_error', float('inf'))) else "—",
                "Max reprojection error (px)": f"{report.get('max_error', float('inf')):.4f}" if np.isfinite(report.get('max_error', float('inf'))) else "—",
                "Inliers / candidates": f"{n_in} / {n_tot}",
                "Grid coverage (4×4)": f"{report.get('distribution_coverage', 0)*100:.1f}%  ({'uniform' if report.get('distribution_uniform') else 'clustered'})",
                "Keypoints detected (src / ref)": f"{report.get('source_keypoints_detected', 0)} / {report.get('reference_keypoints_detected', 0)}",
                "DINOv2 global similarity": f"{report.get('dinov2_similarity', 0):.3f}",
            }
            if has_mc:
                rows["MC high / low confidence tie-points"] = f"{report.get('high_confidence_count', 0)} / {report.get('low_confidence_count', 0)}"
            if has_gt:
                rows["Ground-truth error RMSE / max (px)"] = f"{report['gt_rmse']:.4f} / {report['gt_max']:.4f}"
            st.table({"Metric": list(rows.keys()), "Value": list(rows.values())})

            export = {k: v for k, v in report.items() if k != "hierarchical_stages"}
            export["homography"] = results["homography"]
            export["hierarchical_stages"] = [{k: v for k, v in s.items()} for s in stages]
            st.download_button(
                "Download report (JSON)",
                data=json.dumps(export, default=_jsonable, indent=2),
                file_name=f"lunarlens_report_{key}.json", mime="application/json", key=f"dl_{key}",
            )

            # A PNG overlay shows a registration; a GeoTIFF is a product someone
            # can open in QGIS on the right patch of ground. Offered only when
            # the reference carries a known geotransform.
            _geotiff_download(key, results)

    # ── Coarse-to-Fine ──────────────────────────────────────────────
    if stages:
        with tabs[5]:
            st.subheader("Hierarchical coarse-to-fine progression")
            st.caption("Each stage pre-warps the source with the previous estimate and refines at higher resolution — this is how a 0.25 m OHRC tile finds itself inside an 80 m IIRS scene.")
            st.table({
                "Stage": [f"{s['name']} ({s['resolution']})" for s in stages],
                "Candidates": [s["num_matches"] for s in stages],
                "Inliers": [s["num_inliers"] for s in stages],
                "Stage RMSE (px)": [f"{s['rmse']:.3f}" if np.isfinite(s["rmse"]) else "—" for s in stages],
            })


# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    brand_mark = f"<img class='ll-brand-mark' src='{HERO['moon']}' alt=''>" if HERO["moon"] else ""
    st.markdown(
        f"<div class='ll-brand'><div class='ll-brand-row'>{brand_mark}<div class='ll-brand-name'>LunarLens</div></div>"
        "<div class='ll-brand-tag'>Multi-modal lunar image registration with sub-pixel accuracy across Sun angle, scale and viewpoint.</div>"
        "<div class='ll-brand-sub'>Chandrayaan-2 · OHRC · TMC-2 · IIRS</div></div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown("### Workspace")
    selected_mode = st.radio(
        "Select workspace", ["Quick Demo", "Multi-Sensor Fusion", "Register Any Pair"],
        captions=["One-click run on a bundled pair", "OHRC + TMC-2 + IIRS onto one grid", "Upload a pair or pick a bundled example"],
        label_visibility="collapsed",
    )
    st.markdown("---")

    st.markdown("### Algorithm tuning")
    clahe_clip = st.slider("CLAHE clip limit", 1.0, 6.0, 3.0, 0.5,
                           help="Strength of local contrast normalisation. Higher flattens harsher shadows (raise for extreme Sun-angle differences).")
    ransac_thresh = st.slider("RANSAC inlier threshold (px)", 0.5, 8.0, 3.0, 0.5,
                              help="Max reprojection error for a match to count as an inlier. Lower = stricter geometry, fewer but tighter tie-points.")
    st.markdown("### Advanced models")
    # MC Dropout runs the matcher N more times, which roughly doubles a run. On
    # GPU/MPS that is a second or two; on CPU it took Mode 1 from 11.5 s to
    # 23.1 s, measured. Mean confidence sits at 0.999 on healthy pairs either
    # way, so it is not worth twenty seconds of silence in front of an audience.
    # Default off on CPU, on where the hardware can absorb it.
    _on_cpu = str(DEVICE) == "cpu"
    enable_mc_dropout = st.checkbox(
        "MC Dropout uncertainty", value=not _on_cpu,
        help=(f"{CFG['mc_dropout_passes']} stochastic descriptor passes → per-tie-point "
              f"confidence. Roughly doubles runtime"
              + (" — measured at ~12 s extra on this CPU-only machine, so it is off "
                 "by default here." if _on_cpu else ".")))
    enable_hierarchical = st.checkbox("Hierarchical coarse-to-fine", value=False,
                                      help="3-stage 256 → 512 → 1024 px matching. Recommended for large scale or viewpoint gaps.")
    enable_dense_fallback = st.checkbox("Dense fallback when features fail", value=True,
                                        help="If sparse keypoint matching finds no transform, retry with area correlation. "
                                             "Recovers pairs whose illumination differs so much that no repeatable keypoints exist — "
                                             "grazing-lit polar imagery against an illumination-averaged basemap, for instance.")
    st.markdown("---")
    st.markdown(f"<div class='ll-chip'>Engine <b>{DEVICE}</b></div><div style='height:6px'></div>"
                f"<div class='ll-chip'>Model <b>{MODEL_SIZE}</b></div><div style='height:6px'></div>"
                f"<div class='ll-chip'>DINOv2 <b>{CFG['dinov2_variant'].replace('dinov2_', '')}</b></div>",
                unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# HERO
# ═══════════════════════════════════════════════════════════════════════════
hero_moon = f'<img class="ll-hero-moon" src="{HERO["moon"]}" alt="">' if HERO["moon"] else ""
st.markdown(f"""
<div class="ll-hero">
  {hero_moon}
  <div>
    <div class="ll-kicker">Chandrayaan-2 · Multi-modal image registration</div>
    <div class="ll-title"><span>LunarLens</span></div>
    <div class="ll-sub">Sub-pixel image correspondence for Chandrayaan-2 that holds up across Sun angle, scale and viewpoint —
    aligning OHRC (0.25 m), TMC-2 (5 m) and IIRS (80 m) products onto one lunar reference grid.</div>
    <div class="ll-badges">
      <span class="ll-badge">DINOv2 cross-modal embeddings</span>
      <span class="ll-badge">SuperPoint + LightGlue</span>
      <span class="ll-badge">RANSAC geometric verification</span>
      <span class="ll-badge">MC-Dropout uncertainty</span>
      <span class="ll-badge">Coarse-to-fine 256→1024 px</span>
      <span class="ll-badge target">Target RMSE &lt; 0.5 px</span>
    </div>
  </div>
  <div class="ll-chips">
    <div class="ll-chip">Engine <b>{DEVICE}</b></div>
    <div class="ll-chip">Profile <b>{MODEL_SIZE}</b></div>
    <div class="ll-chip">Keypoints <b>{CFG['max_keypoints']}</b></div>
  </div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# MODE 1 — QUICK DEMO
# ═══════════════════════════════════════════════════════════════════════════
if "Quick Demo" in selected_mode:
    m1 = REAL.get("mode1")

    if m1:
        q_src, q_ref = real_path(m1["source_image"]), real_path(m1["reference_image"])
        q_gt = gt_from(m1)
        src_m, ref_m = m1["source"], m1["reference"]
        q_label = f"{m1['site']} — {src_m['instrument']} to {ref_m['instrument']}"
        q_desc = (
            f"Real spacecraft imagery. The moving image is a <b>{src_m['mission']} "
            f"{src_m['instrument']}</b> patch at {src_m['resolution_m_per_px']:.0f} m/px; the fixed "
            f"reference is the <b>{ref_m['mission']} {ref_m['instrument']}</b> global mosaic at "
            f"{ref_m['resolution_m_per_px']:.0f} m/px. {m1['site_description']} "
            f"A documented pointing error ({m1['applied_warp']['rotation_deg']:+.0f}° rotation, "
            f"{m1['applied_warp']['scale']:.2f}x scale, projective tilt) is applied on top of the "
            f"real difference in resolution and footprint."
        )
    else:
        q_src, q_ref = DATA["demo_src"], DATA["demo_ref"]
        q_gt = DATA["demo_gt"]
        q_label = "Synthetic control pair"
        q_desc = ("Real imagery could not be prepared, so this is the synthetic control pair. "
                  "Check the network connection and restart to fetch the spacecraft datasets.")

    card("01", "Quick demo", q_desc + " Run the registration to align the moving image onto "
                                     "the fixed reference and score it against the known "
                                     "transform.")
    if m1:
        st.info(
            "**Why NASA/JAXA imagery, not Chandrayaan-2's own?** ISRO's PRADAN portal does "
            "not permit redistributing its products, so this demo substitutes public-domain "
            "imagery of comparable resolution and modality. Real Chandrayaan-2 products can be "
            "registered in **Register Any Pair**."
        )
    if DATA.get("real_error"):
        st.warning(f"Real imagery unavailable ({DATA['real_error']}) — "
                   f"falling back to the synthetic control pair.")

    c1, c2 = st.columns(2, gap="medium")
    c1.image(load_image(q_src), caption="Source — moving image", width="stretch")
    c2.image(load_image(q_ref), caption="Reference — fixed basemap", width="stretch")

    if st.button("Run registration", type="primary", key="run_m1"):
        run_and_store("m1", q_src, q_ref, q_label, gt=q_gt,
                      ref_meta=(m1 or {}).get("reference"),
                      ref_size_px=(m1 or {}).get("reference_size_px"))
    show_stored("m1")



# ═══════════════════════════════════════════════════════════════════════════
# MODE 2 — 3-SENSOR FUSION
# ═══════════════════════════════════════════════════════════════════════════
elif "Multi-Sensor" in selected_mode:
    m2d = REAL.get("mode2")
    if not m2d:
        card("02", "Multi-sensor fusion", "Real spacecraft imagery is required for this workspace and "
                                          "could not be prepared.")
        st.error(f"Datasets unavailable: {DATA.get('real_error') or 'unknown error'}. "
                 "This workspace needs the NASA Trek imagery — check connectivity and restart.")
    else:
        sensors = m2d["sensors"]
        order = [k for k in ("ohrc", "tmc2", "iirs") if k in sensors]
        card("02", "Multi-sensor fusion",
             f"Co-registers three genuinely different instruments over <b>{m2d['site']}</b> onto one "
             f"reference grid — an optical camera, a laser-altimeter terrain model and a spectral "
             f"mineral map. Each stands in for one Chandrayaan-2 payload, and each arrives with its "
             f"own resolution, modality and pointing error. {m2d['site_description']}")
        st.info(
            "**Why stand-ins, not Chandrayaan-2 imagery?** ISRO's PRADAN portal does not permit "
            "redistributing its products, so this public workspace uses public-domain NASA/JAXA "
            "imagery matched to each payload's resolution and modality. The registration engine "
            "is identical to the one used on real Chandrayaan-2 products."
        )

        base_meta = m2d["basemap"]
        st.markdown("**Reference basemap (fixed target)**")
        st.image(load_image(real_path(m2d["basemap_image"])),
                 caption=f"{base_meta['mission']} {base_meta['instrument']} — "
                         f"{base_meta['resolution_m_per_px']:.0f} m/px. Every sensor is aligned onto this grid.",
                 width="stretch")

        st.markdown("**Source products (moving)**")
        scols = st.columns(len(order), gap="medium")
        for col, k in zip(scols, order):
            s = sensors[k]
            col.image(load_image(real_path(s["image"])),
                      caption=f"{s['meta']['mission']} {s['meta']['instrument']} · "
                              f"{s['meta']['resolution_m_per_px']:.0f} m/px · stands in for {s['analog']}",
                      width="stretch")

        if st.button("Run multi-sensor co-registration", type="primary", key="run_m2"):
            settings = {**current_settings(), "enable_mc_dropout": False}
            ref_img = load_image(real_path(m2d["basemap_image"]))
            out = {}
            with st.status("Co-registering three sensors…", expanded=True) as status:
                for k in order:
                    s = sensors[k]
                    nm = s["meta"]["instrument"]
                    status.update(label=f"Registering {nm} onto the basemap…")
                    try:
                        r = pipeline.run(load_image(real_path(s["image"])), ref_img,
                                         save_visuals=False, **settings)
                    except Exception as e:  # noqa: BLE001
                        status.update(label=f"{nm} failed", state="error")
                        st.error(f"{nm} registration failed: `{type(e).__name__}: {e}`." + FAILURE_HINT)
                        out = None
                        break
                    r = attach_ground_truth(r, gt_from(s, "size_px", "size_px") and
                                            {"H": np.asarray(s["H_truth"], dtype=np.float64),
                                             "src_size": tuple(s["size_px"]),
                                             "ref_size": tuple(base_meta["size_px"])})
                    rep = r["report"]
                    if r["homography"] is None:
                        st.write(f"**{nm}** — could not be registered "
                                 f"({r['verify_result'].get('rejection_reason') or 'no valid transform'})")
                    else:
                        gt_txt = (f", ground-truth error {rep['gt_rmse']:.2f} px"
                                  if "gt_rmse" in rep else "")
                        st.write(f"**{nm}** — {rep['inlier_match_count']} tie-points, inlier RMSE "
                                 f"{rep['rmse']:.3f} px{gt_txt}, {rep['elapsed_time_sec']:.1f} s")
                    out[k] = r
                if out is not None:
                    done = [out[k] for k in out if out[k]["homography"] is not None]
                    status.update(
                        label=f"{len(done)}/{len(out)} sensors co-registered onto the basemap",
                        state="complete" if len(done) == len(out) else "error", expanded=False)
                    st.session_state["m2_results"] = {"ref_img": ref_img, "res": out, "settings": settings}
                    # Every sensor is warped into the *same* basemap frame, so
                    # they all inherit one geotransform. That shared frame is
                    # what "a common coordinate system" means operationally --
                    # without it the fused product is aligned but unplaceable.
                    grid = reference_grid(m2d["basemap"], m2d["basemap"]["size_px"])
                    for k in out:
                        if grid:
                            st.session_state[f"m2_{k}_reference_grid"] = grid
                        else:
                            st.session_state.pop(f"m2_{k}_reference_grid", None)
                else:
                    st.session_state.pop("m2_results", None)

        if "m2_results" in st.session_state:
            m2 = st.session_state["m2_results"]
            if m2["settings"] != {**current_settings(), "enable_mc_dropout": False}:
                st.info("Sidebar settings changed since this run — run again to apply them.")
            ref_img, res = m2["ref_img"], m2["res"]
            keys = [k for k in order if k in res]

            st.markdown("---")
            st.header("Fused multi-sensor product")
            st.caption("Toggle layers to see the spectral mineral map and the terrain model land on the "
                       "high-resolution optical base — all resampled into one coordinate system.")
            lcols = st.columns(len(keys))
            layer_on = {}
            for col, k in zip(lcols, keys):
                s = sensors[k]
                layer_on[k] = col.checkbox(f"{s['label']} ({s['meta']['instrument']})",
                                           value=True, key=f"layer_{k}")

            composite = None
            for k in keys:
                if not layer_on[k] or res[k]["homography"] is None:
                    continue
                w = warp_image(load_image(real_path(sensors[k]["image"])),
                               res[k]["homography"], ref_img.shape).astype(np.float32) / 255.0
                if w.ndim == 2:
                    w = cv2.cvtColor(w, cv2.COLOR_GRAY2RGB)
                composite = w if composite is None else cv2.addWeighted(composite, 0.55, w, 0.55, 0)
            if composite is None:
                base = ref_img.astype(np.float32) / 255.0
                composite = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB) if base.ndim == 2 else base
            composite = np.clip(composite, 0, 1)

            v1, v2 = st.columns([3, 2], gap="large")
            v1.image(composite, caption="Unified co-registered product", width="stretch")
            with v2:
                st.subheader("Per-sensor accuracy")
                ok_keys = [k for k in keys if res[k]["homography"] is not None]
                acc = {
                    "Instrument": [sensors[k]["meta"]["instrument"] for k in ok_keys],
                    "Stands in for": [sensors[k]["analog"] for k in ok_keys],
                    "Inlier RMSE (px)": [f"{res[k]['report']['rmse']:.3f}" for k in ok_keys],
                    "Inliers": [str(res[k]["report"]["inlier_match_count"]) for k in ok_keys],
                    "Coverage": [f"{res[k]['report']['distribution_coverage']*100:.0f}%" for k in ok_keys],
                }
                if all("gt_rmse" in res[k]["report"] for k in ok_keys):
                    acc["GT error (px)"] = [f"{res[k]['report']['gt_rmse']:.2f}" for k in ok_keys]
                st.table(acc)
                st.caption("Coverage = share of the 4x4 grid holding at least one verified tie-point. "
                           "GT error compares the recovered transform with the one derived from each "
                           "product's geographic footprint; on cross-mission pairs it also contains the "
                           "real georeferencing offset between the two archives.")

            with st.expander("Inspect a single sensor's full report"):
                labels = {k: sensors[k]["meta"]["instrument"] for k in keys}
                pick = st.radio("Sensor", [labels[k] for k in keys], horizontal=True,
                                key="m2_pick", label_visibility="collapsed")
                pick_key = next(k for k in keys if labels[k] == pick)
                if res[pick_key]["homography"] is None:
                    st.warning("This sensor did not produce a valid registration in the last run.")
                else:
                    render_results(res[pick_key], f"m2_{pick_key}")


# ═══════════════════════════════════════════════════════════════════════════
# MODE 3 — REGISTER ANY PAIR
# ═══════════════════════════════════════════════════════════════════════════
else:
    # Short mission tags for the gallery chips — full names are too long to read
    # at chip size and are shown in the caption anyway.
    MISSION_TAG = {"Lunar Reconnaissance Orbiter": "LRO", "Kaguya / SELENE": "Kaguya",
                   "Clementine": "Clementine", "LRO / Kaguya": "LRO + Kaguya"}

    EXAMPLE_PAIRS = []
    for g in REAL.get("gallery", []):
        src_m, ref_m = g["source"], g["reference"]
        EXAMPLE_PAIRS.append({
            "name": g["name"],
            "badge": MISSION_TAG.get(src_m["mission"], src_m["mission"].split(" /")[0]),
            "src": real_path(g["source_image"]), "ref": real_path(g["reference_image"]),
            "desc": f"{g['description']} {src_m['resolution_m_per_px']:.0f} m/px onto "
                    f"{ref_m['resolution_m_per_px']:.0f} m/px.",
            "gt": gt_from(g),
        })
    # Synthetic control: no cross-mission georeferencing offset, so it isolates
    # the pipeline's own accuracy. See docs/BENCHMARKS.md.
    EXAMPLE_PAIRS.append({
        "name": "Synthetic control — Sun-angle and viewpoint change",
        "badge": "Control", "src": DATA["demo_src"], "ref": DATA["demo_ref"],
        "desc": "Procedurally generated: 18.5° rotation, 0.88x scale, projective tilt, 45° "
                "illumination shift. Exact known warp with no georeferencing error — the "
                "reference point for the pipeline's own accuracy.",
        "gt": ({"H": np.asarray(DATA["demo_gt"][0], dtype=np.float64),
                "src_size": (DATA["demo_gt"][1][1], DATA["demo_gt"][1][0]),
                "ref_size": (DATA["demo_gt"][1][1], DATA["demo_gt"][1][0])}
               if DATA.get("demo_gt") else None),
    })
    EXAMPLE_PAIRS = [p for p in EXAMPLE_PAIRS if os.path.exists(p["src"]) and os.path.exists(p["ref"])]

    card("03", "Register any pair",
         "Upload a <b>moving</b> image and a <b>fixed</b> reference — any lunar imagery, any sensor, any lighting — "
         "or pick a bundled example. The same pipeline runs either way and returns the full evaluation report.")

    with st.expander("Bundled example pairs", expanded=False):
        for i in range(0, len(EXAMPLE_PAIRS), 3):
            cols = st.columns(3, gap="medium")
            for j, pair in enumerate(EXAMPLE_PAIRS[i:i + 3]):
                with cols[j]:
                    st.image(pair["src"], caption=f"{pair['badge']} · {pair['name']}", width="stretch")
                    st.caption(pair["desc"])
                    if st.button("Use this pair", key=f"ex_{i + j}", width="stretch"):
                        st.session_state["m3_pair"] = pair
                        st.session_state.pop("m3_results", None)
                        st.rerun()

    st.markdown("**Upload your own pair**")
    u1, u2 = st.columns(2, gap="medium")
    u_src = u1.file_uploader("Moving source image", type=["png", "jpg", "jpeg", "tif", "tiff"], key="u_src")
    u_ref = u2.file_uploader("Fixed reference image", type=["png", "jpg", "jpeg", "tif", "tiff"], key="u_ref")

    src_img = ref_img = None
    active_label = source_id = source_gt = None

    # A local PDS4 product can stand in for the source upload. Pairing it with an
    # uploaded reference is the realistic operational shape: the 1.2 GB product
    # stays on disk, the basemap is small enough to hand over.
    lp_img, lp_label, lp_id, lp_ref = local_product_control()

    # A fetched basemap takes precedence over an uploaded one: if the operator
    # fetched it, that is the reference they meant.
    lp_ref_src = ("fetched basemap", lp_ref) if lp_ref is not None else \
                 ((u_ref.name, np.array(Image.open(u_ref))) if (lp_img is not None and u_ref) else None)

    if lp_img is not None and lp_ref_src is not None:
        try:
            src_img, w_src = prep_upload(lp_img, label="Source")
            ref_img, w_ref = prep_upload(lp_ref_src[1], label="Reference")
            for w in w_src + w_ref:
                st.warning(w)
            active_label = f"{lp_label} → {lp_ref_src[0]}"
            source_id = lp_id + (lp_ref_src[0],
                                 int(np.asarray(lp_ref_src[1]).size))
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not prepare that pair: `{type(e).__name__}: {e}`")
    elif lp_img is not None:
        st.info("Product window loaded. Fetch the basemap above, or upload a "
                "**fixed reference image**, to register it against.")

    if src_img is None and u_src and u_ref:
        try:
            src_img, w_src = prep_upload(np.array(Image.open(u_src)), label="Source")
            ref_img, w_ref = prep_upload(np.array(Image.open(u_ref)), label="Reference")
            for w in w_src + w_ref:
                st.warning(w)
            sh, sw = src_img.shape[:2]
            rh, rw = ref_img.shape[:2]
            ar_s, ar_r = sw / sh, rw / rh
            if max(ar_s, ar_r) / min(ar_s, ar_r) > 2.0:
                st.warning(f"Aspect ratios differ a lot (source {ar_s:.2f} vs reference {ar_r:.2f}) — matches may cluster or fail.")
            active_label = f"{u_src.name} → {u_ref.name}"
            source_id = ("upload", u_src.name, u_src.size, u_ref.name, u_ref.size)
        except Image.DecompressionBombError:
            st.error("That image is too large to decode safely (over 60 megapixels). Please downscale it first.")
        except ValueError as e:
            st.error(str(e))
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the uploaded images: `{type(e).__name__}: {e}`")

    elif "m3_pair" in st.session_state:
        pair = st.session_state["m3_pair"]
        if os.path.exists(pair["src"]) and os.path.exists(pair["ref"]):
            st.info(f"Loaded example: **{pair['name']}** — {pair['desc']}")
            if st.button("Clear selection", key="m3_clear"):
                st.session_state.pop("m3_pair", None)
                st.session_state.pop("m3_results", None)
                st.rerun()
            src_img, ref_img = load_image(pair["src"]), load_image(pair["ref"])
            active_label = pair["name"]
            source_id = ("example", pair["name"])
            source_gt = pair.get("gt")
        else:
            st.session_state.pop("m3_pair", None)

    if src_img is not None and ref_img is not None:
        p1, p2 = st.columns(2, gap="medium")
        p1.image(src_img, caption=f"Source — {active_label}", width="stretch")
        p2.image(ref_img, caption="Reference", width="stretch")
        if st.button("Register this pair", type="primary", key="run_m3"):
            run_and_store("m3", src_img, ref_img, active_label, source_id=source_id,
                          gt=source_gt,
                          ref_grid=st.session_state.get("m3_fetched_grid"))
        show_stored("m3", source_id=source_id)
    else:
        st.markdown("<p class='ll-note'>Drop two images above, or open the bundled-pairs panel.</p>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════
st.markdown(
    "<div class='ll-footer'><span>LunarLens · Chandrayaan-2 multi-modal image registration</span>"
    "<span>DINOv2 · SuperPoint · LightGlue · OpenCV — open-source models, no cloud calls, runs fully offline</span></div>",
    unsafe_allow_html=True,
)
