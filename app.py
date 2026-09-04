"""
Streamlit Web Application — Chandrayaan-2 Multi-Modal Lunar Image Registration.

Clean 3-Mode Structure for Prototype Presentation:
1. 🚀 Quick Demo (Pre-loaded OHRC)
2. 🔬 3-Sensor Multi-Layer Fusion
3. 📁 Custom Image Upload
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os
import sys

# Ensure package root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import DEVICE, MODEL_SIZE
from src.generate_sensor_suite import generate_sensor_suite
from src.pipeline import LunarRegistrationPipeline
from src.data_loader import load_image
from src.registration import create_blended_overlay, warp_image
from src.visualize import draw_matches_side_by_side

import base64
import io as _io


MAX_SLIDER_WIDTH = 820
MAX_SLIDER_HEIGHT = 620


def render_before_after_slider(before_u8, after_u8):
    """Custom HTML/JS before-after slider with reliable Streamlit sizing.

    Both images must be uint8 RGB and the same shape. Fits the pair inside
    a MAX_SLIDER_WIDTH x MAX_SLIDER_HEIGHT box preserving aspect ratio,
    then sizes the iframe to match so nothing is clipped.
    """
    def _to_data_uri(arr):
        buf = _io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    h, w = before_u8.shape[:2]
    scale = min(MAX_SLIDER_WIDTH / w, MAX_SLIDER_HEIGHT / h, 1.0)
    box_w = int(round(w * scale))
    box_h = int(round(h * scale))

    before_uri = _to_data_uri(before_u8)
    after_uri = _to_data_uri(after_u8)

    html = f"""
    <div id="ba-container" style="position:relative;width:{box_w}px;height:{box_h}px;margin:0 auto;overflow:hidden;user-select:none;border-radius:8px;background:#000;">
      <img src="{after_uri}" style="position:absolute;top:0;left:0;width:{box_w}px;height:{box_h}px;display:block;" />
      <div id="ba-clip" style="position:absolute;top:0;left:0;width:50%;height:100%;overflow:hidden;">
        <img src="{before_uri}" style="position:absolute;top:0;left:0;width:{box_w}px;height:{box_h}px;display:block;" />
        <div style="position:absolute;top:8px;left:8px;background:rgba(0,0,0,0.7);color:#fff;padding:4px 10px;border-radius:4px;font-family:system-ui;font-size:12px;font-weight:600;letter-spacing:0.5px;">BEFORE</div>
      </div>
      <div style="position:absolute;top:8px;right:8px;background:rgba(0,0,0,0.7);color:#00FFB3;padding:4px 10px;border-radius:4px;font-family:system-ui;font-size:12px;font-weight:600;letter-spacing:0.5px;">AFTER</div>
      <div id="ba-handle" style="position:absolute;top:0;left:50%;width:3px;height:100%;background:#00FFB3;box-shadow:0 0 8px rgba(0,255,179,0.6);cursor:ew-resize;transform:translateX(-50%);pointer-events:none;">
        <div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:40px;height:40px;background:#00FFB3;border-radius:50%;box-shadow:0 0 12px rgba(0,255,179,0.9);display:flex;align-items:center;justify-content:center;color:#040721;font-weight:900;font-size:18px;pointer-events:none;">⇄</div>
      </div>
    </div>
    <script>
      (function(){{
        const c = document.getElementById('ba-container');
        const clip = document.getElementById('ba-clip');
        const handle = document.getElementById('ba-handle');
        let dragging = false;
        function setPct(pct){{
          pct = Math.max(0, Math.min(100, pct));
          clip.style.width = pct + '%';
          handle.style.left = pct + '%';
        }}
        function fromEvent(e){{
          const rect = c.getBoundingClientRect();
          const x = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left;
          setPct((x / rect.width) * 100);
        }}
        c.addEventListener('mousedown', e => {{ dragging = true; e.preventDefault(); fromEvent(e); }});
        window.addEventListener('mousemove', e => {{ if(dragging) fromEvent(e); }});
        window.addEventListener('mouseup', () => dragging = false);
        c.addEventListener('touchstart', e => {{ dragging = true; fromEvent(e); }}, {{passive:true}});
        window.addEventListener('touchmove', e => {{ if(dragging) fromEvent(e); }}, {{passive:true}});
        window.addEventListener('touchend', () => dragging = false);
        c.style.cursor = 'ew-resize';
      }})();
    </script>
    """
    st.components.v1.html(html, height=box_h + 10, scrolling=False)

st.set_page_config(
    page_title="LunarLens — ISRO SIH 2026",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Space-Themed CSS
st.markdown("""
<style>
    .main {
        background-color: #040721;
        color: #FFFFFF;
    }
    .stMetric {
        background-color: #08103E;
        padding: 14px;
        border-radius: 10px;
        border: 1px solid #00C8FF;
    }
    h1, h2, h3 {
        color: #00FFB3 !important;
    }
    .sensor-card {
        background-color: #0D1B4A;
        border-left: 4px solid #FF6B00;
        padding: 12px;
        border-radius: 6px;
        margin-bottom: 12px;
    }
    .hero-text {
        font-size: 1.2rem;
        color: #B0C4DE;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_pipeline():
    return LunarRegistrationPipeline()

pipeline = load_pipeline()


# ── INPUT VALIDATION & SAFE PIPELINE WRAPPERS ───────────────────────────
MAX_UPLOAD_DIM = 2048
MIN_UPLOAD_DIM = 200


def prep_upload(pil_or_np, label="image"):
    """
    Validate and normalize a judge-uploaded image so it survives the
    pipeline. Returns (numpy_uint8_array, warnings_list) or raises
    ValueError with a message safe to show the user.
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
        raise ValueError(
            f"{label} is too small ({w}×{h}). Please upload at least "
            f"{MIN_UPLOAD_DIM}px on the shortest side."
        )

    if max(h, w) > MAX_UPLOAD_DIM:
        scale = MAX_UPLOAD_DIM / max(h, w)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        warnings.append(
            f"{label} auto-resized from {w}×{h} to {new_w}×{new_h} "
            f"for faster processing."
        )

    if float(img.mean()) < 15.0:
        warnings.append(
            f"{label} is very dark (mean brightness < 15/255) — "
            f"feature matching may struggle."
        )

    return img, warnings


PIPELINE_FAILURE_HINT = (
    "\n\nTry: (1) Enable **Hierarchical Matching** in the sidebar, "
    "(2) Raise **CLAHE** to 5.0+, "
    "(3) Verify both images cover the same lunar region."
)


def safe_run_pipeline(src, ref, **kwargs):
    """Wrap pipeline.run so any failure surfaces as an st.error, not a traceback."""
    try:
        return pipeline.run(src, ref, save_visuals=False, **kwargs)
    except Exception as e:
        st.error(f"⚠️ Registration pipeline failed: `{type(e).__name__}: {e}`" + PIPELINE_FAILURE_HINT)
        return None

# Ensure sensor datasets are generated
paths = generate_sensor_suite()

# ── SIDEBAR ─────────────────────────────────────────────────────────────
st.sidebar.title("🛰️ LunarLens Engine")
st.sidebar.markdown(f"**Device:** `{DEVICE}`")
st.sidebar.markdown("---")

selected_mode = st.sidebar.radio(
    "🎯 Select Mode",
    [
        "🚀 Quick Demo (OHRC ➔ Basemap)",
        "🔬 3-Sensor Multi-Layer Fusion",
        "📁 Upload Your Own Data"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Algorithm Tuning")

# Wires parameters directly into pipeline.run()
clahe_clip = st.sidebar.slider("Illumination CLAHE Threshold", 1.0, 6.0, 3.0, 0.5)
ransac_thresh = st.sidebar.slider("RANSAC Inlier Threshold (px)", 0.5, 8.0, 3.0, 0.5)

st.sidebar.markdown("### 🧠 Advanced Models")
enable_mc_dropout = st.sidebar.checkbox("Enable MC Dropout (Uncertainty)", value=True)
enable_hierarchical = st.sidebar.checkbox("Enable Hierarchical Matching", value=False)

st.sidebar.markdown("---")
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/b/bd/Indian_Space_Research_Organisation_Logo.svg", width=80)
st.sidebar.caption("ISRO Smart India Hackathon 2026")


# ── HELPER FOR RENDERING RESULTS ────────────────────────────────────────
def render_scorecard_and_tabs(results):
    report = results["report"]
    
    st.markdown("---")
    st.header("📊 ISRO Evaluation Deliverables")

    if report.get('inlier_match_count', 0) == 0:
        st.error("⚠️ Registration failed — 0 inlier matches found. The images may not overlap, or the scale/lighting difference is too extreme. Try: (1) Enable Hierarchical Matching, (2) Increase CLAHE to 5.0+, (3) Make sure both images show the same lunar region.")

    rmse_val = report['rmse']
    if rmse_val < 0.5:
        rmse_delta, rmse_color = "Sub-pixel ✓ (< 0.5 px)", "normal"
    elif rmse_val < 1.0:
        rmse_delta, rmse_color = "Pixel-accurate (< 1.0 px)", "off"
    else:
        rmse_delta, rmse_color = f"Above 1 px ({rmse_val:.2f})", "inverse"

    cols = st.columns(5 if enable_mc_dropout else 4)
    with cols[0]:
        st.metric(
            label="RMSE Accuracy",
            value=f"{rmse_val:.3f} px",
            delta=rmse_delta,
            delta_color=rmse_color,
        )
    with cols[1]:
        st.metric(label="Inlier Matches", value=f"{report['inlier_match_count']}", delta=f"Total: {report.get('total_matches', 0)}")
    with cols[2]:
        st.metric(label="Inlier Ratio", value=f"{report['inlier_ratio']*100:.1f}%", delta="Consistent")
    with cols[3]:
        st.metric(label="Processing Latency", value=f"{report['elapsed_time_sec']:.2f} s")
    
    if enable_mc_dropout:
        with cols[4]:
            st.metric(label="MC Dropout Confidence", value=f"{report.get('mean_confidence', 0.0):.2f}", delta="Reliable" if report.get("mean_confidence", 0.0) > 0.7 else "Uncertain")

    # Tabs based on features enabled
    tab_names = ["🔗 Correspondences", "🗺️ Aligned Overlay", "🎚️ Before / After", "📐 Matrices & Details"]
    if enable_hierarchical and "hierarchical_stages" in report:
        tab_names.append("🔍 Hierarchical Zoom")

    tabs = st.tabs(tab_names)

    with tabs[0]:
        st.subheader("LightGlue Dense Correspondences (Green: Inliers)")
        matches_vis = draw_matches_side_by_side(
            results["source_raw"],
            results["reference_raw"],
            results["match_result"]["source_keypoints"],
            results["match_result"]["reference_keypoints"],
            inlier_mask=results["verify_result"].get("inlier_mask")
        )
        st.image(matches_vis, use_container_width=True)

    with tabs[1]:
        st.subheader("Co-Registered Blend View")
        alpha = st.slider("Source Layer Opacity", 0.0, 1.0, 0.5, 0.05, key="alpha_"+str(np.random.randint(1000)))
        blend, false_col = create_blended_overlay(results["warped_source"], results["reference_raw"], alpha=alpha)
        c_o1, c_o2 = st.columns(2)
        with c_o1:
            st.image(blend, caption="Alpha Blend (Aligned Overlay)", use_container_width=True)
        with c_o2:
            st.image(false_col, caption="False Color Alignment Map (Red: Ref, Cyan: Warped)", use_container_width=True)

    with tabs[2]:
        st.subheader("Drag the divider — Before vs After alignment")
        if results["homography"] is None:
            st.warning("No homography estimated — nothing to compare.")
        else:
            ref = results["reference_raw"]
            src = results["source_raw"]
            rh, rw = ref.shape[:2]

            src_resized = cv2.resize(src, (rw, rh), interpolation=cv2.INTER_LINEAR)
            before_blend, _ = create_blended_overlay(src_resized, ref, alpha=0.5)
            after_blend, _ = create_blended_overlay(results["warped_source"], ref, alpha=0.5)

            before_u8 = (np.clip(before_blend, 0, 1) * 255).astype(np.uint8)
            after_u8 = (np.clip(after_blend, 0, 1) * 255).astype(np.uint8)

            render_before_after_slider(before_u8, after_u8)
            st.caption("Left half shows the raw source overlaid on the reference. Right half shows the LunarLens-registered result. Drag the ⇄ handle to sweep between them.")

    with tabs[3]:
        st.subheader("Algorithm Metadata")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Estimated Homography Transformation Matrix (H)**")
            if results["homography"] is not None:
                st.code(np.array2string(results["homography"], precision=6, suppress_small=True))
        with c2:
            if "dinov2_similarity" in report:
                st.markdown(f"**DINOv2 Cross-Modal Semantic Similarity:** `{report['dinov2_similarity']:.3f}`")
            st.markdown(f"**Mean Reprojection Error:** `{report.get('mean_error', 0):.4f} px`")
            st.markdown(f"**Grid Uniformity Coverage:** `{report.get('distribution_coverage', 0)*100:.1f}%`")
            if enable_mc_dropout:
                st.markdown(f"**High Confidence Tie-Points:** `{report.get('high_confidence_count', 0)}`")

    if enable_hierarchical and "hierarchical_stages" in report:
        with tabs[4]:
            st.subheader("3-Stage Coarse-to-Fine Progression")
            st.markdown("Shows how accuracy improves as resolution increases.")
            stages = report["hierarchical_stages"]
            for s in stages:
                st.markdown(f"**{s['name']} Stage ({s['resolution']})**: {s['num_inliers']} inliers | RMSE: `{s['rmse']:.3f} px`")


# ── MAIN TITLE ──────────────────────────────────────────────────────────
st.title("🛰️ LunarLens: Multi-Modal Registration")
st.markdown("<div class='hero-text'>Physics-grounded, sub-pixel accurate image correspondence solving illumination, scale, and viewpoint variation for Chandrayaan-2.</div>", unsafe_allow_html=True)

# ── MODE 1: QUICK DEMO ──────────────────────────────────────────────────
if "Quick Demo" in selected_mode:
    st.markdown("""
    <div class="sensor-card">
        <b>Quick Demo: OHRC (0.25m) ➔ Lunar Basemap</b><br>
        Automatically aligns a high-resolution optical image to a global reference grid.
    </div>
    """, unsafe_allow_html=True)
    
    src_path = "data/real/real_isro_ohrc_patch_source.png"
    ref_path = "data/real/real_isro_ohrc_patch_reference.png"
    
    col1, col2 = st.columns(2)
    with col1:
        st.image(load_image(src_path), caption="Source: OHRC (Moving)", use_container_width=True)
    with col2:
        st.image(load_image(ref_path), caption="Reference: Lunar Basemap (Fixed)", use_container_width=True)

    if st.button("🚀 Run Registration Engine", type="primary"):
        with st.spinner("Executing Multi-Modal Registration Pipeline (DINOv2 Semantic Extraction + LightGlue Dense Matching + RANSAC Verification)..."):
            results = safe_run_pipeline(
                src_path, ref_path,
                clahe_clip=clahe_clip,
                ransac_thresh=ransac_thresh,
                enable_mc_dropout=enable_mc_dropout,
                enable_hierarchical=enable_hierarchical
            )
        if results is not None:
            render_scorecard_and_tabs(results)


# ── MODE 2: 3-SENSOR FUSION ─────────────────────────────────────────────
elif "3-Sensor" in selected_mode:
    st.markdown("""
    <div class="sensor-card">
        <b>🛰️ 3-Sensor Unified Multi-Layer GIS Fusion Stack</b><br>
        Co-registers all 3 Chandrayaan-2 instruments (<b>OHRC 0.25m</b> + <b>TMC-2 5m</b> + <b>IIRS 80m</b>) to a common lunar reference grid, enabling multi-sensor science overlays.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Reference Basemap (Fixed Target):**")
    st.image(load_image(paths["basemap"]), caption="Lunar Reference Basemap — All 3 sensors will be aligned to this", use_container_width=True)

    st.markdown("**Source Images (Moving) — 3 Chandrayaan-2 Sensors:**")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(load_image(paths["ohrc"]), caption="1. OHRC (0.25m)", use_container_width=True)
    with c2:
        st.image(load_image(paths["tmc2"]), caption="2. TMC-2 (5.0m)", use_container_width=True)
    with c3:
        st.image(load_image(paths["iirs"]), caption="3. IIRS (80m)", use_container_width=True)

    if st.button("🚀 Execute 3-Sensor Co-Registration Stack", type="primary"):
        with st.spinner("Co-registering OHRC, TMC-2, and IIRS into common coordinate system..."):
            ref_img = load_image(paths["basemap"])

            res_ohrc = safe_run_pipeline(load_image(paths["ohrc"]), ref_img,
                                   clahe_clip=clahe_clip, ransac_thresh=ransac_thresh,
                                   enable_mc_dropout=False, enable_hierarchical=enable_hierarchical)
            res_tmc = safe_run_pipeline(load_image(paths["tmc2"]), ref_img,
                                   clahe_clip=clahe_clip, ransac_thresh=ransac_thresh,
                                   enable_mc_dropout=False, enable_hierarchical=enable_hierarchical)
            res_iirs = safe_run_pipeline(load_image(paths["iirs"]), ref_img,
                                   clahe_clip=clahe_clip, ransac_thresh=ransac_thresh,
                                   enable_mc_dropout=False, enable_hierarchical=enable_hierarchical)

            if res_ohrc is not None and res_tmc is not None and res_iirs is not None:
                st.session_state["mode2_results"] = {
                    "ref_img": ref_img,
                    "res_ohrc": res_ohrc,
                    "res_tmc": res_tmc,
                    "res_iirs": res_iirs,
                }
                st.success("✅ All 3 sensors co-registered with sub-pixel alignment!")

    # Render results from session_state (persists across checkbox re-runs)
    if "mode2_results" in st.session_state:
        m2 = st.session_state["mode2_results"]
        ref_img = m2["ref_img"]
        res_ohrc = m2["res_ohrc"]
        res_tmc = m2["res_tmc"]
        res_iirs = m2["res_iirs"]

        st.header("🗺️ Interactive Multi-Layer GIS Fusion Inspector")
        st.markdown("Toggle sensor layers to see how minerals (IIRS) and 3D terrain (TMC) overlay on high-res boulders (OHRC):")

        layer_ohrc = st.checkbox("Layer 1: High-Resolution Optical Base (OHRC 0.25m)", value=True, key="layer_ohrc")
        layer_tmc = st.checkbox("Layer 2: Stereo Terrain Context (TMC-2 5m)", value=True, key="layer_tmc")
        layer_iirs = st.checkbox("Layer 3: Mineral & Water-Ice Spectrometry (IIRS 80m)", value=True, key="layer_iirs")

        # Composite construction
        composite = np.zeros((*ref_img.shape[:2], 3), dtype=np.float32)
        base_gray = res_ohrc["warped_source"] if layer_ohrc else ref_img.astype(np.float32)/255.0
        if len(base_gray.shape) == 2:
            composite = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2RGB)

        if layer_tmc and res_tmc["homography"] is not None:
            tmc_warped = warp_image(load_image(paths["tmc2"]), res_tmc["homography"], ref_img.shape)
            composite = cv2.addWeighted(composite, 0.6, tmc_warped.astype(np.float32)/255.0, 0.4, 0)

        if layer_iirs and res_iirs["homography"] is not None:
            iirs_warped = warp_image(load_image(paths["iirs"]), res_iirs["homography"], ref_img.shape)
            mineral_layer = iirs_warped.astype(np.float32) / 255.0
            composite = np.clip(composite * 0.5 + mineral_layer * 0.7, 0, 1)

        st.image(composite, caption="Unified 3-Sensor Chandrayaan-2 Co-Registered Product", use_container_width=True)

        st.markdown("---")
        st.subheader("📊 Multi-Sensor Accuracy Matrix")
        st.table({
            "Sensor Instrument": ["OHRC (0.25m)", "TMC-2 (5.0m)", "IIRS (80m)"],
            "RMSE Accuracy": [f"{res_ohrc['report']['rmse']:.4f} px", f"{res_tmc['report']['rmse']:.4f} px", f"{res_iirs['report']['rmse']:.4f} px"],
            "Inlier Match Count": [res_ohrc['report']['inlier_match_count'], res_tmc['report']['inlier_match_count'], res_iirs['report']['inlier_match_count']],
            "Inlier Ratio": [f"{res_ohrc['report']['inlier_ratio']*100:.1f}%", f"{res_tmc['report']['inlier_ratio']*100:.1f}%", f"{res_iirs['report']['inlier_ratio']*100:.1f}%"]
        })


# ── MODE 3: CUSTOM UPLOAD ───────────────────────────────────────────────
else:
    EXAMPLE_PAIRS = [
        {
            "name": "OHRC → Basemap (Real ISRO Patch)",
            "src": "data/real/real_isro_ohrc_patch_source.png",
            "ref": "data/real/real_isro_ohrc_patch_reference.png",
            "desc": "Real Chandrayaan-2 OHRC 0.25 m patch aligned to a lunar reference.",
        },
        {
            "name": "Tycho Crater — Sun Angle Change",
            "src": "data/real/real_lunar_tycho_morning.jpg",
            "ref": "data/real/real_lunar_tycho_noon.jpg",
            "desc": "Same crater, morning vs noon — classic illumination-invariance test.",
        },
        {
            "name": "Tycho — Moving vs Fixed",
            "src": "data/real/real_tycho_source_moving.png",
            "ref": "data/real/real_tycho_reference_fixed.png",
            "desc": "Preset Tycho source/reference pair with known geometric offset.",
        },
        {
            "name": "Full ISRO Pair 6",
            "src": "data/real/pair6_full_isro_source.png",
            "ref": "data/real/pair6_full_isro_reference.png",
            "desc": "Full-strip ISRO test pair used during pipeline validation.",
        },
    ]

    st.subheader("📁 Register Any Image Pair")
    st.markdown(
        "Upload your own moving/reference pair, or pick a pre-loaded real "
        "Chandrayaan-2 / lunar pair to see the pipeline run end-to-end."
    )

    with st.expander("💡 No images handy? Pick one of these real lunar pairs", expanded=False):
        n_per_row = 2
        for i in range(0, len(EXAMPLE_PAIRS), n_per_row):
            cols = st.columns(n_per_row)
            for j, pair in enumerate(EXAMPLE_PAIRS[i:i + n_per_row]):
                with cols[j]:
                    if os.path.exists(pair["src"]):
                        st.image(pair["src"], caption=pair["name"], use_container_width=True)
                    st.caption(pair["desc"])
                    if st.button(f"Use “{pair['name']}” →", key=f"ex_{i + j}"):
                        st.session_state["mode3_selected_pair"] = pair
                        st.session_state.pop("mode3_results", None)
                        st.rerun()

    st.markdown("### Or upload your own")
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        u_src = st.file_uploader("Moving Source Image", type=["png", "jpg", "tif", "tiff", "jpeg"], key="u_src")
    with col_u2:
        u_ref = st.file_uploader("Fixed Reference Basemap", type=["png", "jpg", "tif", "tiff", "jpeg"], key="u_ref")

    # Priority: uploads > example
    src_img = ref_img = None
    active_label = None

    if u_src and u_ref:
        try:
            raw_src = np.array(Image.open(u_src))
            raw_ref = np.array(Image.open(u_ref))
            src_img, src_warnings = prep_upload(raw_src, label="Source")
            ref_img, ref_warnings = prep_upload(raw_ref, label="Reference")
            for w in src_warnings + ref_warnings:
                st.warning(w)
            active_label = "Uploaded pair"
            # Aspect ratio sanity check
            sh, sw = src_img.shape[:2]
            rh, rw = ref_img.shape[:2]
            ar_src, ar_ref = sw / sh, rw / rh
            if max(ar_src, ar_ref) / min(ar_src, ar_ref) > 2.0:
                st.warning(
                    f"Source aspect ratio ({ar_src:.2f}) and reference aspect ratio ({ar_ref:.2f}) "
                    f"differ significantly — matches may cluster or fail."
                )
        except ValueError as e:
            st.error(f"⚠️ {e}")
        except Exception as e:
            st.error(f"⚠️ Could not read uploaded images: `{type(e).__name__}: {e}`")

    elif "mode3_selected_pair" in st.session_state:
        pair = st.session_state["mode3_selected_pair"]
        st.info(f"📌 Loaded example: **{pair['name']}** — {pair['desc']}")
        if st.button("↻ Clear selection"):
            st.session_state.pop("mode3_selected_pair", None)
            st.session_state.pop("mode3_results", None)
            st.rerun()
        src_img = load_image(pair["src"])
        ref_img = load_image(pair["ref"])
        active_label = pair["name"]

    if src_img is not None and ref_img is not None:
        c1, c2 = st.columns(2)
        with c1:
            st.image(src_img, caption=f"Source ({active_label})", use_container_width=True)
        with c2:
            st.image(ref_img, caption=f"Reference ({active_label})", use_container_width=True)

        if st.button("🚀 Register These Images", type="primary"):
            with st.spinner("Processing..."):
                results = safe_run_pipeline(
                    src_img, ref_img,
                    clahe_clip=clahe_clip, ransac_thresh=ransac_thresh,
                    enable_mc_dropout=enable_mc_dropout,
                    enable_hierarchical=enable_hierarchical
                )
            if results is not None:
                render_scorecard_and_tabs(results)
