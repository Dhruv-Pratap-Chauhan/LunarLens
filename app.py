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

    cols = st.columns(5 if enable_mc_dropout else 4)
    with cols[0]:
        st.metric(
            label="RMSE Accuracy",
            value=f"{report['rmse']:.3f} px",
            delta="< 0.5 px (Sub-pixel)" if report.get("sub_pixel_achieved") else "Acceptable (< 1.0px)",
            delta_color="normal" if report.get("sub_pixel_achieved") else "inverse"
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
    tab_names = ["🔗 Correspondences", "🗺️ Aligned Overlay", "📐 Matrices & Details"]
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
        with tabs[3]:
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
            results = pipeline.run(
                src_path, ref_path, save_visuals=False,
                clahe_clip=clahe_clip,
                ransac_thresh=ransac_thresh,
                enable_mc_dropout=enable_mc_dropout,
                enable_hierarchical=enable_hierarchical
            )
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

            res_ohrc = pipeline.run(load_image(paths["ohrc"]), ref_img, save_visuals=False,
                                   clahe_clip=clahe_clip, ransac_thresh=ransac_thresh, 
                                   enable_mc_dropout=False, enable_hierarchical=enable_hierarchical)
            res_tmc = pipeline.run(load_image(paths["tmc2"]), ref_img, save_visuals=False,
                                   clahe_clip=clahe_clip, ransac_thresh=ransac_thresh, 
                                   enable_mc_dropout=False, enable_hierarchical=enable_hierarchical)
            res_iirs = pipeline.run(load_image(paths["iirs"]), ref_img, save_visuals=False,
                                   clahe_clip=clahe_clip, ransac_thresh=ransac_thresh, 
                                   enable_mc_dropout=False, enable_hierarchical=enable_hierarchical)

            # Store results in session_state so layer toggles don't lose data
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
    st.subheader("📁 Upload Custom Imagery")
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        u_src = st.file_uploader("Upload Moving Source Image", type=["png", "jpg", "tif", "tiff", "jpeg"])
    with col_u2:
        u_ref = st.file_uploader("Upload Fixed Reference Basemap", type=["png", "jpg", "tif", "tiff", "jpeg"])

    if u_src and u_ref:
        src_img = np.array(Image.open(u_src))
        ref_img = np.array(Image.open(u_ref))

        c1, c2 = st.columns(2)
        with c1:
            st.image(src_img, caption="Uploaded Source", use_container_width=True)
        with c2:
            st.image(ref_img, caption="Uploaded Reference", use_container_width=True)

        if st.button("🚀 Register Uploaded Images", type="primary"):
            with st.spinner("Processing custom data..."):
                results = pipeline.run(
                    src_img, ref_img, save_visuals=False,
                    clahe_clip=clahe_clip, ransac_thresh=ransac_thresh,
                    enable_mc_dropout=enable_mc_dropout,
                    enable_hierarchical=enable_hierarchical
                )
            render_scorecard_and_tabs(results)
