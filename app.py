"""
Streamlit Web Application — Chandrayaan-2 Multi-Modal Lunar Image Registration.

Features:
- Upload Source & Reference images or use built-in Lunar test pairs
- Adjust Illumination Preprocessing (CLAHE) & RANSAC Thresholds
- Interactive Side-by-side Match visualization & Alignment Opacity Slider
- Live Quantitative Evaluation Dashboard (RMSE, Inlier Ratio, Sub-pixel Status)
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os
import sys

# Ensure package root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import DEVICE, MODEL_SIZE, SAMPLE_DIR
from src.generate_sample_data import create_lunar_test_pair
from src.pipeline import LunarRegistrationPipeline
from src.data_loader import load_image, resize_to_max, normalize_to_float
from src.registration import create_blended_overlay

st.set_page_config(
    page_title="Chandrayaan-2 Lunar Image Registration",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Space-themed CSS
st.markdown("""
<style>
    .main {
        background-color: #040721;
        color: #FFFFFF;
    }
    .stMetric {
        background-color: #08103E;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #00C8FF;
    }
    h1, h2, h3 {
        color: #00FFB3 !important;
    }
    .status-badge {
        display: inline-block;
        padding: 5px 12px;
        border-radius: 15px;
        font-weight: bold;
        background-color: #0D1B4A;
        border: 1px solid #FF6B00;
        color: #FF6B00;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_pipeline():
    return LunarRegistrationPipeline()


pipeline = load_pipeline()

# Sidebar
st.sidebar.title("🛰️ LunarLens Engine")
st.sidebar.markdown(f"**Device:** `{DEVICE}`")
st.sidebar.markdown(f"**Mode:** `{MODEL_SIZE.upper()}` (Lightweight Prototype)")
st.sidebar.markdown("---")

data_mode = st.sidebar.radio(
    "Select Input Source",
    ["Use Simulated Lunar Crater Pair", "Upload Custom Images"]
)

st.sidebar.markdown("### ⚙️ Pipeline Parameters")
illum_clip = st.sidebar.slider("Illumination Contrast Limit (CLAHE)", 1.0, 6.0, 3.0, 0.5)
ransac_thresh = st.sidebar.slider("RANSAC Inlier Threshold (px)", 0.5, 10.0, 3.0, 0.5)

# Main Title Header
st.title("🛰️ Chandrayaan-2 Multi-Modal Image Registration")
st.markdown(
    "**Team LunarLens** | *Sun-Angle & Scale Invariant Correspondence with Sub-Pixel Accuracy (SIH 2026)*"
)

# Handle Data Input
src_img_data = None
ref_img_data = None

if data_mode == "Use Simulated Lunar Crater Pair":
    st.sidebar.markdown("---")
    if st.sidebar.button("🎲 Generate New Terrain & Lighting"):
        create_lunar_test_pair()
        st.sidebar.success("Generated new test pair!")

    ref_path = os.path.join(SAMPLE_DIR, "lunar_reference_basemap.png")
    src_path = os.path.join(SAMPLE_DIR, "lunar_chandrayaan2_source.png")

    if not os.path.exists(ref_path) or not os.path.exists(src_path):
        create_lunar_test_pair()

    src_img_data = load_image(src_path)
    ref_img_data = load_image(ref_path)

else:
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        u_src = st.file_uploader("Upload Moving Source Image (OHRC/TMC)", type=["png", "jpg", "tif", "tiff"])
    with col_u2:
        u_ref = st.file_uploader("Upload Fixed Reference Basemap", type=["png", "jpg", "tif", "tiff"])

    if u_src and u_ref:
        src_img_data = np.array(Image.open(u_src))
        ref_img_data = np.array(Image.open(u_ref))

# Display input pair
if src_img_data is not None and ref_img_data is not None:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("📦 1. Moving Source (Chandrayaan-2)")
        st.image(src_img_data, use_container_width=True, caption=f"Shape: {src_img_data.shape}")
    with c2:
        st.subheader("🎯 2. Fixed Reference (Lunar Basemap)")
        st.image(ref_img_data, use_container_width=True, caption=f"Shape: {ref_img_data.shape}")

    if st.button("🚀 Run Multi-Modal Registration Pipeline", type="primary"):
        with st.spinner("Processing illumination normalization, feature extraction & RANSAC verification..."):
            results = pipeline.run(
                source_input=src_img_data,
                reference_input=ref_img_data,
                save_visuals=False
            )

        report = results["report"]

        st.markdown("---")
        st.header("📊 Evaluation & Performance Metrics (ISRO Deliverables)")

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric(
                label="RMSE Accuracy",
                value=f"{report['rmse']:.3f} px",
                delta="< 0.5 px (Sub-pixel)" if report["sub_pixel_achieved"] else "Above Target",
                delta_color="normal" if report["sub_pixel_achieved"] else "inverse"
            )
        with m2:
            st.metric(
                label="Inlier Matches",
                value=f"{report['inlier_match_count']}",
                delta=f"Total: {report['total_matches']}"
            )
        with m3:
            st.metric(
                label="Inlier Ratio",
                value=f"{report['inlier_ratio']*100:.1f}%",
                delta="High Consistency" if report['inlier_ratio'] > 0.6 else "Moderate"
            )
        with m4:
            st.metric(
                label="Latency",
                value=f"{report['elapsed_time_sec']:.2f} s",
                delta=f"{DEVICE.type.upper()} Engine"
            )

        # Tabs for details
        tab1, tab2, tab3 = st.tabs(["🔗 Feature Correspondences", "🗺️ Registered Overlay", "📐 Homography Matrix"])

        with tab1:
            st.subheader("LightGlue Matches (Green: Verified Inliers)")
            from src.visualize import draw_matches_side_by_side
            matches_vis = draw_matches_side_by_side(
                results["source_raw"],
                results["reference_raw"],
                results["match_result"]["source_keypoints"],
                results["match_result"]["reference_keypoints"],
                inlier_mask=results["verify_result"]["inlier_mask"]
            )
            st.image(matches_vis, use_container_width=True)

        with tab2:
            st.subheader("Aligned Image Overlay")
            alpha = st.slider("Source Layer Opacity", 0.0, 1.0, 0.5, 0.05)
            blend, false_col = create_blended_overlay(results["warped_source"], results["reference_raw"], alpha=alpha)

            col_o1, col_o2 = st.columns(2)
            with col_o1:
                st.image(blend, caption="Alpha Blend (Aligned Overlay)", use_container_width=True)
            with col_o2:
                st.image(false_col, caption="False Color Alignment Map (Red: Ref, Cyan: Warped)", use_container_width=True)

        with tab3:
            st.subheader("Estimated 3x3 Homography Matrix (H)")
            H_mat = results["homography"]
            if H_mat is not None:
                st.code(np.array2string(H_mat, precision=6, suppress_small=True), language="text")
                st.markdown(f"**Mean Reprojection Error:** `{report['mean_error']:.4f} pixels`")
                st.markdown(f"**Median Reprojection Error:** `{report['median_error']:.4f} pixels`")
                st.markdown(f"**Spatial Uniformity Coverage:** `{report['distribution_coverage']*100:.1f}%`")
            else:
                st.error("Homography estimation failed.")
