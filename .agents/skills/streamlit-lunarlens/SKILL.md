---
name: streamlit-lunarlens
description: >-
  Use this skill when the user asks to build, modify, or debug any Streamlit UI
  component in the LunarLens application. Covers layout patterns, session state
  management, caching, image display, interactive controls, and deployment.
---

# Streamlit — LunarLens UI Patterns

## Architecture

The entire frontend lives in `app.py` (≈1542 lines). It has **three workspaces**
selectable via `st.sidebar`:

1. **Quick Demo** — one-click registration on bundled spacecraft pair (or synthetic fallback)
2. **Multi-Sensor Fusion** — OHRC + TMC-2 + IIRS co-registration with layer toggling
3. **Register Any Pair** — user uploads (PNG/JPG/TIFF) or windowed PDS4 product selection with live LROC NAC basemap fetching

## Layout Patterns

```python
# Sidebar: workspace selection, algorithm sliders, device chips
with st.sidebar:
    workspace = st.radio("Select workspace", ["Quick Demo", "Multi-Sensor Fusion", "Register Any Pair"])
    clahe_clip = st.slider("CLAHE clip limit", 1.0, 6.0, 3.0, 0.5)
    ransac_thresh = st.slider("RANSAC inlier threshold (px)", 0.5, 8.0, 3.0, 0.5)
    enable_mc_dropout = st.checkbox("MC Dropout uncertainty", value=not _on_cpu)
    enable_hierarchical = st.checkbox("Hierarchical coarse-to-fine", value=False)
    enable_dense_fallback = st.checkbox("Dense fallback when features fail", value=True)

# Columns scale dynamically based on enabled features
cols = st.columns(4 + int(has_mc) + int(has_gt), gap="medium")

# Tabbed result views
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Correspondences", "Before / After", "Overlay",
    "Model insights", "Details", "Coarse-to-fine"
])

# Expanders for advanced/optional sections
with st.expander("Bundled examples", expanded=False):
    ...
```

## Session State Patterns

**Always persist expensive results** so tab switches don't trigger re-computation:

```python
# Store results with metadata for invalidation
st.session_state[f"{key}_results"] = {
    "results": res,
    "settings": settings,
    "label": label,
    "source_id": source_id,    # For invalidation on input change
    "gsd": gsd
}

# Invalidation check
def show_stored(key, source_id):
    entry = st.session_state.get(f"{key}_results")
    if entry and entry.get("source_id") != source_id:
        del st.session_state[f"{key}_results"]  # Evict stale results
        return None
    return entry

# Settings-change advisory
if current_settings != entry.get("settings"):
    st.info("Sidebar settings changed since this run — run again to apply them.")

# Versioned keys prevent stale defaults across deployments
margin = st.select_slider("Margin", [2.0, 3.0, 4.0, 5.0], key="lp_margin_v2")
```

## Caching

```python
# Model loading — cache_resource (singleton, not serialized)
@st.cache_resource
def load_pipeline():
    return LunarRegistrationPipeline()

@st.cache_resource
def prepare_datasets():
    ...

@st.cache_resource
def hero_assets():
    ...

# Data loading — cache_data (serialized, hashable args)
@st.cache_data
def _local_products(ttl=120):
    ...

@st.cache_data
def _fetch_basemap_for(max_entries=8):
    ...
```

> **Never** use `@st.cache_data` for PyTorch models or objects with GPU state.
> **Never** use `@st.cache_resource` for plain data arrays you want to copy per session.

## Widget Reference

| Widget | Usage |
|--------|-------|
| `st.radio` | Mode navigation, per-sensor selector |
| `st.slider` | CLAHE clip, RANSAC threshold, overlay alpha |
| `st.select_slider` | Basemap margin expansion |
| `st.selectbox` | Zoom level, PDS4 product picker, window size |
| `st.number_input` | Spectral band, window centre line/sample |
| `st.checkbox` | Algorithm toggles (MC Dropout, hierarchical, dense fallback) |
| `st.button` | Run triggers, PDS4 read/clear/fetch |
| `st.file_uploader` | Multi-format image upload |
| `st.download_button` | GeoTIFF and JSON report export |
| `st.status` | Live 6-stage pipeline execution with step updates |
| `st.metric` | KPI tiles (RMSE, inliers, ratio, latency, confidence) |
| `st.image` | Input/output image display |
| `st.pyplot` | MC Dropout histograms, 4×4 tie-point grids |
| `st.table` | Metrics and configuration summaries |
| `st.code` | 3×3 homography matrix display |
| `components.html` | Custom Before/After comparison slider |

## Custom CSS Theme

```python
st.markdown("""
<style>
    .stApp {
        background:
            radial-gradient(1200px 600px at 8% -10%, rgba(19,46,122,0.85) 0%, rgba(19,46,122,0) 60%),
            radial-gradient(900px 520px at 95% 0%, rgba(0,120,110,0.45) 0%, rgba(0,120,110,0) 55%),
            #050A1F;
    }
    /* Neon primary buttons */
    button[kind="primary"] {
        background: linear-gradient(135deg, #00FFB3, #00C8FF);
    }
    /* Custom cards and chips */
    .ll-card { ... }
    .ll-chip { ... }
    .ll-hero { ... }
</style>
""", unsafe_allow_html=True)
```

## Before/After Slider (Embedded JS)

Images are encoded to Base64 data URIs and rendered via `components.html` with
custom touch/mouse event listeners for drag-based split-screen comparison.

## Error Handling

```python
# Decompression bomb guard
Image.MAX_IMAGE_PIXELS = 60_000_000

# Upload pre-validation (prep_upload)
MIN_UPLOAD_DIM = 200   # Reject too-small uploads
MAX_UPLOAD_DIM = 2048  # Auto-resize with cv2.INTER_AREA
# Also checks: luminance < 15/255, aspect ratio discrepancy > 2.0

# Pipeline execution wrapper
FAILURE_HINT = " Try: (1) enable Hierarchical Matching in the sidebar, " \
               "(2) raise CLAHE to 5.0+, " \
               "(3) check both images cover the same lunar region."
try:
    result = pipeline.run(...)
except Exception as e:
    st.error(f"Registration failed: {e}{FAILURE_HINT}")
    st.stop()
```

## Deployment Checklist

1. `.streamlit/config.toml` — headless, dark palette, security flags
2. `Dockerfile` — multi-stage build, `STREAMLIT_SERVER_PORT=8080` for Cloud Run
3. `deploy.sh` — automated deployment script
4. Decompression bomb guard: 60MP limit
5. Upload size limits in Streamlit config
