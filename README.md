# 🛰️ LunarLens — Chandrayaan-2 Multi-Modal Lunar Image Registration

> **Team LunarLens | Smart India Hackathon (SIH) 2026 | Space Technology**

Physics-grounded, sub-pixel accurate image registration pipeline that aligns Chandrayaan-2 optical images (OHRC, TMC-2, IIRS) to a lunar reference basemap — solving illumination, scale, and viewpoint variation using AI.

**🔗 Live Demo:** [http://15.235.193.186:8501](http://15.235.193.186:8501)

---

## 🎯 Problem Statement (ISRO / SAC)

> *"Multi-modal, Sun angle and scale invariant image correspondence using Chandrayaan-2 optical images (OHRC, TMC and IIRS)"*

**The Problem:** Chandrayaan-2 captures images from 3 different cameras (OHRC 0.25m, TMC-2 5m, IIRS 80m). These images don't line up perfectly due to spacecraft jitter, pointing errors, and varying solar illumination. ISRO needs software that can automatically align these images to a common coordinate system with **sub-pixel accuracy (<0.5px RMSE)** and **uniform spatial distribution** of tie-points.

**Our Solution:** LunarLens uses DINOv2 (a vision foundation model) to understand crater geology regardless of lighting conditions, SuperPoint+LightGlue for precise keypoint matching, RANSAC for geometric verification, and Monte Carlo Dropout for uncertainty estimation — delivering all ISRO-required metrics in an interactive Streamlit dashboard.

---

## 🛰️ Chandrayaan-2 Sensors

| Sensor | Full Name | Resolution | Type | Data Source |
|--------|-----------|-----------|------|-------------|
| **OHRC** | Orbiter High Resolution Camera | 0.25 m/px | Panchromatic Visible | [ISRO PRADAN](https://pradan.issdc.gov.in) |
| **TMC-2** | Terrain Mapping Camera 2 | 5 m/px | Stereo Visible (3-band) | [ISRO PRADAN](https://pradan.issdc.gov.in) |
| **IIRS** | Imaging Infrared Spectrometer | 80 m/px | 256-band Hyperspectral IR | [ISRO PRADAN](https://pradan.issdc.gov.in) |

---

## ⚙️ Pipeline Architecture

```
┌─────────────────────────────────────────────────────────┐
│              LunarLens Registration Pipeline             │
├──────────┬──────────────────────────────────────────────┤
│ Stage 1  │ Data Ingestion                               │
│          │ Load images, resize to max 1024px, grayscale │
├──────────┼──────────────────────────────────────────────┤
│ Stage 2  │ CLAHE Illumination Normalization              │
│          │ Flatten shadows from varying sun angles       │
│          │ Parameterized clip_limit (sidebar slider)     │
├──────────┼──────────────────────────────────────────────┤
│ Stage 3a │ DINOv2 Cross-Modal Semantic Analysis          │
│          │ ViT-S/14 (85MB) — geological feature          │
│          │ understanding across different sensors         │
├──────────┼──────────────────────────────────────────────┤
│ Stage 3b │ SuperPoint + LightGlue Feature Matching       │
│          │ Up to 1024 keypoints, dense correspondences   │
├──────────┼──────────────────────────────────────────────┤
│ Stage 4  │ RANSAC Geometric Verification                 │
│          │ USAC_ACCURATE (LO-RANSAC), 4×4 grid coverage   │
│          │ Parameterized threshold (sidebar slider)       │
├──────────┼──────────────────────────────────────────────┤
│ Stage 5  │ Monte Carlo Dropout Uncertainty               │
│          │ 10 stochastic passes, per-point confidence    │
│          │ Toggleable via sidebar checkbox                │
├──────────┼──────────────────────────────────────────────┤
│ Stage 6  │ Registration + Evaluation                     │
│          │ Warp source onto reference, generate overlay  │
│          │ Compute RMSE, inlier count, inlier ratio      │
├──────────┼──────────────────────────────────────────────┤
│ Optional │ Hierarchical Coarse-to-Fine (3-stage)         │
│          │ 256px → 512px → 1024px progressive matching   │
│          │ Toggleable via sidebar checkbox                │
└──────────┴──────────────────────────────────────────────┘
```

---

## 📊 ISRO-Required Output Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **RMSE** | Root Mean Square reprojection Error | < 0.5 px (sub-pixel) |
| **Inlier Match Count** | RANSAC-verified correct correspondences | Higher = better |
| **Inlier Ratio** | Inliers / Total matches | > 50% |
| **Spatial Distribution** | 4×4 grid uniformity coverage | > 75% cells occupied |
| **DINOv2 Similarity** | Cross-modal semantic similarity score | > 0.5 |
| **MC Confidence** | Mean uncertainty-calibrated confidence | > 0.7 |
| **Ground-Truth Error** | Estimated transform vs the exact warp a synthetic pair was built with — threshold-independent, unlike inlier RMSE | < 0.5 px |

---

## 🧠 AI/ML Models Used

| Model | Purpose | License | Size |
|-------|---------|---------|------|
| **DINOv2 ViT-S/14** | Cross-modal semantic feature extraction (understands crater shapes regardless of lighting) | Apache 2.0 | 85 MB |
| **SuperPoint** | Keypoint detection (finds corners, edges, crater rims) | MIT | ~5 MB |
| **LightGlue** | Feature matching (finds correspondences between keypoint pairs) | Apache 2.0 | ~10 MB |
| **LO-RANSAC (USAC_ACCURATE)** | Geometric verification + outlier filtering — 2× lower ground-truth error than plain RANSAC in our A/B | OpenCV (Apache 2.0) | Built-in |

> All models are 100% open-source with permissive licenses. No API keys, no cloud dependencies.

---

## 🖥️ Streamlit Dashboard (3 Modes)

### Mode 1: Quick Demo
One-click registration of a bundled pair. Uses a real Chandrayaan-2 OHRC patch if one is present in `data/real/`; otherwise a procedurally generated lunar pair with a *known* transform (18.5° rotation, 0.88× scale, projective tilt, 45° Sun-azimuth shift), which also unlocks the ground-truth error metric.

### Mode 2: 3-Sensor Multi-Layer Fusion
Co-registers simulated OHRC + TMC-2 + IIRS products to a common reference grid with per-sensor accuracy (including ground-truth error), a layer-toggle fusion view, and a per-sensor drill-down into the full scorecard.

### Mode 3: Register Any Pair
Upload any source (moving) and reference (fixed) image pair — inputs are validated (size floor/ceiling, RGBA/16-bit normalisation, decompression-bomb cap) and every failure becomes a readable message, never a traceback. A bundled-pairs gallery gives judges a one-click run when they have no imagery to hand.

### Every result page
Live 6-stage progress, honest pass/fail banner, metric tiles, and tabs for correspondences, a draggable before/after slider, blend/false-colour overlay, **AI Insights** (DINOv2 similarity heatmap, MC-Dropout confidence histogram, 4×4 tie-point grid), full details with a JSON report download, and the coarse-to-fine progression when hierarchical mode is on. Results persist across widget interactions.

### Sidebar Controls (All Wired to Backend)
- **CLAHE Threshold** (1.0–6.0): Controls shadow flattening intensity
- **RANSAC Threshold** (0.5–8.0 px): Controls inlier/outlier sensitivity
- **MC Dropout Checkbox**: Enables/disables uncertainty estimation (10 passes)
- **Hierarchical Matching Checkbox**: Enables/disables coarse-to-fine 3-stage pipeline

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.10+
- pip

### Local Setup (Mac/Linux)
```bash
git clone https://github.com/Dhruv-Pratap-Chauhan/LunarLens.git
cd LunarLens

python3 -m venv venv
source venv/bin/activate

pip install torch torchvision
pip install -r requirements.txt
pip install git+https://github.com/cvg/LightGlue.git

streamlit run app.py
```

### VPS Deployment
```bash
# From your local machine:
./deploy.sh
```
The `deploy.sh` script syncs code to the VPS (excluding `venv/` to prevent Mac→Linux binary conflicts), installs the pinned dependencies, warms the model cache so the first visitor doesn't wait for DINOv2 to download, and restarts the systemd service.

---

## 🔒 Security & robustness notes

- Streamlit XSRF protection and CORS are **on**; uploads are capped at 50 MB (`.streamlit/config.toml`).
- `torch.hub` loads DINOv2 from a **pinned commit** with `skip_validation` — no arbitrary upstream code, no GitHub API call at start-up. LightGlue is pinned to a commit in `requirements.txt`.
- Uploads pass through a decompression-bomb cap (60 MP) and dtype/alpha normalisation before touching the pipeline.
- No external requests at runtime — logos and models are local; the app runs fully offline once cached.
- Every pipeline call is wrapped so failures surface as guidance, and results live in session state so nothing vanishes mid-demo.

---

## 📁 Project Structure

```
LunarLens/
├── app.py                          # Streamlit dashboard (3 modes, sidebar controls)
├── deploy.sh                       # One-command VPS deployment script
├── requirements.txt                # Python dependencies
├── run_demo.py                     # CLI script to run pipeline without Streamlit
├── PROTOTYPE_NOTES.md              # Model switching guide (light ↔ full)
│
├── src/
│   ├── config.py                   # Device detection, model size toggle, paths
│   ├── data_loader.py              # Image loading, resize, normalization
│   ├── preprocessing.py            # CLAHE illumination normalization
│   ├── generate_sensor_suite.py    # Synthetic OHRC/TMC/IIRS/Basemap generator
│   ├── matcher.py                  # DINOv2 + SuperPoint + LightGlue engine
│   ├── geometric_verify.py         # RANSAC homography + spatial uniformity
│   ├── uncertainty.py              # Monte Carlo Dropout (10-pass stochastic)
│   ├── hierarchical.py             # 3-stage coarse-to-fine matcher (256→512→1024)
│   ├── registration.py             # Image warping + alpha blend + false-color overlay
│   ├── evaluation.py               # RMSE, inlier count/ratio, grid coverage metrics
│   ├── visualize.py                # Match visualization + 6-panel dashboard figure
│   ├── pipeline.py                 # End-to-end orchestrator (6-stage pipeline)
│   ├── extract_pds_patch.py        # np.memmap reader for raw ISRO PDS4 .img files
│   └── process_real_ohrc.py        # Crop/extract patches from real OHRC strips
│
├── data/
│   ├── sample/                     # Synthetic sensor suite + demo pair (auto-generated, with ground-truth warps)
│   └── real/                       # Not tracked — drop real PRADAN patches here and Mode 1 / the gallery pick them up
│
└── output/                         # Generated visualizations and dashboards
```

---

## ⚡ Prototype vs Final Engine

| Component | Prototype (Now — 8GB) | Final Engine (32GB GPU) |
|-----------|----------------------|------------------------|
| DINOv2 | ViT-S/14 (85MB, 384-dim) | ViT-B/14 (330MB, 768-dim) |
| Matcher | SuperPoint + LightGlue (sparse) | LoFTR (detector-free dense) |
| Segmentation | Not used | SAM ViT-B (375MB) |
| MC Dropout | 10 passes | 50 passes |
| Max Image Size | 1024 × 1024 px | 4096 × 4096 px per tile |
| Sun Correction | CLAHE (statistical) | SPICE + Hapke Model (physics) |
| Hierarchical | 3-stage (256→512→1024) | 5-stage (256→4096) |
| Raw Data | Browse PNG previews | Full PDS4 .img via np.memmap |

> Toggle between modes by changing `MODEL_SIZE = "light"` → `"full"` in `src/config.py`

---

## 🔗 Key Resources

| Resource | URL |
|----------|-----|
| ISRO PRADAN Portal | https://pradan.issdc.gov.in |
| LROC QuickMap (Basemap) | https://quickmap.lroc.asu.edu |
| DINOv2 (Facebook Research) | https://github.com/facebookresearch/dinov2 |
| LightGlue (CVG, ETH Zurich) | https://github.com/cvg/LightGlue |
| SIH 2026 Portal | https://www.sih.gov.in/sih2026PS |

---

## 🏆 Team LunarLens

Smart India Hackathon 2026 — Space Technology — Software

*Last updated: September 4, 2026*
