# 🛰️ SIH 2026 — Chandrayaan-2 Image Registration Project

> **This file is the single source of truth for this project.**
> Read this first before doing anything. Every decision, brief, approach, and context is here.

---

## 📌 Event Info

| Field | Detail |
|---|---|
| **Hackathon** | Smart India Hackathon (SIH) 2026 |
| **Theme** | Space Technology |
| **Category** | Software |
| **Grand Finale** | December 2026 (36-hour non-stop) |
| **Official Portal** | https://www.sih.gov.in/sih2026PS |
| **Launched** | August 21, 2026 |

---

## 🎯 Chosen Problem Statement

**Title:**
> *"Multi-modal, Sun angle and scale invariant image correspondence using Chandrayaan-2 optical images (OHRC, TMC and IIRS)"*

**Organization:** ISRO / SAC (Space Applications Centre)

**Found on:** sih.gov.in/sih2026PS → Space Technology theme → Search "Chandrayaan" or "OHRC"

---

## 📄 Exact Problem Statement (from ISRO portal)

### Background
Image Registration is the process of aligning two or more images of the same scene taken at different times, from different viewpoints, or by different sensors into a common coordinate system.

It has two main components:
- **Source Image (Moving):** The image that is to be geometrically transformed to align with the reference image.
- **Reference Image (Fixed):** The target image about which source image is to be geometrically transformed.

### Description
The process of lunar image registration involves finding match points between source and reference image and then aligning the source image with the reference image.

**The 3 key challenges:**

1. **Illumination Variation** — Changes in sun azimuth and elevation affect surface lighting conditions, making features hard to correlate across images.
2. **Viewpoint Variation** — Geometric distortions caused by different camera positions/orientations. Objects appear shifted, scaled, rotated, or perspective-distorted.
3. **Scale Variation** — Lunar imaging missions operate at vastly different altitudes and spatial resolutions, creating large scale ratios.

### Expected Solution
Generic software solution for finding correspondence between Chandrayaan-2 acquired optical images and Lunar reference images with **sub-pixel accuracy**, maintaining **uniform distribution** of match points across the images.

**Deliverables:**
- Software + registered product with corresponding match points
- Evaluation metrics: **RMSE, inlier match count, inlier ratio**

---

## 🛰️ Chandrayaan-2 Sensors We Work With

| Sensor | Full Name | Resolution | Type |
|---|---|---|---|
| **OHRC** | Orbiter High Resolution Camera | 0.25 m/pixel | Panchromatic Visible |
| **TMC-2** | Terrain Mapping Camera 2 | 5 m/pixel | Stereo Visible (3-band) |
| **IIRS** | Imaging Infrared Spectrometer | 80 m/pixel | 256-band Hyperspectral |

**Data Source:** ISRO PRADAN Portal → https://pradan.nrsc.gov.in
All Chandrayaan-2 Level-2 data is publicly accessible. Free.

---

## 🧠 Our Solution (Final Enhanced Approach)

### What We're Building
A **physics-grounded, multi-modal image registration pipeline** that:
- Takes Chandrayaan-2 optical images (OHRC / TMC-2 / IIRS) as the **source (moving)** image
- Aligns them to a **lunar reference basemap** (LRO WAC mosaic or Kaguya) as the **fixed** image
- Outputs sub-pixel accurate registered images + uniformly distributed tie-points + full evaluation report

### How We Solve Each Challenge

| Challenge | Final Solution | Prototype today |
|---|---|---|
| Illumination Variation | NASA SPICE kernels → compute exact per-pixel solar incidence angle → physics-based radiometric normalization | CLAHE stand-in (`src/preprocessing.py`) |
| Viewpoint Variation | LoFTR (detector-free dense matcher) → handles geometric distortions without sparse keypoints | SuperPoint + LightGlue + RANSAC (`src/matcher.py`, `src/geometric_verify.py`) |
| Scale Variation | Hierarchical coarse-to-fine matching → progressively bridges the ~320× resolution gap (IIRS 80 m vs OHRC 0.25 m) | ✅ 3-stage hierarchical matching (`src/hierarchical.py`) |
| Cross-sensor appearance | DINOv2 embeddings guide matching | DINOv2 ViT-S/14 similarity score + heatmap only; does not yet guide matching |
| Textureless regions | SAM (Segment Anything Model) masks → constrains matches to geologically distinct zones | ❌ Not implemented |
| Match distribution | SAM region-aware sampling → ensures uniform spatial distribution, not edge clustering | 4×4 grid uniformity check (measures, does not resample) |
| Confidence | Monte Carlo Dropout → uncertainty score on every tie-point | ✅ MC Dropout: test-time dropout injected into LightGlue's transformer layers (`src/uncertainty.py`) |

### Full Pipeline: Data → Intelligence → Decision → Action

```
[INPUT]
Chandrayaan-2 Level-2 GeoTIFF (OHRC / TMC-2 / IIRS)
       ↓
[PREPROCESSING]
SPICE kernel sun-angle computation
Radiometric normalization
CRS co-registration (GDAL/Rasterio)
       ↓
[FEATURE EXTRACTION & MATCHING]
DINOv2 fine-tuned on lunar patches → cross-modal embeddings
LoFTR detector-free dense matching
SAM segmentation masks as spatial priors
       ↓
[GEOMETRIC VERIFICATION]
RANSAC homography filtering
Monte Carlo uncertainty scoring
Uniform distribution check + resampling
       ↓
[OUTPUT]
Registered image pair (GeoTIFF)
Tie-point dataset with confidence intervals
Evaluation report: RMSE + Inlier Count + Inlier Ratio
GIS overlay visualization (QGIS / Folium)
Command-line demo + saved visual dashboard (PNG)
```

---

## 🔧 Technical Stack

### AI / ML Models
- **LoFTR** — Detector-free dense matching (primary matcher, works on textureless surfaces)
- **DINOv2** — Foundation model fine-tuned on lunar patches for cross-modal embeddings
- **SuperGlue** — Backup matcher for high-texture regions
- **SAM (Segment Anything)** — Region segmentation for spatial priors + uniform distribution
- **RANSAC** — Geometric verification and outlier filtering
- **Monte Carlo Dropout** — Uncertainty quantification on matches

### Data Processing
- **GDAL / Rasterio** — Geospatial raster I/O and reprojection
- **NASA SPICE Toolkit (SpiceyPy)** — Exact solar incidence angle per pixel
- **OpenCV** — Image preprocessing, augmentation
- **PyProj / PROJ** — CRS transformations
- **NumPy / SciPy** — Numerical operations

### Infrastructure & Visualization
- **PyTorch** — Model training and fine-tuning
- **ONNX Runtime** — Optimized inference
- **QGIS / Folium** — GIS output overlay
- **Weights & Biases** — Experiment tracking

### Evaluation Metrics (as per ISRO requirement)
- RMSE (Root Mean Square Error)
- Inlier Match Count
- Inlier Ratio
- Sub-pixel accuracy (< 0.5 px target)

---

## ⚡ Prototype vs Final — Light → Original

> We build with lightweight model variants first (M1 Mac 8GB), then shift to original full-weight models on RTX 5050 (16GB).

| Component | Prototype (Light) | Final (Original) |
|---|---|---|
| DINOv2 | ViT-S/14 (85MB) | ViT-B/14 (330MB) |
| Matcher | LightGlue | LoFTR |
| SAM | Skipped | SAM ViT-B (375MB) |
| MC Dropout | 10 passes | 50 passes |
| Image Resolution | 1024px max | 4096px full res |
| SPICE | CLAHE stand-in | NASA SpiceyPy (original) |

> See [`PROTOTYPE_NOTES.md`](PROTOTYPE_NOTES.md) for full details, memory budgets, and switch instructions.

---

## ✍️ Registration Form Brief (Solution Description)

> We are building a physics-grounded image registration pipeline that aligns Chandrayaan-2 optical images (OHRC, TMC-2, IIRS) to a lunar reference basemap with sub-pixel accuracy and uniform spatial distribution of match points. Our solution tackles all three core challenges directly: for illumination variation, we use NASA SPICE kernels to compute exact per-pixel solar incidence angles and apply physics-based radiometric normalization before matching. For viewpoint and geometric distortion, we deploy LoFTR — a detector-free dense matcher that establishes dense correspondences without relying on sparse keypoints, which fail on textureless lunar terrain. For scale variation, a hierarchical coarse-to-fine strategy progressively bridges large resolution gaps between source and reference images. SAM-generated region masks ensure match points are uniformly distributed across geologically distinct zones rather than clustering on high-contrast edges. The system outputs the registered image pair, a spatially uniform tie-point set, and a full evaluation report including RMSE, inlier match count, and inlier ratio — ready for direct use in ISRO's lunar mapping workflows.

**Word count: ~170**

---

## 📋 Why This Wins (Judge's Scorecard)

1. ✅ **Real ISRO Data** — PRADAN OHRC data in `data/real/` (the 3-sensor demo mode still uses simulated sensor images)
2. ✅ **Not a chatbot/wrapper** — Deep CV pipeline, cannot be replicated with an API call
3. ✅ **Addresses all 3 stated challenges** — Illumination, Viewpoint, Scale — each with a specific technical solution
4. 🔄 **Physics-grounded** — SPICE-based sun-angle correction (planned; prototype uses CLAHE)
5. ✅ **Their exact deliverables** — RMSE + inlier count + inlier ratio, registered output
6. ✅ **Uniform distribution explicitly measured** — grid coverage check today, SAM region sampling planned
7. ✅ **Full pipeline demonstrated** — Data → Intelligence → Decision → Action, every stage real
8. 🔄 **Measurable output** — RMSE / inlier metrics computed today; SIFT/ORB baseline comparison still to be run
9. ✅ **National strategic value** — Supports Chandrayaan-4, Gaganyaan, future ISRO missions

---

## 🏆 Team Name Options

| Name | Why |
|---|---|
| **LunarLens** ⭐ (Recommended) | Short, memorable, CV + Moon |
| **PixelChandra** | Desi + technical, pixel-level precision |
| **TiePoint** | Exact geodesy term for matched features |
| **SubPixel** | Your core accuracy metric, own it |
| **ShadowMatch** | References the sun-angle challenge |
| **320X** | The scale gap you're solving (IIRS 80 m → OHRC 0.25 m) |
| **Vikram's Eye** | After Chandrayaan-2 lander, emotional + technical |

---

## ❌ What This Project Is NOT

- Not a chatbot
- Not a generic LLM wrapper
- Not a UI dashboard only
- Not relying only on synthetic data (real PRADAN OHRC included; synthetic pairs are used for tests)
- Not solving a vague "AI for space" problem

---

## 📁 Project Files

| Path | What it is |
|---|---|
| `run_demo.py` | Command-line demo of the full pipeline (tuning flags: `--clahe-clip`, `--ransac-thresh`, `--hierarchical`, `--no-mc-dropout`) |
| `src/pipeline.py` | End-to-end registration pipeline |
| `src/matcher.py` | SuperPoint + LightGlue matching, DINOv2 similarity |
| `src/uncertainty.py` | MC Dropout tie-point uncertainty |
| `src/hierarchical.py` | 3-stage coarse-to-fine matching |
| `src/geometric_verify.py` | RANSAC homography + uniformity check |
| `src/evaluation.py` | RMSE / inlier count / inlier ratio report |
| `src/config.py` | `MODEL_SIZE = "light"` / `"full"` switch |
| `data/real/` | Real PRADAN OHRC patches and real lunar image pairs |
| `data/sample/` | Simulated OHRC / TMC-2 / IIRS images for the 3-sensor demo |
| `tests/` | Pytest suite (MC Dropout, CLI) |
| `PROTOTYPE_NOTES.md` | Light vs full model variants and the engineering decision log |

---

## ▶️ Running Locally

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt pytest
.venv/bin/python run_demo.py                       # synthetic pair, results in output/
.venv/bin/python run_demo.py --source a.png --reference b.png --hierarchical
.venv/bin/pytest
```

The first run downloads DINOv2 (via `torch.hub`) and the SuperPoint/LightGlue weights.

---

## 🗓️ Next Steps

- [x] Idea submission prepared (PS 26166, team Lunar Lens)
- [x] Download sample Chandrayaan-2 OHRC data from ISRO PRADAN portal
- [x] Implement hierarchical coarse-to-fine pipeline
- [x] Command-line demo with saved visual dashboard
- [x] Evaluation metrics (RMSE, inlier count, inlier ratio)
- [x] MC Dropout tie-point uncertainty
- [ ] Download TMC-2 and IIRS data so the 3-sensor mode runs on real imagery
- [ ] Build SPICE-based sun-angle correction module
- [ ] Use DINOv2 embeddings to guide matching; fine-tune on lunar patches
- [ ] Integrate SAM for region masking and uniform sampling
- [ ] Add LoFTR as the dense matcher on the GPU machine
- [ ] Run the SIFT/ORB baseline comparison
- [ ] GeoTIFF output with CRS (GDAL/Rasterio)

---

## 🔗 Key External Resources

- ISRO PRADAN Portal: https://pradan.nrsc.gov.in
- Chandrayaan-2 data: https://www.isro.gov.in/chandrayaan2.html
- NASA SPICE: https://naif.jpl.nasa.gov/naif/toolkit.html
- SpiceyPy (Python SPICE): https://github.com/AndrewAnnex/SpiceyPy
- LoFTR paper + code: https://zju3dv.github.io/loftr/
- DINOv2: https://github.com/facebookresearch/dinov2
- SAM: https://github.com/facebookresearch/segment-anything
- LRO WAC Mosaic (reference basemap): https://wms.lroc.asu.edu/lroc
- SIH 2026 Portal: https://www.sih.gov.in/sih2026PS

---

*Last updated: October 4, 2026 | SIH 2026 — Space Technology — Software*
