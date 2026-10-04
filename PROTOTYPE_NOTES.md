# 🔧 Prototype Technical Notes

> **Read this file to understand what variants we're using and why.**
> Updated as we build. This is the engineering decision log.

> [!IMPORTANT]
> **PROTOTYPE = LIGHTER VARIANTS. NOT FINAL.**
> We are currently using lightweight versions of all models to develop and test on M1 Mac (8GB).
> Once the pipeline is working, we **shift to original full-weight models** on the RTX 5050 laptop (16GB).
> This file tracks exactly what's light, what's original, and when we upgrade.

---

## 🔄 UPGRADE PLAN: Light → Original

| Component | Prototype (NOW) | Final (SHIFT TO) | When to Switch |
|---|---|---|---|
| **DINOv2** | ViT-S/14 (85MB, light) | ViT-B/14 (330MB, original) | When moving to RTX 5050 |
| **Matcher** | LightGlue (light, fast) | LoFTR (original, more accurate) | When moving to RTX 5050 |
| **SAM** | ❌ Skipped | SAM ViT-B (375MB, original) | When moving to RTX 5050 |
| **MC Dropout** | 10 passes (light) | 50 passes (original) | When moving to RTX 5050 |
| **Image Resolution** | 1024px max (light) | 4096px full res (original) | When moving to RTX 5050 |
| **SPICE Kernels** | CLAHE stand-in (light) | NASA SpiceyPy (original) | When we have ISRO PRADAN data |
| **GIS Output** | PNG overlay (light) | GeoTIFF + Folium (original) | When we have real georeferenced data |

> **How to switch:** Change `DEVICE = "cuda"` and `MODEL_SIZE = "full"` in `config.py`. Model size, image size and MC passes scale up automatically. SAM is **not** implemented yet — the `sam_enabled` flag is not read by any code.

## 💻 Development Machines

| Machine | Specs | Used For |
|---|---|---|
| **MacBook M1** (primary dev) | Apple M1, 8GB RAM, MPS GPU | Development, testing, quick runs |
| **Laptop (final deploy)** | RTX 5050, 16GB RAM, CUDA | Full training, heavy inference, final demo |
| **Google Colab** (backup) | Tesla T4, 16GB VRAM, 12GB RAM | Fine-tuning DINOv2 if needed |

---

## 🧠 Model Variants — What We Use vs Full Version

| Component | Prototype (M1 / 8GB) | Full Version (RTX 5050 / 16GB / 32GB) | Why Prototype is Lighter |
|---|---|---|---|
| **Feature Detector** | SuperPoint (default weights) | SuperPoint (same) | Already lightweight, no change needed |
| **Matcher** | LightGlue (light) | LightGlue or LoFTR (full) | LightGlue is 3× faster, same accuracy |
| **Cross-Modal Embeddings** | ✅ **DINOv2 ViT-S/14** (~85MB) | DINOv2 ViT-B/14 (~330MB) | ViT-S fits in 8GB, ViT-B needs more |
| **Segmentation (SAM)** | ❌ Skipped in v1 prototype | SAM ViT-B (~375MB) | Too heavy for 8GB with other models loaded |
| **RANSAC** | ✅ cv2.findHomography | Same | CPU-only, runs anywhere |
| **Uncertainty (MC Dropout)**| ✅ **10 passes, p=0.01** | 50 passes, p=0.01 | Fewer passes = less memory |
| **Image Resolution** | Downscaled to 1024×1024 max | Full resolution (up to 4096×4096) | Memory constraint |
| **Scale Variation** | ✅ **Hierarchical 3-Stage** | Hierarchical 5-Stage Tiled | 3-stage (256/512/1024) works on M1 |

---

## 📊 Memory Budget (8GB M1)

```
Available:     ~5.5 GB (after OS)
SuperPoint:    ~50 MB
LightGlue:     ~100 MB
DINOv2 ViT-S:  ~85 MB
Image buffers: ~200 MB (2 images at 1024×1024)
OpenCV/NumPy:  ~100 MB
──────────────────────
Total:         ~535 MB  ✅ Comfortable
```

```
RTX 5050 / 32GB GPU:
SuperPoint:    ~50 MB
LightGlue:     ~100 MB  (or LoFTR ~200MB)
DINOv2 ViT-B:  ~330 MB
SAM ViT-B:     ~375 MB
Image buffers: ~800 MB (full res)
──────────────────────
Total:         ~1.65 GB  ✅ Plenty of room
```

---

## 🔄 What Changes When Moving to 32GB GPU

| Step | On M1 (now) | On 32GB GPU (later) |
|---|---|---|
| Device | `mps` or `cpu` | `cuda` |
| DINOv2 variant | `dinov2_vits14` | `dinov2_vitb14` |
| Image max size | 1024 px | 4096 px (Tiled) |
| SAM | Disabled | Enabled (ViT-B) |
| MC Dropout passes | 10 | 50 |
| Batch matching | 1 pair at a time | Can do 4-8 pairs |
| LoFTR | Not used (too heavy) | Can enable as alternative to LightGlue |

**Code handles this automatically via `config.py` — just change `DEVICE` and `MODEL_SIZE` and everything scales up.**

---

## 📦 Dependencies Quick Reference

```
torch              — Model inference (MPS on Mac, CUDA on laptop)
torchvision        — Image transforms
opencv-python      — Image I/O, preprocessing, RANSAC
numpy              — Array operations
kornia             — Geometric transforms, feature matching utils
lightglue          — LightGlue + SuperPoint (pip install git+...)
matplotlib         — Visualization
rasterio           — GeoTIFF I/O (if using real ISRO data)
Pillow             — Image handling
```

---

## 🚫 What We're NOT Using in Prototype (Add Later)

| Tool | Why Skipped | When to Add |
|---|---|---|
| NASA SPICE (SpiceyPy) | Needs real Chandrayaan-2 SPICE kernels + setup | When we have ISRO PRADAN data |
| SAM | Too heavy for 8GB | When running on RTX 5050 |
| LoFTR (full) | ~500MB + slow on CPU | When running on RTX 5050 |
| ONNX Runtime | Optimization step, not needed for prototype | Before grand finale |
| Weights & Biases | Experiment tracking, not needed yet | When fine-tuning DINOv2 |
| QGIS / Folium | GIS output, needs real georeferenced data | When we have GeoTIFFs |
| Docker | Deployment packaging | Before grand finale |

---

## 📝 Decision Log

| Date | Decision | Reason |
|---|---|---|
| Aug 25, 2026 | Use LightGlue over SuperGlue | Apache 2.0 license (SuperGlue is non-commercial) |
| Aug 25, 2026 | Use LightGlue over LoFTR for prototype | Lighter, fits M1 8GB, faster inference |
| Aug 25, 2026 | Use DINOv2 ViT-S/14 for prototype | Only 85MB, fits memory budget |
| Aug 25, 2026 | Skip SAM in v1 prototype | Too heavy alongside other models on 8GB |
| Aug 25, 2026 | Use CLAHE for illumination correction | Stand-in for SPICE until we have real orbital data |
| Aug 25, 2026 | Max image resolution 1024px on M1 | Memory constraint |
| Aug 25, 2026 | Dev on M1, final on RTX 5050 laptop | Build light → scale up |
| Oct 4, 2026 | MC Dropout = test-time dropout injected at the GELU of every LightGlue transformer FFN (`src/uncertainty.py`) | LightGlue has no dropout layers; the earlier version only added Gaussian noise to descriptors |
| Oct 4, 2026 | Dropout rate p = 0.01 | p ≥ 0.05 collapses LightGlue (717 → ~150 matches/pass); at 0.01, >5 px outliers are 0.9% of the high-confidence half vs 11.4% of the low-confidence half on the synthetic pair |
| Oct 4, 2026 | Confidence = match rate across passes ÷ (1 + positional σ) | Most dropout variability is matches dropping in/out, not moving; σ alone rated flickering matches as fully confident |
| Oct 4, 2026 | Removed the Streamlit dashboard; `run_demo.py` is the interface (tuning via CLI flags) | Not needed for the project; keeps the repo to the pipeline itself |

---

*Last updated: October 4, 2026*
