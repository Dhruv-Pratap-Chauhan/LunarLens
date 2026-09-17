---
name: pytorch-cv-pipeline
description: >-
  Use this skill when the user asks to modify, debug, or extend the computer
  vision pipeline, feature matching, dense alignment, image preprocessing,
  DINOv2 similarity, uncertainty estimation, or any PyTorch/OpenCV/kornia
  operations in the LunarLens backend (src/).
---

# PyTorch + CV Pipeline — LunarLens Backend Patterns

## Pipeline Architecture

```
LunarRegistrationPipeline (src/pipeline.py)
  │
  ├── Data Ingestion → data_loader.py (load, resize to max 1024px, float normalize)
  ├── Preprocessing → preprocessing.py (intensity stretch + CLAHE + Gaussian blur)
  │
  ├── Matching Strategy (one of):
  │   ├── Standard Sparse → matcher.py (DINOv2 + SuperPoint + LightGlue)
  │   ├── Hierarchical → scale_pyramid.py + hierarchical.py (coarse-to-fine)
  │   └── Dense Fallback → dense_align.py (FFT sweep + window NCC + sub-pixel)
  │
  ├── Geometric Verification → geometric_verify.py (USAC_ACCURATE RANSAC + gates)
  ├── Uncertainty → uncertainty.py (MC Dropout: 10 passes, descriptor perturbation)
  └── Output → registration.py (warp + blend) + evaluation.py (metrics)
```

### Fallback Chain
1. **Sparse matching** (SuperPoint + LightGlue) → success → geometric verify
2. If H is None and dense_fallback enabled → **Dense correlation** (FFT + NCC)
3. Dense has stricter gates: coverage ≥50%, inliers ≥60%, RMSE ≤2.0px
4. MC Dropout skipped for dense results (not applicable to area correlation)

## Key Classes & Interfaces

```python
class LunarMatcher:
    def __init__(self, device=None)
    def match(self, source: np.ndarray, reference: np.ndarray) -> dict
    def extract_features(self, img: np.ndarray) -> dict
    def compute_dinov2_similarity(self, source: np.ndarray, reference: np.ndarray) -> dict

class ScalePyramidMatcher:
    def __init__(self, matcher: LunarMatcher)
    def estimate_scale_ratio(self, source, reference, ...) -> tuple[float, list]
    def match(self, source, reference, scale_ratio=None, ...) -> dict

class DenseAreaMatcher:
    def __init__(self, grid: int = 14, window_px: int = 96)
    def match(self, source: np.ndarray, reference: np.ndarray, ...) -> dict

class LunarRegistrationPipeline:
    def __init__(self, device=None)
    def run(self, source_input, reference_input,
            save_visuals=True, output_prefix="lunar_registration",
            clahe_clip=3.0, ransac_thresh=None,
            enable_mc_dropout=True, enable_hierarchical=False,
            enable_dense_fallback=True, force_dense=False,
            scale_ratio=None, source_gsd=None, reference_gsd=None,
            progress_callback=None) -> dict
```

## Device Management

```python
from src.config import DEVICE  # Auto-detects: CUDA (verified) → MPS → CPU

# CUDA verification — tests real matmul, not just is_available()
def _cuda_actually_works() -> bool:
    probe = torch.randn(64, 64, device="cuda")
    float((probe @ probe).sum().item())  # Real kernel execution
    return True

# MPS recovery escalation (matcher.py: _extract_robust)
# 1. Extract on MPS
# 2. If 0 keypoints → torch.mps.synchronize() + empty_cache() + retry
# 3. If still 0 → fall back to CPU SuperPoint, move tensors back to MPS
```

> **Rule**: Never hardcode `"cuda"` or `"cpu"`. Always use `DEVICE` from config.

## Image Format Conventions

| Context | Format | Range | Layout |
|---------|--------|-------|--------|
| NumPy grayscale | `np.float32` | 0.0–1.0 | (H, W) |
| NumPy color | `np.uint8/float32` | 0–255 / 0.0–1.0 | (H, W, 3) RGB |
| Keypoint arrays | `np.float64` | pixel coords | (N, 2) as (x, y) |
| Homography | `np.float64` | — | (3, 3), normalized by H[2,2] |
| SuperPoint/LightGlue | `torch.float32` | 0.0–1.0 | (1, 1, H, W), dims % 8 == 0 |
| DINOv2 | `torch.float32` | ImageNet norm | (1, 3, H, W), dims % 14 == 0 |

### Safe Float Normalization

```python
def _to_unit_range(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    if img.dtype == np.uint16:
        return img.astype(np.float32) / 65535.0
    out = img.astype(np.float32, copy=False)
    if out.size and float(out.max()) > 1.5:
        out = out / 255.0
    return np.clip(out, 0.0, 1.0)
```
> Prevents subtle bugs where 1.0000001 triggers a second /255 division.

## Resampling Discipline

- **Downscale**: Always `cv2.INTER_AREA` (simulates sensor pixel integration, prevents aliasing)
- **Upscale / Warp**: `cv2.INTER_LINEAR` or `cv2.INTER_CUBIC`

## Feature Matching Pattern

```python
from lightglue import LightGlue, SuperPoint
from lightglue.utils import rbd

# Extract (images cropped to multiples of 8)
extractor = SuperPoint(max_num_keypoints=2048).eval().to(DEVICE)
feats0 = extractor.extract(img0_tensor)
feats1 = extractor.extract(img1_tensor)

# Match
matcher = LightGlue(features="superpoint").eval().to(DEVICE)
matches01 = matcher({"image0": feats0, "image1": feats1})
feats0, feats1, matches01 = [rbd(x) for x in [feats0, feats1, matches01]]

# Get matched keypoints
mkpts0 = feats0["keypoints"][matches01["matches"][..., 0]]
mkpts1 = feats1["keypoints"][matches01["matches"][..., 1]]
```

## Geometric Verification

```python
# USAC_ACCURATE (LO-RANSAC + SPRT)
H, mask = cv2.findHomography(mkpts0_np, mkpts1_np, cv2.USAC_ACCURATE, 3.0,
                              maxIters=10000, confidence=0.999)

# Acceptance gates: ≥15 inliers, ≥10% inlier ratio
# Degeneracy checks (validate_homography):
#   1. Non-finite check
#   2. det(H[:2,:2]) > 0 (no reflections), 1e-4 < det < 1e4
#   3. cond(H[:2,:2]) ≤ 1e4 (no near-singular collapses)
#   4. Corner projection: finite, positive area, convex (no bow-ties)
#   5. Projected corners within 20× reference frame

# Always normalize
H = H / H[2, 2]
```

## Dense Alignment Fallback

When illumination destroys keypoint repeatability (polar craters, grazing shadows):

1. **High-pass** both images (σ=12.0 px) to remove illumination gradients
2. **360° FFT rotational search** with peak-to-sidelobe ratio scoring
3. **14×14 grid of 96×96 windows** — normalized cross-correlation (`cv2.matchTemplate`)
4. **2D parabola fitting** over correlation peaks for sub-pixel accuracy
5. **Stricter acceptance**: ≥50% grid coverage, ≥60% inliers, RMSE ≤2.0 px

## DINOv2 Cross-Modal Similarity

```python
# Images resized to multiples of 14 (DINOv2 patch size)
# ImageNet mean/std normalized
# Extract: x_norm_patchtokens from facebookresearch/dinov2 (commit-pinned)
# Cosine similarity of mean-pooled embeddings across sensors
```

## Large Image Handling

```python
import rasterio

# OHRC strips: 12,000 × 101,075 px (1.21 GB) — NEVER load fully
with rasterio.open(path) as src:
    window = rasterio.windows.Window(col_off, row_off, width, height)
    patch = src.read(1, window=window)

# Also: isro_pds4.py uses np.memmap for dependency-free windowed reads
```

## Supply-Chain Pinning

```python
# DINOv2 pinned to specific commit
DINOV2_HUB_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
torch.hub.load(DINOV2_HUB_REPO, ..., trust_repo=True, skip_validation=True)

# LightGlue pinned in requirements.txt
lightglue @ git+https://github.com/cvg/LightGlue.git@eb42fee2d71449efb0aa5c10549752b5d75384d8
```

## Adding New Pipeline Steps

1. Create a new module in `src/` with clear single responsibility
2. Accept numpy/torch arrays + config dict, return result dict
3. Wire into `LunarRegistrationPipeline.run()` in `pipeline.py`
4. Add metrics to `evaluation.py` if measurable
5. Expose parameters through `src/service.py` + `server/app.py`, then in the settings rail and report tabs under `web/js/`
6. Use `from __future__ import annotations` for modern typing

## Testing

```bash
python benchmark.py    # Full evaluation suite
python run_demo.py     # Quick CLI demo
```
