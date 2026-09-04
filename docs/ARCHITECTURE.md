# Architecture

Complete technical reference for the LunarLens registration engine. This
document is written to be self-sufficient: every model, parameter, data
structure and design decision needed to resume work is recorded here.

- [1. The problem](#1-the-problem)
- [2. System overview](#2-system-overview)
- [3. Models](#3-models)
- [4. The six-stage pipeline](#4-the-six-stage-pipeline)
- [5. Hierarchical coarse-to-fine matching](#5-hierarchical-coarse-to-fine-matching)
- [6. Uncertainty estimation](#6-uncertainty-estimation)
- [7. Metrics](#7-metrics)
- [8. Data structures](#8-data-structures)
- [9. Configuration reference](#9-configuration-reference)
- [10. Module map](#10-module-map)
- [11. Design decisions and their reasons](#11-design-decisions-and-their-reasons)
- [12. Known limitations](#12-known-limitations)

---

## 1. The problem

Chandrayaan-2 carries three imaging payloads with very different
characteristics:

| Payload | Full name | Resolution | Modality |
|---|---|---|---|
| **OHRC** | Orbiter High Resolution Camera | 0.25 m/px | Panchromatic visible |
| **TMC-2** | Terrain Mapping Camera 2 | 5 m/px | Stereo visible, 3 bands |
| **IIRS** | Imaging Infrared Spectrometer | 80 m/px | 256-band hyperspectral IR |

Images from these instruments do not line up. The causes are spacecraft
attitude jitter, ephemeris and pointing error, differing viewing geometry, and
— most awkwardly for classical feature matching — wildly different solar
illumination between passes. A crater photographed at a 68° incidence angle and
the same crater at 8° look like different terrain to a corner detector: at low
Sun the image is dominated by shadow geometry, at high Sun by albedo.

The task is to compute, automatically, the geometric transform that maps one
image onto another, to sub-pixel accuracy, with tie-points spread uniformly
across the frame rather than clustered in one textured corner.

**Why classical methods struggle.** SIFT/SURF descriptors encode local
gradient patterns. Reverse the illumination direction and the gradients invert;
change resolution 300-fold and the scale-space peaks no longer correspond. What
survives such changes is *semantic* structure — "this is a crater rim, that is a
central peak" — which is what a self-supervised vision foundation model
provides.

---

## 2. System overview

```
                        ┌──────────────────────────┐
   source (moving) ───▶ │                          │
                        │   LunarRegistrationPipe  │ ──▶ homography H (3x3)
   reference (fixed) ─▶ │                          │ ──▶ warped source
                        └──────────────────────────┘ ──▶ metrics report
                                     │
        ┌────────────────────────────┼────────────────────────────┐
        ▼                            ▼                            ▼
   preprocessing              matcher (3 models)          geometric_verify
   CLAHE, normalise        DINOv2 + SuperPoint            LO-RANSAC + gates
                                + LightGlue
```

Three layers:

1. **`src/`** — the engine. Pure functions and small classes, no UI
   dependencies. Importable and testable on its own.
2. **`app.py`** — Streamlit dashboard. Owns presentation, session state and
   input validation only; contains no registration logic.
3. **`benchmark.py` / `run_demo.py`** — headless entry points that exercise the
   engine without the UI.

The engine never imports from the UI. `app.py` is a consumer of `src`, which
means the pipeline can be embedded in a batch job, a notebook, or a service
without modification.

---

## 3. Models

Three neural networks and one classical estimator. All weights are open-source
with permissive licences; nothing calls a cloud API, and after the first run
everything works fully offline.

### 3.1 DINOv2 ViT-S/14 — cross-modal semantic embeddings

| Property | Value |
|---|---|
| Architecture | Vision Transformer, small variant, 14x14 patches |
| Parameters | ~21 M |
| Embedding dimension | 384 |
| Weights | `dinov2_vits14`, Meta AI, Apache-2.0 |
| Loaded via | `torch.hub`, pinned commit (see below) |
| Role | Cross-modal similarity scoring and a per-patch similarity map |

DINOv2 is trained self-supervised on 142 M images with no labels. Its patch
embeddings capture structure and semantics rather than raw intensity, which is
exactly the invariance the illumination problem needs: the embedding of a
crater rim at low Sun is close to the embedding of the same rim at high Sun,
even though the pixels are nearly inverted.

In this pipeline DINOv2 provides:

- **A global similarity score** (cosine similarity of pooled CLS embeddings)
  reported as `dinov2_similarity`. It answers "do these two images show the
  same place?" before any geometry is attempted.
- **A per-patch similarity map**, surfaced in the UI as a heatmap, showing
  *where* the model finds correspondence. This is a diagnostic: a map that is
  bright only in one corner predicts clustered tie-points.

**Supply-chain pinning.** `torch.hub.load` executes `hubconf.py` from the
upstream repository at load time. Tracking `main` would mean whatever was
pushed upstream runs on our machine. The repo is therefore pinned to an exact
commit in `src/config.py`:

```python
DINOV2_HUB_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
```

`skip_validation=True` is also passed, which avoids a GitHub API round-trip on
every start — that call hangs on a server with restricted outbound access.

### 3.2 SuperPoint — keypoint detection

| Property | Value |
|---|---|
| Type | Self-supervised CNN detector + descriptor |
| Descriptor | 256-dimensional |
| Keypoint budget | 1024 (`max_keypoints`) |
| Licence | MIT |
| Source | bundled with the LightGlue package |

SuperPoint jointly detects interest points and computes descriptors in one
forward pass. It was trained with homographic adaptation — synthetic warps of
real images — so it is inherently robust to the viewpoint changes this task
involves. It finds crater rims, boulder edges and ridge lines.

### 3.3 LightGlue — feature matching

| Property | Value |
|---|---|
| Type | Attention-based sparse matcher (transformer) |
| Input | Two SuperPoint keypoint/descriptor sets |
| Output | Match indices plus confidence scores |
| Licence | Apache-2.0 |
| Pin | commit `eb42fee2d71449efb0aa5c10549752b5d75384d8` |

LightGlue is the successor to SuperGlue: it reasons jointly over both keypoint
sets using self- and cross-attention, and is adaptive — it exits early on easy
pairs, which is why a typical run takes 1–3 seconds. It produces far cleaner
correspondences than nearest-neighbour descriptor matching, because it accounts
for global consistency rather than matching each point independently.

Pinned to a commit in `requirements.txt` for the same supply-chain reason as
DINOv2: `pip install` from a moving branch is not reproducible.

### 3.4 LO-RANSAC (`cv2.USAC_ACCURATE`) — geometric verification

Not a neural network, but the component that decides what is true. It fits a
homography to the proposed matches, rejecting those inconsistent with a single
global transform.

`USAC_ACCURATE` was selected over plain `cv2.RANSAC` by measurement, not
preference. Against a known warp:

| Estimator | GT RMSE | GT max | Time |
|---|---|---|---|
| `cv2.RANSAC` | 0.208 px | 0.769 px | ~1 ms |
| `cv2.USAC_MAGSAC` | 0.137 px | 0.463 px | ~2 ms |
| **`cv2.USAC_ACCURATE`** | **0.095 px** | **0.283 px** | ~2 ms |

`USAC_ACCURATE` implements local optimisation (LO-RANSAC) with SPRT early
termination: after finding a promising consensus set it re-fits on all inliers
rather than only the minimal sample. It is also markedly less sensitive to the
threshold setting, where plain RANSAC degrades at tight thresholds.

The choice lives in one constant, `HOMOGRAPHY_METHOD` in
`src/geometric_verify.py`, with the measurements recorded beside it.

---

## 4. The six-stage pipeline

Implemented in `src/pipeline.py::LunarRegistrationPipeline.run()`. Each stage
reports progress through an optional `progress_callback(step, total, message)`,
which the dashboard renders live.

### Stage 1 — Ingestion

`src/data_loader.py`

Accepts a file path or a NumPy array. Converts to grayscale, normalises to
float32 in [0, 1], and downsamples so the longest side is at most
`max_image_size` (1024 in the light profile), recording the scale factor.

The size cap bounds both runtime and memory. It is also why ground-truth
matrices must be *rebased* before comparison — see §7.3.

### Stage 2 — Illumination normalisation

`src/preprocessing.py::preprocess_pair`

CLAHE (Contrast Limited Adaptive Histogram Equalisation) with an 8x8 tile grid
and a configurable clip limit (default 3.0, exposed as a slider).

Global histogram equalisation would fail here: a frame containing both a
sunlit rim and a shadowed floor has a bimodal histogram, and stretching it
globally crushes one mode. CLAHE equalises within each tile, so shadowed
regions gain local contrast without blowing out lit ones. The clip limit caps
per-tile amplification, which prevents noise in near-black shadow from being
amplified into false texture — raise it (5.0+) for extreme Sun-angle
differences, lower it for already well-lit pairs.

CLAHE is a statistical correction, not a physical one. A radiometric model
(Hapke, driven by SPICE geometry) would be the principled replacement; see
[ROADMAP.md](ROADMAP.md).

### Stage 3 — Semantic analysis and matching

`src/matcher.py::LunarMatcher.match`

1. DINOv2 embeds both images; cosine similarity gives `dinov2_similarity` and
   the per-patch similarity map.
2. SuperPoint extracts up to 1024 keypoints with descriptors from each image.
3. LightGlue matches the two sets, returning corresponding index pairs and
   per-match confidence.

Output: `source_keypoints` and `reference_keypoints`, both `(N, 2)` float
arrays in the working (post-resize) pixel frame.

### Stage 4 — Geometric verification

`src/geometric_verify.py::verify_matches`

LO-RANSAC fits a homography, then three **acceptance gates** run before the
result is allowed to be called a success:

1. `num_inliers >= MIN_INLIERS` (15)
2. `inlier_ratio >= MIN_INLIER_RATIO` (0.10)
3. `validate_homography(H, src_shape, ref_shape)` passes

`validate_homography` exists because the reprojection-error metric is blind to
a specific and dangerous failure: a matrix fitted to four clustered or nearly
collinear points scores an *excellent* error on its own inliers while folding,
mirroring or exploding the image. Such a matrix was previously reported as a
successful registration, rendering as a garbage overlay. The checks:

| Check | Rejects |
|---|---|
| finite, normalisable (`h33` non-zero) | numerical failure |
| `det(H[:2,:2]) > 0`, within `[1e-4, 1e4]` | mirroring, implausible scaling |
| condition number of the linear part `< 1e4` | collapse to a line |
| projected corners finite, area above a floor | degenerate collapse |
| corner quad convex (consistent cross-product sign) | self-intersecting "bow-tie" |
| corners within 20x the reference extent; area ratio in `[1e-4, 1e3]` | result landing far outside the frame |

When a gate fails the run returns `homography=None` plus a human-readable
`rejection_reason`, which the dashboard shows verbatim. Refusing to answer is
treated as a correct outcome; a confident wrong answer is not.

A 4x4 grid uniformity check also runs here, producing `distribution_coverage`
(fraction of cells containing at least one inlier) and a coefficient of
variation.

### Stage 5 — Uncertainty (optional)

See §6.

### Stage 6 — Warping and reporting

`src/registration.py`, `src/evaluation.py`

Warps the source into the reference frame (`cv2.warpPerspective`), builds the
alpha blend and the red/cyan false-colour overlay, and assembles the metrics
report.

---

## 5. Hierarchical coarse-to-fine matching

`src/hierarchical.py` — optional, toggled in the sidebar.

Three passes at increasing resolution, each initialised from the previous:

| Stage | Resolution | Purpose |
|---|---|---|
| Coarse | 256 px | Approximate alignment — find the region |
| Medium | 512 px | Refine |
| Fine | 1024 px | Sub-pixel lock |

After each stage the source is **pre-warped** by the current estimate, so the
next stage sees a nearly-aligned pair and only has to find a small residual.
This is what lets a large scale gap be bridged: at 256 px a high-resolution
patch and a coarse basemap are closer in effective resolution, so matching
succeeds where it would fail at full size.

**The coordinate-frame subtlety.** Each stage runs on images that have been
both *scaled* and *pre-warped*. Its keypoints are therefore in that stage's
frame, not the original one. Returning them directly produces `RMSE = inf` and
zero grid coverage — the failure this module originally had. `_finalize()` maps
every stage's keypoints back to original image coordinates by composing the
inverse scale and inverse pre-warp matrices, so the reported metrics and the
correspondence visualisation are all in one consistent frame.

Measured effect (see [BENCHMARKS.md](BENCHMARKS.md)): hierarchical roughly
halves the error on hard cross-modal pairs — the LOLA-to-WAC case improves from
2.10 px to 1.11 px — at roughly double the runtime. It is off by default because
most pairs do not need it.

---

## 6. Uncertainty estimation

`src/uncertainty.py` — Monte Carlo Dropout, optional, on by default.

Runs matching `mc_dropout_passes` times (10), perturbing feature descriptors
stochastically on each pass. Tie-points that survive every pass with a stable
position are trustworthy; those that wander are not.

Per point, confidence is `1 / (1 + sigma)` where `sigma` is the standard
deviation of its matched position across passes. Reported fields:

- `mean_confidence` — mean across all consistent tie-points
- `high_confidence_count` — points above 0.8
- `low_confidence_count` — the remainder
- `per_point_confidence` — the full vector, rendered as a histogram

This matters operationally: a registration is not just a transform but a
transform *with a stated reliability*. A downstream science product should be
able to ask how much to trust the alignment before mosaicking on top of it.

---

## 7. Metrics

Two error numbers appear in the report, and conflating them is the single
easiest way to misread the system.

### 7.1 Inlier RMSE

Root-mean-square reprojection error of the verified tie-points about the fitted
model.

It measures *scatter of the surviving points*, and it moves with the RANSAC
threshold — tighten the threshold and it falls, because loose points are
excluded, not because the transform improved. It says nothing about whether the
recovered transform is correct: the degenerate matrices described in §4 scored
excellent inlier RMSE.

Reported because it is the conventional figure, and because ISRO's brief names
RMSE. It should never be quoted alone.

### 7.2 Ground-truth error

Distance between the recovered transform and the true one, sampled on a 25x25
grid across the interior of the frame (12% margin excluded, since edges are
where extrapolation error is largest and least meaningful).

Threshold-independent, and it measures the thing that actually matters. Both
RMS and maximum are reported. Available whenever the true transform is known —
which, thanks to georeferencing, is every bundled dataset.

### 7.3 Rebasing ground truth

Ground-truth matrices are defined on the *saved image* dimensions. The pipeline
downsamples to `max_image_size`. Comparing without correction compares matrices
in two different pixel frames and yields a meaningless number.

The correction, in `app.py::attach_ground_truth` and `benchmark.py::rebase`:

```
H_working = S_ref @ H_truth @ S_source

S_source = diag(src_w_orig / src_w_working, src_h_orig / src_h_working, 1)
S_ref    = diag(ref_w_working / ref_w_orig, ref_h_working / ref_h_orig, 1)
```

`S_source` lifts working-frame source pixels to original source pixels;
`H_truth` maps those to original reference pixels; `S_ref` brings them down into
the working reference frame.

### 7.4 Other reported fields

| Field | Meaning |
|---|---|
| `inlier_match_count` | Tie-points passing geometric verification |
| `total_matches` | Candidates proposed by LightGlue |
| `inlier_ratio` | `inliers / total` |
| `distribution_coverage` | Fraction of the 4x4 grid holding at least one inlier |
| `distribution_uniform` | Coverage >= 0.5 and coefficient of variation < 1.5 |
| `mean_error`, `median_error`, `max_error` | Reprojection error statistics |
| `dinov2_similarity` | Global cross-modal semantic similarity |
| `sub_pixel_achieved` | `rmse < 0.5` |
| `elapsed_time_sec` | Wall-clock for the run |
| `hierarchical_stages` | Per-stage records when hierarchical is enabled |

---

## 8. Data structures

### 8.1 `pipeline.run()` return value

```python
{
  "report":          dict,        # metrics, see §7.4
  "homography":      np.ndarray | None,   # 3x3, source -> reference; None if rejected
  "source_raw":      np.ndarray,  # working-resolution source (uint8)
  "reference_raw":   np.ndarray,  # working-resolution reference (uint8)
  "warped_source":   np.ndarray,  # source warped into the reference frame
  "blend_overlay":   np.ndarray,  # alpha blend of warped source and reference
  "match_result":    dict,        # see 8.2
  "verify_result":   dict,        # see 8.3
  "uncertainty_result": dict | None,
}
```

### 8.2 `match_result`

```python
{
  "source_keypoints":        np.ndarray,  # (N, 2) working frame
  "reference_keypoints":     np.ndarray,  # (N, 2) working frame
  "num_matches":             int,
  "match_confidence":        np.ndarray,  # (N,) LightGlue scores
  "dinov2_similarity":       float,
  "dinov2_similarity_map":   np.ndarray,  # per-patch grid
}
```

### 8.3 `verify_result`

```python
{
  "homography":          np.ndarray | None,
  "inlier_mask":         np.ndarray,  # (N,) bool
  "inlier_src_pts":      np.ndarray,  # (M, 2)
  "inlier_ref_pts":      np.ndarray,  # (M, 2)
  "num_inliers":         int,
  "num_total":           int,
  "inlier_ratio":        float,
  "rejection_reason":    str | None,  # populated only on rejection
  "reprojection_errors": np.ndarray,
  "mean_reproj_error":   float,
  "distribution":        dict,        # grid, coverage, coefficient_of_variation
}
```

### 8.4 Dataset manifest

`data/real/manifest.json`, produced by `src/build_demo_data.py`. Every entry
carries full provenance (instrument, mission, agency, geographic bounding box,
resolution, source URL template, credit) plus `H_truth` and the pixel
dimensions it is defined on. Documented in [DATA.md](DATA.md).

---

## 9. Configuration reference

`src/config.py` is the single place where behaviour is tuned.

### Profiles

`MODEL_SIZE` selects a profile. The current profile is `"light"`:

| Key | light | full |
|---|---|---|
| `dinov2_variant` | `dinov2_vits14` | `dinov2_vitb14` |
| `lightglue_features` | `superpoint` | `superpoint` |
| `max_keypoints` | 1024 | 4096 |
| `max_image_size` | 1024 | 4096 |
| `mc_dropout_passes` | 10 | 50 |
| `sam_enabled` | False | True |

Switching to `"full"` requires more memory but changes no calling code — the
profile is read through `get_model_config()`.

### Registration constants

| Constant | Default | Meaning |
|---|---|---|
| `RANSAC_THRESHOLD` | 3.0 | Reprojection threshold, px (slider: 0.5–8.0) |
| `RANSAC_CONFIDENCE` | 0.999 | RANSAC confidence level |
| `MIN_MATCHES` | 10 | Minimum candidates to attempt estimation |
| `MIN_INLIERS` | 15 | Minimum verified inliers to accept a result |
| `MIN_INLIER_RATIO` | 0.10 | Minimum share of candidates agreeing |
| `SUBPIXEL_TARGET` | 0.5 | Target accuracy, px |

### Device selection

`DEVICE` auto-detects CUDA, then Apple MPS, then CPU. The pipeline is
device-agnostic; only throughput changes.

### Paths

`PROJECT_ROOT`, `DATA_DIR`, `SAMPLE_DIR`, `REAL_DIR`, `OUTPUT_DIR` — all derived
from the module location, so the code runs unchanged on any machine.

---

## 10. Module map

| Module | Responsibility |
|---|---|
| `src/config.py` | Device detection, model profiles, thresholds, paths, hub pin |
| `src/data_loader.py` | Loading, grayscale, float normalisation, resize-to-max |
| `src/preprocessing.py` | CLAHE, unsharp, intensity normalisation, `preprocess_pair` |
| `src/matcher.py` | `LunarMatcher` — DINOv2 + SuperPoint + LightGlue |
| `src/geometric_verify.py` | LO-RANSAC, `validate_homography`, acceptance gates, grid uniformity |
| `src/hierarchical.py` | 3-stage coarse-to-fine with coordinate-frame restoration |
| `src/uncertainty.py` | Monte Carlo Dropout confidence |
| `src/registration.py` | Warping, alpha blend, false-colour overlay |
| `src/evaluation.py` | RMSE, inlier ratio, error statistics, report assembly |
| `src/visualize.py` | Correspondence rendering, dashboard figure |
| `src/pipeline.py` | Orchestrates the six stages |
| `src/fetch_lunar_data.py` | NASA Trek WMTS client, product catalogue, tile cache |
| `src/build_demo_data.py` | Builds datasets, computes georeferenced ground truth |
| `src/generate_sample_data.py` | Synthetic control pair with an exactly known warp |
| `src/extract_pds_patch.py` | Memory-mapped reader for raw PDS4 `.img` files |
| `app.py` | Streamlit dashboard |
| `benchmark.py` | Headless accuracy benchmark |
| `run_demo.py` | Headless single-pair CLI |

---

## 11. Design decisions and their reasons

**Ground truth from georeferencing, not only from synthetic warps.** Every NASA
Trek product is registered to the same lunar grid, so a patch's geographic
footprint is known and the transform between two patches is closed-form. This
gives a true reference on *real* imagery, which a synthetic pair cannot.

**Refusing to answer is a valid outcome.** The acceptance gates in §4 mean the
system reports "could not register, and here is why" rather than emitting a
plausible-looking wrong transform. For a tool whose output feeds a science
product, a silent wrong answer is worse than a loud failure.

**Two error metrics, always both.** Inlier RMSE alone is gameable by tightening
a threshold. Reporting ground-truth error beside it makes the claim honest and
makes the threshold's effect visible.

**Estimator chosen by measurement.** `USAC_ACCURATE` beat the alternatives on a
ground-truth A/B, and the numbers are recorded next to the constant so the
choice can be re-examined rather than inherited on faith.

**Pinned model sources.** Both DINOv2 (via `torch.hub`) and LightGlue (via
`pip`) execute upstream code. Both are pinned to exact commits so a run is
reproducible and an upstream push cannot change what executes.

**Engine independent of UI.** `src/` has no Streamlit import. The dashboard is
one consumer among several possible ones.

**Results in session state.** Streamlit re-runs the whole script on every widget
interaction. Results are stored in `st.session_state` so touching a slider or a
tab never discards a completed run.

---

## 12. Known limitations

- **Scale gaps beyond roughly 3x** defeat single-pass sparse matching. The
  hierarchical mode extends this but does not remove the limit. A 64x gap
  (sub-metre NAC against a 100 m/px basemap) does not register.
- **Cross-mission residual.** Registering products from different archives
  carries a ~2–4 px floor that is *real georeferencing disagreement*, not
  pipeline error — quantified in [BENCHMARKS.md](BENCHMARKS.md).
- **CLAHE is statistical.** It equalises contrast; it does not model
  photometry. Extreme incidence-angle differences remain the hardest case.
- **Homography assumes a plane.** Over large areas or high relief, lunar terrain
  is not planar, and a single homography cannot describe the mapping exactly.
  Piecewise or non-rigid models are the successor.
- **Sparse matching needs texture.** Smooth mare terrain yields few keypoints;
  the Marius Hills dataset is included specifically as this harder case.
- **Spectral products are low resolution.** Clementine UVVIS is served at
  333 m/px, so patches must cover a wide area to contain enough pixels to match.
