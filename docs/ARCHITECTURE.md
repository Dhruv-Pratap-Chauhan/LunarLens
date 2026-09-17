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
2. **`server/` + `web/`** — the web app. `server/` is a FastAPI layer over
   `src/service.py` (input validation, ground truth, exports) with a
   one-at-a-time job queue; `web/` is the landing page and workspaces. Neither
   contains registration logic. See [WEB.md](WEB.md).
3. **`benchmark.py` / `run_demo.py`** — headless entry points that exercise the
   engine without the UI.

The engine never imports from the UI. The web app is a consumer of `src`, which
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

## 5. Scale bridging

`src/scale_pyramid.py` — the component that addresses the core brief:
correspondence across sensors whose ground sample distances differ by orders of
magnitude. OHRC 0.25 m, TMC-2 5 m and IIRS 80 m are 20x, 16x and 320x apart.

### 5.1 Why the original hierarchical matcher did not solve this

`src/hierarchical.py` resizes *both* images to 256, then 512, then 1024 px.
Scaling both by the same factor leaves the ratio between them unchanged — a 20x
gap is still 20x at every level. That ladder delivers progressive refinement and
tolerance to large misalignment, both genuinely useful, but it does not bridge
scale. Measurements confirmed it: failure beyond roughly 3x, and an early
64x pairing failed outright.

### 5.2 The physical constraint

Two images can only be matched where they share spatial frequencies. A feature
0.5 m across exists in an OHRC frame and is simply *absent* from an IIRS pixel
that integrates 80 m of ground — not faint, absent. No matcher recovers a
correspondence that has no counterpart.

The only route is to bring both to a common ground scale, which means
downsampling the finer image until its content band overlaps the coarser one's.
That is not a workaround; it is a physical requirement.

### 5.3 The algorithm

1. **Determine the scale ratio**, defined as `reference GSD / source GSD`. From
   sensor metadata when available — exact and free. Otherwise recovered by
   searching candidate ratios in log space, scoring each by how many
   geometrically consistent matches it yields. A wrong ratio leaves the content
   bands non-overlapping and scores poorly, so the signal is strong.
2. **Normalise** by resampling the finer image with `INTER_AREA`, which averages
   over the source footprint — the same operation a coarser sensor performs
   physically. The matcher then never faces more than a ~1:1 content gap.
3. **Localise coarsely** at the common scale, falling back to progressively
   smaller working sizes if the first attempt finds nothing: a large initial
   misalignment is easier to capture when both images are small, because the
   residual shrinks with the pixel grid.
4. **Refine** with pre-warped passes at increasing resolution, each facing only
   a small residual, composing every transform back into original coordinates.

The search is **lazy and biased toward unity**. Unity is evaluated first, and if
it already matches confidently (≥ 40 inliers) the search is skipped entirely —
most pairs are near the same ground scale, and searching an already-good pair
costs a dozen matcher passes while risking a worse answer drawn from
coarse-stage noise. A non-unity ratio must beat the unity baseline by 30% to be
adopted. Both guards were added after blind search degraded pairs that had
previously worked.

### 5.4 The pixel-count limit

Downsampling costs pixels. The usable ratio is bounded by the source's own size:

```
max_ratio  ~  min(source_width, source_height) / 160
```

Measured, on real Kaguya imagery: a 690 px source bridges 4x; a 1380 px source
bridges 12x. Extrapolating, a full OHRC strip at ~12,000 px reaches roughly 75x,
which puts OHRC to TMC-2 (20x) comfortably in range — **provided the full strip
is used rather than a crop**. A 1024 px OHRC frame covers 256 m; at IIRS's
80 m/px that is 3x3 pixels, and nothing remains to match.

This is an information limit, not an algorithmic one.

### 5.5 Consequence for a three-sensor stack

OHRC to IIRS directly is not solvable at any realistic frame size. The correct
structure is a **chain**: OHRC → TMC-2 (20x) and TMC-2 → IIRS (16x), each within
range, composing the two transforms to relate OHRC to IIRS. Registering every
sensor to a common intermediate-resolution reference achieves the same thing and
is what Mode 2 does.

### 5.6 Measured effect

Scale is the only variable; ground truth exact ([BENCHMARKS.md](BENCHMARKS.md)):

| Ratio | Old hierarchical | Scale pyramid |
|---|---|---|
| 2x | 0.225 px | **0.063 px** |
| 4x | 0.453 px | **0.089 px** |
| 8x | 0.884 px | **0.250 px** |
| 12x | 0.616 px | **0.199 px** |

Sub-pixel throughout, where the previous path degraded past 0.5 px from 4x
onward.

### 5.7 Coordinate-frame bookkeeping

Every stage runs on images that have been scaled, capped and pre-warped, so its
keypoints live in that stage's frame rather than the original. Returning them
directly yields `RMSE = inf` and zero grid coverage — the failure the original
hierarchical module shipped with. Both matchers now map keypoints back to
original coordinates by composing the inverse scale, cap and pre-warp matrices,
so metrics and the correspondence visualisation share one consistent frame.

---

## 5A. Dense area matching — when features do not exist

`src/dense_align.py`. Scale bridging solves a *resolution* gap. This solves an
*appearance* gap, which is a different failure and needs a different estimator.

### 5A.1 The failure it addresses

SuperPoint and LightGlue need repeatable **keypoints**. Two frames of the same
ground under very different illumination do not have them: a crater that appears
as a shadow-filled crescent in one image appears as a faint albedo ring in the
other, and the detector fires in different places. No amount of CLAHE fixes
this, because the problem is not contrast — it is that the two images are
pictures of different physical quantities.

Measured on Chandrayaan-2 OHRC at 84.9 S against LROC controlled polar products,
the sparse path was rejected **32 times out of 32** — four crops, two reference
types, two reference resolutions, both matching modes — never exceeding six
geometrically consistent matches. DINOv2 still recognised the terrain
semantically; the break is entirely in keypoint correspondence.

### 5A.2 Why area correlation survives it

What the two images do share is the terrain, and that signal is spread across
every pixel rather than concentrated at interest points. A normalised
correlation window integrates all of it, so it detects a correlation far too
weak to produce a single stable keypoint.

The signal also lives at **coarse spatial scales**. Between a grazing-lit frame
and an illumination-averaged mosaic, an individual window peaks around 0.2-0.5,
nowhere near the 0.8 typical of same-sensor imagery, and it disappears entirely
under an aggressive high-pass. Early passes therefore run downsampled with a
gentle high-pass, and later passes sharpen both.

### 5A.3 Stages

1. **Scale normalisation.** The finer image is resampled to the coarser one's
   ground scale, from sensor GSD when known and by correlation search otherwise.
   Whichever image is finer is the one resampled — a reference finer than the
   source is just as common as the other way round.

2. **Coarse search.** FFT cross-correlation of high-passed images over
   candidate rotations, giving rotation and translation with no initial guess.
   The angular search is **global**: a full-circle sweep at 4 degrees on a small
   canvas, then a 0.5 degree refinement on a larger one. A polar strip can run
   at any bearing relative to the basemap's grid north — Chandrayaan-2 over the
   south pole sits within a degree of 180 — so assuming a small rotation is the
   easiest way to make this stage silently fail.

3. **Tie-point extraction.** The source is warped into the reference frame by
   the current estimate, and a grid of windows cut from the *warped* image is
   located individually in the reference, each peak refined to sub-pixel by a
   parabola fit. Cutting the templates from the unwarped source instead makes
   every window fail — template correlation cannot see through a rotation — and
   it fails quietly, at every window size, which is what makes it worth naming.

4. **Verification.** The tie-points go through exactly the same LO-RANSAC,
   degeneracy rejection and reporting as the sparse path.

Stage 4 is the reason stage 3 exists. An estimator that returned only a
transform would have no residuals, and so no way to distinguish a good
registration from a confident wrong one. Extracting real correspondences keeps
the acceptance gates in §4 in force, and makes a dense result directly
comparable with a sparse one.

### 5A.4 Guarding against self-confirmation

Windows are cut from an image already warped by the current estimate, so an
implementation that measured no offset would trivially agree with its own seed —
the same class of bug that once made the pre-warped refinement report an RMSE of
5x10^-5 px. Two things prevent it here. Each window's position is measured
independently against the reference, so its residual carries information the
seed did not; and the correspondences are stored in original source and
reference coordinates, so the RANSAC fit is to absolute positions rather than to
offsets. A pass that cannot improve on its predecessor is discarded rather than
accepted.

### 5A.5 What the other stages mean on a dense result

The dense path reuses the sparse path's verification wholesale but not its
diagnostics, and the difference matters:

| Stage | On a dense result |
|---|---|
| **LO-RANSAC + gates** | **Fully applied.** Correlation tie-points go through the same `ransac_homography`, degeneracy checks and inlier gates. A dense result is held to the sparse standard. |
| **DINOv2 similarity** | **Carried across from the sparse attempt.** It is most informative here — evidence the terrain was recognised semantically even though no keypoint survived. On the polar OHRC pair it reads **0.841** while sparse matching finds nothing. |
| **MC Dropout** | **Not reported.** It perturbs the *sparse* matcher's descriptors and measures how far its keypoints wander. Those keypoints are not the tie-points behind a dense result — they are the ones that just failed verification. |

That last row was a real defect, caught by asking what the number actually
described. A dense run reported `mean_confidence = 0.985` over **82** sparse
keypoints beside **194** dense tie-points that were never measured: a reassuring
figure attached to the wrong thing. The report now omits it and records why.

The general rule: a metric must describe the result it sits next to, or not
appear at all.

### 5A.6 Where it sits

The pipeline runs it as a **fallback**: sparse matching first, dense only when
sparse produces no accepted transform (`enable_dense_fallback`, on by default),
or directly via `force_dense`. Sparse matching is more accurate when it works,
and it works on the large majority of pairs. The report names which estimator
produced the result, and the dashboard says so explicitly rather than presenting
a dense result as a keypoint one.

---

## 5B. Georeferenced I/O

`src/geotiff_io.py`. Optional — the module degrades to a clear message rather
than an import error when rasterio is absent, so the rest of the pipeline runs
unchanged on a machine without it.

### 5B.1 Why a PNG overlay is not a product

Until this module the pipeline consumed pixels and emitted pixels. That is
enough to *show* a registration but not to *use* one. A registered OHRC frame
becomes useful downstream only when it carries the coordinate reference system
and affine transform saying where each pixel landed — which is what lets someone
open it in QGIS, ArcGIS or Earth Engine and have it fall on the right ground.

### 5B.2 Output

`write_geotiff()` writes tiled GeoTIFF with internal overviews. Both matter:
tiling lets a GIS read a sub-region without streaming the file, and overviews let
it draw a zoomed-out view from a decimated level. Without them a large product is
correct but unusable.

`write_registered()` is the one that matters operationally. After
`register_images`, the warped source occupies the reference's pixel frame — same
size, same grid — so it inherits the reference's transform exactly. That single
fact is what turns a warped array into a georeferenced product.

Two CRS definitions, both **spherical**, per the IAU convention for the Moon.
Using an ellipsoid here would silently shift every coordinate by tens of metres:

| Frame | PROJ definition |
|---|---|
| Equirectangular (Trek) | `+proj=eqc +lat_ts=0 +lat_0=0 +lon_0=0 +a=1737400 +b=1737400` |
| South polar (QuickMap) | `+proj=stere +lat_0=-90 +lon_0=0 +k=1 +a=1737400 +b=1737400` |

Verified rather than assumed: exporting the Tycho pair and reading its corner
coordinates back reproduces the manifest bounding box to **0.0 m** in both axes.

### 5B.3 The common coordinate system

The brief opens by defining registration as bringing images "into a common
coordinate system", and that is two separate jobs. Aligning the pixels is one;
saying where on the Moon the aligned stack sits is the other. A result that does
only the first is a picture, not a product.

Every mode now does both:

| Mode | Common frame | Where its geotransform comes from |
|---|---|---|
| Quick demo | reference pixels | Trek manifest bounding box |
| Multi-sensor fusion | **one** basemap frame, shared by all three sensors | Trek manifest bounding box |
| Register any pair | reference pixels | QuickMap tile grid — exact projected origin and pixel size |

The third has the best provenance and was, for a while, the only one without an
export — the flow with exact projected coordinates could not emit them. A
fetched tile patch's grid now takes precedence over a manifest bounding box
wherever both exist, since a quoted bbox is rounded and a tile origin is not.

**What this is not.** Each sensor is registered against the basemap
*independently*. If two carry error *e* each, their error relative to one
another can reach *2e*. Enforcing consistency across all sensors at once is
bundle adjustment, and it is not implemented — see
[ROADMAP.md](ROADMAP.md).

### 5B.4 Reading large products

GDAL's PDS4 driver reads a Chandrayaan-2 OHRC strip — 12000 x 101075 uint8,
**1.21 GB** — directly from its `.xml` label, windowed. A 1200 x 1200 patch
touches ~1.4 MB rather than materialising the array.

`src/isro_pds4.py` does the same with `np.memmap` and is retained as the
dependency-free path. This one additionally understands ISIS3 cubes and the
label's own georeferencing, which is what the 4096-px tiled processing in
[ROADMAP.md](ROADMAP.md) will need.

Pass the **label**, not the `.img` — the label carries the array shape, storage
type and band layout, and the driver follows it to the detached data file.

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

The correction, in `src/service.py::attach_ground_truth` and `benchmark.py::rebase`:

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

`DEVICE` auto-detects CUDA by launching a real matrix multiplication kernel (to prevent silent failures on unsupported architectures like Blackwell with older `cu` wheels), then gracefully falls back to Apple MPS, and finally CPU. The pipeline is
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
| `src/scale_pyramid.py` | Scale-ratio estimation, common-GSD normalisation, pre-warped refinement |
| `src/dense_align.py` | `DenseAreaMatcher` — global rotation search, FFT correlation, correlation-window tie-points |
| `src/hierarchical.py` | Original 3-stage coarse-to-fine (retained; superseded for scale gaps) |
| `src/uncertainty.py` | Monte Carlo Dropout confidence |
| `src/registration.py` | Warping, alpha blend, false-colour overlay |
| `src/evaluation.py` | RMSE, inlier ratio, error statistics, report assembly |
| `src/visualize.py` | Correspondence rendering, dashboard figure |
| `src/pipeline.py` | Orchestrates the six stages |
| `src/fetch_lunar_data.py` | NASA Trek WMTS client, product catalogue, tile cache, local metric reprojection |
| `src/fetch_quickmap.py` | LROC QuickMap south-polar tile client — NAC polar mosaic, LOLA topography, hillshade rendering |
| `src/geotiff_io.py` | GeoTIFF output with lunar CRS; windowed GDAL reads of large PDS4 / ISIS products |
| `src/isro_pds4.py` | Chandrayaan-2 PDS4 ingestion — label, memory-mapped strip, geometry, reprojection |
| `src/build_isro_data.py` | Builds datasets from Chandrayaan-2 products (git-ignored output) |
| `src/build_demo_data.py` | Builds datasets, computes georeferenced ground truth |
| `src/generate_sample_data.py` | Synthetic control pair with an exactly known warp |
| `src/extract_pds_patch.py` | Memory-mapped reader for raw PDS4 `.img` files |
| `src/service.py` | Workflow logic behind the web API |
| `server/` | FastAPI app: JSON API, job queue, static site |
| `web/` | Landing page and workspaces |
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

**Engine independent of UI.** `src/` has no web-framework import. The web app is
one consumer among several possible ones. The matcher contract is deliberately
narrow (see [ROADMAP.md §0](ROADMAP.md#0-model-upgrade-path)) so a stronger
model is a new class rather than a refactor.

**Never infer data semantics from a floating-point comparison.** The image
normaliser originally tested `if img.max() > 1.0: img /= 255`. Resampling a
float image whose maximum is exactly 1.0 can overshoot to 1.0000001 through
ordinary interpolation rounding — which tripped that test, divided a perfectly
good image by 255, and left it near-black. SuperPoint then returned zero
keypoints, the registration was rejected, and every metric reported a
*difficult pair* rather than a destroyed input. `_to_unit_range()` now decides
on dtype and magnitude with a wide margin, then clamps. The lesson generalises:
a one-part-in-ten-million numerical artefact must never change how data is
interpreted.

**Results by id.** A run's full result lives server-side in a bounded store and
is addressed by a random id, so changing a setting or a tab in the browser never
discards a completed run, and a "settings changed since this run" notice says
when a re-run would differ.

---

## 12. Known limitations

- **Scale gaps are bounded by source pixel count**, at roughly
  `min(source dimension) / 160`. The scale pyramid reaches 12x on a 1380 px
  source and stays sub-pixel throughout; a small frame cannot go further, and
  OHRC-to-IIRS directly (320x) is unreachable at any realistic frame size —
  register through TMC-2 instead (§5.5).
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
- **Polar geometry needs a metric frame.** Above about 80 degrees latitude an
  equirectangular frame stretches a square patch of ground by more than tenfold.
  Products are resampled onto a local tangent-plane grid first; without that
  step, matching at the Chandrayaan-2 south-polar target region fails outright.
- **Extreme illumination defeats *sparse* matching.** A polar OHRC acquisition
  against an illumination-averaged basemap is rejected with a handful of
  consistent matches: one frame is dominated by shadow, the other evenly lit.
  DINOv2 similarity stays at 0.72-0.77, so the terrain *is* recognised
  semantically — the failure is in keypoint correspondence. This is what
  `src/dense_align.py` (§5A) exists for; those pairs now register, and the
  remaining limitation is that dense matching is slower and is not attempted
  until sparse matching has already failed.
- **Dense matching has no independent scale search worth trusting.** Its
  correlation-based ratio search is coarser than the sparse pyramid's. Supply
  sensor GSDs where they are known.
