# Roadmap

Where LunarLens goes next. Ordered by what the measurements say is limiting,
not by what is fashionable.

Nothing here is gated on particular hardware. Every item is a capability, and
each names the specific limitation it removes and how to tell whether it
worked.

- [0. Model upgrade path](#0-model-upgrade-path)
- [1. Where the system actually loses accuracy](#1-where-the-system-actually-loses-accuracy)
- [2. Near term](#2-near-term)
- [3. Medium term](#3-medium-term)
- [4. Long term](#4-long-term)
- [5. Operational hardening](#5-operational-hardening)
- [6. Research directions](#6-research-directions)
- [7. Explicitly not planned](#7-explicitly-not-planned)

---

## 0. Model upgrade path

The current models are the *prototype* profile, chosen to run on modest
hardware. The architecture was built so they can be replaced without touching
the surrounding logic: scale handling, geometric verification, acceptance
gates, uncertainty and reporting all sit outside the matcher.

### The interface a model must satisfy

Anything implementing this contract can be dropped in — see
`src/matcher.py::LunarMatcher.match`:

```python
match(source: np.ndarray, reference: np.ndarray) -> {
    "source_keypoints":    np.ndarray,   # (N, 2) in source pixel coordinates
    "reference_keypoints": np.ndarray,   # (N, 2) in reference pixel coordinates
    "confidence":          np.ndarray,   # (N,) per-match score
    "num_matches":         int,
    # optional, used for diagnostics only
    "dinov2_similarity":     float,
    "dinov2_similarity_map": np.ndarray,
}
```

Everything downstream — `ScalePyramidMatcher`, `geometric_verify`,
`evaluation` — consumes only this. A new matcher is a new class, not a
refactor.

### Priority 1 — Dense matching (largest single gain)

Sparse detectors only propose matches where they find corners, which is why
low-texture mare terrain yields few, clustered tie-points. Detector-free dense
matchers correspond across a regular grid and produce matches in textureless
regions where SuperPoint finds nothing.

**A classical form of this already ships.** `src/dense_align.py` performs area
correlation — FFT rotation search, then correlation-window tie-points — and runs
automatically when sparse matching produces no accepted transform. It is what
makes the Chandrayaan-2 south-polar case work at all: sparse matching is
rejected 32 times out of 32 there, dense registers 8 of 8
([BENCHMARKS.md §10](BENCHMARKS.md)).

It is deliberately classical, and its limits are measured rather than assumed:
it is *less* accurate than sparse matching wherever sparse matching works, its
own scale search is coarse, and it needs three extra acceptance gates to avoid
confident wrong answers. The learned dense matchers below replace the
correlation step while keeping the same coarse search, verification and gates —
they are an upgrade to an existing stage, not a new one.

| Model | Why it fits this problem | Trade-off |
|---|---|---|
| **RoMa** | Currently the most robust dense matcher available, and it is built *on a frozen DINOv2 backbone* — the same features already loaded here. Strongest option for extreme illumination and viewpoint change. | Heaviest; needs real GPU memory |
| **MASt3R** | Matches *and* reconstructs 3D. Removes the planar-homography assumption at its root, and gives terrain structure as a by-product. | Heaviest; different output contract (3D points, not just 2D matches) |
| **EfficientLoFTR** | Roughly the accuracy of LoFTR at a fraction of the cost. Best accuracy-per-compute of the dense family. | Less robust than RoMa at extremes |
| **LoFTR** | The well-understood baseline; abundant reference implementations. | Superseded on both speed and accuracy |
| **DKM** | RoMa's predecessor, still strong. | Use RoMa instead unless memory-bound |

Recommendation: **RoMa** as the accuracy target, **EfficientLoFTR** as the
practical default once resources allow. Keep SuperPoint + LightGlue as the
lightweight fallback — a dense matcher is wasteful on an easy 1:1 pair.

### Priority 2 — Better sparse detector (measured, not adopted)

**ALIKED was tried.** It ships inside the pinned LightGlue package and needed
only a config change (`cfg["lightglue_features"] = "aliked"`, already wired in
`src/matcher.py`). Result: inlier RMSE roughly halves on the Chandrayaan-2 pair
and Trek NAC pair (localisation genuinely improves), but on the hardest
cross-modal pair tested — a false-colour Clementine iron map against grey
optical imagery — its transform error was **13x worse** than SuperPoint's
(15.2 px vs 1.17 px) on far fewer candidate matches. Full numbers in
[BENCHMARKS.md §6c](BENCHMARKS.md#6c-aliked-vs-superpoint). Not adopted as the
default; available behind the same config key for further work, e.g. tuned per
pair kind (optical-to-optical vs spectral) rather than globally.

| Model | Status |
|---|---|
| ALIKED | **Tested — regresses on spectral cross-modal pairs, kept as an opt-in** |
| **DeDoDe** | Not tried — separately trained detector/descriptor, worth the same A/B before adopting |
| **XFeat** | Not tried — lightest option, the candidate for onboard/near-real-time operation |

LightGlue already accepts alternative feature types, so trying either of the
remaining two is the same one-line change ALIKED was. **Keep LightGlue** — it
remains an excellent matcher regardless of which detector feeds it.

If a lighter detector is revisited, benchmark it the same way ALIKED was: the
full dataset set including the Aristarchus spectral pair, not just the easy
optical cases — that is where ALIKED's regression only showed up.

### Priority 3 — Stronger semantic backbone

DINOv2 provides the cross-modal understanding that makes illumination
invariance work. Scaling it is a one-line change in `src/config.py`:

| Variant | Embedding dim | Note |
|---|---|---|
| `dinov2_vits14` (current) | 384 | Prototype profile |
| `dinov2_vitb14` | 768 | Already wired as the `"full"` profile |
| `dinov2_vitl14` / `dinov2_vitg14` | 1024 / 1536 | Best dense features in the family |
| **DINOv3** | — | Successor with improved dense correspondence; the natural target |
| **CroCo v2** | — | Pretrained by cross-view completion, i.e. trained *for* matching and stereo rather than adapted to it |

Note that adopting RoMa brings a stronger backbone implicitly, since it is
DINOv2-based — these two upgrades overlap.

### Priority 4 — Terrain and 3D

The planar-homography assumption is a real accuracy ceiling over crater walls
and central peaks ([§3.2](#32-terrain-aware-transforms)).

| Model | Role |
|---|---|
| **MASt3R / DUSt3R** | Pairwise 3D reconstruction — matching and terrain in one model |
| **Depth Anything V2** | Relative monocular depth; enough to detect and down-weight high-relief regions |
| **UniDepth** | Metric monocular depth where absolute scale is needed |

Existing LOLA and merged LOLA/Kaguya DEMs ([DATA.md](DATA.md)) are already
reachable through the same source as the imagery, so DEM-driven
orthorectification does not depend on a new model at all — only on plumbing.

### Priority 5 — Segmentation for feature-level matching

| Model | Role |
|---|---|
| **SAM 2** | Segment craters, boulders and rilles as objects |
| **Grounding DINO + SAM** | Text-promptable segmentation ("crater", "boulder") without training data |

Matching "this crater to that crater" is more robust than matching corner
patches, and produces correspondences a geologist can audit. The `sam_enabled`
flag already exists in the model profile as the hook.

### Priority 6 — Better uncertainty

MC Dropout is the crude option: it perturbs descriptors and measures spread.
Stronger alternatives:

- **Native matcher confidence.** LoFTR, RoMa and MASt3R emit calibrated
  per-match confidence directly — better grounded than post-hoc perturbation,
  and free.
- **Deep ensembles** — the reliable baseline for uncertainty, at N× inference.
- **Evidential deep learning** — single-pass uncertainty, no ensemble cost.

### What not to change

**LO-RANSAC stays.** Learned estimators (CLNet, NG-RANSAC) have not shown a
margin over `USAC_ACCURATE` that justifies losing the ability to explain why a
transform was accepted — and the acceptance gates depend on that
interpretability. Measurements in
[BENCHMARKS.md §6](BENCHMARKS.md#6-estimator-selection).

### Sequencing

1. Swap DINOv2 to a larger variant — one line, immediate gain.
2. Add EfficientLoFTR behind the same interface; select per pair by which
   yields better-distributed correspondences.
3. Adopt RoMa as the accuracy target once resources allow.
4. Bring in MASt3R when moving to terrain-aware transforms — it addresses
   matching and 3D together.

Each step is additive. `benchmark.py` measures the effect of every one against
the same ground truth, so a regression is visible immediately rather than
inferred.

---

## 1. Where the system actually loses accuracy

From [BENCHMARKS.md](BENCHMARKS.md), in order of contribution:

| Limitation | Cost | Addressed by |
|---|---|---|
| Cross-archive georeferencing disagreement | ~2.7 px | [Bundle adjustment](#33-multi-image-bundle-adjustment) — or accept it as the measurement |
| Scale gaps beyond ~3x | Total failure | [Dense matching](#23-dense-matching-loftr-class), [deeper hierarchy](#22-deeper-hierarchical-pyramid) |
| Planar homography over non-planar terrain | Grows with area and relief | [Terrain-aware models](#32-terrain-aware-transforms) |
| CLAHE is statistical, not photometric | Worst at extreme incidence angles | [Physical illumination model](#31-physically-grounded-illumination-correction) |
| Low-texture terrain yields few keypoints | Sparse, clustered tie-points | [Dense matching](#23-dense-matching-loftr-class), [segmentation priors](#42-segmentation-guided-matching) |
| Working resolution capped at 1024 px | Discards real detail | [Tiled full-resolution](#21-tiled-full-resolution-registration) |

The single largest term is not a defect the pipeline can fix — it is a real
offset between archives. That makes items 2–6 the ones worth engineering.

---

## 2. Near term

### 2.1 Tiled full-resolution registration

Inputs are downsampled to 1024 px. A real OHRC strip is tens of thousands of
pixels on a side, so this discards the detail that makes a 0.25 m sensor worth
flying.

Register on a grid of overlapping tiles at native resolution, then fuse the
per-tile transforms into a global model with a consistency constraint across
tile boundaries. Memory stays bounded by tile size rather than image size, so
this scales to arbitrarily large products.

*Success:* a full OHRC strip registered end to end with no accuracy loss versus
a hand-cropped patch, and per-tile residuals reported as a spatial map.

### 2.2 Deeper hierarchical pyramid

The current ladder is 256 → 512 → 1024. Extending both ends — coarser for
initial localisation, finer for the final lock — widens the tractable scale gap
beyond the present ~3x limit.

*Success:* the NAC-to-WAC pairing (64x gap) that currently fails registers
successfully.

### 2.3 Dense matching (LoFTR class)

SuperPoint is a *detector*: it only proposes matches where it finds corners.
Smooth mare terrain, dune fields and low-relief volcanic plains therefore yield
few, clustered tie-points — the Marius Hills dataset exists to demonstrate this.

Detector-free dense matchers (LoFTR, and successors such as ELoFTR and RoMa)
match across a regular grid using transformer attention and produce
correspondences in textureless regions where a detector finds nothing.

Run alongside SuperPoint rather than replacing it, selected by whichever
produces better-distributed correspondences — or fused.

*Success:* grid coverage above 0.9 on low-texture datasets; more uniform
tie-point distribution at equal or better ground-truth error.

### 2.4 Radiometric preprocessing beyond CLAHE

CLAHE equalises local contrast without modelling why the contrast exists.
Intermediate improvements before a full physical model: illumination-invariant
colour spaces, gradient-domain and phase-congruency representations, and
shadow-aware masking so RANSAC is not fed tie-points from cast shadows that
move between acquisitions.

*Success:* measurable improvement on a deliberately extreme incidence-angle
pair (for example LROC NAC at 68° versus 8°).

---

## 3. Medium term

### 3.1 Physically grounded illumination correction

Replace statistical contrast normalisation with a radiometric model: compute
true illumination geometry (solar incidence, emission and phase angles) from
spacecraft ephemeris and pointing, then invert a photometric function — Hapke
or Lommel-Seeliger — to recover intrinsic surface reflectance.

Registering reflectance rather than radiance removes the illumination variable
at its source instead of suppressing its symptoms. This also produces a
scientifically meaningful intermediate product in its own right.

Requires ingesting mission ephemeris and instrument pointing kernels alongside
the imagery.

*Success:* extreme Sun-angle pairs register with no CLAHE tuning, and the
recovered reflectance is consistent between two acquisitions of the same terrain
under different lighting.

### 3.2 Terrain-aware transforms

A homography describes a plane. Lunar terrain is not one, and the approximation
degrades with area and relief — crater walls and central peaks are exactly where
it is worst.

Progression:
1. **Piecewise homography** over a mesh with continuity constraints — a modest
   change that captures most of the benefit.
2. **Thin-plate spline / free-form deformation** for smooth non-rigid warps.
3. **DEM-driven orthorectification.** With a digital elevation model, project
   both images to a common surface before matching. LOLA and merged LOLA/Kaguya
   DEMs are already available through the same source as the imagery
   ([DATA.md](DATA.md)), so this is reachable now.

*Success:* residual error no longer correlates with local relief; error maps
flat across crater walls rather than peaking there.

### 3.3 Multi-image bundle adjustment

Registration is currently pairwise. Given many overlapping images, pairwise
transforms are individually optimal but mutually inconsistent — A→B composed
with B→C does not equal A→C.

Global bundle adjustment optimises all transforms jointly against all
correspondences, enforcing loop closure. This is also the principled way to
handle the cross-archive offset quantified in
[BENCHMARKS.md §5](BENCHMARKS.md#5-the-control-experiment): with enough
overlapping products, the systematic disagreement between two archives becomes
an estimable parameter rather than an error floor.

*Success:* loop-closure error near zero across a chain of three or more
products; a reported estimate of the LRO-to-Kaguya systematic offset.

### 3.4 Georeferenced output products — **partly shipped**

`src/geotiff_io.py` now emits GeoTIFF with the correct lunar CRS, tiled with
internal overviews, so a registered product opens directly in QGIS or ArcGIS on
the right patch of ground. Verified: exporting the Tycho pair and reading the
corner coordinates back reproduces the manifest bounding box to **0.0 m**.

Two CRS definitions are supported, both spherical per the IAU convention
(using an ellipsoid would silently shift every coordinate by tens of metres):

```
equirectangular  +proj=eqc  +lat_ts=0 +lat_0=0 +lon_0=0 +a=1737400 +b=1737400
south polar      +proj=stere +lat_0=-90 +lon_0=0 +k=1 +a=1737400 +b=1737400
```

The dashboard offers the export as a download whenever the reference declares a
geotransform — Trek patches carry a lat/lon bounding box, QuickMap patches carry
a projected origin and pixel size. A judge's own upload has neither, so no
button appears rather than a wrong one.

**Still to do:** PDS4-compliant output labels for archive submission, and
Cloud-Optimised GeoTIFF (COG) layout for streaming access.

*Success:* an output product loads in QGIS at the correct lunar coordinates
without manual georeferencing. **Met for GeoTIFF; PDS4 labels outstanding.**

### 3.5 Batch and service interfaces

A queue-driven batch mode for whole-archive processing, and a REST API so other
systems can submit pairs. The engine is already UI-independent
([ARCHITECTURE.md §2](ARCHITECTURE.md#2-system-overview)), so this is an
interface layer, not a rewrite.

*Success:* an archive of hundreds of products processed unattended, with a
machine-readable report per pair.

---

## 4. Long term

### 4.1 Learned lunar-specific descriptors

DINOv2 and SuperPoint are trained on terrestrial imagery. Lunar surfaces have
distinctive statistics — no atmosphere, no vegetation, extreme dynamic range,
dominated by impact morphology. Fine-tuning on lunar data, using
georeferenced archives to generate correspondences without manual labelling,
should yield descriptors better matched to the domain.

Self-supervised: the georeferencing *is* the label.

### 4.2 Segmentation-guided matching

Segment craters, boulders, rilles and ridges explicitly (SAM-class models), then
match at the level of identified features rather than raw keypoints. Matching
"this crater to that crater" is more robust than matching corner patches, and
yields interpretable correspondences a geologist can audit.

The `sam_enabled` flag already exists in the model profile as the hook for this.

### 4.3 Uncertainty-weighted fusion

MC Dropout currently reports confidence. The next step is to *use* it: weight
tie-points by confidence inside the estimator rather than treating every inlier
equally, and propagate registration uncertainty into downstream products so a
mosaic carries a per-pixel confidence layer.

### 4.4 Temporal change detection

Once registration is reliable, differencing co-registered acquisitions of the
same site across time reveals new impacts, mass wasting and surface change.
Registration accuracy sets the detection floor directly: sub-pixel registration
means metre-scale change detection.

This is where accurate registration stops being infrastructure and becomes
science output.

### 4.5 Onboard and near-real-time operation

Model distillation and quantisation to run registration close to acquisition
rather than after downlink, enabling autonomous targeting and adaptive
observation planning. The staged pyramid is naturally suited to a compute
budget: run coarse stages always, deeper stages when the budget allows.

---

## 5. Operational hardening

Practical items, independent of the science.

- **TLS termination.** The deployment currently serves plain HTTP; a reverse
  proxy with certificates is the next deployment change. See
  [DEPLOYMENT.md](DEPLOYMENT.md).
- **Automated regression testing.** `benchmark.py` produces machine-readable
  output; wiring it to CI with thresholds would catch accuracy regressions on
  every change.
- **Dependency lockfile.** DINOv2 and LightGlue are pinned to exact commits, but
  the remaining dependencies use range specifiers. A full lock would make builds
  bit-reproducible.
- **Structured logging and metrics.** Per-run records with timing and accuracy,
  for spotting drift across a large batch.
- **Result caching.** Identical inputs with identical settings should not
  recompute.

---

## 6. Research directions

Open questions this work surfaced that are worth pursuing.

**Quantifying inter-archive offsets systematically.** The control experiment
measured ~2.7 px between LRO and Kaguya at one site. Repeating it across many
sites would produce a *map* of archive disagreement — useful to anyone
combining these datasets, and publishable in its own right.

**Registration confidence as a science product.** If every co-registered product
carried calibrated per-pixel uncertainty, downstream analyses could propagate it
rather than assuming perfect alignment.

**Cross-modal limits.** Registering an iron-abundance map onto optical imagery
works at ~1.1 px. How far does this extend — thermal to optical? radar to
optical? Where does semantic correspondence break down entirely?

**Illumination-invariant representation learning.** Rather than correcting
illumination then matching, learn a representation in which illumination is
factored out by construction, trained on multi-illumination acquisitions of
identical terrain.

---

## 7. Explicitly not planned

Recording these avoids revisiting settled questions.

- **Cloud inference APIs.** The system runs fully offline after first setup.
  Sending lunar data to a third-party endpoint adds dependency and latency for
  no accuracy gain.
- **Replacing the classical estimator with a learned one.** LO-RANSAC is fast,
  interpretable and measurably accurate ([BENCHMARKS.md §6](BENCHMARKS.md#6-estimator-selection)).
  Learned estimators have not shown an advantage that justifies losing the
  ability to explain why a transform was accepted.
- **Dropping the synthetic control pair.** It contains no cross-archive
  georeferencing component, which makes it the only clean measure of the
  pipeline's own accuracy. It stays.
- **Bundling real Chandrayaan-2 products in the repository.** PRADAN's terms do
  not permit redistribution. The ingestion path is documented instead
  ([DATA.md §10](DATA.md#10-real-chandrayaan-2-data)).
