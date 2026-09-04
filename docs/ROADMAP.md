# Roadmap

Where LunarLens goes next. Ordered by what the measurements say is limiting,
not by what is fashionable.

Nothing here is gated on particular hardware. Every item is a capability, and
each names the specific limitation it removes and how to tell whether it
worked.

- [1. Where the system actually loses accuracy](#1-where-the-system-actually-loses-accuracy)
- [2. Near term](#2-near-term)
- [3. Medium term](#3-medium-term)
- [4. Long term](#4-long-term)
- [5. Operational hardening](#5-operational-hardening)
- [6. Research directions](#6-research-directions)
- [7. Explicitly not planned](#7-explicitly-not-planned)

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

### 3.4 Georeferenced output products

Emit GeoTIFF with correct lunar CRS (IAU Moon 2000) rather than plain PNG, so
results open directly in QGIS, ArcGIS or ISIS. Add PDS4-compliant labels for
archive submission.

*Success:* an output product loads in QGIS at the correct lunar coordinates
without manual georeferencing.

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
  ([DATA.md §10](DATA.md#10-adding-real-chandrayaan-2-data)).
