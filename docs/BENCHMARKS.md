# Benchmarks

Measured registration accuracy on real lunar spacecraft imagery, with the
methodology needed to reproduce and to interpret the numbers.

- [1. What is measured](#1-what-is-measured)
- [2. Reproducing](#2-reproducing)
- [3. Headline results](#3-headline-results)
- [4. Full results](#4-full-results)
- [5. The control experiment](#5-the-control-experiment)
- [6. Estimator selection](#6-estimator-selection)
- [6a. Scale-gap sweep](#6a-scale-gap-sweep)
- [6b. Real Chandrayaan-2 data](#6b-real-chandrayaan-2-data)
- [6c. ALIKED vs SuperPoint](#6c-aliked-vs-superpoint)
- [7. Effect of hierarchical matching](#7-effect-of-hierarchical-matching)
- [8. Effect of the RANSAC threshold](#8-effect-of-the-ransac-threshold)
- [8a. Does this meet the sub-pixel target?](#8a-does-this-meet-the-sub-pixel-target)
- [9. How to read these numbers](#9-how-to-read-these-numbers)

---

## 1. What is measured

Two error figures, and the distinction between them is the whole point.

**Inlier RMSE** — root-mean-square reprojection error of the verified
tie-points about the fitted model. Measures scatter of the surviving points. It
*moves with the RANSAC threshold*: tighten the threshold and it falls, because
loose points are excluded, not because the transform improved. It cannot detect
a transform that is confidently wrong.

**Ground-truth error** — distance between the recovered transform and the true
one, sampled on a 25x25 grid across the interior of the frame (12% margin
excluded). Threshold-independent. This is the number that reflects registration
accuracy, and it is the one to quote.

Ground truth is available for every bundled dataset because all products are
georeferenced to a common lunar grid; the derivation is in
[DATA.md §5](DATA.md#5-how-ground-truth-is-derived).

**Pair kinds.** Results are grouped by a distinction that turns out to dominate
everything else:

- **same-product** — source and reference cut from one archive. `H_truth` is
  complete, so the residual is pipeline error alone.
- **control** — same-product pairs constructed with *identical* geometry to a
  cross-mission dataset, isolating the mission variable (§5).
- **cross-mission** — source and reference from different archives. The residual
  additionally contains genuine georeferencing disagreement between them.

---

## 2. Reproducing

```bash
python benchmark.py --controls
python benchmark.py --sweep-only                      # scale-gap sweep only
python benchmark.py --controls --scale-sweep --json results.json
python benchmark.py --flat-only                       # skip hierarchical pass
python benchmark.py --dense --flat-only               # also run the dense estimator (§10)
```

Configuration for the run below — Apple M-series, MPS backend, `MODEL_SIZE =
"light"` (DINOv2 ViT-S/14, 1024 keypoints, 1024 px working resolution), RANSAC
threshold 3.0 px, MC Dropout disabled for timing consistency.

Datasets are fetched once and cached; the benchmark is deterministic apart from
sub-millisecond timing noise.

---

## 3. Headline results

22 runs across 9 datasets in two matching modes. **22/22 produced an accepted
transform** — no rejections, no degenerate matrices.

| Pair kind | Runs | Median GT RMSE | Best |
|---|---|---|---|
| **same-product** | 2 | **0.274 px** | 0.205 px |
| **control** | 4 | **0.497 px** | 0.447 px |
| cross-mission | 16 | 2.978 px | 1.107 px |

The pipeline is **sub-pixel** when ground truth is unambiguous. On
cross-mission pairs it settles at roughly 3 px — and §5 shows that this is not
pipeline error.

Those 22 runs all use sparse feature matching, which handles every bundled pair.
[§10](#10-dense-area-matching-at-the-lunar-south-pole) covers the case it cannot
handle at all — Chandrayaan-2 OHRC at 84.9 S against a controlled polar
basemap, where sparse matching is rejected **32 times out of 32** and dense area
correlation registers **8 of 8**, agreeing with an independent reference to a
median of 3.7 m.

---

## 4. Full results

Flat = single-pass matching. Hier = 3-stage coarse-to-fine.
`cand` = candidate matches from LightGlue, `inl` = geometrically verified
inliers, `cov` = fraction of the 4x4 grid occupied.

| Dataset | Mode | Kind | cand | inl | Inlier RMSE | **GT RMSE** | GT max | cov | s |
|---|---|---|---|---|---|---|---|---|---|
| mode1: Tycho Crater | flat | cross-mission | 326 | 261 | 1.497 | 3.173 | 4.321 | 0.69 | 2.8 |
| mode2: Kaguya Terrain Camera | flat | cross-mission | 218 | 97 | 1.701 | 2.821 | 3.290 | 0.62 | 1.7 |
| mode2: LOLA + Kaguya DEM | flat | cross-mission | 152 | 65 | 1.696 | 2.095 | 6.442 | 0.75 | 1.8 |
| mode2: Clementine UVVIS | flat | cross-mission | 212 | 41 | 1.891 | 2.389 | 7.831 | 0.81 | 1.1 |
| gallery: copernicus_kaguya_wac | flat | cross-mission | 337 | 140 | 1.624 | 5.947 | 18.695 | 0.69 | 2.0 |
| **gallery: apollo11_nac** | flat | **same-product** | 400 | 376 | 1.172 | **0.344** | 1.104 | 0.81 | 1.5 |
| gallery: aristarchus_feo_wac | flat | cross-mission | 227 | 60 | 1.913 | 1.123 | 2.437 | 0.88 | 1.2 |
| gallery: tycho_lola_wac | flat | cross-mission | 219 | 153 | 1.624 | 3.183 | 5.483 | 0.88 | 2.0 |
| gallery: marius_kaguya_wac | flat | cross-mission | 405 | 343 | 1.711 | 3.536 | 4.312 | 1.00 | 1.6 |
| **control: WAC → WAC** | flat | **control** | 460 | 447 | 0.957 | **0.480** | 0.687 | 0.69 | 1.7 |
| **control: Kaguya → Kaguya** | flat | **control** | 446 | 436 | 0.960 | **0.514** | 0.778 | 0.69 | 1.6 |
| mode1: Tycho Crater | hier | cross-mission | 339 | 267 | 1.523 | 3.233 | 6.302 | 0.69 | 3.5 |
| mode2: Kaguya Terrain Camera | hier | cross-mission | 182 | 102 | 1.746 | 2.664 | 3.921 | 0.75 | 2.9 |
| mode2: LOLA + Kaguya DEM | hier | cross-mission | 237 | 125 | 1.744 | **1.107** | 1.708 | 0.94 | 3.0 |
| mode2: Clementine UVVIS | hier | cross-mission | 209 | 48 | 1.577 | 2.511 | 5.557 | 0.75 | 2.9 |
| gallery: copernicus_kaguya_wac | hier | cross-mission | 360 | 192 | 1.579 | 3.831 | 6.770 | 0.69 | 3.9 |
| **gallery: apollo11_nac** | hier | **same-product** | 446 | 440 | 0.965 | **0.205** | 0.462 | 0.88 | 3.2 |
| gallery: aristarchus_feo_wac | hier | cross-mission | 214 | 60 | 1.857 | 1.238 | 3.619 | 1.00 | 3.5 |
| gallery: tycho_lola_wac | hier | cross-mission | 236 | 163 | 1.678 | 3.136 | 4.865 | 0.88 | 3.3 |
| gallery: marius_kaguya_wac | hier | cross-mission | 416 | 324 | 1.705 | 3.521 | 4.495 | 1.00 | 3.7 |
| **control: WAC → WAC** | hier | **control** | 488 | 476 | 0.798 | **0.447** | 0.733 | 0.69 | 3.3 |
| **control: Kaguya → Kaguya** | hier | **control** | 467 | 457 | 0.819 | **0.609** | 1.433 | 0.69 | 3.4 |

Note the two columns diverging: inlier RMSE sits in a narrow 0.8–1.9 px band
across *every* row, while ground-truth error ranges from 0.2 px to 5.9 px. Inlier
RMSE simply does not distinguish a near-perfect registration from a mediocre
one. That is the case for reporting both.

The `aristarchus_feo_wac` row deserves note: a Clementine iron-abundance map —
false-colour, 333 m/px, a different physical quantity entirely — registered onto
grey optical imagery at **1.12 px**, with 88–100% grid coverage. That is the
hardest modality gap in the set.

---

## 5. The control experiment

The cross-mission results cluster around 3 px while same-product results are
sub-pixel. Two explanations were possible: the pipeline degrades on cross-modal
input, or the archives genuinely disagree. These are distinguishable.

**Method.** Hold everything constant except the mission. Same site (Tycho), same
spans (2.3° source into 3.2° reference), same applied warp (−12°, 0.95x,
+16/−11 px, 0.25 tilt), same pipeline settings. Vary only whether source and
reference come from one archive or two.

**Result** (hierarchical mode):

| Pair | Inliers | GT RMSE | GT max |
|---|---|---|---|
| LRO WAC → LRO WAC | 476 | **0.447 px** | 0.733 px |
| Kaguya TC → Kaguya TC | 457 | **0.609 px** | 1.433 px |
| Kaguya TC → LRO WAC | 267 | **3.233 px** | 6.302 px |

Identical geometry, identical warp, identical settings. The only variable is
whether the two images come from the same mission — and the error rises by a
factor of six.

**Conclusion.** The pipeline recovers the transform to **0.45–0.61 px**. The
additional ~2.7 px on cross-mission pairs is *real georeferencing disagreement
between independently controlled archives*: LRO (2009–), Kaguya (2007–2009) and
Clementine (1994) were each tied to the lunar reference frame separately, with
different control networks and different epochs, and they do not agree
perfectly.

This reframes the result. The system is not failing to reach sub-pixel on real
data — it is **measuring a real offset between two space agencies' lunar
archives**, which is precisely the class of problem the registration brief
exists to solve. A ~3 px disagreement at 83 m/px is roughly 250 m on the
surface, a meaningful figure for anyone mosaicking products from both archives.

---

## 6. Estimator selection

`cv2.findHomography` estimator, chosen by measurement on the synthetic control
pair (662 candidates, 3 px threshold), scored against the known warp:

| Estimator | Inlier RMSE | **GT RMSE** | GT max | Time |
|---|---|---|---|---|
| `cv2.RANSAC` | 0.976 | 0.208 | 0.769 | ~1 ms |
| `cv2.USAC_MAGSAC` | 0.967 | 0.137 | 0.463 | ~2 ms |
| **`cv2.USAC_ACCURATE`** | 0.965 | **0.095** | **0.283** | ~2 ms |

`USAC_ACCURATE` (LO-RANSAC with SPRT) halves the ground-truth error against
plain RANSAC for about 1 ms. Inlier RMSE barely moves — again, it is not
measuring transform quality.

It is also far less threshold-sensitive. Plain RANSAC at a 1 px threshold
reports a *better* inlier RMSE (0.618) while its ground-truth error degrades to
1.48 px max — a case where the conventional metric actively misleads.

Set in `HOMOGRAPHY_METHOD`, `src/geometric_verify.py`.

---

## 6a. Scale-gap sweep

The core brief is correspondence across sensors whose resolutions differ by
orders of magnitude. This isolates scale as the *only* variable: the reference
is the source decimated by R, the source is rotated by a known 8°, so ground
truth is exact and nothing else changes between rows. Real Kaguya Terrain
Camera imagery over Copernicus, through the full pipeline.

```bash
python benchmark.py --sweep-only
```

Three configurations per ratio: **flat** (no scale bridge), **bridge** with the
ratio recovered by search, and **bridge +gsd** with the ratio supplied as sensor
metadata would supply it. Ground-truth RMSE in pixels.

**Source 1380 × 1380 px**

| Ratio | Reference | flat | bridge (search) | bridge (+gsd) |
|---|---|---|---|---|
| 2× | 690 px | 0.257 | **0.065** | 0.074 |
| 4× | 345 px | 0.440 | **0.085** | 0.092 |
| 8× | 172 px | 1.047 | 0.532 | **0.310** |
| 12× | 115 px | 0.656 | 0.332 | **0.216** |
| 16× | 86 px | rejected | rejected | rejected |
| 24×, 32× | 57, 43 px | rejected | rejected | rejected |

**Source 690 × 690 px**

| Ratio | Reference | flat | bridge (search) | bridge (+gsd) |
|---|---|---|---|---|
| 2× | 345 px | 0.355 | 0.070 | **0.068** |
| 4× | 172 px | 1.009 | 0.544 | **0.259** |
| 8× | 86 px | rejected | rejected | rejected |

Three results matter.

**The bridge beats no bridge at every ratio** — roughly 4× better at 2–4× and
2× better at 8–12×, while returning two to ten times as many inliers (at 12×,
23 inliers become 376).

**Sensor metadata is worth having.** Supplying the ratio rather than recovering
it makes little difference at small gaps but clearly helps at large ones: 8×
improves 0.532 → 0.310, 12× improves 0.332 → 0.216, and the 690 px source at 4×
improves 0.544 → 0.259. It is also faster, since the search is skipped. This is
why the pipeline accepts `source_gsd` and `reference_gsd`, and why a
Chandrayaan-2 product's own GSD is passed through.

**The ceiling is pixel-count, not algorithmic.** A 690 px source stops at 4×; a
1380 px source reaches 12×. The limit tracks

```
max_ratio  ~  min(source dimension) / 160
```

Extrapolating, a full OHRC strip at ~12,000 px reaches roughly 75×, placing
OHRC → TMC-2 (20×) comfortably in range — *provided the full strip is used
rather than a crop*. A 1024 px OHRC frame covers 256 m of ground; resampled to
IIRS's 80 m/px that is 3×3 pixels, and nothing remains to match. This is an
information limit, and it is why a three-sensor stack must be registered as a
chain (OHRC → TMC-2 → IIRS) rather than end to end.

Note that rejections here are *correct behaviour*: past the pixel limit the
acceptance gates decline rather than emitting a plausible-looking wrong
transform.

---

## 6b. Real Chandrayaan-2 data

A real OHRC acquisition from ISRO PRADAN, over the lunar south pole
(−84.93°, 25.10°), registered against a 10× decimated copy of the same strip —
the decimation ratio ISRO itself ships as the browse product. Ground truth is
that decimation composed with a documented 9° rotation, and is exact.

| Configuration | Inliers | Inlier RMSE | **GT RMSE** | Coverage |
|---|---|---|---|---|
| flat | 387 / 397 | 0.985 | 0.283 | 1.00 |
| bridge (search) | 495 / 498 | 0.657 | 0.104 | 1.00 |
| **bridge + sensor GSD** | 496 / 499 | 0.654 | **0.083** | 1.00 |

Sub-pixel on genuine Chandrayaan-2 imagery, with the full 4×4 grid covered.

**A rebasing subtlety worth recording.** Sensor GSD describes the images as
stored, but ingestion downsamples anything above `max_image_size` and matching
happens at the working resolution. Passing the stored ratio unrebased
over-normalises the source and makes the bridge perform *worse than no bridge*
— 0.826 px against 0.283 px. Rebasing by the ingestion factors, exactly as the
ground-truth matrix is rebased, gives the 0.083 px above.

**An honest negative.** OHRC against Kaguya TC at the same location was
**rejected** with four consistent matches. DINOv2 similarity held at 0.72–0.77,
so the terrain *is* recognised semantically; the failure is keypoint
correspondence under extreme polar illumination — the Kaguya frame is
shadow-dominated while the OHRC acquisition is evenly lit, and Kaguya must be
upsampled tenfold from 20 m/px. OHRC → TMC-2 should behave far better: same
mission, same epoch, comparable illumination. This is the clearest argument in
the whole benchmark for dense matching
([ROADMAP.md §0](ROADMAP.md#0-model-upgrade-path)).

---

## 7. Effect of hierarchical matching

Enabling 3-stage coarse-to-fine, by dataset (GT RMSE, px):

| Dataset | Flat | Hier | Change |
|---|---|---|---|
| mode2: LOLA + Kaguya DEM | 2.095 | **1.107** | −47% |
| gallery: copernicus_kaguya_wac | 5.947 | **3.831** | −36% |
| gallery: apollo11_nac | 0.344 | **0.205** | −40% |
| control: WAC → WAC | 0.480 | **0.447** | −7% |
| mode2: Kaguya Terrain Camera | 2.821 | 2.664 | −6% |
| mode2: Clementine UVVIS | 2.389 | 2.511 | +5% |
| mode1: Tycho Crater | 3.173 | 3.233 | +2% |
| gallery: aristarchus_feo_wac | 1.123 | 1.238 | +10% |

Hierarchical helps most where the scale gap or misalignment is largest, and is
roughly neutral elsewhere, at about double the runtime (1.5 s → 3.3 s typical).
It also consistently improves grid coverage — the LOLA case goes from 0.75 to
0.94 — because the pre-warped later stages find correspondences in regions the
single-pass matcher misses.

Off by default; worth enabling for large scale gaps or when coverage is poor.

---

## 8. Effect of the RANSAC threshold

On the synthetic control pair, showing why the threshold must not be tuned
against inlier RMSE:

| Estimator | Threshold | Inliers | Inlier RMSE | **GT RMSE** | GT max |
|---|---|---|---|---|---|
| RANSAC | 3.0 | 638 | 0.976 | 0.208 | 0.769 |
| RANSAC | 1.5 | 581 | 0.789 | 0.177 | 0.431 |
| RANSAC | 1.0 | 445 | 0.618 | 0.378 | 1.476 |
| USAC_ACCURATE | 3.0 | 638 | 0.965 | 0.095 | 0.283 |
| USAC_ACCURATE | 1.5 | 576 | 0.768 | 0.078 | 0.243 |
| USAC_ACCURATE | 1.0 | 451 | 0.605 | 0.074 | 0.177 |

With plain RANSAC, tightening from 1.5 to 1.0 px *improves* inlier RMSE
(0.789 → 0.618) while *degrading* true accuracy (0.177 → 0.378). Optimising the
visible metric makes the result worse. `USAC_ACCURATE` does not exhibit this,
which is a second reason it was chosen.

---

## 8a. Does this meet the sub-pixel target?

The brief calls for sub-pixel accuracy, conventionally stated as RMSE < 0.5 px.
Two different numbers can answer that, and they differ by an order of
magnitude, so the honest position needs both.

Measured on the real Chandrayaan-2 OHRC pair:

| Quantity | Value | Meets < 0.5 px |
|---|---|---|
| **Transform accuracy vs ground truth** | **0.07–0.09 px** | **yes** |
| Tie-point reprojection RMSE | 0.88 px | no |

On cross-mission Trek pairs tie-point RMSE runs 1.2–1.6 px, and the transform
error there is dominated by real archive disagreement (§5), not by the pipeline.

**Why the two differ by roughly 10×.** A single SuperPoint keypoint localises to
about 0.9 px. Fitting a transform to 431 of them averages that noise down by
roughly √431 ≈ 21. The recovered transform is therefore far more accurate than
any individual measurement that produced it. This is ordinary statistics, not a
reporting trick — but it does mean "RMSE" must be qualified.

**A flaw that was flattering these numbers.** The hierarchical path used to
report reprojection error from correspondences detected on the *pre-warped*
source. By the final refinement stage the two images are nearly identical, so
keypoints coincide and the residual collapses: one pair reported **5×10⁻⁵ px**
while its transform was genuinely 0.4 px from truth. Those correspondences are
self-consistent with the transform by construction and measure nothing. The
scale pyramid now takes a final independent pass over the *un-pre-warped* pair
and scores the transform against that. Reported RMSE rose (0.654 → 0.883 on the
Chandrayaan-2 pair) and became threshold-independent, which is what an honest
measurement looks like.

**What does not fix the gap** — both tested rather than assumed:

- *Tightening the RANSAC threshold.* After the fix, RMSE no longer moves with
  it. Before the fix it did, and on the Tycho pair a 0.75 px threshold produced
  a passing-looking 0.397 px while true error stayed at 3.3 px. That is metric
  gaming, and the ground-truth column is what exposes it.
- *Raising working resolution.* Swept 1024 → 2400 px with up to 4096 keypoints:
  RMSE moved 0.883 → 0.935 px, i.e. not resolution-limited.

**What would fix it.** Keypoint localisation is the binding constraint, so the
answer is a detector or matcher that localises better: ALIKED or DeDoDe in place
of SuperPoint, or a dense matcher (EfficientLoFTR, RoMa) which produces
sub-pixel correspondences natively. This is the top item in
[ROADMAP.md §0](ROADMAP.md#0-model-upgrade-path), and it is the same conclusion
the polar illumination failure points to.

**How to state the result.** Lead with ground-truth error, because that is what
registration accuracy means and it is threshold-independent: **0.084 px on real
Chandrayaan-2 data**. Report tie-point RMSE beside it and say plainly which is
which. If a reader requires tie-point RMSE below 0.5 px specifically, the
accurate answer today is "not with SuperPoint — here is the measured reason and
the fix", not a retuned threshold.

---

## 6c. ALIKED vs SuperPoint

ALIKED ships inside the pinned LightGlue package (`from lightglue import ALIKED`)
with its own pretrained LightGlue weights (`aliked_lightglue`), so trying it
needed no new dependency — a one-line config change
(`cfg["lightglue_features"] = "aliked"`, wired in `src/matcher.py`). It is a
plausible fix for the keypoint-localisation noise behind §8a's inlier-RMSE gap,
so it was measured rather than assumed.

```bash
python -c "
import src.config as C; C.MODELS['light']['lightglue_features']='aliked'
from src.pipeline import LunarRegistrationPipeline
LunarRegistrationPipeline()  # loads ALIKED + LightGlue(aliked) instead
"
```

| Dataset | Extractor | Inliers | Inlier RMSE | **GT RMSE** |
|---|---|---|---|---|
| Chandrayaan-2 OHRC | SuperPoint | 329 / 366 | 1.457 | 0.826 |
| Chandrayaan-2 OHRC | ALIKED | 632 / 636 | **0.632** | 0.835 |
| Trek Apollo 11 NAC | SuperPoint | 377 / 406 | 1.209 | **0.278** |
| Trek Apollo 11 NAC | ALIKED | 502 / 505 | **0.775** | 0.371 |
| Trek Tycho (cross-mission) | SuperPoint | 282 / 335 | 1.574 | **3.234** |
| Trek Tycho (cross-mission) | ALIKED | 199 / 259 | 1.636 | 4.009 |
| **Trek Aristarchus FeO (hardest)** | SuperPoint | 39 / 169 | 1.952 | **1.170** |
| **Trek Aristarchus FeO (hardest)** | ALIKED | 35 / 82 | 5.119 | **15.202** |

Two things, both reproduced twice before recording:

**ALIKED localises tighter.** Inlier RMSE roughly halves on the Chandrayaan-2
and NAC pairs (1.46 → 0.63 px, 1.21 → 0.78 px), with 1.5–1.9× more candidate
matches surviving to inlier status. This is the localisation improvement §8a
identified as the actual fix for the tie-point-RMSE gap, and on these two pairs
it delivers exactly that.

**It fails badly on the hardest cross-modal pair.** Aristarchus FeO is a
false-colour Clementine iron-abundance map against grey optical imagery — a
different physical quantity, not just different lighting. There ALIKED found
fewer than half the candidate matches SuperPoint did (82 vs 169) and its
transform was **13× further from ground truth** (15.2 px vs 1.17 px).
Tighter self-consistency among the keypoints ALIKED does find does not imply
those keypoints correspond correctly across the widest modality gap in the
benchmark — and SuperPoint+LightGlue is the far more extensively validated
pairing for exactly this kind of cross-domain matching.

**Verdict: not adopted as the default.** A localisation gain that costs
reliability on the hardest case is not a trade worth making right before a
demonstration, particularly since IIRS-analog spectral pairs are exactly what
Mode 2 exercises. `cfg["lightglue_features"]` accepts `"aliked"` for anyone who
wants to reproduce or extend this comparison; `"superpoint"` remains the
measured default.

**One supply-chain note if this changes.** LightGlue's ALIKED wrapper downloads
its checkpoint from `github.com/Shiaoming/ALIKED/raw/main/...` — a `main`-branch
reference, unpinned, even though the LightGlue package itself is pinned to a
commit. Adopting ALIKED for real would need that closed the same way DINOv2 and
LightGlue are pinned in `src/config.py` / `requirements.txt`.

---

## 9. How to read these numbers

**Quote ground-truth error, not inlier RMSE.** The former is threshold-independent
and reflects whether the transform is right. The latter is a scatter statistic
that a tighter threshold can always improve.

**Sub-pixel is achieved** — 0.205 to 0.609 px — whenever ground truth is
unambiguous, which is exactly the same-product and control cases.

**The ~3 px on cross-mission pairs is a measurement, not a miss.** §5 isolates
it: the pipeline contributes ~0.5 px, and the rest is real disagreement between
archives.

**Coverage matters alongside error.** A 0.5 px transform fitted to points
clustered in one corner will not hold across the frame. Coverage of 0.69–1.00
means tie-points are spread across most of the 4x4 grid, which is why maximum
ground-truth error stays close to the RMS.

**Every run was accepted.** With acceptance gates active (≥15 inliers, ≥10%
ratio, non-degenerate geometry), 22/22 runs produced a valid transform and none
required rejection — meaning the gates are not silently discarding good work.
Their value is shown by what they caught during development: before they
existed, four datasets returned "successful" registrations with ground-truth
errors between 725 and 46,000 px, from matrices fitted to 4–5 clustered points
that scored excellent inlier RMSE.

**Two defects these measurements exposed**, both invisible to the conventional
metric and worth recording:

1. *Degenerate homographies scored well.* A matrix fitted to four clustered
   points folds the image while achieving an excellent inlier RMSE, because the
   error is computed on the very points that defined it. Only ground-truth
   comparison revealed errors up to 46,000 px. Fixed by `validate_homography`.
2. *A floating-point epsilon silently destroyed images.* The normaliser tested
   `if img.max() > 1.0: img /= 255`; interpolation can push a float image's
   maximum to 1.0000001, which divided the image by 255 and left it near-black.
   SuperPoint returned zero keypoints and the pair was reported as
   *unregisterable* rather than *corrupted*. One dataset failed for this reason
   across every configuration until the cause was found. Fixed by
   `_to_unit_range`, after which acceptance went from 8/9 to **9/9**.

Both are the kind of failure that a metric measuring only its own inliers can
never surface, which is the argument for holding ground truth alongside it.

---

## 10. Dense area matching at the lunar south pole

The hardest case in the project, and the one the dense estimator
(`src/dense_align.py`, [ARCHITECTURE.md §5A](ARCHITECTURE.md)) was built for.

### 10.1 The pair

| | |
|---|---|
| Source | Chandrayaan-2 OHRC browse crop, `ch2_ohr_ncp_20260103T1005176450_d_img_d18`, 1200x1200 px at 2.64 m/px |
| Location | 84.7-85.1 S, 24-26 E — four crops spanning ~4.5 km of one strip |
| Reference | LROC NAC 1 m Polar Average Controlled Mosaic (`lnpole_avg`), and a hillshade rendered from LOLA topography (`qts_demstack`), both via `src/fetch_quickmap.py` |
| Frame | South polar stereographic, `+proj=stere +lat_0=-90 +a=1737400` |
| Scale gap | 1.34x |
| Rotation | ~180 degrees — the strip runs opposite to the basemap's grid north |

The georeferencing was verified by reassembling QuickMap's own on-screen view
from tiles and confirming it matches the live service pixel-for-pixel, so
nothing below rests on an assumed grid.

### 10.2 Sparse matching fails, completely

**32 runs, 32 rejections.** Four crops x two reference types x two reference
resolutions (3.55 and 1.78 m/px) x two matching modes. Candidate counts ran
6-48; geometrically consistent matches never exceeded **six**, against a
minimum of 15.

This is not a tuning failure. OHRC at 84.9 S is roughly half cast shadow at
about one degree of sun elevation, while the NAC polar product is an *average*
over many illuminations — it carries albedo and almost no shading. DINOv2 still
recognises the terrain; the detector simply does not fire in the same places.

Raising CLAHE (3, 5, 8), changing reference layer, and changing resolution were
all tried. None moved it.

### 10.3 Dense area correlation succeeds

Same pairs, same acceptance gates, through the full pipeline:

| Crop | Reference | Inliers | Inlier ratio | Tie-point RMSE | Coverage | Time |
|---|---|---|---|---|---|---|
| crop1 | NAC polar average | 194 | 0.99 | 0.940 px | 1.00 | 3.2 s |
| crop1 | LOLA hillshade | 184 | 1.00 | 0.770 px | 1.00 | 2.8 s |
| crop2 | NAC polar average | 196 | 1.00 | 0.905 px | 1.00 | 2.8 s |
| crop2 | LOLA hillshade | 174 | 0.99 | 1.019 px | 1.00 | 2.7 s |
| crop3 | NAC polar average | 130 | 0.99 | 0.952 px | 0.81 | 2.8 s |
| crop3 | LOLA hillshade | 93 | 0.99 | 0.831 px | 0.81 | 2.7 s |
| crop4 | NAC polar average | 173 | 0.94 | 1.341 px | 0.94 | 2.7 s |
| crop4 | LOLA hillshade | 170 | 0.98 | 1.183 px | 1.00 | 2.7 s |

**8/8, from 0/32.**

### 10.4 Accuracy without a trusted ground truth

There is no controlled truth for this pair — that is the whole problem, since
the OHRC geolocation is what is in question. Two checks avoid the circularity.

**Agreement between independent references.** The NAC mosaic measures albedo;
the hillshade is rendered from LOLA topography. Different instruments, different
physical quantities. Registering against each separately and comparing the two
recovered transforms bounds the error:

| Crop | Disagreement |
|---|---|
| crop1 | 0.77 px (2.7 m) |
| crop2 | 0.74 px (2.6 m) |
| crop3 | 1.23 px (4.4 m) |
| crop4 | 1.03 px (3.7 m) |

**Median 3.7 m**, roughly one reference pixel.

**Known-warp control.** Warping a reference by an exact homography, decimating
it, and registering it back measures the estimator with no archive in the loop:

| Rotation | Decimation | Inliers | Inlier RMSE | GT RMSE |
|---|---|---|---|---|
| -173 deg | 1.34x | 172 | 0.183 px | **0.494 px** |
| 0 deg | 1.34x | 196 | 0.171 px | **0.061 px** |
| 20 deg | 2.0x | 157 | 0.217 px | **0.546 px** |
| 90 deg | 4.0x | 196 | 0.558 px | 2.983 px |

Sub-pixel to 2x; 4x is where a 366 px normalised source starts to run out of
signal, the same pixel-count ceiling as §6a.

### 10.5 What this measured about the data

The recovered transforms say the strip's nominal geolocation is displaced by
about **1.34 km**, consistently along its length:

| Crop | Offset (east, north) |
|---|---|
| crop1 | (-337 m, +1293 m) |
| crop2 | (-355 m, +1286 m) |
| crop3 | (-337 m, +1303 m) |
| crop4 | (-320 m, +1325 m) |

Spread: ±18 m in x, ±32 m in y over 4.5 km of strip. That is a uniform bias, not
noise — consistent with the PDS4 label's `isda:reference_data_used = System`,
meaning predicted orbit and attitude with no ground control. Correcting exactly
this is what registration to a controlled basemap is for.

### 10.6 Where dense matching does *not* help

Run against the bundled datasets — pairs sparse matching already handles — the
dense estimator is clearly the weaker tool:

| Dataset | Sparse GT RMSE | Dense |
|---|---|---|
| gallery: tycho_lola_wac | 3.505 px | 3.278 px |
| gallery: aristarchus_feo_wac | 2.272 px | 8.021 px |
| mode1: Tycho Crater | 3.206 px | rejected |
| mode2: Terrain Camera (TC) | 2.806 px | rejected |
| mode2: LOLA + Kaguya merged DEM | 1.532 px | rejected |
| mode2: UVVIS multispectral | 2.383 px | rejected |
| gallery: copernicus_kaguya_wac | 4.508 px | rejected |
| gallery: apollo11_nac | 0.422 px | rejected |
| gallery: marius_kaguya_wac | 3.791 px | rejected |

This is why it is a **fallback**, not the default. It runs only when sparse
matching produces no accepted transform.

### 10.7 The gates that make the fallback safe

A fallback that returns a confident wrong answer is worse than one that
declines. Three dense-specific gates were added *because* measurement caught
false positives, and each is named after what it caught:

| Gate | Threshold | What it caught |
|---|---|---|
| Inlier ratio | 0.60 | UVVIS pair: 48% agreement, 127 px wrong |
| Tie-point RMSE | 2.0 px | same pair, 3.4 px scatter |
| Inlier coverage | 0.50 | LOLA+Kaguya pair: **80 inliers at 1.3 px scatter, 204 px wrong**, inliers occupying a quarter of the frame |

The third is the instructive one. Inlier count, inlier ratio and RMSE all looked
healthy; only the spatial distribution of the tie-points revealed a partial lock
onto the wrong ground. Correct dense fits in §10.3 score 0.81-1.00 coverage,
because the windows are laid out on a regular grid over the whole overlap.

**A second, larger instance of the same failure — and how it was confirmed.**
Fetching the basemap with too generous a footprint margin gives the matcher more
candidate ground, and the Moon is repetitive enough that something else can win.
Same product, same window, only the margin varied:

| Margin | Basemap | Tie-points | Where it says the source centre is | |
|---|---|---|---|---|
| 3.0 | 3.2 km | 194 | — | accepted, RMSE 0.324 px |
| 4.0 | 4.2 km | 196 | 85.1126 S, 25.9707 E | accepted, RMSE 0.277 px |
| 5.0 | 5.3 km | 77 | 85.2324 S, 25.8813 E | **rejected, coverage 38%** |

The two answers are **3644 m apart**. Fitting a homography to the 77 points
directly — bypassing the gate to see where they actually pointed — confirms they
were not merely sparse but *wrong*: a self-consistent fit to a different patch of
ground 3.6 km away.

This distinction was worth measuring rather than assuming. Sparse-but-correct and
confidently-wrong both present as "fewer tie-points, clustered", and only
comparing the recovered position against a known-good run separates them. The
mechanism claimed here — wider search admits a wrong lock — was originally
asserted without evidence; this is the evidence.

Note what did *not* catch it: 77 inliers is a healthy count, they agreed with
each other, and they fitted cleanly. Coverage was the only signal. A correct fit
spreads tie-points across the whole overlap because the ground matches
everywhere; a wrong lock can only match where something happens to resemble.

With all three active, the dense pass produces **no false positives** across the
bundled datasets while retaining 8/8 on the polar pairs.

### 10.8 Confirmed from the raw product, independently

Everything above was measured from the **browse** image — the 10x-decimated
preview ISRO ships beside the data. The pipeline now reads the Level-2 product
itself, which allows the whole result to be re-derived through a path sharing no
code with the first.

| | First measurement | Confirmation |
|---|---|---|
| Source | browse PNG, 1200 px @ 2.64 m/px | raw `.img`, 4096 px @ 0.257 m/px |
| Read via | `np.memmap` on the decimated preview | GDAL PDS4 driver, windowed, 20 ms |
| Reference | NAC mosaic + LOLA hillshade @ 3.55 m/px | NAC mosaic @ 1.776 m/px |
| Method | FFT correlation search over sun angles | full pipeline, dense fallback |
| **Result** | **1336 m** | **1334 m** |

Pushing the source window's centre through the recovered transform and into
projected metres:

```
product's own geometry says   85.0698 S  25.8585 E
registration says             85.1127 S  25.9710 E
correction                    1334 m   (east -306, north -1298)
```

Two independent paths agreeing to **2 m** on a 1.3 km correction. That is the
strongest evidence in this document, and it is worth more than either
measurement alone: the first could have been an artefact of the browse
decimation or of the correlation search, and the second could have been an
artefact of the dense estimator. Both being wrong by the same 2 m is not
plausible.

**A null result that measured nothing.** The obvious check — read the exported
GeoTIFF's centre coordinate and compare it with the nominal position — reports
0 m and looks like a clean pass. It is vacuous. The file is georeferenced to the
basemap patch, so its centre *is* the patch centre by construction and can only
ever be 0. The correction lives in where the warped source content sits inside
that frame, which is what the figure above measures. A check that cannot fail is
not a check.

### 10.9 Two bugs this exercise exposed

Both silent, both found only by measuring against something independent:

1. *Templates cut from an unrotated source.* Tie-point windows were taken from
   the source and searched for in the reference, but template correlation cannot
   see through rotation, and this pair sits at ~180 degrees. Every window failed
   at every window size, with correlations of 0.09-0.26 that looked like a weak
   signal rather than a bug. Warping the source into the reference frame first
   raised window correlations to 0.5-0.85 and tie-point counts from 0 to ~190.
2. *Raw correlation height used to choose scale.* Peak height is only comparable
   between surfaces built from the same number of samples, so the scale search
   always chose the smallest candidate — shrinking a 699 px source to 44 px and
   reporting a "correlation" of 1.65, which is not even a possible value.
   Replaced with a peak-to-sidelobe ratio, measured against each surface's own
   noise.

---
