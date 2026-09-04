# LunarLens

**Multi-modal lunar image registration with sub-pixel accuracy across Sun angle,
scale and viewpoint.**

Aligns imagery from different lunar instruments — different resolutions,
different modalities, different missions — onto a common reference grid, and
reports how accurate the result is against known ground truth.

Built for the Chandrayaan-2 payload set: OHRC (0.25 m panchromatic), TMC-2 (5 m
stereo) and IIRS (80 m hyperspectral).

---

## What it does

Two images of the same lunar terrain rarely line up. Spacecraft attitude jitter,
pointing and ephemeris error, differing viewing geometry, and — hardest of all —
different solar illumination mean that a crater photographed at a 68° Sun
incidence angle and the same crater at 8° look like different terrain to a
classical corner detector. At low Sun the image is shadow geometry; at high Sun
it is albedo.

LunarLens recovers the geometric transform between such images by matching on
*semantic* structure rather than raw intensity, verifies the result
geometrically, and refuses to answer when it cannot verify it.

---

## Results

Measured on real spacecraft imagery from LRO, Kaguya and Clementine, against
ground truth derived from georeferencing. Full methodology and per-dataset
tables in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Pair type | Median error vs ground truth | Best |
|---|---|---|
| Same-product | **0.274 px** | 0.205 px |
| Controlled same-archive | **0.497 px** | 0.447 px |
| Cross-mission | 2.978 px | 1.107 px |

22 of 22 benchmark runs produced an accepted transform.

### The cross-mission result is a measurement, not a miss

Holding site, framing, applied warp and every setting constant, and varying
*only* whether the two images come from the same archive:

| Pair | Error vs ground truth |
|---|---|
| LRO WAC → LRO WAC | **0.447 px** |
| Kaguya TC → Kaguya TC | **0.609 px** |
| Kaguya TC → LRO WAC | **3.233 px** |

The pipeline contributes ~0.5 px. The additional ~2.7 px is genuine
georeferencing disagreement between two independently controlled lunar archives
— LRO (2009–) and Kaguya (2007–2009) were each tied to the lunar reference frame
separately. At 83 m/px that is roughly 250 m on the surface, which matters to
anyone mosaicking products from both.

That disagreement is exactly the class of problem multi-sensor registration
exists to solve, and the system is measuring it.

---

## How it works

```
source (moving) ─┐
                 ├─▶ CLAHE ─▶ DINOv2 ─▶ SuperPoint ─▶ LightGlue ─▶ LO-RANSAC ─▶ H
reference (fixed)┘           semantic   keypoints     matching     + geometric
                             similarity                            acceptance gates
```

| Component | Role | Licence |
|---|---|---|
| **DINOv2 ViT-S/14** | Cross-modal semantic embeddings — recognises a crater regardless of lighting | Apache-2.0 |
| **SuperPoint** | Keypoint detection and description | MIT |
| **LightGlue** | Attention-based matching between keypoint sets | Apache-2.0 |
| **LO-RANSAC** (`USAC_ACCURATE`) | Geometric verification and outlier rejection | Apache-2.0 (OpenCV) |
| **MC Dropout** | Per-tie-point confidence from stochastic passes | — |

Optional 3-stage coarse-to-fine matching (256 → 512 → 1024 px) bridges large
scale gaps by pre-warping the source with each stage's estimate.

All models are open-source and run locally. No cloud APIs, no keys; fully
offline after first setup.

Full technical detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Two error metrics, always both

**Inlier RMSE** measures scatter of the surviving tie-points about the fitted
model. It moves with the RANSAC threshold — tighten it and the number falls
because points were excluded, not because the transform improved — and it cannot
detect a transform that is confidently wrong.

**Ground-truth error** measures the distance between the recovered transform and
the true one, sampled across the frame. Threshold-independent. This is the
number that reflects accuracy.

During development, four datasets returned "successful" registrations with
excellent inlier RMSE and ground-truth errors between 725 and 46,000 px —
degenerate matrices fitted to four or five clustered points. Geometric
acceptance gates now reject those, and the system reports *why* it declined
rather than emitting a plausible-looking wrong answer.

---

## Data

Every bundled image is genuine lunar spacecraft data from
[NASA Solar System Treks](https://trek.nasa.gov/moon/) — nothing is drawn or
invented. Because all products are georeferenced to one lunar grid, the true
transform between any two patches is known in closed form, which is what makes
ground-truth accuracy measurable on real imagery.

| Instrument | Mission | Agency | Resolution | Stands in for |
|---|---|---|---|---|
| LROC Narrow Angle Camera | LRO | NASA/ASU | 0.65 m/px | OHRC (0.25 m) |
| Kaguya Terrain Camera | Kaguya/SELENE | JAXA | 20.8 m/px | TMC-2 (5 m) |
| LROC Wide Angle Camera | LRO | NASA/ASU | 83 m/px | Reference basemap |
| Clementine UVVIS FeO / TiO₂ | Clementine | NASA/USGS | 333 m/px | IIRS (80 m) |
| LOLA + Kaguya merged DEM | LRO / Kaguya | NASA/JAXA | 20.8 m/px | Terrain context |

Sites include Tycho, Copernicus, Aristarchus, Marius Hills and Tranquility Base.

Provenance, licensing, the ground-truth derivation and how to add real
Chandrayaan-2 products: [docs/DATA.md](docs/DATA.md).

---

## The dashboard

Three workspaces:

**Quick demo** — one-click registration of Kaguya Terrain Camera imagery onto
the LRO WAC basemap at Tycho Crater, scored against ground truth.

**Multi-sensor fusion** — co-registers three genuinely different instruments
over Aristarchus Plateau (optical camera, laser-altimeter terrain model,
spectral mineral map) onto one grid, with per-sensor accuracy and a layer-toggle
fused product.

**Register any pair** — upload any two images, or pick from a gallery of
bundled real pairs. Inputs are validated; failures surface as guidance, never a
traceback.

Every result includes live six-stage progress, correspondence visualisation, a
draggable before/after slider, blend and false-colour overlays, a DINOv2
similarity heatmap, MC-Dropout confidence histogram, 4×4 tie-point distribution
grid, and a downloadable JSON report.

---

## Quick start

```bash
python3 -m venv venv && source venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
streamlit run app.py
```

First launch downloads model weights (~85 MB) and builds the real-imagery
datasets (~9 MB). Subsequent launches are immediate.

```bash
python benchmark.py --controls        # reproduce the accuracy tables
python run_demo.py                    # headless single pair
python -m src.fetch_lunar_data --list # available products and sites
python -m src.build_demo_data --force # rebuild datasets from source
```

Deployment, security posture and operations:
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## Documentation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Every model, pipeline stage, parameter, data structure and design decision |
| [DATA.md](docs/DATA.md) | Data sources, provenance, ground-truth derivation, adding Chandrayaan-2 data |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | Methodology, full results, control experiment, estimator selection |
| [ROADMAP.md](docs/ROADMAP.md) | Where the system loses accuracy and what removes each limitation |
| [DEPLOYMENT.md](docs/DEPLOYMENT.md) | Setup, VPS deployment, Docker, security, troubleshooting |

---

## Project layout

```
app.py                      Streamlit dashboard
benchmark.py                Accuracy benchmark against ground truth
run_demo.py                 Headless single-pair CLI
deploy.sh                   Mirror, install, warm up, restart

src/
  config.py                 Device, model profiles, thresholds, paths
  pipeline.py               Six-stage orchestrator
  matcher.py                DINOv2 + SuperPoint + LightGlue
  geometric_verify.py       LO-RANSAC, degeneracy rejection, acceptance gates
  hierarchical.py           3-stage coarse-to-fine matching
  uncertainty.py            Monte Carlo Dropout confidence
  preprocessing.py          CLAHE illumination normalisation
  registration.py           Warping, blending, false-colour overlay
  evaluation.py             Metrics and report assembly
  visualize.py              Correspondence and dashboard rendering
  data_loader.py            Loading, normalisation, resizing
  fetch_lunar_data.py       NASA Trek WMTS client and product catalogue
  build_demo_data.py        Dataset construction with georeferenced ground truth
  generate_sample_data.py   Synthetic control pair
  extract_pds_patch.py      Memory-mapped PDS4 .img reader

data/real/                  Real spacecraft imagery + manifest with ground truth
data/sample/                Synthetic control pair (regenerated on demand)
docs/                       Documentation
```

---

## Acknowledgements

Lunar imagery courtesy of NASA/GSFC/Arizona State University (LROC),
NASA/USGS (Clementine), and JAXA (Kaguya/SELENE), delivered via
[NASA Solar System Treks](https://trek.nasa.gov/moon/).

Models: [DINOv2](https://github.com/facebookresearch/dinov2) (Meta AI),
[LightGlue and SuperPoint](https://github.com/cvg/LightGlue) (CVG, ETH Zürich),
[OpenCV](https://opencv.org/).
