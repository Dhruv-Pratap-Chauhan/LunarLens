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

## What the problem statement asks for

SIH 2026 **PS 26166** (ISRO, Space Technology) — *"Multi-modal, Sun angle and
scale invariant image correspondence using Chandrayaan-2 optical images (OHRC,
TMC and IIRS)."*

> **Expected solution:** Generic software solution for finding correspondence
> between Chandrayaan-2 acquired optical images and Lunar reference images with
> a sub-pixel accuracy of source image maintaining uniform distribution across
> the images. Software and registered product with corresponding match points.
> Evaluation metric (eg. RMSE, inlier match count, inlier ratio, etc.)

| Required | Delivered |
|---|---|
| Chandrayaan-2 → **lunar reference** images | OHRC registered onto the LROC NAC Polar Average **Controlled** Mosaic — the reference the statement itself names |
| **Sub-pixel** accuracy | 0.42–0.54 px against ground truth on controlled pairs |
| **Uniform distribution** across the image | `distribution_coverage` reported on every run, and enforced as an acceptance gate in the dense path |
| Registered **product** with match points | GeoTIFF carrying the lunar CRS, plus tie-points and full report as JSON |
| Evaluation metric: **RMSE, inlier match count, inlier ratio** | All three, on every run, beside a threshold-independent ground-truth error |

Its three named challenges, and where each is answered:

| Challenge | Answer |
|---|---|
| **Illumination variation** — sun azimuth and elevation | CLAHE, and [dense area correlation](docs/ARCHITECTURE.md) where illumination defeats keypoints entirely |
| **Viewpoint variation** — shift, scale, rotation, perspective | Homography with degeneracy rejection; global 360° rotation search in the dense path |
| **Scale variation** — different altitudes and resolutions | Scale-bridging pyramid; sub-pixel to a 12× gap |

### Why a basemap, and not sensor-to-sensor

OHRC, TMC-2 and IIRS do not photograph the same ground at the same moment, so
they cannot be matched against each other directly. They do not need to be. Each
is registered independently onto one fixed **controlled basemap**, and once every
image knows its true position on that map, they share a coordinate system without
ever having been acquired together.

This works because the Moon does not change: a controlled mosaic built years ago
is still a valid reference today. It is also what the statement asks for in as
many words — *Chandrayaan-2 images against **lunar reference images***.

**Caveat, stated plainly:** each sensor is registered against the basemap
independently, so if two carry error *e* each, their error relative to one
another can reach *2e*. Solving all sensors simultaneously is bundle adjustment,
which is on the [roadmap](docs/ROADMAP.md) and not implemented.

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

### When features fail entirely: the lunar south pole

Chandrayaan-2 OHRC at 84.9°S is roughly half cast shadow at about one degree of
sun elevation. The LROC controlled polar basemap is an *average* over many
illuminations — albedo, almost no shading. Sparse keypoint matching does not
degrade on this pair, it stops working: **32 runs, 32 rejections**, across four
crops, two reference types, two resolutions and both matching modes, never
exceeding six geometrically consistent matches.

Dense area correlation registers **8 of 8** of the same pairs. Its accuracy is
bounded without any assumed ground truth, by registering against two
independent references — the NAC albedo mosaic and a hillshade rendered from
LOLA topography — and comparing the results: **median 3.7 m**, about one
reference pixel.

What that measured: the strip's nominal geolocation is displaced by a uniform
**1.34 km**, holding to ±32 m along 4.5 km of the strip. The PDS4 label records
`isda:reference_data_used = System` — predicted orbit and attitude, no ground
control. Correcting exactly that is what registration to a controlled basemap is
for. Full detail in [docs/BENCHMARKS.md §10](docs/BENCHMARKS.md).

---

## Bridging the sensor scale gap

The central difficulty in the Chandrayaan-2 brief is that the three payloads
differ in ground resolution by orders of magnitude — OHRC 0.25 m, TMC-2 5 m,
IIRS 80 m, which is 20×, 16×, and 320× end to end.

Two images can only be matched where they share spatial frequencies. A 0.5 m
feature exists in an OHRC frame and is *absent* from an IIRS pixel averaging
80 m of ground. LunarLens therefore recovers the scale ratio (from sensor
metadata, or by search), resamples to a common ground scale, then refines with
pre-warped passes so the matcher never faces more than a ~1:1 content gap.

Scale isolated as the only variable, against exact ground truth:

| Scale ratio | No bridging | **Scale bridging** | **+ sensor GSD** |
|---|---|---|---|
| 2× | 0.257 px | **0.065 px** | 0.074 px |
| 4× | 0.440 px | **0.085 px** | 0.092 px |
| 8× | 1.047 px | 0.532 px | **0.310 px** |
| 12× | 0.656 px | 0.332 px | **0.216 px** |

Sub-pixel throughout. The ceiling is set by source pixel count
(`≈ min(dimension) / 160`), not by the algorithm — so a full OHRC strip at
~12,000 px reaches roughly 75×, putting OHRC → TMC-2 comfortably in range,
while a small crop does not. OHRC → IIRS directly is unreachable at any
realistic frame size and is registered *through* TMC-2 instead.

## How it works

```
source (moving) ─┐
                 ├─▶ CLAHE ─▶ DINOv2 ─▶ SuperPoint ─▶ LightGlue ─▶ LO-RANSAC ─▶ H
reference (fixed)┘           semantic   keypoints     matching     + geometric
                     │       similarity                            acceptance gates
                     │                                                    │
                     │                            no transform accepted   │
                     └──▶ dense area correlation ◀────────────────────────┘
                          FFT rotation search → correlation-window tie-points
```

| Component | Role | Licence |
|---|---|---|
| **DINOv2 ViT-S/14** | Cross-modal semantic embeddings — recognises a crater regardless of lighting | Apache-2.0 |
| **SuperPoint** | Keypoint detection and description | MIT |
| **LightGlue** | Attention-based matching between keypoint sets | Apache-2.0 |
| **LO-RANSAC** (`USAC_ACCURATE`) | Geometric verification and outlier rejection | Apache-2.0 (OpenCV) |
| **MC Dropout** | Per-tie-point confidence from stochastic passes | — |
| **Dense area correlation** | Fallback for pairs with no repeatable keypoints — global rotation search, FFT correlation, correlation-window tie-points | Apache-2.0 (OpenCV) |
| **GDAL** (via rasterio) | GeoTIFF output with lunar CRS; windowed reads of 1 GB+ PDS4 products | MIT / BSD |

All models are open-source and run locally. No cloud APIs, no keys; fully
offline after first setup.

These are the *prototype* profile. The architecture keeps scale handling,
geometric verification, acceptance gates and reporting outside the matcher, so
a stronger model (RoMa, MASt3R, EfficientLoFTR, a larger DINOv2) is a new class
behind the same interface rather than a rewrite — see the
[model upgrade path](docs/ROADMAP.md#0-model-upgrade-path).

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

## Real Chandrayaan-2 data

Chandrayaan-2 products are ingested directly from ISRO PRADAN. `src/isro_pds4.py`
parses the PDS4 label, memory-maps the strip so a 1.2 GB array is never loaded
whole, and reads the geometry file that carries latitude and longitude per pixel.

Measured on a real OHRC acquisition over the lunar south pole (−84.93°, 25.10°),
registered against a 10× decimated copy of the same strip — the decimation ratio
ISRO itself ships as the browse product:

| | Result |
|---|---|
| Ground-truth error (transform accuracy) | **0.084 px** (max 0.14 px) |
| Tie-point reprojection RMSE | 0.88 px |
| Verified tie-points | 431 of 499 |
| Grid coverage | 100% |
| MC-Dropout confidence | 0.99 |
| Without scale bridging | 0.283 px |

The pair declares a 4× resolution gap through its sensor GSD, so the app
enables scale bridging for it automatically rather than expecting the operator
to know which box to tick.

PRADAN's terms forbid redistribution, so nothing built from these products is
committed or deployed; the app falls back to the public NASA/JAXA datasets when
they are absent. See [docs/DATA.md §10](docs/DATA.md#10-real-chandrayaan-2-data).

Near the pole a square patch of ground spans a 13:1 box in degrees, so both
products are resampled onto a local metric grid before matching — an
equirectangular frame stretches the terrain past recognition there.

## Reference data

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

## The web app

Live at **https://lunarlens.online**. A landing page tells the story of a
registration in 3D; the workspaces at `/app` run it. Three workspaces:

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
grid, a downloadable JSON report and, where the reference is georeferenced, a
GeoTIFF of the registered product.

---

## Quick start

### macOS / Linux
```bash
python3 -m venv venv && source venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
./start.sh                            # http://localhost:8000
```

### Windows (Automated Setup)
```cmd
start.bat
```
`start.bat` provides a zero-friction clone-and-run experience for Windows:
- Creates the `venv` and installs dependencies automatically.
- Installs PyTorch with **CUDA 12.8 (cu128)** for compatibility with the latest NVIDIA GPUs (including Blackwell).
- Verifies CUDA actually works by executing a test kernel matmul (not just checking driver presence). If the kernel fails, it safely falls back to a CPU installation.
- Warms the model caches (downloads DINOv2 weights) before launching the app, eliminating the 20-60s cold start for the first user.

### Headless execution

```bash
python benchmark.py --controls        # reproduce the accuracy tables
python run_demo.py                    # headless single pair
python -m src.fetch_lunar_data --list # available products and sites
python -m src.build_demo_data --force # rebuild datasets from source
```

**Optimization Note:** On CPU-only hosts, Monte Carlo Dropout is now disabled by default to save ~12 seconds per run. It remains active by default on CUDA/MPS devices.

The web app's structure, API and quality checks: [docs/WEB.md](docs/WEB.md).
Deployment, security posture and operations: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## Documentation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Every model, pipeline stage, parameter, data structure and design decision |
| [DATA.md](docs/DATA.md) | Data sources, provenance, ground-truth derivation, adding Chandrayaan-2 data |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | Methodology, full results, control experiment, estimator selection |
| [ROADMAP.md](docs/ROADMAP.md) | Where the system loses accuracy and what removes each limitation |
| [WEB.md](docs/WEB.md) | Web app: layout, API, the 3D landing story, quality checks |
| [DEPLOYMENT.md](docs/DEPLOYMENT.md) | Setup, VPS deployment, Docker, security, troubleshooting |

---

## Project layout

```
start.sh / start.bat        Launch the web app locally
benchmark.py                Accuracy benchmark against ground truth
run_demo.py                 Headless single-pair CLI
deploy.sh                   Deploy to the VPS (deploy/: systemd unit, nginx site)

server/                     FastAPI app: JSON API, job queue, static site
web/                        Landing page and workspaces (HTML, CSS, JS, Three.js)
tools/                      Asset bake (build_web_assets.py) and browser checks (webcheck/)

src/
  config.py                 Device, model profiles, thresholds, paths
  service.py                Workflow logic behind the web API (validation, ground truth, exports)
  pipeline.py               Six-stage orchestrator
  matcher.py                DINOv2 + SuperPoint + LightGlue
  geometric_verify.py       LO-RANSAC, degeneracy rejection, acceptance gates
  scale_pyramid.py          Scale-ratio recovery, common-GSD normalisation, refinement
  dense_align.py            Dense area correlation — the fallback when features fail
  hierarchical.py           Original coarse-to-fine (retained)
  uncertainty.py            Monte Carlo Dropout confidence
  preprocessing.py          CLAHE illumination normalisation
  registration.py           Warping, blending, false-colour overlay
  evaluation.py             Metrics and report assembly
  visualize.py              Correspondence rendering
  data_loader.py            Loading, normalisation, resizing
  fetch_lunar_data.py       NASA Trek WMTS client and product catalogue
  fetch_quickmap.py         LROC QuickMap polar client — NAC polar mosaic, LOLA topography
  geotiff_io.py             GeoTIFF output with lunar CRS; windowed GDAL reads of 1 GB+ products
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
