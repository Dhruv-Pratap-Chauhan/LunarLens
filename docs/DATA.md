# Data

Every image bundled with LunarLens is genuine lunar spacecraft data. Nothing in
the demo datasets is drawn or invented. This document records where each product
comes from, how it is fetched, how ground truth is derived, and how to add more.

- [1. Why real data](#1-why-real-data)
- [2. Source: NASA Solar System Treks](#2-source-nasa-solar-system-treks)
- [3. Product catalogue](#3-product-catalogue)
- [4. Named sites](#4-named-sites)
- [5. How ground truth is derived](#5-how-ground-truth-is-derived)
- [6. The bundled datasets](#6-the-bundled-datasets)
- [7. Fetching and rebuilding](#7-fetching-and-rebuilding)
- [8. Manifest format](#8-manifest-format)
- [9. The synthetic control pair](#9-the-synthetic-control-pair)
- [10. Adding real Chandrayaan-2 data](#10-adding-real-chandrayaan-2-data)
- [11. Licensing and attribution](#11-licensing-and-attribution)

---

## 1. Why real data

Procedurally generated crater fields are easy to register and easy to dismiss.
They contain exactly the structures the generator drew, with clean edges,
uniform noise and no atmosphere of real acquisition. A pipeline that works on
them proves very little.

Real spacecraft imagery brings the difficulties that matter: genuine sensor
noise, compression history, real illumination geometry, real terrain that is
smooth in places and cluttered in others, and — critically — *real
georeferencing disagreement between archives*, which turns out to be the most
interesting thing the system measures (see [BENCHMARKS.md](BENCHMARKS.md)).

A synthetic pair is retained, but only as an experimental control (§9).

---

## 2. Source: NASA Solar System Treks

**Moon Trek** (<https://trek.nasa.gov/moon/>) is NASA's lunar data portal. It
serves georeferenced raster products from multiple missions as OGC WMTS tiles
over plain HTTPS, with no authentication.

Two properties make it the right source here:

1. **Multiple instruments, one grid.** Products from LRO, Kaguya, Clementine
   and merged DEMs are all projected to the same lunar equirectangular
   coordinate system (IAU Moon 2000, `EPSG:104903`). A patch cut at a given
   latitude/longitude box has a *known* footprint in every product.
2. **Public and scriptable.** No login, no quota, stable URL scheme — so the
   dataset build is reproducible by anyone who clones the repository.

### Tile URL scheme

```
https://trek.nasa.gov/tiles/Moon/EQ/{layer}/1.0.0/default/default028mm/{z}/{row}/{col}.{ext}
```

Capabilities for any layer:

```
https://trek.nasa.gov/tiles/Moon/EQ/{layer}/1.0.0/WMTSCapabilities.xml
```

### Grid convention

Equirectangular, `default028mm` tile matrix set, 256 px tiles:

```
level z  ->  2^(z+1) columns x 2^z rows
world    ->  512 * 2^z  by  256 * 2^z  pixels covering 360 x 180 degrees

deg_per_pixel = 360 / (512 * 2^z)
col = floor((lon + 180) / (180 / 2^z))
row = floor((90  - lat) / (180 / 2^z))       # row 0 is the north edge
```

Ground sample distance at the equator, with a lunar radius of 1,737,400 m:

```
metres_per_pixel = deg_per_pixel * (pi / 180) * 1_737_400
```

Implemented in `src/fetch_lunar_data.py`. Tiles are cached under
`data/real/.tilecache/` (git-ignored) so a rebuild does not re-download.

---

## 3. Product catalogue

Every layer below was verified against its `WMTSCapabilities.xml`. Resolutions
are at the deepest zoom the service publishes.

| Key | Instrument | Mission | Agency | Kind | Max zoom | Best resolution | Coverage | Stands in for |
|---|---|---|---|---|---|---|---|---|
| `nac_apollo11` | LROC Narrow Angle Camera | Lunar Reconnaissance Orbiter | NASA/ASU | optical | 15 | **0.65 m/px** | Apollo 11 site | OHRC (0.25 m) |
| `nac_south_pole` | LROC Narrow Angle Camera | Lunar Reconnaissance Orbiter | NASA/ASU | optical | 12 | 5.21 m/px | South pole | OHRC (0.25 m) |
| `kaguya_tc` | Terrain Camera (TC) | Kaguya / SELENE | JAXA | optical | 10 | 20.82 m/px | Global | TMC-2 (5 m) |
| `wac_basemap` | LROC Wide Angle Camera | Lunar Reconnaissance Orbiter | NASA/ASU | optical | 8 | 83.29 m/px | Global | Reference basemap |
| `clementine_feo` | UVVIS multispectral camera | Clementine | NASA/USGS | spectral | 6 | 333.14 m/px | Global | IIRS (80 m) |
| `clementine_tio2` | UVVIS multispectral camera | Clementine | NASA/USGS | spectral | 6 | 333.14 m/px | Global | IIRS (80 m) |
| `lola_hillshade` | LOLA + Kaguya TC merged DEM | LRO / Kaguya | NASA/JAXA | topography | 10 | 20.82 m/px | 60°N–60°S | Terrain context |

### Layer identifiers

| Key | WMTS layer |
|---|---|
| `nac_apollo11` | `LRO_NAC_Apollo11_Mosaic_p` |
| `nac_south_pole` | `LRO_NAC_AvgMosaic_SPole855_1mp_EQ` |
| `kaguya_tc` | `Kaguya_TCortho_Mosaic_Global_4096ppd` |
| `wac_basemap` | `LRO_WAC_Mosaic_Global_303ppd_v02` |
| `clementine_feo` | `Clem_UVVIS_FeO_Clr_Global_152ppd` |
| `clementine_tio2` | `Clem_UVVIS_TiO2_Clr_Global_152ppd` |
| `lola_hillshade` | `LRO_LOLAKaguya_ClrHillshade_60N60S_512ppd` |

### Why these map onto Chandrayaan-2

The point is not that these *are* Chandrayaan-2 instruments — they are not —
but that they reproduce the same registration difficulties:

- **Resolution ladder spanning 500x** (0.65 m/px to 333 m/px) reproduces the
  OHRC-to-IIRS scale problem.
- **Genuinely different modalities.** An optical camera, a laser-altimeter
  terrain model and a spectral abundance map do not share intensity statistics.
  Registering a false-colour iron map onto grey optical imagery is a harder
  cross-modal problem than any optical-to-optical pair.
- **Different missions and epochs** — LRO (2009–), Kaguya (2007–2009),
  Clementine (1994) — which is where the real georeferencing offsets come from.

### Other verified layers, not currently used

Available on the same service should they become useful:
`Clem_UVVIS_Mosaic_Global_256ppd_v02`, `Clem_UVVIS_OpticalMaturity_Gray_Global_152ppd`,
`Lunar_Kaguya_MIMap_MineralDeconv_AbundanceSMFe_50N50S` (Kaguya Multiband Imager
mineral deconvolution), `LRO_LOLAKaguya_DEM_60N60S_512ppd`,
`LRO_WAC-GLD100_ClrShade_79S79N_256ppd`, `LRO_NAC_Apollo12/14/15/16_Mosaic_p`,
and ~900 `LRO_NAC_ClrConf_*` regional NAC mosaics at 1.5–4 m/px.

---

## 4. Named sites

Defined in `src/fetch_lunar_data.py::SITES`. Longitudes are east-positive.

| Key | Name | Latitude | Longitude | Why it is interesting |
|---|---|---|---|---|
| `copernicus` | Copernicus Crater | 9.62 | −20.08 | 93 km, terraced walls, central peaks |
| `tycho` | Tycho Crater | −43.31 | −11.36 | 85 km, the Moon's most prominent ray system |
| `aristarchus` | Aristarchus Plateau | 23.73 | −47.49 | Brightest large feature; strong mineral contrast |
| `apollo11` | Tranquility Base | 0.674 | 23.473 | First crewed landing site; sub-metre NAC coverage |
| `south_pole` | Lunar South Pole | −89.0 | 0.0 | Permanently shadowed; Chandrayaan-2/3 target |
| `marius` | Marius Hills | 13.10 | −56.50 | Volcanic domes; low relief, deliberately hard |

---

## 5. How ground truth is derived

This is the reason for using a georeferenced source, and it is what allows a
threshold-independent accuracy figure on real imagery.

### 5.1 The georeferenced transform

A patch's geographic footprint is known exactly. Mapping a source pixel to a
reference pixel is therefore closed-form:

```
source pixel  ->  lon/lat  ->  reference pixel
```

Expanding, for source bbox `s`, reference bbox `r`, source size `(Ws, Hs)` and
reference size `(Wr, Hr)`:

```
sx = (dlon_s / Ws) * Wr / dlon_r          tx = (s.lon_min - r.lon_min) * Wr / dlon_r
sy = (dlat_s / Hs) * Hr / dlat_r          ty = (r.lat_max - s.lat_max) * Hr / dlat_r

H_georef = [[sx, 0, tx],
            [0, sy, ty],
            [0,  0,  1]]
```

A pure scale-and-translation matrix, exact to machine precision.
`src/build_demo_data.py::georef_homography`.

### 5.2 The applied pointing error

Same-footprint patches are already aligned, so registering them would show no
visible "before" misalignment and would not exercise rotation. A documented
warp `W` is therefore applied to each source, standing in for spacecraft
attitude and pointing error:

```python
make_warp(w, h, rotation_deg, scale, shift_x, shift_y, tilt)
```

Rotation about the image centre, uniform scale, translation, and an optional
slight projective tilt (off-nadir viewing geometry). Every dataset's exact
parameters are recorded in the manifest under `applied_warp`.

### 5.3 Composition

`W` maps original source pixels to warped source pixels, so recovering the
original requires its inverse:

```
H_truth = H_georef @ inv(W)
```

This is the transform the pipeline must recover, known exactly.

### 5.4 What the residual contains

For a **same-product** pair, `H_truth` is the whole story and any residual is
pipeline error plus resampling loss. Measured: **0.2–0.6 px**.

For a **cross-mission** pair there is a further term. LRO, Kaguya and Clementine
products were each independently controlled to the lunar reference frame, and
they do not agree perfectly. `H_georef` assumes they do. The residual therefore
includes the genuine archive-to-archive offset. Measured: **2–4 px**.

That is not a defect in the measurement — it is the measurement working. See
[BENCHMARKS.md](BENCHMARKS.md) for the controlled experiment separating the two.

---

## 6. The bundled datasets

Built by `python -m src.build_demo_data` into `data/real/`.

### Quick Demo — Tycho Crater

| | Product | Resolution | Size |
|---|---|---|---|
| Source (moving) | Kaguya TC | 83 m/px | 838 x 837 |
| Reference (fixed) | LRO WAC | 83 m/px | 1165 x 1165 |

Applied warp: −12° rotation, 0.95x scale, +16/−11 px shift, 0.25 tilt.
The source covers a 2.3° box inside the reference's 3.2° box, so the pipeline
must localise it as well as orient it.

### Multi-Sensor Fusion — Aristarchus Plateau

Basemap: LRO WAC, 4.4° span, 167 m/px, 801 x 801.

| Key | Product | Stands in for | Resolution | Applied warp |
|---|---|---|---|---|
| `ohrc` | Kaguya TC | OHRC (0.25 m) | 83 m/px | +10°, 0.96x, −14/+9, tilt 0.2 |
| `tmc2` | LOLA + Kaguya DEM hillshade | TMC-2 (5 m) | 83 m/px | −8°, 1.03x, +12/+13 |
| `iirs` | Clementine UVVIS FeO | IIRS (80 m) | 333 m/px | +6°, 0.97x, −8/−6 |

Three distinct modalities over one site: optical, topographic, spectral.

### Gallery pairs

| Key | Pair | Character |
|---|---|---|
| `copernicus_kaguya_wac` | Kaguya TC → LRO WAC | Cross-mission optical, terraced crater |
| `apollo11_nac` | LROC NAC → LROC NAC | Same-product, 1.3 m/px, closest OHRC analogue |
| `aristarchus_feo_wac` | Clementine FeO → LRO WAC | Hardest modality gap: iron map onto optical |
| `tycho_lola_wac` | LOLA hillshade → LRO WAC | Laser topography onto camera imagery |
| `marius_kaguya_wac` | Kaguya TC → LRO WAC | Low-relief volcanic terrain, few sharp corners |

### Constraints learned from testing

Two limits shaped every span and zoom choice above:

- Patches below roughly **400 px** yield too few keypoints to verify. This is
  why Clementine patches must cover a wide area — the product is only served to
  zoom 6.
- Linear scale gaps beyond roughly **3x** defeat single-pass sparse matching.
  An early NAC-to-WAC pairing at a 64x gap failed outright and was replaced by
  the same-product NAC pair.

---

## 7. Fetching and rebuilding

```bash
# List every available product and site
python -m src.fetch_lunar_data --list

# Fetch one arbitrary patch
python -m src.fetch_lunar_data --product kaguya_tc --site copernicus --span 2.0

# Build all demo datasets (cached; no-op if already present)
python -m src.build_demo_data

# Force a full re-download and rebuild
python -m src.build_demo_data --force
```

The dashboard calls `build()` at startup, so a fresh clone populates itself on
first run provided the machine can reach `trek.nasa.gov`. If it cannot, the app
starts anyway and falls back to the synthetic control pair with a visible
warning.

`fetch_patch()` reduces zoom automatically when a requested span would exceed
`max_px` (default 1400), so a wide span never assembles thousands of tiles.

### Adding a new site or product

Add an entry to `SITES` or `PRODUCTS` in `src/fetch_lunar_data.py`. For a new
product, verify it first:

```bash
curl -s "https://trek.nasa.gov/tiles/Moon/EQ/<LAYER>/1.0.0/WMTSCapabilities.xml" \
  | grep -oE "<ows:Identifier>[0-9]+</ows:Identifier>" | tail -1   # max zoom
```

Record `ext` (`png` or `jpg` — the capabilities document states which),
`max_zoom`, and the instrument metadata. Then add a dataset definition in
`src/build_demo_data.py` and rebuild.

---

## 8. Manifest format

`data/real/manifest.json` is the contract between the data build and the app.

```jsonc
{
  "_about":  "provenance statement",
  "_source": "https://trek.nasa.gov/moon/",
  "_files":  ["...relative image paths..."],   // used to detect an incomplete build

  "mode1": {
    "source_image":      "mode1_tycho_source.png",
    "reference_image":   "mode1_tycho_reference.png",
    "source":            { /* full patch metadata, see below */ },
    "reference":         { /* ... */ },
    "applied_warp":      { "rotation_deg": -12.0, "scale": 0.95, ... },
    "H_truth":           [[...], [...], [...]],   // 3x3, source -> reference
    "source_size_px":    [838, 837],
    "reference_size_px": [1165, 1165],
    "scale_ratio":       1.0,
    "site":              "Tycho Crater",
    "site_description":  "..."
  },

  "mode2": {
    "site": "...", "basemap_image": "...", "basemap": { /* metadata */ },
    "sensors": {
      "ohrc": { "image": "...", "label": "...", "analog": "OHRC (0.25 m)",
                "meta": { /* metadata */ }, "applied_warp": {...},
                "H_truth": [...], "size_px": [w, h] }
    }
  },

  "gallery": [ { "key": "...", "name": "...", "description": "...", ... } ]
}
```

Patch metadata, attached to every image:

```jsonc
{
  "product_key": "kaguya_tc",
  "layer": "Kaguya_TCortho_Mosaic_Global_4096ppd",
  "instrument": "Terrain Camera (TC)",
  "mission": "Kaguya / SELENE",
  "agency": "JAXA",
  "kind": "optical",
  "chandrayaan2_analog": "TMC-2 (5 m)",
  "note": "...",
  "zoom": 8,
  "resolution_m_per_px": 83.286,
  "bbox_deg":   { "lon_min": ..., "lon_max": ..., "lat_min": ..., "lat_max": ... },
  "center_deg": { "lat": ..., "lon": ... },
  "span_deg": 2.3,
  "size_px": [838, 837],
  "tiles_returned": "20/20",
  "source_url_template": "https://trek.nasa.gov/tiles/...",
  "credit": "JAXA — Kaguya / SELENE / Terrain Camera (TC), via NASA Solar System Treks (public domain)"
}
```

`H_truth` is always defined on the **saved image** dimensions. The pipeline
downsamples large inputs, so it must be rebased before comparison — see
[ARCHITECTURE.md §7.3](ARCHITECTURE.md#73-rebasing-ground-truth).

---

## 9. The synthetic control pair

`src/generate_sample_data.py` builds an 800 x 800 procedural crater field and a
warped copy: 18.5° rotation, 0.88x scale, +35/−20 px shift, projective tilt, and
a 45° Sun-azimuth illumination change simulated as a directional brightness
gradient. Fixed seed, so it is identical on every machine.

It is retained for one reason: it has **no cross-mission georeferencing
component**. Any error measured on it is pipeline error alone, which makes it
the reference point for interpreting the real-data numbers. It appears in the
Mode 3 gallery labelled "Control".

Output is git-ignored and regenerated on demand.

---

## 10. Adding real Chandrayaan-2 data

Actual Chandrayaan-2 products are not bundled, because ISRO's PRADAN portal
(<https://pradan.issdc.gov.in/ch2/>) requires registration and its terms do not
permit redistribution. Nothing in the pipeline is specific to the Trek
datasets — real OHRC, TMC-2 and IIRS products drop straight in.

### Route 1 — Upload through the dashboard

Register any pair in the **Register Any Pair** workspace. No ground truth is
available for arbitrary uploads, so the report shows inlier RMSE, tie-point
counts and coverage but omits ground-truth error.

### Route 2 — Add as a bundled dataset

Place the images in `data/real/`, add an entry to `GALLERY` in
`src/build_demo_data.py`, and supply a `H_truth` if one is known.

### Route 3 — Raw PDS4 archives

`src/extract_pds_patch.py` memory-maps a multi-gigabyte uncompressed PDS4
`.img` file and extracts a tile without loading the whole array into RAM:

```python
from src.extract_pds_patch import extract_patch_from_img
extract_patch_from_img("ohrc_strip.img", lines=101075, samples=12000,
                       crop_center_y=50000, crop_center_x=6000,
                       crop_size=1024, output_png="ohrc_patch.png")
```

`lines` and `samples` come from the accompanying PDS4 XML label. A PRADAN
download contains `data/`, `browse/` and `miscellaneous/` folders; the label is
in `data/` beside the `.img`.

---

## 11. Licensing and attribution

| Product | Provider | Status |
|---|---|---|
| LROC NAC / WAC | NASA / Arizona State University | Public domain (NASA data) |
| Clementine UVVIS | NASA / USGS | Public domain (NASA data) |
| Kaguya Terrain Camera | JAXA | Public domain for research; credit JAXA |
| LOLA + Kaguya merged DEM | NASA / JAXA | Public domain (NASA data) |
| Delivery | NASA Solar System Treks | Public NASA service |

NASA does not require permission for its imagery but does ask for
acknowledgement. Every image in the manifest carries a `credit` string; the
dashboard displays instrument and mission for each product on screen.

Suggested acknowledgement:

> Lunar imagery courtesy of NASA/GSFC/Arizona State University (LROC),
> NASA/USGS (Clementine), and JAXA (Kaguya/SELENE), delivered via NASA Solar
> System Treks.

Software licences: DINOv2 Apache-2.0, SuperPoint MIT, LightGlue Apache-2.0,
OpenCV Apache-2.0, PyTorch BSD-3-Clause.
