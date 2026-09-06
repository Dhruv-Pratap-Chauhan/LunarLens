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
- [10. Real Chandrayaan-2 data](#10-real-chandrayaan-2-data)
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

## 10. Real Chandrayaan-2 data

Chandrayaan-2 products are ingested directly. They are **not** bundled: ISRO's
PRADAN portal requires registration and its terms do not permit redistribution,
so anything built from them is written to `data/real/isro/`, which is
git-ignored and never deployed. When no product is present the application
falls back to the public NASA/JAXA datasets, so a clone still runs.

### 10.1 What a PRADAN download contains

```
ch2_ohr_ncp_<timestamp>_d_img_d18/
  data/calibrated/<date>/<product>.img     raw uncompressed array (1.21 GB for OHRC)
  data/calibrated/<date>/<product>.xml     PDS4 label: dimensions, dtype, offset
  browse/calibrated/<date>/<product>.png   decimated quick-look of the same strip
  geometry/calibrated/<date>/<product>.csv Longitude,Latitude,Pixel,Scan
  miscellaneous/...                        orbit and attitude products
```

The **geometry CSV** is the important one. It carries latitude and longitude on
a grid of pixel positions, which is what ties a patch to a georeferenced
basemap and makes ground-truth accuracy measurable on ISRO data.

The reference OHRC product used during development:

| Property | Value |
|---|---|
| Array | 101,075 lines x 12,000 samples, unsigned byte, 1.21 GB |
| Ground extent | 25.3 km along-track x 3.0 km cross-track at 0.25 m/px |
| Browse image | 1200 x 10,107 — a 10x decimation of the strip |
| Geometry | 122,452 control points |
| Footprint | lon 22.79-27.75, lat -85.33 to -84.52 |
| Location | Lunar south pole — the Chandrayaan-2 target region |

### 10.2 Using it

```bash
export LUNARLENS_ISRO_DIR=/path/to/pradan/downloads   # optional
python -m src.isro_pds4 <product_dir>                 # inspect a product
python -m src.build_isro_data --force                 # build the datasets
```

`src/build_isro_data.py` also scans the usual download locations for `ch2_*`
directories, so an unpacked download is normally found without configuration.
Whatever it builds takes precedence over the NASA/JAXA stand-ins in the
dashboard.

`src/isro_pds4.py` parses the PDS4 label, memory-maps the array so a
multi-gigabyte strip is never loaded whole, reads the geometry CSV, and
reprojects a product onto a local metric grid.

### 10.3 Why a local metric grid is required

The Chandrayaan-2 products sit at about -85 degrees latitude. There a degree of
longitude is roughly 2.6 km while a degree of latitude is 30.3 km, so a patch
of ground that is nearly square — 3.6 km by 3.1 km — spans **1.36 by 0.10
degrees**, a 13:1 box. Any equirectangular tile covering it is stretched by the
same factor, local appearance no longer corresponds, and matching fails however
good the matcher is.

Both products are therefore resampled onto a north-up tangent-plane grid in
metres (`fetch_lunar_data.local_metric_frame`,
`isro_pds4.reproject_to_frame`) before matching, where ground distances are
isotropic. The pushbroom mapping is not a closed-form projection, so lon/lat to
pixel is fitted as a quadratic surface over the control points rather than
assumed.

### 10.4 What is built

**`ohrc_scale`** — an OHRC patch against a 10x decimated copy of the same
acquisition. The ratio is the mission's own, since ISRO ships exactly that
decimation as the browse product; ground truth is the decimation composed with
a documented rotation, and is exact. This drives **Quick Demo**.

Measured on the reference product: **0.083 px ground-truth error**, 496 of 499
matches verified, full 4x4 grid coverage, when the scale ratio is supplied from
sensor GSD. Without the scale bridge the same pair gives 0.283 px.

**`ohrc_to_tmc2`, `tmc2_to_iirs`** — cross-sensor pairs, built automatically
whenever products covering the same ground are present. Both are placed on one
local metric grid, so the residual is the georeferencing disagreement between
the two payloads.

### 10.5 Which pairings are reachable

From the pixel-count limit in
[ARCHITECTURE.md §5.4](ARCHITECTURE.md#54-the-pixel-count-limit):

| Pair | Ratio | Status |
|---|---|---|
| OHRC to TMC-2 | 20x | Reachable **with a full strip** (12,000 px supports ~75x) |
| TMC-2 to IIRS | 16x | Reachable |
| OHRC to IIRS | 320x | **Not reachable** — chain through TMC-2 |
| OHRC to Kaguya TC | 80x | Attempted and rejected — see below |

OHRC to Kaguya TC was tested at the south pole and failed with only four
consistent matches, despite a DINOv2 similarity of 0.72-0.77 showing the model
does recognise the terrain. The cause is illumination: at that latitude the
Kaguya frame is dominated by deep shadow while the OHRC acquisition is evenly
lit, and Kaguya must be upsampled tenfold from 20 m/px. OHRC to TMC-2 should
behave far better — same mission, same epoch, comparable illumination.

### 10.6 Choosing products to download

- **Take the full strip, not a crop.** The reachable scale ratio is bounded by
  source pixel count; a 1024 px OHRC frame covers 256 m, which is 3x3 pixels at
  IIRS resolution.
- **Start from OHRC.** It is a targeted instrument with sparse coverage, so it
  constrains where an overlapping set exists. Find an OHRC product, then look
  for TMC-2 and IIRS covering the same ground.
- **Browse PNGs are a valid fast path.** Each browse covers its own product's
  footprint, so the effective ratio between an OHRC browse and a TMC-2 browse
  is far smaller than 20x and registers readily.

### 10.7 Raw PDS4 access

For direct use of the array outside the builders:

```python
from src.isro_pds4 import find_product, parse_label, read_patch, Geometry
parts = find_product("ch2_ohr_ncp_..._d_img_d18")
label = parse_label(parts["label"])          # 101075 x 12000, UnsignedByte
patch, window = read_patch(parts["img"], label, line0=48000, samp0=3000,
                           height=6000, width=6000)
geom = Geometry(parts["geometry"])           # lon/lat control points
```

---

## 10a. Polar reference data: LROC QuickMap

`src/fetch_quickmap.py`. Moon Trek's equirectangular grid is unusable above
about 80 degrees latitude — a square patch of ground spans a wildly elongated
box in degrees, and the products that matter at the pole are not published on
that grid at all. LROC QuickMap serves the same region on a **south polar
stereographic** grid, which is the projection the polar products are built in.

This is the only route in the project to a controlled polar basemap, and it is
what makes the Chandrayaan-2 south-polar registration in
[BENCHMARKS.md §10](BENCHMARKS.md) possible.

### Layers

| Key | Layer | Kind | Native | Units |
|---|---|---|---|---|
| `nac_polar` | LROC NAC 1 m Polar Average Controlled Mosaic (`lnpole_avg`) | optical | 1 m | reflectance |
| `lola_dem` | LOLA / stacked terrain elevation (`qts_demstack`) | topography | 5 m | metres |
| `lola_slope` | LOLA / stacked terrain slope (`qts_demstack_slope`) | topography | 5 m | degrees |

`nac_polar` is a USGS-controlled mosaic — the reference frame a Chandrayaan-2
polar strip has to be brought into. Because it averages many acquisitions it
carries albedo but almost no shading, which is precisely why sparse feature
matching fails against a single grazing-lit frame.

`lola_dem` returns **real elevations in metres**, so a hillshade can be rendered
at any sun angle (`fetch_quickmap.hillshade`). Under grazing polar illumination
the signal an OHRC frame shares with a basemap is the terrain rather than the
albedo, which makes a synthetic hillshade a *better* reference than a real image.

### Grid convention

```
projection   +proj=stere +lat_0=-90 +lon_0=0 +k=1 +a=1737400 +b=1737400
grid extent  -931070 .. +931070 metres on both axes
level z      2^z x 2^z tiles of 256 px
resolution   2 * 931070 / (2^z * 256) metres per pixel
col = floor((x + 931070) / span)
row = floor((931070 - y) / span)        # row 0 is the +y (grid north) edge
```

| z | m/px | z | m/px |
|---|---|---|---|
| 10 | 7.104 | 13 | 0.888 |
| 11 | 3.552 | 14 | 0.444 |
| 12 | 1.776 | | |

This grid was derived from the service's own layer catalogue and then
**verified**: reassembling QuickMap's on-screen view from tiles reproduces the
live service pixel-for-pixel. Nothing downstream rests on an assumed grid.

### Tile format

Tiles are requested as `.flt`: a 9-byte header (width and height as big-endian
`uint32`, then a type byte) followed by 256x256 little-endian `float32`. That
yields raw reflectance and raw elevation rather than a palette-rendered image,
so no display stretch is baked into the data. Absent tiles are cached as empty
so a sparse region is not re-requested.

### Usage

```bash
# List layers and zoom levels
python -m src.fetch_quickmap --list

# A 4.3 km NAC polar patch at the Chandrayaan-2 target
python -m src.fetch_quickmap --lat -85.07 --lon 25.86 --size 4300 --zoom 12

# The same ground as a hillshade at a chosen sun angle
python -m src.fetch_quickmap --layer lola_dem --lat -85.07 --lon 25.86 \
    --size 4300 --zoom 11 --sun-azimuth 0 --sun-altitude 5
```

```python
from src.fetch_quickmap import fetch_at_lonlat, hillshade, to_u8

patch = fetch_at_lonlat("nac_polar", -85.07, 25.86, size_m=4300, zoom=12)
image = to_u8(patch["array"])
# (x0, y1, res_m) is a complete geotransform: pixel (j, i) -> projected metres
x, y = patch["x0"] + j * patch["res_m"], patch["y1"] - i * patch["res_m"]
```

### Licensing

LROC NAC products are NASA/GSFC/Arizona State University, public domain, as with
the Moon Trek products. The controlled polar mosaic is credited to the USGS
(Archinal et al., LPSC 2023, abstract #2333). QuickMap is operated by Intuitive
Machines / Applied Coherent Technology; it is a public, unauthenticated service,
and this client caches tiles locally rather than re-requesting them.

---

## 10b. Reading large products with GDAL

A full Chandrayaan-2 OHRC strip is **12000 x 101075 uint8 — 1.21 GB**, and TMC-2
strips are comparable. Neither fits comfortably in memory on the prototype's
8 GB target, and neither should need to.

Two paths exist, deliberately:

| Path | Module | Dependency | Use when |
|---|---|---|---|
| `np.memmap` on the raw `.img` | `src/isro_pds4.py` | none | Default. Works anywhere, no install. |
| GDAL PDS4 driver on the `.xml` label | `src/geotiff_io.py` | rasterio | You also want the label's georeferencing, ISIS3 cubes, or GeoTIFF output |

Pass GDAL the **label**, not the `.img`. The label carries the array shape,
storage type and band layout; the driver follows it to the detached data file.

```python
from src.geotiff_io import probe, read_planetary

probe("ch2_ohr_ncp_..._d_img_d18.xml")
# {'driver': 'PDS4', 'width': 12000, 'height': 101075,
#  'dtype': 'uint8', 'megapixels': 1212.9}

patch = read_planetary("ch2_ohr_ncp_..._d_img_d18.xml",
                       line0=25260, samp0=0, height=1200, width=1200)
# reads ~1.4 MB, not 1.21 GB
```

rasterio ships GDAL inside its wheels, so there is no separate system
dependency — no `brew install gdal`, no version matching. GDAL 3.12 is what
`pip install rasterio` currently pulls, and it registers the PDS4, PDS, ISIS3
and GTiff drivers this project uses.

### Reading a product from the dashboard

**Register Any Pair** offers *Read from a local PDS4 product* when one is found
on the machine. Pick the product, pick a centre line/sample and a window size,
and the window becomes the moving source — pair it with an uploaded basemap and
register as normal.

Products are **discovered, not typed**. `PRODUCT_SEARCH_DIRS` in
`src/config.py` lists the roots that are scanned (`data/real/isro/` and
`~/Downloads` by default), bounded to `PRODUCT_SCAN_MAX_DEPTH`. A free-text
server path field would be an arbitrary-file-read hole on a public host, and
filtering extensions does not fix that; a `.xml` only counts as a product if its
`.img` sits beside it, which also keeps unrelated XML out of the list.

The control simply does not appear where no products exist — which is the case
on the public VPS, since PRADAN terms forbid redistributing the data and
`deploy.sh` actively purges it.

Once a window is read, the basemap is **fetched, not uploaded**. The product's
own geometry table says where the window sits, so the dashboard queries LROC
QuickMap for the controlled mosaic covering it. Nothing is typed and nothing is
uploaded — the whole pair comes from a product on disk plus a tile service.

The **footprint margin** control exists because the product's stated position is
not its real one. Measured on the bundled OHRC strip (1.05 km window, ~1.34 km
georeferencing bias):

| Margin | Basemap | Result |
|---|---|---|
| 2x | 1185 px | rejected — source falls partly outside the reference |
| **3x** | 1778 px | 194 inliers, 0.324 px |
| 4x | 2370 px | 196 inliers, 0.277 px |
| 5x | 2963 px | rejected — acceptance gates catch a wrong lock |

Wider is not safer. Too tight and the source is not inside the reference; too
wide and the matcher has room to lock onto the wrong ground, which the
coverage and inlier-ratio gates then reject. 3x is the default.

Measured on an M1: scan 0.28 s, a 4096 x 4096 window out of the 1.21 GB strip in
**20 ms**, basemap fetch 56 tiles, end-to-end registration 17.7 s.

### Why this matters for the roadmap

Tiled processing at native resolution (4096 px tiles, parallel registration)
is not possible while ingestion loads whole images. Windowed reads are the
precondition: they let a tile scheduler pull exactly the tile it needs from a
1 GB strip without touching the rest.

---

## 11. Licensing and attribution

| Product | Provider | Status |
|---|---|---|
| LROC NAC / WAC | NASA / Arizona State University | Public domain (NASA data) |
| Clementine UVVIS | NASA / USGS | Public domain (NASA data) |
| Kaguya Terrain Camera | JAXA | Public domain for research; credit JAXA |
| LOLA + Kaguya merged DEM | NASA / JAXA | Public domain (NASA data) |
| LROC NAC Polar Average Controlled Mosaic | NASA / ASU, controlled by USGS | Public domain (NASA data) |
| LOLA topography (stacked DEM) | NASA / GSFC | Public domain (NASA data) |
| Delivery | NASA Solar System Treks; LROC QuickMap (polar) | Public services, unauthenticated |

NASA does not require permission for its imagery but does ask for
acknowledgement. Every image in the manifest carries a `credit` string; the
dashboard displays instrument and mission for each product on screen.

Suggested acknowledgement:

> Lunar imagery courtesy of NASA/GSFC/Arizona State University (LROC),
> NASA/USGS (Clementine), and JAXA (Kaguya/SELENE), delivered via NASA Solar
> System Treks.

Software licences: DINOv2 Apache-2.0, SuperPoint MIT, LightGlue Apache-2.0,
OpenCV Apache-2.0, PyTorch BSD-3-Clause.
