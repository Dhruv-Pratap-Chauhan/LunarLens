# LunarLens web frontend — design

Date: 2026-09-17
Status: approved in conversation (sections 1–3 explicitly; 4–5 folded in at the
user's request to start building)

## Goal

A cinematic, 3D, motion-driven web frontend for the LunarLens registration
engine, built in plain HTML/CSS/JS, with **feature parity** with the Streamlit
dashboard. Streamlit (`app.py`, `start.sh`, `start.bat`) stays untouched.

## Decisions

| Decision | Choice | Why |
|---|---|---|
| Stack | Plain HTML/CSS/JS ES modules + Three.js, served by FastAPI | No Node or build step; runs offline; what was asked for |
| Existing React/Vite scaffold | Moved to `archive/react-scaffold/`, not deleted | Never committed, so not recoverable from git; its API routes called `pipeline.run` with wrong argument names |
| Hero background | Live Three.js Moon built from our own public data | Genuinely 3D, offline, small; the reference video was a third-party asset of unknown licence, unrelated to the Moon, and needed internet |
| Landing structure | Template-1 hero + six scroll chapters that act out the pipeline | Template 2's scroll-driven morphing, mapped onto the engine's actual stages |
| Launch | New `start_web.sh` (macOS/Linux) only | User: skip Windows; `start.bat` unchanged |
| OHRC imagery | Never baked into committed site assets | PRADAN terms forbid redistribution |
| Brand | New LunarLens mark in the template's silver-gradient style | The template's mark belongs to someone else |

## 1. Architecture

```
Browser ──> http://127.0.0.1:8000
             ├─ /                 web/index.html   landing + story
             ├─ /app              web/app.html     workspaces
             ├─ /static/*         web/ (css, js, vendor, fonts, assets)
             └─ /api/*            JSON API
                   │
             server/ (FastAPI) ── src/service.py ── src/pipeline.py (unchanged)
```

| Path | Role |
|---|---|
| `server/main.py` | App factory; loads the pipeline once at startup; mounts the site; binds 127.0.0.1 by default |
| `server/jobs.py` | Job registry: one worker thread + GPU lock; per-job progress queue; results kept for the last 20 runs |
| `server/routes/*.py` | health, datasets, jobs (+ SSE events), results (+ images, downloads), products |
| `src/service.py` | UI-agnostic engine logic copied from `app.py` (no FastAPI imports): upload validation, ground truth, effective settings, reference grids, basemap-for-product fetch, advisory maths, overlay maths, report serialisation |
| `web/` | Static site: `index.html`, `app.html`, `css/`, `js/`, `vendor/three.module.min.js`, `fonts/Manrope*.woff2` + OFL, `assets/lunar/` |
| `tools/build_web_assets.py` | Bakes landing textures, heightmap and story tie-points from public Moon Trek / QuickMap data |
| `start_web.sh` | Launches the server on :8000 and opens the browser |
| `requirements.txt` | + `fastapi`, `uvicorn`, `python-multipart` |
| `requirements-dev.txt` | `pytest`, `httpx` |

`app.py` keeps its own copies of the helper logic. Parity tests run the service
and the Streamlit helper maths on identical inputs so the two cannot drift.

## 2. API

Runs are jobs (2–25 s) streaming progress over Server-Sent Events.

| Method & path | Purpose |
|---|---|
| `GET /api/health` | device, profile, DINOv2 variant, max keypoints, MC passes, max image size, `mc_dropout_default` (false on CPU), slider ranges |
| `GET /api/datasets` | quick-demo pair, fusion basemap + sensors, example pairs (incl. synthetic control), with image URLs, descriptions, GT availability |
| `GET /api/data/{name}` | dataset images, confined to `data/real/` and `data/sample/` |
| `POST /api/jobs` | kinds: `quick`, `fusion`, `example` (+index), `upload` (multipart source+reference), `product` (+window id, basemap id); plus the 5 settings. Returns `job_id` or 422 with a readable message |
| `GET /api/jobs/{id}/events` | SSE: `progress {step, total, message}`, `sensor {key, …}` (fusion), `done {result_id or result_ids}`, `failed {message, hint}` |
| `GET /api/results/{id}` | full report (all metrics, notes, homography, run config, stages, per-point confidence, coverage grid, warnings, auto-enabled bridge note, geotiff availability) |
| `GET /api/results/{id}/image/{kind}.png` | `matches`, `source`, `reference`, `warped`, `source_on_reference` (source resized to reference size), `similarity` |
| `GET /api/results/{id}/report.json` | download, same content as Streamlit's |
| `GET /api/results/{id}/geotiff` | download when a reference grid exists, else 404 |
| `GET /api/products` | discovered PDS4 products by index |
| `POST /api/products/{n}/window` | read a window → `window_id`, preview PNG URL, read ms, bytes |
| `GET /api/products/{n}/advisory?window_id&margin` | footprint, tolerance, overlap fraction, warn flag |
| `POST /api/products/{n}/basemap` | fetch LROC NAC basemap → `basemap_id`, preview URL, info |

Client-side only: before/after slider, overlay opacity + false colour, fusion
layer compositing, "settings changed since this run" notice.

Safety: uploads min 200 px, resized above 2048 px, 60-megapixel bomb guard;
products and cached arrays referenced by id/index, never by client-sent path.

## 3. Visual system and landing

Tokens: stage `#050505`; `--ink #fafafa`; `--muted #a7a6a6`; `--nav #b6b5b5`;
`--strip #8b8a8a`; white pill `#fff`/`#050505`. Manrope variable 200–800,
self-hosted. Height-locked units from the template (`--u = 100dvh/1058`,
`--h` clamp), portrait flow layout below aspect 11/10. Easing
`cubic-bezier(.22,1,.36,1)`, staggered rise; reduced motion honoured.

The interface is monochrome. Colour appears only in data visuals: verified
tie-points cool white `#e8f1ff`, rejected muted red `#d0645a`, heatmaps in a
restrained grey→amber ramp. No purple, no glow orbs, no cards.

Landing (`index.html`): template-1 hero, then chapters A–F pinned while a
full-bleed WebGL canvas morphs:

| Chapter | Copy | Scene |
|---|---|---|
| Hero | "Every pixel, / in its true place." + one line; pill **Open workspace**; ghost *See how it works*; bottom strip: ISRO PRADAN · NASA LRO · JAXA SELENE · USGS (text) | Globe slowly rotating |
| A 001/006 | A controlled map stays true | Globe turns the south pole into view |
| B 002/006 | A new image arrives in the wrong place | Camera dives to 85° S terrain; strip lands 1.34 km off |
| C 003/006 | Sun angle changes everything | Low sun sweeps; cast shadows move |
| D 004/006 | Matching finds the same ground | Tie-point lines draw between strip and terrain |
| E 005/006 | Verification rejects what disagrees | Red lines fade, white lines lock |
| F 006/006 | Registered | Strip slides to true position, "corrected 1334 m"; CTA |

Assets: globe = Moon Trek WAC global mosaic (equirectangular, ≤2048×1024);
pole = QuickMap `qts_demstack` heights (256² grid) + `lnpole_avg` texture;
strip + tie-points = a real engine run on public LRO data. Budget ≤ 3 MB.
Cursor adds slight camera parallax. Pixel ratio capped at 1.5; render loop
pauses when hidden. No WebGL or reduced motion → still frames per chapter.

## 4. Workspaces (`app.html`)

Layout: left rail (brand, workspace switcher Quick demo / Multi-sensor fusion /
Register any pair, engine settings, engine chips); main column with the
workspace; hash routes `#quick`, `#fusion`, `#register`. Hairline dividers
instead of cards; the canvas behind shows the static globe, dimmed.

Shared results view: headline sentence (success or failure + hint); metric row
(Inlier RMSE + tier, Inliers of total, Inlier ratio + consistency, Latency +
device, MC confidence when present, Ground-truth error + max when present);
dense-estimator note with DINOv2 similarity; MC not-applicable note; metric
explainer; tabs Correspondences, Before / After, Overlay, Model insights,
Details, Coarse-to-fine (only when stages exist); JSON and GeoTIFF downloads.
Live 6-step progress while a job runs.

## 5. Feature-parity checklist

Settings
- [ ] Workspace switcher (3 workspaces)
- [ ] CLAHE clip 1.0–6.0 step 0.5, default 3.0
- [ ] RANSAC threshold 0.5–8.0 step 0.5, default 3.0
- [ ] MC Dropout, default off on CPU, on otherwise, help text says why
- [ ] Hierarchical coarse-to-fine, default off
- [ ] Dense fallback, default on
- [ ] Engine chips: device, profile, DINOv2 variant
- [ ] "Settings changed since this run — run again" notice

Quick demo
- [ ] Description (instrument, mission, resolutions, site, applied warp)
- [ ] Why-NASA/JAXA note; real-imagery-unavailable warning + synthetic fallback
- [ ] Source and reference previews
- [ ] Run → live progress → results with ground truth
- [ ] GeoTIFF export (manifest bbox grid)

Multi-sensor fusion
- [ ] Description + stand-ins note; unavailable-data error
- [ ] Basemap preview; three sensor previews with "stands in for"
- [ ] Run (MC Dropout forced off) with per-sensor progress lines
- [ ] Fused composite with per-sensor layer toggles
- [ ] Per-sensor accuracy table (instrument, stands in for, RMSE, inliers, coverage, GT error)
- [ ] Inspect one sensor's full results; GeoTIFF per sensor

Register any pair
- [ ] Bundled example pairs incl. synthetic control; use / clear selection
- [ ] Upload source + reference (png/jpg/jpeg/tif/tiff) with all validation warnings (too small, resized, very dark, aspect ratio, decompression bomb)
- [ ] Local PDS4 product: list, band selector for cubes, centre line/sample, window size 1024/2048/4096/8192, read with timing, clear
- [ ] Basemap: margin 2/3/4/5 default 3, zoom 11/12/13 default 12, overlap advisory, fetch with info
- [ ] Register; auto-enable scale bridge when a GSD gap is declared, with the note
- [ ] GeoTIFF from the fetched grid

Results
- [ ] Headline success/failure sentence with GT clause and failure hint
- [ ] Metric row with conditional MC and GT metrics
- [ ] Dense note with DINOv2 similarity; MC not-applicable note; explainer
- [ ] Correspondences image (dense caption variant)
- [ ] Before / After draggable divider
- [ ] Overlay: opacity 0–1 step 0.05, blend + false colour
- [ ] Model insights: similarity heatmap + global score, why-it-matters list, confidence histogram (with 0.8 line), 4×4 coverage grid
- [ ] Details: homography, run configuration, metrics table (all rows)
- [ ] Coarse-to-fine stage table when present
- [ ] JSON report download

## 6. Errors

Every pipeline exception becomes `failed {message, hint}` with Streamlit's hint
text; no tracebacks reach the page. Upload validation returns 422 with the same
messages. WebGL failure never blocks the workspaces. The site reports "engine
starting" while `/api/health` is unavailable.

## 7. Testing

- `tests/test_service.py`: upload validation, ground-truth rebasing, effective
  settings, advisory maths, overlay maths — including parity with `app.py`'s
  formulas on identical inputs.
- `tests/test_api.py`: FastAPI `TestClient` with a fake pipeline (fast):
  health, datasets, path confinement, job lifecycle, SSE, results, downloads,
  422s.
- One real smoke run of the quick demo through the API.
- Browser verification of every checklist item via the preview tools.

## Out of scope

Windows launcher; VPS deployment of the web site; editing `app.py`; auth.

## Revision — landing header and hero (2026-09-17)

Chosen in the visual companion from three directions (glass capsule,
editorial horizon, instrument HUD): **A with C's bottom readout**.

- Header: one floating glass capsule centred at the top — mark + wordmark,
  hairline separator, the four links, and the white **Open workspace** pill.
  Frosted (`backdrop-filter`), 12% white hairline, soft drop shadow.
- Hero: a status chip ("Lunar image registration", pulsing verified-white
  dot) above a silver-gradient headline (white → grey, weight 500, tight
  tracking); sub-copy and CTA pair unchanged in wording.
- Bottom of the first screen: the plain source strip is replaced by a
  telemetry readout — monospace labels (Sources, Models, Runs) over values
  (PRADAN · LRO · SELENE · USGS; DINOv2 · SuperPoint · LightGlue; Fully
  offline) above a hairline.
- Portrait: capsule collapses to mark + wordmark with the burger menu;
  readout stacks to one column (three across from 600 px).
- Scroll chapters, footer and workspaces are unchanged in this revision.

## Revision — landing motion (2026-09-17)

Desktop-first; phones and tablets keep working but get no special design.

- Pinned capsule that condenses after the hero, with a story-progress hairline.
- Headline lines rise out of masks, then one highlight sweeps the silver text.
- Final chapter: reticle brackets close on the strip with an overshoot; a
  LOCKED tag follows the projected corner.
- Chapter index (001–006) on the right edge: active tick lights, hover shows
  the chapter title, click scrolls to it. Hidden in portrait.
- Chapter copy enters line by line (rendered lines, re-split on resize),
  scroll-linked; exit fades the whole block.
- Fine pointers only: white pills lean toward the cursor (CSS `translate`, so
  entrance animations keep `transform`); a sheen follows the pointer on the
  capsule.
- Handoff to /app: camera pushes in, content falls away, the globe dims under
  the workspace gradient; /app continues the globe's rotation from the value
  passed in sessionStorage and skips the slow fade-in.
- Sparse fixed-size starfield in both scenes, drifting with scroll and pointer,
  dimmed on the terrain.

## Revision — the stunning pass (2026-09-17)

Approved in conversation: all twelve suggestions, desktop first, with the
workspaces (`/app`, "the engine") upgraded to the same standard as the landing
page. Streamlit is unchanged.

1. **Photoreal Moon** — custom globe shader: lunar (Lommel-Seeliger) reflectance
   instead of Lambert limb darkening, a soft terminator, relief from a normal
   map baked from the LOLA-Kaguya DEM (60°N–60°S; relief fades out poleward),
   and faint cool Earthshine on the night side.
2. **Cinematic intro** — first visit only, ≤3 s, skippable by click, key,
   scroll or the Skip control: stars fade in, the Moon rises, a crosshair
   sweeps and locks, then the hero entrance plays. Skipped entirely under
   reduced motion.
3. **Hands-on demo** — a "Try it" section: drag a misaligned strip onto the
   terrain; tie-points from the baked story run fly out, rejected ones turn
   red and fall away, the strip snaps home. Precomputed, offline.
4. **Workspaces upgrade** — glass rail, count-up metrics, a six-stage progress
   ring, toasts, image skeletons, a ⌘K command palette, and a 3D results view
   (warped source settling onto the reference with tie-point lines in 3D).
5. **New landing sections** — Gallery (baked before/after sliders from real
   engine runs on the public example pairs), Under the hood (animated pipeline
   diagram), Proof (animated charts from `docs/BENCHMARKS.md`), and a full
   footer (oversized wordmark, links, data credits, licences).
6. **Film finish** — CSS grain and vignette over the plate; additive glow on
   verified tie-points only.
7. **Crosshair cursor** — landing page, fine pointers only; snaps to links and
   buttons.
8. **Typography** — self-hosted IBM Plex Mono (OFL) for data labels and
   readouts alongside Manrope.
9. **Brand kit** — built locally (SVG favicon, touch icon, 1200×630 Open Graph
   image rendered from HTML, web manifest). Adobe / Canva / Figma / Cloudinary
   need sign-in and are not used.
10. **Accessibility pass** — keyboard order and focus, landing skip link,
    contrast of text tokens, reduced-motion paths.
11. **SEO and sharing** — meta description, Open Graph / Twitter tags, JSON-LD,
    `robots.txt`.
12. **Quality harness** — `tools/webcheck/`: headless-Chrome checks, a scroll
    frame-timing benchmark and screenshot comparison, used to verify every
    item above.

Numbers are allowed where they are evidence (Proof charts, the demo readout,
gallery captions); the story chapter captions stay general.
