# Web app

A cinematic, 3D web app for the LunarLens engine, served by FastAPI from one
process: a landing page that tells the story of a registration, and three
workspaces that run it. It replaced the original Streamlit dashboard, whose
behaviour it reproduces (see Tests). Live at https://lunarlens.online.

Design decisions and the full feature-parity checklist are in
[superpowers/specs/2026-09-17-web-frontend-design.md](superpowers/specs/2026-09-17-web-frontend-design.md).

## Run it (macOS / Linux)

```bash
pip install -r requirements.txt
./start.sh
```

On Windows, `start.bat` also creates the virtual environment and installs
PyTorch (CUDA when it works, CPU otherwise) before launching.

| URL | Page |
|---|---|
| http://localhost:8000/ | Landing page with the scroll-driven 3D story |
| http://localhost:8000/app | Workspaces: `#quick`, `#fusion`, `#register` |
| http://localhost:8000/api/docs | Interactive API reference |

The page opens straight away and shows "Engine starting" while the models load.
`./start.sh --fresh` restarts a running instance. `LUNARLENS_WEB_PORT`
overrides the port. The server binds to 127.0.0.1 only.

## Layout

| Path | Role |
|---|---|
| `server/app.py` | HTTP layer: JSON API under `/api`, static site under `/static` |
| `server/engine.py` | Loads the pipeline on a background thread; runs pairs and fusion; bounded stores for results, windows and basemaps |
| `server/jobs.py` | One worker thread, so runs never share the GPU; per-job event log streamed as Server-Sent Events |
| `src/service.py` | Engine logic with no web imports: upload validation, ground truth, scale-bridge rule, advisory maths, report serialisation |
| `web/index.html`, `web/js/landing.js` | Landing page: glass header, hero, scroll story, chapter index, workspace handoff |
| `web/js/intro.js` | First-visit intro (once per browser, skippable, off under reduced motion) |
| `web/js/playground.js` | "Try it": drag the misplaced strip and watch it register |
| `web/js/sections.js` | Gallery sliders, pipeline diagram, proof charts |
| `web/js/cursor.js` | Crosshair cursor (fine pointers only) |
| `web/js/scene.js`, `web/js/moon-material.js` | Three.js: the story scene, the dimmed workspace backdrop, the lunar surface shader |
| `web/app.html`, `web/js/app.js` | Workspaces: glass rail, top bar, progress rings (`ring.js`), ⌘K palette (`palette.js`), toasts |
| `web/js/results.js`, `web/js/results3d.js` | The evaluation report and its 3D view |
| `web/vendor`, `web/fonts` | three.js 0.170.0 (MIT), Manrope and IBM Plex Mono (OFL), self-hosted so the site runs offline |
| `web/assets/lunar`, `web/assets/gallery`, `web/assets/benchmarks.json` | Baked scene data, gallery pairs, benchmark numbers for the charts |
| `web/brand`, `web/site.webmanifest` | Favicon, app icons, share image (`og.html` → `og-image.png`), manifest |
| `tools/build_web_assets.py` | Rebuilds vendor files, fonts, the globe relief map, the story run and the gallery |

`src/service.py` began as the Streamlit dashboard's helper logic. That
dashboard is retired; `tests/test_service.py` pins the service to its recorded
outputs (`tests/golden/streamlit_parity.json`) on inputs either side of each
threshold, so behaviour cannot drift unnoticed.

## API

| Method & path | Purpose |
|---|---|
| `GET /api/health` | `starting` / `ready` / `error`, device, model profile, defaults, slider ranges, product options |
| `GET /api/datasets` | Quick-demo pair, fusion sensors, example pairs — ids and image URLs, never server paths |
| `POST /api/jobs` | `kind` = `quick`, `fusion`, `example`, `upload` or `product`, plus `settings` JSON. Returns `job_id`, or 422 with a readable message |
| `GET /api/jobs/{id}/events` | SSE: `queued`, `progress {step,total,message}`, `sensor {...}`, `done`, `failed {message,hint}` |
| `GET /api/results/{id}` | Everything the report shows |
| `GET /api/results/{id}/image/{source,reference,warped,source_on_reference,similarity}.png` | Report images |
| `GET /api/results/{id}/report.json` | Every metric, the homography and coarse-to-fine stages |
| `GET /api/results/{id}/geotiff` | Registered product, when the reference has a known grid |
| `GET /api/fusion/{id}/{basemap,<sensor>}.png` | Fusion layers, composited in the browser |
| `GET /api/products` | Local PDS4 products, by index |
| `POST /api/products/{n}/window` | Read a window: `{line, sample, size, band}` |
| `GET /api/products/{n}/advisory` | What a footprint margin buys |
| `POST /api/products/{n}/basemap` | Fetch the LROC NAC controlled basemap for a window |

Products, windows, basemaps and results are addressed by index or id. The
client never sends a file path.

When an accounts file is configured (`LUNARLENS_AUTH_FILE`, see
docs/DEPLOYMENT.md), every route above except `/api/health` answers 401 without
a session, and `/app` redirects to `/login`. Sign-in routes: `POST /api/login`
`{username, password, next}`, `POST /api/logout`, `GET /api/me` (the account,
or `user: null`), and `GET /guest/{token}` for guest links.

## The landing story

The scene is built only from public NASA data, baked by
`tools/build_web_assets.py`:

- Globe: LRO WAC global mosaic via Moon Trek.
- South-pole terrain: LOLA stacked elevation (257² heightmap) draped with the
  LROC NAC polar controlled mosaic, 6 km across, via LROC QuickMap.
- Strip and tie-points: a real engine run. A 1.05 km NAC patch is rotated 11°,
  scaled 0.94× and relit, then matched against a 2.4 km reference at
  1.8 m/px. On the current bake 317 of 344 candidates verify; the verified
  tie-points land within about 2 m of the true position.

The page never includes Chandrayaan-2 imagery: PRADAN terms forbid
redistribution.

Scroll progress runs 0–7 (hero, then chapters A–F). Without WebGL, or with
reduced motion enabled, the page shows still frames instead.

Rendering is on demand: once scroll and pointer settle and the globe is out of
view, no frames are drawn. The shadow map is redrawn only when the Sun moves,
shaders compile while the hero is still on screen, and the pixel ratio (capped
at 1.5) steps down towards 1 if frames keep arriving late. The workspace
backdrop draws at 30 fps and pixel ratio 1. Measured on an M1 while scrolling
the whole story: every frame on time at 60 Hz (p95 16.8 ms, worst 17.6 ms).

### Below the story

- **Try it** — the strip starts at its predicted position; drag it (or arrow
  keys + Enter) and the baked tie-points pull it home with a reticle lock.
- **Gallery** — before/after pairs from real engine runs on the public example
  pairs, with tie-point counts and ground-truth error.
- **Under the hood** — the five pipeline stages, lit in sequence.
- **Proof** — headline numbers and charts from `web/assets/benchmarks.json`,
  copied from [BENCHMARKS.md](BENCHMARKS.md) §3 and §6a.

The globe uses a Lommel-Seeliger shader with relief from the LOLA + Kaguya DEM
(60°N–60°S) and faint Earthshine; a sparse starfield, film grain and a
vignette finish the plate.

To rebuild the assets (needs internet once, and loads the models for the story
run and the gallery):

```bash
python tools/build_web_assets.py          # only what is missing
python tools/build_web_assets.py --force  # everything
node tools/webcheck/brand.mjs             # re-render icons and the share image (server running)
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests
```

`tests/test_api.py` drives the API with a fake pipeline and a real
GDAL-written PDS4 product, so it runs in about a second without models.

## Quality checks

`tools/webcheck/` drives a headless Chrome over the DevTools Protocol with no
npm dependencies (Node 22+ and Google Chrome). Start the server first
(`./start.sh`), then:

```bash
node tools/webcheck/run.mjs smoke moon app-shell ring palette results3d \
  intro playground gallery sections polish a11y responsive nav   # every check
WEBCHECK_BASE=... WEBCHECK_USER=... WEBCHECK_PASS=... node tools/webcheck/run.mjs auth
node tools/webcheck/bench.mjs                  # 14 s scroll; fails on any frame over 20 ms
python tools/webcheck/compare.py gallery       # screenshot vs baseline (--accept to update)
```

| Check | Covers |
|---|---|
| `smoke` | Both pages load and render with no console errors |
| `moon` | Earthshine on the night side, bright limb, relief detail at the terminator |
| `app-shell` | Workspace indicator, condensing top bar, image skeletons, count-up metrics, toasts |
| `ring` | Six-stage progress ring advances in order; one ring per fusion sensor |
| `palette` | ⌘K / `/` open, filter, Enter, Escape restores focus; closed palette never blocks clicks |
| `results3d` | 3D view renders, switches mode, releases its WebGL context |
| `intro` | Plays once, holds the hero, hands over, skippable by key |
| `playground` | Drag or keyboard registration lands on the true position |
| `gallery` | Snapping track, before/after by drag and keyboard |
| `nav` | Navbar links only to public sections, stays above every section, marks the one in view |
| `auth` | Locked workspace and API, rejected password, sign-in, account in the top bar, sign-out (needs a server with accounts) |
| `sections` | Pipeline lights in order; charts match the benchmark data; footer links and credits |
| `polish` | Plex Mono applied, grain subtle, cursor wraps controls, no cursor on touch |
| `a11y` | Text contrast, visible focus ring on a keyboard walk, names, skip link, reduced motion |
| `responsive` | No horizontal overflow at 375 and 768 px on either page |

Baselines for `compare.py` are kept locally in `output/webcheck/baseline/`.

Every check fails on console errors, and on a page that did not load, so a
stopped server cannot pass. Screenshots go to `output/webcheck/` (git-ignored).
The benchmark measures the machine it runs on; close other WebGL tabs and
repeat a failing run once before treating it as a regression. Set `CHROME` if
Chrome is not at the macOS default path, and `WEBCHECK_BASE` for another host.
