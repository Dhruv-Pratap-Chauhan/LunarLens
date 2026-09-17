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
| `web/index.html`, `web/js/landing.js` | Landing page |
| `web/app.html`, `web/js/app.js`, `web/js/results.js` | Workspaces and the shared evaluation report |
| `web/js/scene.js` | Three.js scene: the story on the landing page, the dimmed globe behind the workspaces |
| `web/vendor`, `web/fonts` | three.js 0.170.0 (MIT) and Manrope (OFL), self-hosted so the site runs offline |
| `web/assets/lunar` | Baked scene data, 1.3 MB |
| `tools/build_web_assets.py` | Rebuilds everything in `web/vendor`, `web/fonts` and `web/assets/lunar` |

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

To rebuild the assets (needs internet once, and loads the models for the story
run):

```bash
python tools/build_web_assets.py          # only what is missing
python tools/build_web_assets.py --force  # everything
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
node tools/webcheck/run.mjs smoke              # named checks from tools/webcheck/checks/
node tools/webcheck/bench.mjs                  # 14 s scroll; fails on any frame over 20 ms
python tools/webcheck/compare.py smoke-landing # screenshot vs baseline (--accept to update)
```

Every check fails on console errors, and on a page that did not load, so a
stopped server cannot pass. Screenshots go to `output/webcheck/` (git-ignored).
The benchmark measures the machine it runs on; close other WebGL tabs and
repeat a failing run once before treating it as a regression. Set `CHROME` if
Chrome is not at the macOS default path, and `WEBCHECK_BASE` for another host.
