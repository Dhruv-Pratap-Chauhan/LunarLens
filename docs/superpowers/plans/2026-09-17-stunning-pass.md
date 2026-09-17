# Stunning Pass Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Take the LunarLens web frontend from polished to stunning: a photoreal Moon, cinematic intro, hands-on demo, new landing sections, upgraded workspaces, and the quality tooling to prove none of it regresses.

**Architecture:** Plain HTML/CSS/ES modules served by FastAPI (`server/app.py`), Three.js scenes in `web/js/scene.js`, baked assets from `tools/build_web_assets.py`. Visual behaviour is verified with a dependency-free headless-Chrome driver (`tools/webcheck/`), Python behaviour with pytest.

**Tech Stack:** Python 3.14 / FastAPI / OpenCV / NumPy; three.js 0.170.0; Node 25 built-ins (fetch, WebSocket) for the Chrome DevTools Protocol driver; Google Chrome headless.

**Spec:** `docs/superpowers/specs/2026-09-17-web-frontend-design.md` — section "Revision — the stunning pass".

## Global Constraints

- No Chandrayaan-2 / PRADAN imagery in any committed site asset.
- Offline: every script, font and texture is self-hosted under `web/`.
- Interface is monochrome; colour only in data (`--verified #e8f1ff`, `--rejected #d0645a`, amber ramp).
- No hackathon/SIH/judge copy and no emoji labels anywhere in the UI.
- `prefers-reduced-motion: reduce` gets still or instant versions of every motion.
- Desktop first; phones and tablets must not break (no horizontal overflow) but get no bespoke design.
- Story chapter captions stay general (no run numbers); numbers are fine as evidence (charts, demo readout, gallery).
- Streamlit has been retired (2026-09-17); the web app is the only interface. Production: https://lunarlens.online via `deploy.sh`.
- Server binds 127.0.0.1; products referenced by index; no client-sent paths.
- Scroll benchmark after every visual task: 0 frames over 20 ms on the reference machine (M1, 1487×1058).
- One commit per task, message ending with the Co-Authored-By trailer. Do not push without asking.

## Verification approach

These are visual features, so the "failing test" for most tasks is a headless-browser
check in `tools/webcheck/checks/` written before the feature, run to fail, then
passing. Checks assert DOM state, computed styles, animation state and pixel
statistics from screenshots; screenshots land in `output/webcheck/` (git-ignored)
for human review. Python-side work (asset bakes, routes) uses pytest.

Run any check with:

```bash
node tools/webcheck/run.mjs <check-name>        # server must be running on :8000
```

## File map

| Path | Responsibility |
|---|---|
| `tools/webcheck/cdp.mjs` | Launch headless Chrome, expose `goto/eval/shot/mouse/drag/key/sleep`, collect console errors |
| `tools/webcheck/run.mjs` | Run named checks, print JSON results, non-zero exit on failure |
| `tools/webcheck/checks/*.mjs` | One check per feature |
| `tools/webcheck/bench.mjs` | Scroll frame-timing benchmark |
| `tools/webcheck/compare.py` | Screenshot diff against `output/webcheck/baseline/` |
| `tools/build_web_assets.py` | + `relief()`, `gallery()`, `fonts()` (Plex Mono), `brand()` |
| `web/js/moon-material.js` | Globe ShaderMaterial (lunar reflectance, relief, Earthshine) |
| `web/js/scene.js` | Uses moon material; `intro()` API; tie-point glow |
| `web/js/intro.js` | First-visit intro timeline |
| `web/js/playground.js` | Drag-to-register demo |
| `web/js/sections.js` | Gallery sliders, pipeline diagram, proof charts |
| `web/js/cursor.js` | Crosshair cursor |
| `web/js/palette.js` | ⌘K command palette (workspaces) |
| `web/js/ring.js` | Six-stage progress ring (workspaces) |
| `web/js/results3d.js` | 3D results view (workspaces) |
| `web/css/landing.css`, `web/css/app.css`, `web/css/base.css` | Styles |
| `web/index.html`, `web/app.html`, `web/og.html` | Pages |
| `server/app.py` | `/robots.txt`, `/site.webmanifest`, favicon routes |
| `tests/test_api.py`, `tests/test_assets.py` | pytest for routes and baked assets |

---

### Task 1: Quality harness (item 12, foundation)

**Files:**
- Create: `tools/webcheck/cdp.mjs`, `tools/webcheck/run.mjs`, `tools/webcheck/bench.mjs`, `tools/webcheck/compare.py`, `tools/webcheck/checks/smoke.mjs`
- Modify: `.gitignore` (add `output/webcheck/`), `docs/WEB.md` (Quality section)

**Interfaces:**
- Produces: `export async function withBrowser(fn, {width=1487,height=1058})` in `cdp.mjs`, where `fn(b)` receives
  `b.goto(url)`, `b.eval(expr) -> value`, `b.shot(name) -> path`, `b.mouse(x,y)`, `b.drag([x0,y0],[x1,y1],steps)`,
  `b.key(key, modifiers)`, `b.sleep(ms)`, `b.errors` (array of console errors/exceptions).
  Each check module: `export default async function (b) -> {ok: boolean, ...details}`.

- [ ] **Step 1:** Port the scratch driver (session scratchpad `cdp/cdp.mjs`) into `tools/webcheck/cdp.mjs` as `withBrowser`, adding `drag` (mousePressed → N mouseMoved → mouseReleased) and `key` (Input.dispatchKeyEvent keyDown/keyUp with modifiers bitmask). Chrome path from `$CHROME` or the macOS default.
- [ ] **Step 2:** Write `checks/smoke.mjs`: load `/` and `/app`, return `{ok: b.errors.length === 0 && title && hasCanvas}`.
- [ ] **Step 3:** Write `run.mjs`: `node run.mjs smoke [more...]` → import each check, print JSON, exit 1 if any `ok` is false.
- [ ] **Step 4:** Run `node tools/webcheck/run.mjs smoke` against the running server. Expected: `ok: true`.
- [ ] **Step 5:** Write `bench.mjs` (the 14 s full-page scroll timing used in this session) returning `{p50,p95,max,over20ms}`; `ok` when `over20ms === 0`. Run it; record the baseline numbers in the commit message.
- [ ] **Step 6:** Write `compare.py <name>`: loads `output/webcheck/<name>.png` and `output/webcheck/baseline/<name>.png` with PIL, prints mean absolute difference, exit 1 above 6.0.
- [ ] **Step 7:** Document the harness in `docs/WEB.md`; commit `test: headless-Chrome web checks, scroll benchmark and screenshot compare`.

### Task 2: Photoreal Moon (item 1)

**Files:**
- Modify: `tools/build_web_assets.py` (add `relief()`), `web/js/scene.js`
- Create: `web/js/moon-material.js`, `web/assets/lunar/moon_normal_2048.jpg`, `tools/webcheck/checks/moon.mjs`, `tests/test_assets.py`

**Interfaces:**
- Consumes: `src.fetch_lunar_data._fetch_tile`, `TREK_TILE_URL`; layer `LRO_LOLAKaguya_DEM_60N60S_512ppd` (8-bit grey + alpha, 60°N–60°S).
- Produces: `export function createMoonMaterial({map, normalMap}) -> THREE.ShaderMaterial` with uniforms
  `sunDirection: Vector3 (world)`, `opacity: float`, `earthshine: float`, `reliefStrength: float`.

- [ ] **Step 1 (test):** `tests/test_assets.py::test_moon_normal_map_is_a_unit_normal_field` — load the JPEG, decode RGB → `n = rgb/127.5 - 1`, assert shape `(1024, 2048, 3)`, median `|n| ∈ [0.9, 1.1]`, median `n.z > 0.85`, and rows above 62°N / below 62°S have `n.z > 0.97` (relief faded out). Run: fails (file missing).
- [ ] **Step 2:** `relief()`: stitch z=4 tiles (32×16 → 8192×4096 luminance where alpha>0), downsample to 2048×1024 with INTER_AREA, Gaussian σ=1.2, Sobel gradients scaled so a 1-level step at 512 ppd is visible, normal = normalize(−gx·k, −gy·k, 1), multiply the xy components by a latitude fade (1 inside ±55°, cosine ramp to 0 at ±62°), encode `(n+1)·127.5`, JPEG q=90. Run the test: PASS.
- [ ] **Step 3 (check):** `checks/moon.mjs` — load `/` at progress 0, screenshot, sample the globe: night-side mean luminance ∈ [3, 20] (Earthshine, not pure black), and lit-limb/lit-centre luminance ratio ≥ 0.75 (lunar reflectance, no strong limb darkening). Run: fails on the Lambert material.
- [ ] **Step 4:** `moon-material.js`: vertex shader passes world normal, world position and uv; fragment builds a tangent frame from the sphere normal (east = normalize(cross(up, n)), north = cross(n, east)), perturbs the normal from the normal map × `reliefStrength`, computes `mu0 = dot(nPerturbed, sun)`, `mu = dot(nGeom, view)`, lunar term `L = mu0 > 0 ? mu0 / (mu0 + mu) : 0` smoothed across a soft terminator `smoothstep(-0.04, 0.10, mu0)`, adds `earthshine · vec3(0.55,0.62,0.75) · (1 - smoothstep(-0.1, 0.2, mu0))`, samples `map` in sRGB→linear, outputs with `opacity`. Transparent, `depthWrite` true.
- [ ] **Step 5:** `scene.js`: replace the globe's MeshStandardMaterial with `createMoonMaterial`; load the normal map with the WAC texture; drive `sunDirection` from the existing `sun.position` and `opacity` from the existing fade; backdrop mode uses `earthshine 0.6`, story `1.0`.
- [ ] **Step 6:** Run `moon` check (PASS), `bench` (0 over 20 ms), view `output/webcheck/moon.png`. Commit `feat: photoreal Moon — lunar reflectance, LOLA relief, Earthshine`.

### Task 3: Workspaces upgrade — glass, metrics, toasts, skeletons (item 4a)

**Files:**
- Modify: `web/app.html`, `web/css/app.css`, `web/js/app.js`, `web/js/results.js`, `web/js/ui.js`
- Create: `tools/webcheck/checks/app-shell.mjs`

**Interfaces:**
- Produces in `ui.js`: `export function toast(message, kind = "info")`, `export function countUp(el, to, {decimals, suffix, ms=900})`, `export function skeleton(aspect = "4 / 3") -> HTMLElement`.

- [ ] **Step 1 (check):** `app-shell.mjs` — `/app`: rail has `backdrop-filter` ≠ none; after clicking Run on quick demo and waiting for the report, each `.metric-value` has `data-counted="true"` and its text equals the final value; a `.toast` appears containing "Registered"; figure frames show `.skeleton` before images load (throttle via `Network.emulateNetworkConditions`). Run: FAIL.
- [ ] **Step 2:** Rail: glass (rgba(10,10,10,.55) + blur 18px + inner hairline), active workspace gets a sliding indicator; main header gets a sticky condensed bar matching the landing capsule.
- [ ] **Step 3:** `countUp` (requestAnimationFrame, easeOutCubic, instant under reduced motion) used by `renderResults` for RMSE, inliers, ratio, latency, MC and GT metrics.
- [ ] **Step 4:** `toast` stack bottom-right (glass, auto-dismiss 4 s, `role=status`); fired on run success, failure, basemap fetch, window read.
- [ ] **Step 5:** `figure()` wraps images in a skeleton shimmer until `load`.
- [ ] **Step 6:** Run `app-shell` (PASS) and `smoke`; commit `feat: workspaces — glass rail, count-up metrics, toasts, skeletons`.

### Task 4: Workspaces — six-stage progress ring (item 4b)

**Files:** Create `web/js/ring.js`, `tools/webcheck/checks/ring.mjs`; Modify `web/js/app.js`, `web/css/app.css`

**Interfaces:**
- Produces: `export function progressRing({steps: string[]}) -> {el, set(step, message), complete(text), fail(text)}`; six arc segments, centre shows step number and message.

- [ ] **Step 1 (check):** `ring.mjs` — run quick demo; poll every 150 ms; record `data-step` values seen on `.ring`; assert monotonic, reaches 6, ends `data-state=complete`. Run: FAIL.
- [ ] **Step 2:** Implement SVG ring (r=54, six arcs with 4° gaps, completed arcs `--ink`, active arc animated dash, pending `--line-strong`), stage labels from the pipeline messages; replace the bar in `progressPanel` while keeping the text log beneath.
- [ ] **Step 3:** Fusion uses one ring per sensor in a row.
- [ ] **Step 4:** Run `ring` (PASS); commit `feat: workspaces — six-stage progress ring`.

### Task 5: Workspaces — ⌘K command palette (item 4c)

**Files:** Create `web/js/palette.js`, `tools/webcheck/checks/palette.mjs`; Modify `web/js/app.js`, `web/css/app.css`, `web/app.html`

**Interfaces:**
- Produces: `export function createPalette(commands: {id, label, hint?, run: () => void}[]) -> {open(), close()}`; opens on ⌘K / Ctrl+K and `/`.

- [ ] **Step 1 (check):** `palette.mjs` — press Meta+K: `.palette[open]` exists and input is focused; type "fusion", press Enter: `location.hash === "#fusion"`; Escape closes and returns focus. Run: FAIL.
- [ ] **Step 2:** Commands: go to each workspace, run the current workspace, toggle MC Dropout / hierarchical / dense fallback, reset settings, open landing page, open API docs. Fuzzy match on label (subsequence scoring), arrow keys, Enter, Escape, focus trap, `role=dialog aria-modal`.
- [ ] **Step 3:** Rail footer hint "⌘K".
- [ ] **Step 4:** Run `palette` (PASS); commit `feat: workspaces — command palette`.

### Task 6: Workspaces — 3D results view (item 4d)

**Files:** Create `web/js/results3d.js`, `tools/webcheck/checks/results3d.mjs`; Modify `web/js/results.js`

**Interfaces:**
- Consumes: result image URLs `/api/results/{id}/image/{reference,source_on_reference,warped}.png`, `summary.matches`, `summary.sizes`.
- Produces: `export function mountResults3D(container, summary) -> {dispose()}`.

- [ ] **Step 1 (check):** `results3d.mjs` — run quick demo, open tab "3D view", wait 2 s, screenshot the tab region: pixel standard deviation > 12 (not blank); toggling "Before / After" sets `data-mode`. Run: FAIL.
- [ ] **Step 2:** Scene: reference as a lit plane; source layer floats above at an offset and rotation from the naive placement, then settles onto the reference with an overshoot; verified matches drawn as white arcs from source to reference points, rejected in red that fade; orbit on drag, auto-rotate slowly; Before/After control swaps the floating layer between naive and warped textures. Dispose on tab change.
- [ ] **Step 3:** Add tab "3D view" first in the tab bar when WebGL is available.
- [ ] **Step 4:** Run `results3d`, `bench` for `/app` scroll; commit `feat: workspaces — 3D results view`.

### Task 7: Cinematic intro (item 2)

**Files:** Create `web/js/intro.js`, `tools/webcheck/checks/intro.mjs`; Modify `web/index.html`, `web/css/landing.css`, `web/js/landing.js`, `web/js/scene.js`

**Interfaces:**
- Consumes: scene API. Produces in scene: `intro(progress: 0..1)` — stars opacity scale and globe vertical offset (rise from −0.9 to 0).
- Produces: `export function playIntro({scene, onDone}) -> {skip()}`; sets `localStorage["ll-intro-seen"]="1"`.

- [ ] **Step 1 (check):** `intro.mjs` — clear localStorage; load `/`; at 400 ms `.intro` visible and headline `.line-inner` animation is paused; at 3.4 s `body.intro-done` and headline animation finished; reload: `.intro` never shown; reload with storage cleared then press Space at 300 ms: `intro-done` within 500 ms. Run: FAIL.
- [ ] **Step 2:** Overlay with a centred SVG crosshair (four arms + circle) and a Skip button; timeline 0–0.8 s stars in, 0.4–1.9 s Moon rises, 1.4–2.4 s crosshair sweeps from 1.8× scale and locks with overshoot, 2.4–2.9 s overlay fades; hero entrance animations gated by `body:not(.intro-done) … { animation-play-state: paused }`.
- [ ] **Step 3:** Skip on click, keydown, wheel, touchstart; reduced motion or seen-flag → `intro-done` immediately.
- [ ] **Step 4:** Run `intro` (PASS), `bench`; commit `feat: first-visit cinematic intro`.

### Task 8: Hands-on demo (item 3)

**Files:** Create `web/js/playground.js`, `tools/webcheck/checks/playground.mjs`; Modify `web/index.html`, `web/css/landing.css`

**Interfaces:**
- Consumes: `web/assets/lunar/pole_nac_1024.jpg`, `story_strip.jpg`, `story_tiepoints.json`, `pole_meta.json`.
- Produces: section `#try` with `data-state` ∈ `idle | dragging | matching | registered`.

- [ ] **Step 1 (check):** `playground.mjs` — scroll to `#try`; drag the strip handle 180 px right and 60 px down; within 3.5 s `data-state=registered`; the strip's centre is within 6 px of the target computed from `pole_meta.true_uv`; readout shows the verified and candidate counts from the JSON. Run: FAIL.
- [ ] **Step 2:** Canvas stage (2D): terrain crop centred between true and nominal positions; strip drawn at a user-draggable position with 11° rotation; on release: tie-point lines animate from strip points to terrain points (staggered), rejected turn red and fade, then the strip tweens to the true pose with overshoot and a reticle locks; "Reset" returns to idle.
- [ ] **Step 3:** Keyboard alternative: focusable strip, arrow keys move, Enter registers.
- [ ] **Step 4:** Run `playground` (PASS), `bench`; commit `feat: hands-on registration demo`.

### Task 9: Gallery bake and section (item 5a)

**Files:** Modify `tools/build_web_assets.py` (add `gallery()`), `web/index.html`, `web/css/landing.css`; Create `web/js/sections.js`, `web/assets/gallery/*`, `tools/webcheck/checks/gallery.mjs`; Test `tests/test_assets.py`

**Interfaces:**
- Consumes: `src.service.load_catalogue()["examples"]` (public NASA/JAXA/USGS pairs only), `LunarRegistrationPipeline.run`.
- Produces: `web/assets/gallery/gallery.json` — list of `{slug, name, badge, desc, before, after, inliers, candidates, gt_rmse}`; images `<slug>_before.jpg` (naive 50/50 overlay) and `<slug>_after.jpg` (warped 50/50 overlay), longest side 900 px.

- [ ] **Step 1 (test):** `test_gallery_manifest_matches_files_and_has_no_isro_imagery` — every entry's files exist, `gt_rmse` finite, and no slug or name contains "ohrc", "tmc", "iirs", "isro" or "pradan". Run: FAIL.
- [ ] **Step 2:** Implement `gallery()` (skip the synthetic control and anything whose source path is under `data/real/isro`); run it; test PASS.
- [ ] **Step 3 (check):** `gallery.mjs` — section `#gallery` has ≥4 cards; dragging a card's divider changes its `--split`; horizontal track scrolls with snap. Run: FAIL.
- [ ] **Step 4:** Section markup + `sections.js` gallery sliders (pointer and keyboard). Run check: PASS. Commit `feat: gallery of real registrations`.

### Task 10: Under the hood, Proof charts, footer (items 5b–5d)

**Files:** Modify `web/index.html`, `web/css/landing.css`, `web/js/sections.js`; Create `web/assets/benchmarks.json`, `tools/webcheck/checks/sections.mjs`

**Interfaces:**
- Produces: `benchmarks.json` = `{headline: [{kind, runs, median_gt_rmse, best}], scale_gap: [{ratio, flat, bridge}], source: "docs/BENCHMARKS.md"}` with values copied from BENCHMARKS.md §3 and §6a (first table).

- [ ] **Step 1 (check):** `sections.mjs` — scroll `#pipeline` into view: all five stage nodes get `data-lit` in order within 2.5 s; scroll `#proof`: bars reach heights proportional to `median_gt_rmse` (±2 px) and the scale-gap line path length > 0; footer contains the wordmark, links to `/app#quick`, `/app#fusion`, `/app#register`, and the data-credit text; no horizontal overflow at 1487 px. Run: FAIL.
- [ ] **Step 2:** Pipeline: SVG nodes (Ingest → Normalise → DINOv2 + SuperPoint/LightGlue → RANSAC + checks → Warp + GeoTIFF) with travelling pulse along connectors; IntersectionObserver lights nodes in sequence.
- [ ] **Step 3:** Proof: bar chart (median GT RMSE by pair kind, log-free linear axis, sub-pixel line at 0.5 px) and scale-gap line chart (flat vs bridge); animate on view; labels in Plex Mono; values from the JSON.
- [ ] **Step 4:** Footer: oversized outlined "LunarLens" wordmark, three link columns (Product, Project, Data), data credits and licences, back-to-top.
- [ ] **Step 5:** Run `sections` (PASS), `bench`; commit `feat: pipeline, proof and footer sections`.

### Task 11: Film finish, crosshair cursor, typography (items 6–8)

**Files:** Modify `tools/build_web_assets.py` (`fonts()` adds IBM Plex Mono 400/500 woff2 + OFL from `@fontsource/ibm-plex-mono@5.1.0`), `web/css/base.css`, `web/css/landing.css`, `web/css/app.css`, `web/js/scene.js`; Create `web/js/cursor.js`, `tools/webcheck/checks/polish.mjs`

**Interfaces:**
- Produces: CSS token `--mono: "IBM Plex Mono", ui-monospace, …`; `initCursor()` in `cursor.js`.

- [ ] **Step 1 (check):** `polish.mjs` — `document.fonts.check('500 12px "IBM Plex Mono"')` true after load; `.grain` overlay exists with opacity ≤ 0.08; moving the mouse over the hero CTA gives `.cursor.is-snapped` whose box encloses the CTA; cursor hidden when `(pointer: coarse)` emulated; `bench` 0 over 20 ms. Run: FAIL.
- [ ] **Step 2:** Fonts bake + `@font-face`; switch readout labels, chapter indices, rail numbers, lock label, metric labels and code blocks to `--mono`.
- [ ] **Step 3:** Grain: fixed pseudo-element with an inline SVG `feTurbulence` data URI, opacity .06, `mix-blend-mode: overlay`, stepped animation of background-position at 8 fps (none under reduced motion); vignette radial gradient on `.plate`.
- [ ] **Step 4:** Tie-point glow: second additive `Points` set per verified tie-point with a soft radial sprite (32 px texture generated on a canvas), opacity follows the verified set.
- [ ] **Step 5:** Cursor: dot + ring following with lag; ring morphs to the hovered interactive element's rounded rect (`.is-snapped`); native cursor hidden on landing only for fine pointers.
- [ ] **Step 6:** Run `polish` (PASS); commit `feat: film finish, crosshair cursor, Plex Mono`.

### Task 12: Brand kit (item 9)

**Files:** Create `web/brand/favicon.svg`, `web/brand/icon-180.png`, `web/brand/icon-512.png`, `web/brand/og-image.png`, `web/og.html`, `web/site.webmanifest`, `tools/webcheck/og.mjs`; Modify `web/index.html`, `web/app.html`, `server/app.py`; Test `tests/test_api.py`

- [ ] **Step 1 (test):** `test_brand_routes` — `/favicon.ico` redirects to `/static/brand/favicon.svg`, `/site.webmanifest` is JSON with `name == "LunarLens"` and two icons, `/static/brand/og-image.png` is 1200×630. Run: FAIL.
- [ ] **Step 2:** `favicon.svg` from the mark; `og.html` composition (globe poster, headline, mark, readout) at 1200×630; `tools/webcheck/og.mjs` renders it and the two PNG icons via `Page.captureScreenshot` with clip.
- [ ] **Step 3:** Routes in `server/app.py`; `<link rel=icon>`, `apple-touch-icon`, `manifest`, `theme-color` in both pages.
- [ ] **Step 4:** Run pytest (PASS); commit `feat: brand kit — favicon, icons, Open Graph image, manifest`.

### Task 13: Accessibility pass (item 10)

**Files:** Create `tools/webcheck/checks/a11y.mjs`; Modify pages, CSS and JS as findings require

- [ ] **Step 1 (check):** `a11y.mjs` — on `/` and `/app`: every visible text node's computed contrast against its effective background ≥ 4.5 (≥ 3 for ≥ 24 px or ≥ 19 px bold); tabbing 40 times visits only visible elements and each has a non-`none` focus outline; landing has a skip link to `#main-content`; the chapter rail, palette and playground have accessible names; with reduced motion emulated no element has a running CSS animation longer than 0.01 s after load. Run: expect failures; list them.
- [ ] **Step 2:** Fix each finding (token contrast adjustments such as `--faint`, `--strip` on dark glass, missing labels, focus styles).
- [ ] **Step 3:** Run `a11y` (PASS), `smoke`; commit `fix: accessibility pass — contrast, focus, names, reduced motion`.

### Task 14: SEO and sharing (item 11)

**Files:** Modify `web/index.html`, `web/app.html`, `server/app.py`; Test `tests/test_api.py`

- [ ] **Step 1 (test):** `test_landing_has_share_metadata` — `/` HTML contains `meta name="description"`, `og:title`, `og:image` pointing at `/static/brand/og-image.png`, `twitter:card=summary_large_image`, one `application/ld+json` block parsing to `@type: SoftwareApplication`; `/robots.txt` returns `User-agent: *`. Run: FAIL.
- [ ] **Step 2:** Apply the searchfit-seo on-page and schema-markup guidance: tags, JSON-LD (name, applicationCategory "ScientificApplication", operatingSystem, offers price 0, description), `/robots.txt` route; `/app` gets `noindex` (a tool, not content).
- [ ] **Step 3:** Run pytest (PASS); commit `feat: share metadata, JSON-LD and robots.txt`.

### Task 15: Final regression sweep (item 12, close-out)

- [ ] **Step 1:** Run every check: `node tools/webcheck/run.mjs smoke moon app-shell ring palette results3d intro playground gallery sections polish a11y` and `node tools/webcheck/bench.mjs`; `pytest tests`.
- [ ] **Step 2:** Capture baselines into `output/webcheck/baseline/` for `hero`, `chapter-c`, `registered`, `gallery`, `proof`, `app-report`; document the refresh command in `docs/WEB.md`.
- [ ] **Step 3:** Mobile sanity: at 375×812 and 768×1024, `scrollWidth === innerWidth` on `/` and `/app`, no console errors.
- [ ] **Step 4:** Update `docs/WEB.md` (new sections, harness usage, asset rebuild steps); commit `docs: web frontend — stunning pass and quality harness`.
