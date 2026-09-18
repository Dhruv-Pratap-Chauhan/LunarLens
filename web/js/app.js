// Workspaces: quick demo, multi-sensor fusion and register-any-pair.
// Quick demo, multi-sensor fusion and register-any-pair, with the same settings,
// the same messages and the same evaluation report.

import { createScene, webglAvailable } from "./scene.js";
import { ApiError, getJSON, postJSON, runJob } from "./api.js";
import { renderResults } from "./results.js";
import { progressRing } from "./ring.js";
import { createPalette } from "./palette.js";
import { h, mount, clear, rich, fx, note, figure, table, loadImage, pixels, segmented, toast } from "./ui.js";

const state = {
  health: null,
  datasets: null,
  settings: null,
  products: null,
};
const settingsListeners = new Set();

// ── backdrop ────────────────────────────────────────────────────────────────
const backdrop = document.querySelector(".backdrop-canvas");
// Arriving from the landing page: pick up the globe at the same turn and skip
// the slow fade-in, so the two pages read as one continuous scene.
let handoff = null;
try {
  handoff = JSON.parse(sessionStorage.getItem("ll-handoff") || "null");
  sessionStorage.removeItem("ll-handoff");
} catch { /* storage unavailable */ }
if (handoff && Date.now() - handoff.at > 5000) handoff = null;
if (handoff) document.body.classList.add("handoff");
if (webglAvailable() && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
  createScene(backdrop, {
    mode: "backdrop",
    startClock: handoff ? handoff.clock + (Date.now() - handoff.at) / 1000 : 0,
    onReady: () => backdrop.classList.add("is-ready"),
  });
} else {
  document.body.classList.add("no-webgl");
}

// ── engine status ───────────────────────────────────────────────────────────
const statusEl = document.getElementById("engine-status");
const views = {
  quick: document.getElementById("ws-quick"),
  fusion: document.getElementById("ws-fusion"),
  register: document.getElementById("ws-register"),
};

async function boot() {
  let health;
  for (;;) {
    try {
      health = await getJSON("/api/health");
      if (health.status !== "starting") break;
      mount(statusEl, note("info", h("span", { class: "spinner", "aria-hidden": "true" }),
        "Engine starting — loading the models. This takes a moment on first launch."));
    } catch {
      mount(statusEl, note("warn", "Waiting for the engine to respond…"));
    }
    await new Promise((r) => setTimeout(r, 1500));
  }
  state.health = health;
  if (health.status === "error") {
    mount(statusEl, note("error", ...rich(`The engine failed to start: \`${health.error}\``)));
    document.getElementById("app-bar-engine")?.classList.add("is-error");
    return;
  }
  clear(statusEl);
  const engineChip = document.getElementById("app-bar-engine");
  if (engineChip) {
    engineChip.classList.add("is-ready");
    engineChip.querySelector("span").textContent = `Engine ready · ${health.device}`;
  }
  buildRail(health);
  try {
    state.datasets = await getJSON("/api/datasets");
  } catch (e) {
    mount(statusEl, note("error", `Could not load the datasets: ${e.message}`));
    return;
  }
  try {
    state.products = await getJSON("/api/products");
  } catch {
    state.products = [];
  }
  buildQuick();
  buildFusion();
  buildRegister();
  route();
}

// ── router ──────────────────────────────────────────────────────────────────
function route() {
  const key = (location.hash || "#quick").slice(1);
  const current = views[key] ? key : "quick";
  for (const [k, el] of Object.entries(views)) el.hidden = k !== current;
  document.querySelectorAll("[data-ws]").forEach((a) => {
    a.setAttribute("aria-current", a.dataset.ws === current ? "page" : "false");
  });
  const crumb = document.getElementById("app-bar-title");
  if (crumb) crumb.textContent = { quick: "Quick demo", fusion: "Multi-sensor fusion", register: "Register any pair" }[current];
  placeIndicator();
  window.scrollTo({ top: 0 });
}
window.addEventListener("hashchange", route);

// Sliding highlight behind the active workspace link.
function placeIndicator() {
  const indicator = document.querySelector(".switcher-indicator");
  const active = document.querySelector('.switcher a[aria-current="page"]');
  if (!indicator || !active) return;
  indicator.style.transform = `translateY(${active.offsetTop}px)`;
  indicator.style.height = `${active.offsetHeight}px`;
  indicator.classList.add("is-placed");
}
window.addEventListener("resize", placeIndicator);

// The top bar condenses once the page scrolls.
const appBar = document.querySelector(".app-bar");
const onAppScroll = () => appBar && appBar.classList.toggle("is-condensed", window.scrollY > 40);
window.addEventListener("scroll", onAppScroll, { passive: true });
onAppScroll();

// ── settings rail ───────────────────────────────────────────────────────────
function buildRail(health) {
  state.settings = { ...health.defaults };
  const onCPU = health.device === "cpu";
  const changed = () => settingsListeners.forEach((fn) => fn());

  const help = (text) => {
    const body = h("p", { class: "help-body", hidden: true }, text);
    const btn = h("button", { type: "button", class: "help-btn", "aria-label": "About this setting", "aria-expanded": "false",
      onclick: () => { body.hidden = !body.hidden; btn.setAttribute("aria-expanded", String(!body.hidden)); } }, "?");
    return [btn, body];
  };

  const slider = (key, label, text) => {
    const r = health.ranges[key];
    const out = h("output", { class: "slider-value" }, state.settings[key].toFixed(1));
    const input = h("input", { type: "range", min: r.min, max: r.max, step: r.step, value: state.settings[key], id: `set-${key}` });
    input.addEventListener("input", () => {
      state.settings[key] = Number(input.value);
      out.textContent = Number(input.value).toFixed(1);
      changed();
    });
    const [btn, body] = help(text);
    return h("div", { class: "field" },
      h("div", { class: "field-label" }, h("label", { for: `set-${key}` }, label), h("span", { class: "field-tools" }, out, btn)),
      input, body);
  };

  const toggle = (key, label, text) => {
    const input = h("input", { type: "checkbox", id: `set-${key}`, role: "switch" });
    input.checked = !!state.settings[key];
    input.addEventListener("change", () => { state.settings[key] = input.checked; changed(); });
    const [btn, body] = help(text);
    return h("div", { class: "field" },
      h("div", { class: "field-label" },
        h("label", { class: "switch", for: `set-${key}` }, input, h("span", { class: "switch-track", "aria-hidden": "true" }), label),
        btn),
      body);
  };

  mount(document.getElementById("settings"),
    h("p", { class: "rail-heading" }, "Algorithm tuning"),
    slider("clahe_clip", "CLAHE clip limit",
      "Strength of local contrast normalisation. Higher flattens harsher shadows (raise for extreme Sun-angle differences)."),
    slider("ransac_thresh", "RANSAC inlier threshold (px)",
      "Max reprojection error for a match to count as an inlier. Lower = stricter geometry, fewer but tighter tie-points."),
    h("p", { class: "rail-heading" }, "Advanced models"),
    toggle("enable_mc_dropout", "MC Dropout uncertainty",
      `${health.mc_dropout_passes} stochastic descriptor passes → per-tie-point confidence. Roughly doubles runtime` +
      (onCPU ? " — measured at ~12 s extra on this CPU-only machine, so it is off by default here." : ".")),
    toggle("enable_hierarchical", "Hierarchical coarse-to-fine",
      "3-stage 256 → 512 → 1024 px matching. Recommended for large scale or viewpoint gaps."),
    toggle("enable_dense_fallback", "Dense fallback when features fail",
      "If sparse keypoint matching finds no transform, retry with area correlation. Recovers pairs whose illumination " +
      "differs so much that no repeatable keypoints exist — grazing-lit polar imagery against an illumination-averaged basemap, for instance."));

  mount(document.getElementById("chips"),
    h("span", { class: "chip" }, "Engine ", h("b", {}, health.device)),
    h("span", { class: "chip" }, "Model ", h("b", {}, health.model_size)),
    h("span", { class: "chip" }, "DINOv2 ", h("b", {}, String(health.dinov2_variant).replace("dinov2_", ""))));
}

const SETTING_KEYS = ["clahe_clip", "ransac_thresh", "enable_mc_dropout", "enable_hierarchical", "enable_dense_fallback"];

function resultsContext({ fusion = false } = {}) {
  return {
    health: state.health,
    settingsMatch(ran) {
      if (!ran) return true;
      const now = fusion ? { ...state.settings, enable_mc_dropout: false } : state.settings;
      const was = fusion ? { ...ran, enable_mc_dropout: false } : ran;
      return SETTING_KEYS.every((k) => (typeof now[k] === "number" ? Math.abs(now[k] - was[k]) < 1e-9 : !!now[k] === !!was[k]));
    },
    onSettingsChange(fn, root) {
      const wrapped = () => (root.isConnected ? fn() : settingsListeners.delete(wrapped));
      settingsListeners.add(wrapped);
    },
  };
}

// ── shared pieces ───────────────────────────────────────────────────────────
function header(index, title, ...desc) {
  return h("header", { class: "ws-head" },
    h("p", { class: "eyebrow" }, `${index} / 03`),
    h("h1", {}, title),
    h("p", { class: "lede" }, ...desc));
}

// Live progress: a six-stage ring per run (one per sensor for fusion) beside
// the current status and a log of completed stages.
function progressPanel(label, sensors = null) {
  const status = h("p", { class: "progress-status" }, ...rich(`Registering **${label}**…`));
  const lines = h("ol", { class: "progress-lines" });
  const rings = sensors
    ? Object.fromEntries(sensors.map((sensor) => [sensor.key, progressRing({ size: 96 })]))
    : { main: progressRing() };
  const ringRow = h("div", { class: `ring-row${sensors ? " is-multi" : ""}` },
    Object.entries(rings).map(([key, ring]) => sensors
      ? h("div", { class: "ring-cell" }, ring.el, h("span", { class: "ring-caption" }, sensors.find((x) => x.key === key).meta.instrument))
      : ring.el));
  const el = h("div", { class: "progress", role: "status", "aria-live": "polite" },
    ringRow, h("div", { class: "progress-text" }, status, lines));
  let current = sensors ? null : rings.main;
  return {
    el,
    status(text, kind = "running") {
      mount(status, ...rich(text));
      el.dataset.state = kind;
    },
    step(ev) {
      if (current) current.set(ev.step, ev.total);
      if (sensors) return;                      // fusion logs one line per sensor instead
      mount(status, ...rich(`Step ${ev.step}/${ev.total} — ${ev.message}`));
      lines.append(h("li", {}, h("b", {}, `${ev.step}/${ev.total}`), " ", ev.message));
    },
    sensorStart(key) { current = rings[key]; },
    sensorDone(key, ok) { ok ? rings[key].complete("Registered") : rings[key].fail("Rejected"); },
    line(text) { lines.append(h("li", {}, ...rich(text))); },
    finish(kind, text) {
      el.dataset.state = kind;
      mount(status, ...rich(text));
      if (!sensors) kind === "error" ? rings.main.fail("Failed") : rings.main.complete("Registered");
      if (kind !== "error") lines.hidden = true;
    },
  };
}

function settingsForm(kind) {
  const f = new FormData();
  f.append("kind", kind);
  f.append("settings", JSON.stringify(state.settings));
  return f;
}

function failureNote(e) {
  if (e instanceof ApiError) return note("error", e.message);
  return note("error", ...rich(`${e.message || "The run failed."}${e.hint ? ` ${e.hint}` : ""}`));
}

/** Run one registration job and render its report into `out`. */
async function runPair({ form, label, button, progressEl, out }) {
  button.disabled = true;
  const panel = progressPanel(label);
  mount(progressEl, panel.el);
  clear(out);
  try {
    const done = await runJob(form, {
      queued: (ev) => { if (ev.position > 0) panel.status(`Queued behind ${ev.position} run(s)…`); },
      progress: (ev) => panel.step(ev),
    });
    const summary = await getJSON(`/api/results/${done.result_id}`);
    const m = summary.metrics;
    if (summary.ok) {
      panel.finish("complete", `Registered in ${fx(m.elapsed_time_sec, 1)} s — ${m.inlier_match_count} tie-points, inlier RMSE ${fx(m.rmse, 3)} px`);
      toast(`Registered in ${fx(m.elapsed_time_sec, 1)} s — ${m.inlier_match_count} tie-points`, "success");
    } else {
      panel.finish("error", "No geometrically consistent matches found");
      toast("No geometrically consistent matches found", "error");
    }
    mount(out, renderResults(summary, resultsContext()));
    return summary;
  } catch (e) {
    panel.finish("error", e instanceof ApiError ? "Could not start the run" : "Registration failed");
    toast(e instanceof ApiError ? "Could not start the run" : "Registration failed", "error");
    mount(progressEl, panel.el, failureNote(e));
    return null;
  } finally {
    button.disabled = false;
  }
}

const runButton = (label) => h("button", { type: "button", class: "pill pill-run" }, h("span", {}, label));

// ── 01 quick demo ───────────────────────────────────────────────────────────
function buildQuick() {
  const d = state.datasets;
  const m1 = d.mode1;
  const el = views.quick;
  let desc;
  if (m1 && !m1.synthetic) {
    const s = m1.source, r = m1.reference, w = m1.applied_warp;
    const sign = w.rotation_deg >= 0 ? "+" : "−";
    desc = `Real spacecraft imagery. The moving image is a **${s.mission} ${s.instrument}** patch at ${s.resolution_m_per_px.toFixed(0)} m/px; ` +
      `the fixed reference is the **${r.mission} ${r.instrument}** global mosaic at ${r.resolution_m_per_px.toFixed(0)} m/px. ${m1.site_description} ` +
      `A documented pointing error (${sign}${Math.abs(w.rotation_deg).toFixed(0)}° rotation, ${w.scale.toFixed(2)}x scale, projective tilt) is applied on top of the ` +
      "real difference in resolution and footprint.";
  } else {
    desc = "Real imagery could not be prepared, so this is the synthetic control pair. " +
      "Check the network connection and restart to fetch the spacecraft datasets.";
  }
  const button = runButton("Run registration");
  const progressEl = h("div", { class: "progress-slot" });
  const out = h("div", { class: "results-slot" });
  button.addEventListener("click", () => runPair({ form: settingsForm("quick"), label: m1.label, button, progressEl, out }));

  mount(el,
    header("01", "Quick demo", ...rich(`${desc} Run the registration to align the moving image onto the fixed reference and score it against the known transform.`)),
    m1 && !m1.synthetic && note("info", ...rich("**Why NASA/JAXA imagery, not Chandrayaan-2's own?** ISRO's PRADAN portal does " +
      "not permit redistributing its products, so this demo substitutes public-domain " +
      "imagery of comparable resolution and modality. Real Chandrayaan-2 products can be " +
      "registered in **Register any pair**.")),
    d.real_error && note("warn", `Real imagery unavailable (${d.real_error}) — falling back to the synthetic control pair.`),
    h("div", { class: "pair" },
      figure(m1.source_url, "Source — moving image"),
      figure(m1.reference_url, "Reference — fixed basemap")),
    h("div", { class: "actions" }, button),
    progressEl, out);
}

// ── 02 multi-sensor fusion ──────────────────────────────────────────────────
function buildFusion() {
  const d = state.datasets;
  const m2 = d.mode2;
  const el = views.fusion;
  if (!m2) {
    mount(el,
      header("02", "Multi-sensor fusion", "Real spacecraft imagery is required for this workspace and could not be prepared."),
      note("error", `Datasets unavailable: ${d.real_error || "unknown error"}. This workspace needs the NASA Trek imagery — check connectivity and restart.`));
    return;
  }
  const base = m2.basemap;
  const button = runButton("Run multi-sensor co-registration");
  const progressEl = h("div", { class: "progress-slot" });
  const out = h("div", { class: "results-slot" });
  button.addEventListener("click", () => runFusion({ m2, button, progressEl, out }));

  mount(el,
    header("02", "Multi-sensor fusion", ...rich(
      `Co-registers three genuinely different instruments over **${m2.site}** onto one reference grid — an optical camera, ` +
      "a laser-altimeter terrain model and a spectral mineral map. Each stands in for one Chandrayaan-2 payload, and each arrives " +
      `with its own resolution, modality and pointing error. ${m2.site_description}`)),
    note("info", ...rich("**Why stand-ins, not Chandrayaan-2 imagery?** ISRO's PRADAN portal does not permit " +
      "redistributing its products, so this public workspace uses public-domain NASA/JAXA " +
      "imagery matched to each payload's resolution and modality. The registration engine " +
      "is identical to the one used on real Chandrayaan-2 products.")),
    h("h3", { class: "block-title" }, "Reference basemap (fixed target)"),
    figure(m2.basemap_url, `${base.mission} ${base.instrument} — ${base.resolution_m_per_px.toFixed(0)} m/px. Every sensor is aligned onto this grid.`, { class: "fig fig-wide" }),
    h("h3", { class: "block-title" }, "Source products (moving)"),
    h("div", { class: "triple" }, m2.sensors.map((s) => figure(s.url,
      `${s.meta.mission} ${s.meta.instrument} · ${s.meta.resolution_m_per_px.toFixed(0)} m/px · stands in for ${s.analog}`))),
    h("div", { class: "actions" }, button),
    progressEl, out);
}

async function runFusion({ m2, button, progressEl, out }) {
  button.disabled = true;
  const panel = progressPanel("three sensors", m2.sensors);
  panel.status("Co-registering three sensors…");
  mount(progressEl, panel.el);
  clear(out);
  const total = m2.sensors.length;
  let finished = 0;
  const outcome = {};
  try {
    const done = await runJob(settingsForm("fusion"), {
      progress: (ev) => panel.step(ev),
      sensor: (ev) => {
        if (ev.state === "running") {
          panel.sensorStart(ev.key);
          panel.status(`Registering ${ev.name} onto the basemap…`);
          return;
        }
        finished += 1;
        outcome[ev.key] = ev;
        panel.sensorDone(ev.key, ev.ok);
        if (!ev.ok) {
          panel.line(`**${ev.name}** — could not be registered (${ev.reason || "no valid transform"})`);
        } else {
          const gt = ev.gt_rmse != null ? `, ground-truth error ${fx(ev.gt_rmse, 2)} px` : "";
          panel.line(`**${ev.name}** — ${ev.inliers} tie-points, inlier RMSE ${fx(ev.rmse, 3)} px${gt}, ${fx(ev.seconds, 1)} s`);
        }
      },
    });
    const okCount = Object.values(outcome).filter((o) => o.ok).length;
    panel.status(`${okCount}/${Object.keys(outcome).length} sensors co-registered onto the basemap`, okCount === total ? "complete" : "error");
    toast(`Registered ${okCount} of ${total} sensors onto the basemap`, okCount === total ? "success" : "error");
    const summaries = {};
    await Promise.all(Object.entries(done.results).map(async ([k, rid]) => {
      summaries[k] = await getJSON(`/api/results/${rid}`);
    }));
    mount(out, fusedProduct(m2, done.fusion_id, summaries));
  } catch (e) {
    panel.finish("error", "Co-registration failed");
    toast("Co-registration failed", "error");
    progressEl.append(failureNote(e));
  } finally {
    button.disabled = false;
  }
}

function fusedProduct(m2, fid, summaries) {
  const keys = m2.sensors.map((s) => s.key).filter((k) => summaries[k]);
  const byKey = Object.fromEntries(m2.sensors.map((s) => [s.key, s]));
  const on = Object.fromEntries(keys.map((k) => [k, true]));
  const canvas = h("canvas", { class: "canvas-fill", role: "img", "aria-label": "Unified co-registered product" });

  const stale = note("info", "Settings changed since this run — run again to apply them.");
  const firstSettings = summaries[keys[0]]?.settings;
  const ctxFusion = resultsContext({ fusion: true });
  const root = h("section", { class: "report" });
  const syncStale = () => { stale.hidden = ctxFusion.settingsMatch(firstSettings); };
  syncStale();
  ctxFusion.onSettingsChange(syncStale, root);

  const layers = {};
  let basePixels = null;
  const draw = () => {
    if (!basePixels) return;
    const { width: w, height: hh } = basePixels;
    let comp = null;
    for (const k of keys) {
      if (!on[k] || !layers[k]) continue;
      const src = layers[k].data;
      if (!comp) {
        comp = new Float32Array(w * hh * 3);
        for (let i = 0, j = 0; i < src.length; i += 4, j += 3) { comp[j] = src[i]; comp[j + 1] = src[i + 1]; comp[j + 2] = src[i + 2]; }
      } else {
        // cv2.addWeighted(composite, 0.55, layer, 0.55, 0), clipped at the end.
        for (let i = 0, j = 0; i < src.length; i += 4, j += 3) {
          comp[j] = comp[j] * 0.55 + src[i] * 0.55;
          comp[j + 1] = comp[j + 1] * 0.55 + src[i + 1] * 0.55;
          comp[j + 2] = comp[j + 2] * 0.55 + src[i + 2] * 0.55;
        }
      }
    }
    const out = new ImageData(w, hh);
    const b = basePixels.data;
    for (let i = 0, j = 0; i < out.data.length; i += 4, j += 3) {
      out.data[i] = comp ? Math.min(255, comp[j]) : b[i];
      out.data[i + 1] = comp ? Math.min(255, comp[j + 1]) : b[i + 1];
      out.data[i + 2] = comp ? Math.min(255, comp[j + 2]) : b[i + 2];
      out.data[i + 3] = 255;
    }
    canvas.width = w;
    canvas.height = hh;
    canvas.getContext("2d").putImageData(out, 0, 0);
  };

  loadImage(`/api/fusion/${fid}/basemap.png`).then(async (base) => {
    basePixels = pixels(base);
    await Promise.all(keys.filter((k) => summaries[k].ok).map((k) =>
      loadImage(`/api/fusion/${fid}/${k}.png`).then((im) => { layers[k] = pixels(im, base.naturalWidth, base.naturalHeight); }).catch(() => {})));
    draw();
  }).catch((e) => root.append(note("warn", e.message)));

  const toggles = h("div", { class: "toggles" }, keys.map((k) => {
    const input = h("input", { type: "checkbox", id: `layer-${k}` });
    input.checked = true;
    input.addEventListener("change", () => { on[k] = input.checked; draw(); });
    return h("label", { class: "check", for: `layer-${k}` }, input, `${byKey[k].label} (${byKey[k].meta.instrument})`);
  }));

  const okKeys = keys.filter((k) => summaries[k].ok);
  const headers = ["Instrument", "Stands in for", "Inlier RMSE (px)", "Inliers", "Coverage"];
  const allGT = okKeys.length && okKeys.every((k) => summaries[k].metrics.gt_rmse != null);
  if (allGT) headers.push("GT error (px)");
  const rows = okKeys.map((k) => {
    const m = summaries[k].metrics;
    const row = [byKey[k].meta.instrument, byKey[k].analog, fx(m.rmse, 3), String(m.inlier_match_count), `${Math.round((m.distribution_coverage || 0) * 100)}%`];
    if (allGT) row.push(fx(m.gt_rmse, 2));
    return row;
  });

  // Inspect one sensor.
  const inspectOut = h("div", {});
  const showSensor = (k) => {
    if (!summaries[k].ok) mount(inspectOut, note("warn", "This sensor did not produce a valid registration in the last run."));
    else mount(inspectOut, renderResults(summaries[k], ctxFusion));
  };
  const picker = segmented(keys.map((k) => ({ value: k, label: byKey[k].meta.instrument })), keys[0], showSensor, "Sensor");
  const inspect = h("details", { class: "disclosure" },
    h("summary", {}, "Inspect a single sensor's full report"),
    h("div", { class: "disclosure-body" }, picker, inspectOut));
  inspect.addEventListener("toggle", () => { if (inspect.open && !inspectOut.firstChild) showSensor(keys[0]); }, { once: true });

  root.append(
    h("header", { class: "report-head" }, h("p", { class: "eyebrow" }, "Fused multi-sensor product"),
      h("h2", { class: "report-title" }, "Unified co-registered product")),
    stale,
    h("p", { class: "caption" }, "Toggle layers to see the spectral mineral map and the terrain model land on the " +
      "high-resolution optical base — all resampled into one coordinate system."),
    toggles,
    h("div", { class: "split split-wide" },
      h("figure", { class: "fig" }, h("div", { class: "fig-frame" }, canvas), h("figcaption", {}, "Unified co-registered product")),
      h("div", {},
        h("h3", {}, "Per-sensor accuracy"),
        table(headers, rows),
        h("p", { class: "caption" }, "Coverage = share of the 4x4 grid holding at least one verified tie-point. " +
          "GT error compares the recovered transform with the one derived from each " +
          "product's geographic footprint; on cross-mission pairs it also contains the " +
          "real georeferencing offset between the two archives."))),
    inspect);
  return root;
}

// ── 03 register any pair ────────────────────────────────────────────────────
function buildRegister() {
  const d = state.datasets;
  const el = views.register;
  const reg = {
    example: null,
    srcFile: null, refFile: null,
    product: null,      // { index, info }
    window: null,       // API window response + name
    basemap: null,      // API basemap response
    pairKey: null,
  };

  const pairSlot = h("div", { class: "pair-slot" });
  const progressEl = h("div", { class: "progress-slot" });
  const out = h("div", { class: "results-slot" });
  const uploadWarnings = h("div", { class: "report-notes" });

  // Bundled examples.
  const exampleGrid = h("div", { class: "gallery" }, d.examples.map((ex) => h("div", { class: "gallery-item" },
    figure(ex.source_url, `${ex.badge} · ${ex.name}`),
    h("p", { class: "caption" }, ex.desc),
    h("button", { type: "button", class: "ghost", onclick: () => { reg.example = ex; examples.open = false; refresh(); pairSlot.scrollIntoView({ behavior: "smooth", block: "start" }); } }, "Use this pair"))));
  const examples = h("details", { class: "disclosure" },
    h("summary", {}, "Bundled example pairs"), h("div", { class: "disclosure-body" }, exampleGrid));

  // Uploads.
  const drop = (label, key) => {
    const name = h("span", { class: "drop-name" }, "PNG, JPG or TIFF");
    const input = h("input", { type: "file", accept: ".png,.jpg,.jpeg,.tif,.tiff,image/png,image/jpeg,image/tiff", class: "drop-input", "aria-label": label });
    const clearBtn = h("button", { type: "button", class: "drop-clear", hidden: true, "aria-label": `Remove ${label}` }, "×");
    const zone = h("div", { class: "drop" }, h("span", { class: "drop-label" }, label), name, input, clearBtn);
    const set = (file) => {
      reg[key] = file;
      name.textContent = file ? `${file.name} · ${(file.size / 1e6).toFixed(1)} MB` : "PNG, JPG or TIFF";
      zone.classList.toggle("has-file", !!file);
      clearBtn.hidden = !file;
      if (!file) input.value = "";
      refresh();
    };
    input.addEventListener("change", () => set(input.files[0] || null));
    clearBtn.addEventListener("click", () => set(null));
    zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("is-over"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("is-over"));
    zone.addEventListener("drop", (e) => { e.preventDefault(); zone.classList.remove("is-over"); if (e.dataTransfer.files[0]) set(e.dataTransfer.files[0]); });
    return zone;
  };

  const productPanel = buildProductPanel(reg, () => refresh());

  mount(el,
    header("03", "Register any pair", ...rich("Upload a **moving** image and a **fixed** reference — any lunar imagery, any sensor, any lighting — " +
      "or pick a bundled example. The same pipeline runs either way and returns the full evaluation report.")),
    examples,
    h("h3", { class: "block-title" }, "Upload your own pair"),
    h("div", { class: "pair" }, drop("Moving source image", "srcFile"), drop("Fixed reference image", "refFile")),
    productPanel,
    uploadWarnings,
    pairSlot, progressEl, out);

  function active() {
    if (reg.window && (reg.basemap || reg.refFile)) {
      const refName = reg.basemap ? "fetched basemap" : reg.refFile.name;
      return {
        kind: "product",
        key: `product:${reg.window.window_id}:${reg.basemap ? reg.basemap.basemap_id : `${reg.refFile.name}:${reg.refFile.size}`}`,
        label: `${reg.window.name} [${reg.window.line0}:${reg.window.size}] → ${refName}`,
        source: reg.window.preview_url,
        reference: reg.basemap ? reg.basemap.preview_url : reg.refFile,
      };
    }
    if (reg.window) return { pending: true };
    if (reg.srcFile && reg.refFile) {
      return {
        kind: "upload",
        key: `upload:${reg.srcFile.name}:${reg.srcFile.size}:${reg.refFile.name}:${reg.refFile.size}`,
        label: `${reg.srcFile.name} → ${reg.refFile.name}`,
        source: reg.srcFile, reference: reg.refFile,
      };
    }
    if (reg.example) {
      return { kind: "example", key: `example:${reg.example.index}`, label: reg.example.name,
        source: reg.example.source_url, reference: reg.example.reference_url, example: reg.example };
    }
    return null;
  }

  function preview(src, caption) {
    if (typeof src === "string") return figure(src, caption);
    const isTiff = /\.tiff?$/i.test(src.name);
    if (isTiff) return h("figure", { class: "fig" }, h("div", { class: "fig-frame fig-empty" }, h("span", {}, "TIFF preview is not shown in the browser")), h("figcaption", {}, caption));
    const url = URL.createObjectURL(src);
    const f = figure(url, caption);
    f.querySelector("img").addEventListener("load", () => URL.revokeObjectURL(url), { once: true });
    return f;
  }

  function refresh() {
    const a = active();
    const key = a && a.key;
    if (key !== reg.pairKey) {
      reg.pairKey = key;
      clear(out);
      clear(progressEl);
      clear(uploadWarnings);
    }
    if (!a) {
      mount(pairSlot, h("p", { class: "caption" }, "Drop two images above, or open the bundled-pairs panel."));
      return;
    }
    if (a.pending) {
      mount(pairSlot, note("info", ...rich("Product window loaded. Fetch the basemap above, or upload a **fixed reference image**, to register it against.")));
      return;
    }
    const button = runButton("Register this pair");
    button.addEventListener("click", async () => {
      const form = settingsForm(a.kind);
      if (a.kind === "example") form.append("example", String(a.example.index));
      if (a.kind === "upload") {
        form.append("source", reg.srcFile, reg.srcFile.name);
        form.append("reference", reg.refFile, reg.refFile.name);
      }
      if (a.kind === "product") {
        form.append("window_id", reg.window.window_id);
        if (reg.basemap) form.append("basemap_id", reg.basemap.basemap_id);
        else form.append("reference", reg.refFile, reg.refFile.name);
      }
      clear(uploadWarnings);
      await runPair({ form, label: a.label, button, progressEl, out });
    });
    mount(pairSlot,
      a.kind === "example" && note("info",
        h("p", {}, ...rich(`Loaded example: **${a.example.name}** — ${a.example.desc}`)),
        h("button", { type: "button", class: "ghost", onclick: () => { reg.example = null; refresh(); } }, "Clear selection")),
      h("div", { class: "pair" }, preview(a.source, `Source — ${a.label}`), preview(a.reference, "Reference")),
      h("div", { class: "actions" }, button));
  }

  refresh();
}

// Always shown, like a device scan should be: when nothing is found it says
// where it looked and offers to look again, instead of silently disappearing.
function buildProductPanel(reg, onChange) {
  const opts = state.health.product_options;
  const search = state.health.product_search || { dirs: [], max_depth: 6 };
  const body = h("div", { class: "disclosure-body" });
  const summary = h("summary", {});
  const panel = h("details", { class: "disclosure" }, summary, body);

  const scanButton = (label, cls) => {
    const btn = h("button", { type: "button", class: cls }, cls.includes("pill") ? h("span", {}, label) : label);
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      try {
        state.products = await getJSON("/api/products?refresh=true");
      } catch (e) {
        body.append(note("error", `Could not scan for products: ${e.message}`));
        btn.disabled = false;
        return;
      }
      reg.product = reg.window = reg.basemap = null;
      onChange();
      populate();
    });
    return btn;
  };

  function populate() {
    const products = state.products || [];
    summary.textContent = `Read from a local PDS4 product (${products.length} found on this machine)`;
    if (!products.length) {
      mount(body,
        h("p", { class: "caption" }, ...rich(
          `No PDS4 products found. Scanned ${search.dirs.map((d) => `\`${d}\``).join(" and ")}, up to ${search.max_depth} folders deep. ` +
          (search.help || ""))),
        h("div", { class: "actions" }, scanButton("Scan again", "pill pill-small")));
      return;
    }

    const select = h("select", { id: "lp-product" }, products.map((p) =>
      h("option", { value: String(p.index) }, `${p.name}  (${(p.size_bytes / 1e9).toFixed(2)} GB)`)));
    const productInfo = h("div", {});
    const windowSlot = h("div", {});
    const basemapSlot = h("div", {});

    const clearProduct = () => {
      reg.window = null;
      reg.basemap = null;
      clear(windowSlot);
      clear(basemapSlot);
      onChange();
    };

    function renderProduct() {
      const p = products[Number(select.value)];
      reg.product = p;
      const bands = p.count > 1 ? ` · ${p.count} bands` : "";
      const band = h("input", { type: "number", min: "1", max: String(p.count), step: "1", value: "1", id: "lp-band" });
      const line = h("input", { type: "number", min: "0", max: String(p.height - 1), step: "1000", value: String(Math.min(31260, Math.floor(p.height / 2))), id: "lp-line" });
      const samp = h("input", { type: "number", min: "0", max: String(p.width - 1), step: "500", value: String(Math.floor(p.width / 2)), id: "lp-samp" });
      const size = h("select", { id: "lp-size" }, opts.window_sizes.map((s) => h("option", { value: String(s), selected: s === 4096 }, String(s))));
      const range = h("p", { class: "caption" });
      const clampInt = (input, lo, hi) => Math.max(lo, Math.min(hi, Math.round(Number(input.value) || 0)));
      const updateRange = () => {
        const sz = Math.min(Number(size.value), p.width, p.height);   // the server clips the same way
        const half = Math.floor(sz / 2);
        const line0 = Math.max(0, Math.min(p.height - sz, clampInt(line, 0, p.height - 1) - half));
        const samp0 = Math.max(0, Math.min(p.width - sz, clampInt(samp, 0, p.width - 1) - half));
        range.textContent = `lines ${line0}–${line0 + sz}, samples ${samp0}–${samp0 + sz} — ` +
          `${(sz * sz / 1e6).toFixed(1)} Mpx, ${((sz * sz) / (p.width * p.height) * 100).toFixed(2)}% of the strip`;
      };
      [line, samp, size].forEach((i) => i.addEventListener("input", updateRange));
      updateRange();

      const read = h("button", { type: "button", class: "pill pill-small" }, h("span", {}, "Read window as source"));
      read.addEventListener("click", async () => {
        read.disabled = true;
        mount(windowSlot, note("info", h("span", { class: "spinner", "aria-hidden": "true" }), "Reading window…"));
        try {
          const w = await postJSON(`/api/products/${p.index}/window`, {
            line: clampInt(line, 0, p.height - 1), sample: clampInt(samp, 0, p.width - 1),
            size: Number(size.value), band: p.count > 1 ? clampInt(band, 1, p.count) : 1,
          });
          reg.window = { ...w, name: p.name };
          toast(`Read a ${w.size} px window in ${w.read_ms} ms`, "success");
          reg.basemap = null;
          renderWindow(p);
          onChange();
        } catch (e) {
          mount(windowSlot, note("error", `Could not read that product: ${e.message}`));
        } finally {
          read.disabled = false;
        }
      });

      mount(productInfo,
        h("p", { class: "caption" }, `${p.driver} · ${p.width} x ${p.height} ${p.dtype}${bands} · ${Math.round(p.megapixels)} megapixels · read windowed, the file is never loaded whole`),
        p.count > 1 && h("p", { class: "caption" }, `This product is a spectral cube with ${p.count} bands. Registration matches on one band at a time — pick the one to use.`),
        p.count > 1 && h("label", { class: "field field-inline", for: "lp-band" }, h("span", { class: "field-label" }, "Band"), band),
        h("div", { class: "row3" },
          h("label", { class: "field", for: "lp-line" }, h("span", { class: "field-label" }, "Centre line"), line),
          h("label", { class: "field", for: "lp-samp" }, h("span", { class: "field-label" }, "Centre sample"), samp),
          h("label", { class: "field", for: "lp-size" }, h("span", { class: "field-label" }, "Window (px)"), size)),
        range,
        h("div", { class: "actions" }, read));
    }

    function renderWindow(p) {
      const w = reg.window;
      const clearBtn = h("button", { type: "button", class: "ghost", onclick: clearProduct }, "Clear");
      mount(windowSlot,
        note("success", ...rich(`Read ${w.size} x ${w.size} from \`${w.name}\` in ${w.read_ms} ms — ${w.megabytes.toFixed(1)} MB of a ${w.product_gigabytes.toFixed(2)} GB product.`)),
        h("div", { class: "actions" }, clearBtn));
      renderBasemap(p);
    }

    function renderBasemap(p) {
      if (!p.has_geometry) {
        mount(basemapSlot, h("p", { class: "caption" }, "This bundle shipped no geometry table, so the basemap cannot be located automatically — upload a reference above instead."));
        return;
      }
      let margin = 3.0, zoom = 12;
      const advisory = h("div", {});
      const status = h("div", {});
      const updateAdvisory = async () => {
        try {
          const a = await getJSON(`/api/products/${p.index}/advisory?window_id=${encodeURIComponent(reg.window.window_id)}&margin=${margin}`);
          const msg = `Fetches ${a.basemap_km.toFixed(2)} km of basemap around a ${(a.footprint_m / 1000).toFixed(2)} km source — holds the source fully inside for up to **${Math.round(a.tolerance_m)} m** of position error.`;
          const pct = Math.round(a.overlap * 100);
          if (a.warn) {
            mount(advisory, note("warn", ...rich(`${msg} This strip's error is **${Math.round(a.bias_m)} m**, which would leave only **${pct}%** of the source overlapping the basemap. Measured: 23% is rejected, 73% registers. Raise the margin.`)));
          } else {
            mount(advisory, h("p", { class: "caption" }, ...rich(`${msg} At this strip's ${Math.round(a.bias_m)} m error that leaves ${pct}% of the source overlapping.`)));
          }
        } catch {
          clear(advisory);   // an advisory must never block the fetch
        }
      };
      const marginSeg = segmented(opts.margins.map((m) => ({ value: m, label: `${m.toFixed(1)}×` })), margin, (v) => { margin = v; updateAdvisory(); }, "Footprint margin");
      const zoomSel = h("select", { id: "lp-zoom" }, opts.zooms.map((z) =>
        h("option", { value: String(z), selected: z === zoom }, `z=${z} (${((2 * 931070) / (2 ** z * 256)).toFixed(2)} m/px)`)));
      zoomSel.addEventListener("change", () => { zoom = Number(zoomSel.value); });

      const fetchBtn = h("button", { type: "button", class: "pill pill-small" }, h("span", {}, "Fetch LROC NAC controlled basemap"));
      fetchBtn.addEventListener("click", async () => {
        fetchBtn.disabled = true;
        mount(status, note("info", h("span", { class: "spinner", "aria-hidden": "true" }), "Fetching tiles from LROC QuickMap…"));
        try {
          const b = await postJSON(`/api/products/${p.index}/basemap`, { window_id: reg.window.window_id, margin, zoom });
          reg.basemap = b;
          toast("Controlled basemap fetched", "success");
          mount(status, note("success", ...rich(
            `LROC NAC 1 m Polar Average **Controlled** Mosaic — ${b.px}x${b.px} at ${b.res_m.toFixed(3)} m/px, tiles ${b.tiles}, ` +
            `${Math.round(b.valid * 100)}% valid. Window centre ${Math.abs(b.lat).toFixed(3)}°S ${b.lon.toFixed(3)}°E, ` +
            `source ${(b.footprint_m / 1000).toFixed(2)} km at ${b.gsd_source.toFixed(3)} m/px → scale ratio ${(b.res_m / b.gsd_source).toFixed(2)}x.`)));
          onChange();
        } catch (e) {
          mount(status, note("error", `Could not fetch the basemap: ${e.message}`));
        } finally {
          fetchBtn.disabled = false;
        }
      });

      mount(basemapSlot,
        h("h3", { class: "block-title" }, "Reference basemap"),
        h("div", { class: "row2" },
          h("div", { class: "field" },
            h("span", { class: "field-label" }, "Footprint margin"),
            marginSeg,
            h("p", { class: "help-inline" }, "Multiple of the source footprint to fetch. Predicted-orbit georeferencing can be off by over a kilometre and the source must land inside the reference — but too wide also fails, by giving the matcher room to lock onto the wrong ground.")),
          h("label", { class: "field", for: "lp-zoom" }, h("span", { class: "field-label" }, "Basemap detail"), zoomSel)),
        advisory,
        h("div", { class: "actions" }, fetchBtn),
        status);
      updateAdvisory();
    }

    select.addEventListener("change", () => { clearProduct(); renderProduct(); });
    mount(body,
      h("label", { class: "field", for: "lp-product" }, h("span", { class: "field-label" }, "Product"), select),
      productInfo, windowSlot, basemapSlot,
      h("div", { class: "actions" }, scanButton("Scan again", "ghost")));
    renderProduct();
  }

  populate();
  return panel;
}

// ── command palette ─────────────────────────────────────────────────────────
function currentWorkspace() {
  const key = (location.hash || "#quick").slice(1);
  return views[key] ? key : "quick";
}

function setToggle(key, value) {
  const input = document.getElementById(`set-${key}`);
  if (!input) return;
  input.checked = value;
  input.dispatchEvent(new Event("change"));
}

const palette = createPalette(() => {
  const commands = [
    { label: "Go to Quick demo", hint: "Workspace", run: () => { location.hash = "#quick"; } },
    { label: "Go to Multi-sensor fusion", hint: "Workspace", run: () => { location.hash = "#fusion"; } },
    { label: "Go to Register any pair", hint: "Workspace", run: () => { location.hash = "#register"; } },
    {
      label: "Run registration", hint: "Current workspace",
      run: () => {
        const button = views[currentWorkspace()].querySelector(".pill-run");
        if (button && !button.disabled) button.click();
        else toast("Nothing to run here yet — choose or upload a pair first.");
      },
    },
  ];
  if (state.settings) {
    const s = state.settings;
    commands.push(
      { label: `${s.enable_mc_dropout ? "Disable" : "Enable"} MC Dropout uncertainty`, hint: "Setting", run: () => setToggle("enable_mc_dropout", !s.enable_mc_dropout) },
      { label: `${s.enable_hierarchical ? "Disable" : "Enable"} hierarchical coarse-to-fine`, hint: "Setting", run: () => setToggle("enable_hierarchical", !s.enable_hierarchical) },
      { label: `${s.enable_dense_fallback ? "Disable" : "Enable"} dense fallback`, hint: "Setting", run: () => setToggle("enable_dense_fallback", !s.enable_dense_fallback) },
      {
        label: "Reset settings to defaults", hint: "Setting",
        run: () => {
          const d = state.health.defaults;
          for (const key of ["clahe_clip", "ransac_thresh"]) {
            const input = document.getElementById(`set-${key}`);
            if (input) { input.value = d[key]; input.dispatchEvent(new Event("input")); }
          }
          for (const key of ["enable_mc_dropout", "enable_hierarchical", "enable_dense_fallback"]) setToggle(key, d[key]);
          toast("Settings reset to defaults", "success");
        },
      },
    );
  }
  commands.push(
    { label: "Open the landing page", hint: "Navigate", run: () => { location.href = "/"; } },
    { label: "Open the API reference", hint: "Navigate", run: () => { location.href = "/api/docs"; } },
  );
  return commands;
});
document.getElementById("palette-hint")?.addEventListener("click", () => palette.open());

boot();

// ── account ───────────────────────────────────────────────────────────────
// Who is signed in, and a way out. A local install without sign-in shows nothing.
(async () => {
  let me;
  try { me = await getJSON("/api/me"); } catch { return; }
  if (!me || !me.user || me.kind === "local") return;
  const who = document.getElementById("account-who");
  if (me.kind === "guest") {
    const hours = Math.max(0, (me.expires * 1000 - Date.now()) / 36e5);
    who.textContent = hours >= 24 ? `Guest access · ${Math.round(hours / 24)} d left` : `Guest access · ${Math.ceil(hours)} h left`;
    who.classList.add("is-guest");
  } else {
    who.textContent = me.user;
  }
  document.getElementById("account").hidden = false;
  document.getElementById("account-out").addEventListener("click", async () => {
    try { await fetch("/api/logout", { method: "POST" }); } catch { /* signing out regardless */ }
    location.assign("/");
  });
})();
