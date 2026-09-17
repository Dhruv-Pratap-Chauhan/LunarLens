// The evaluation report shared by every workspace. Server-side images and
// numbers; overlays, before/after and correspondences are composed here from
// the same pixels.

import { h, mount, rich, fx, finite, note, table, loadImage, pixels, countUp } from "./ui.js";
import { mountResults3D } from "./results3d.js";

const GRID_RAMP = ["#1a1a1a", "#3a3530", "#6b5634", "#a47a3d", "#d9a44a"];

export function renderResults(summary, ctx) {
  const m = summary.metrics || {};
  const rid = summary.result_id;
  const rmse = m.rmse;
  const nIn = m.inlier_match_count || 0;
  const nTot = m.total_matches || 0;
  const ok = summary.ok;
  const tier = summary.tier || { label: "Above 1 px", tier: "above 1 px" };
  const hasMC = m.mean_confidence != null;
  const hasGT = m.gt_rmse != null;
  const hint = ctx.health ? ` ${ctx.health.failure_hint}` : "";

  const root = h("section", { class: "report", "aria-label": "Evaluation report" });

  // Settings changed since this run.
  const stale = note("info", "Settings changed since this run — run again to apply them.");
  const syncStale = () => { stale.hidden = ctx.settingsMatch(summary.settings); };
  syncStale();
  ctx.onSettingsChange(syncStale, root);

  const head = h("header", { class: "report-head" },
    h("p", { class: "eyebrow" }, "Evaluation report"),
    h("h2", { class: "report-title" }, summary.label || "Result"));

  const notes = h("div", { class: "report-notes" });
  for (const w of summary.warnings || []) notes.append(note("warn", w));
  if (summary.bridge_note) notes.append(h("p", { class: "caption" }, summary.bridge_note));

  let headline;
  if (!ok) {
    headline = note("error", ...rich("**Registration failed** — no geometrically consistent match set was found. " +
      "The images may not overlap, or the scale/illumination gap is too large." + hint));
  } else {
    let msg = `**Registered in ${fx(m.elapsed_time_sec, 1)} s** — ${nIn} verified tie-points out of ${nTot} candidates, ` +
      `inlier RMSE **${fx(rmse, 3)} px** (${tier.tier}), ${Math.round((m.distribution_coverage || 0) * 100)}% of the 4×4 grid covered.`;
    if (hasGT) {
      msg += ` Against the **known transform**: **${fx(m.gt_rmse, 3)} px** RMSE, max ${fx(m.gt_max, 2)} px anywhere in the frame.`;
    }
    headline = note("success", ...rich(msg));
  }

  // Metric row.
  const metric = (label, value, delta, tone = "off") => {
    const valueEl = h("p", { class: "metric-value" });
    countUp(valueEl, value);
    return h("div", { class: "metric" },
      h("p", { class: "metric-label" }, label),
      valueEl,
      h("p", { class: `metric-delta tone-${tone}` }, delta));
  };
  const ratio = m.inlier_ratio || 0;
  const metrics = h("div", { class: "metrics" },
    metric("Inlier RMSE", finite(rmse) ? `${rmse.toFixed(3)} px` : "—", tier.label,
      tier.tier === "sub-pixel" ? "good" : tier.tier === "pixel-accurate" ? "off" : "bad"),
    metric("Inliers", String(nIn), `of ${nTot}`),
    metric("Inlier ratio", `${(ratio * 100).toFixed(1)}%`, ratio >= 0.5 ? "Consistent" : "Low consistency", ratio >= 0.5 ? "good" : "bad"),
    metric("Latency", `${fx(m.elapsed_time_sec, 2)} s`, summary.run_config?.device || ""),
    hasMC && metric("MC confidence", fx(m.mean_confidence, 2), m.mean_confidence > 0.7 ? "Reliable" : "Uncertain", m.mean_confidence > 0.7 ? "good" : "bad"),
    hasGT && metric("Ground-truth error", `${fx(m.gt_rmse, 3)} px`, `max ${fx(m.gt_max, 2)} px`, m.gt_rmse < 0.5 ? "good" : "bad"));

  const after = h("div", { class: "report-notes" });
  if (summary.dense_used) {
    const parts = [h("p", {}, ...rich("Registered by **dense area correlation** — sparse feature matching found no transform for this pair. " +
      "This is the expected route for imagery whose illumination differs too much for repeatable keypoints."))];
    if (m.dinov2_similarity != null) {
      parts.push(h("p", {}, ...rich(`DINOv2 cross-modal similarity was **${fx(m.dinov2_similarity, 3)}** on this pair — the terrain was ` +
        "recognised semantically; it is keypoint correspondence that failed, not scene understanding.")));
    }
    after.append(note("info", ...parts));
  }
  if (summary.uncertainty_not_applicable) {
    after.append(h("p", { class: "caption" }, `No MC Dropout confidence shown: ${summary.uncertainty_not_applicable}`));
  }
  if (hasGT) {
    after.append(h("p", { class: "caption" }, "Inlier RMSE measures keypoint scatter and moves with the RANSAC threshold. " +
      "Ground-truth error compares the estimated transform with the exact warp used to build this pair — " +
      "it is threshold-independent and is the number that matters for registration accuracy."));
  }

  // Downloads.
  const downloads = h("div", { class: "downloads" },
    h("a", { class: "ghost", href: `/api/results/${rid}/report.json`, download: `lunarlens_report_${rid}.json` }, "Download report (JSON)"),
    summary.has_geotiff && h("a", { class: "ghost", href: `/api/results/${rid}/geotiff`, download: `lunarlens_registered_${rid}.tif` }, "Download registered product (GeoTIFF)"));
  if (summary.has_geotiff && summary.geotiff) {
    downloads.append(h("p", { class: "caption" },
      `Georeferenced to ${summary.geotiff.crs_label} at ${fx(summary.geotiff.res_m, 2)} m/px — opens in QGIS on the right ground.`));
  }

  // Tabs.
  // The 3D view is rebuilt each time it is shown, so its WebGL context is only
  // held while it is on screen.
  const webgl = (() => { try { return !!document.createElement("canvas").getContext("webgl2"); } catch { return false; } })();
  const tabs = [
    ...(webgl && (summary.matches?.source || []).length ? [["3D view", () => view3d(summary), true]] : []),
    ["Correspondences", () => correspondences(summary)],
    ["Before / After", () => beforeAfter(summary)],
    ["Overlay", () => overlay(summary)],
    ["Model insights", () => insights(summary)],
    ["Details", () => details(summary)],
  ];
  if ((summary.stages || []).length) tabs.push(["Coarse-to-fine", () => stagesView(summary)]);

  const tabBar = h("div", { class: "tabs", role: "tablist", "aria-label": "Report views" });
  const panel = h("div", { class: "tab-panel", role: "tabpanel" });
  const built = new Map();
  const select = (i) => {
    [...tabBar.children].forEach((b, k) => {
      b.setAttribute("aria-selected", String(k === i));
      b.tabIndex = k === i ? 0 : -1;
    });
    if (!built.has(i) || tabs[i][2]) built.set(i, tabs[i][1]());
    mount(panel, built.get(i));
    panel.setAttribute("aria-label", tabs[i][0]);
  };
  tabs.forEach(([name], i) => {
    tabBar.append(h("button", {
      type: "button", role: "tab", class: "tab",
      onclick: () => select(i),
      onkeydown: (e) => {
        if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
        const next = (i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length;
        select(next);
        tabBar.children[next].focus();
      },
    }, name));
  });
  select(0);

  root.append(head, stale, notes, headline, metrics, after, downloads, tabBar, panel);
  return root;
}

// ── 3D view ─────────────────────────────────────────────────────────────────

function view3d(s) {
  const wrap = h("div", { class: "view" },
    h("h3", {}, s.ok ? "Registered layer settling onto the reference" : "Source layer over the reference"),
    h("p", { class: "caption" }, "Each arc joins where the source puts a tie-point to where the reference has it. " +
      "Verified arcs (white) shrink to nothing as the registered layer lands; rejected ones (red) stay long."));
  mountResults3D(wrap, s);
  return wrap;
}

// ── correspondences ─────────────────────────────────────────────────────────

function correspondences(s) {
  const wrap = h("div", { class: "view" },
    h("h3", {}, s.dense_used ? "Correlation-window tie-points" : "SuperPoint + LightGlue correspondences"),
    h("p", { class: "caption" }, "White lines are RANSAC-verified inliers; red lines were rejected as geometrically inconsistent. Up to 150 shown."));
  if (s.dense_used) {
    wrap.append(h("p", { class: "caption" }, "Sparse keypoint matching found no transform for this pair, so these tie-points come from " +
      "area correlation: a grid of windows located individually in the reference and refined to " +
      "sub-pixel. They are verified by the same RANSAC and degeneracy checks as keypoint matches."));
  }
  const canvas = h("canvas", { class: "canvas-fill", role: "img", "aria-label": "Source and reference side by side with tie-point lines" });
  wrap.append(h("div", { class: "fig-frame" }, canvas));

  Promise.all([loadImage(img(s, "source")), loadImage(img(s, "reference"))]).then(([src, ref]) => {
    const H = Math.min(900, Math.max(src.naturalHeight, ref.naturalHeight));
    const ks = H / src.naturalHeight, kr = H / ref.naturalHeight;
    const ws = Math.round(src.naturalWidth * ks), wr = Math.round(ref.naturalWidth * kr);
    const gap = Math.round(H * 0.02);
    canvas.width = ws + gap + wr;
    canvas.height = H;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#050505";
    ctx.fillRect(0, 0, canvas.width, H);
    ctx.drawImage(src, 0, 0, ws, H);
    ctx.drawImage(ref, ws + gap, 0, wr, H);

    const mt = s.matches || { source: [], reference: [], inlier: [] };
    const sx = ws / (s.sizes?.source?.[0] || src.naturalWidth), sy = H / (s.sizes?.source?.[1] || src.naturalHeight);
    const rx = wr / (s.sizes?.reference?.[0] || ref.naturalWidth), ry = H / (s.sizes?.reference?.[1] || ref.naturalHeight);
    const lw = Math.max(1, H / 600);
    // Rejected first, so verified lines sit on top.
    for (const pass of [false, true]) {
      ctx.strokeStyle = pass ? "rgba(232,241,255,.78)" : "rgba(208,100,90,.85)";
      ctx.fillStyle = pass ? "#e8f1ff" : "#d0645a";
      ctx.lineWidth = lw;
      mt.source.forEach((p, i) => {
        if (!!mt.inlier[i] !== pass) return;
        const q = mt.reference[i];
        const x0 = p[0] * sx, y0 = p[1] * sy, x1 = ws + gap + q[0] * rx, y1 = q[1] * ry;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
        for (const [x, y] of [[x0, y0], [x1, y1]]) {
          ctx.beginPath();
          ctx.arc(x, y, lw * 1.8, 0, Math.PI * 2);
          ctx.fill();
        }
      });
    }
  }).catch((e) => wrap.append(note("warn", e.message)));
  return wrap;
}

// ── before / after ──────────────────────────────────────────────────────────

function beforeAfter(s) {
  const wrap = h("div", { class: "view" }, h("h3", {}, "Drag the divider — raw overlay vs registered result"));
  if (!s.ok) {
    wrap.append(note("warn", "No homography estimated — nothing to compare."));
    return wrap;
  }
  const before = h("canvas", { class: "ba-layer ba-before", "aria-hidden": "true" });
  const after = h("canvas", { class: "ba-layer", "aria-hidden": "true" });
  const handle = h("div", { class: "ba-handle", "aria-hidden": "true" }, h("span", {}, "⇄"));
  const range = h("input", { type: "range", min: "0", max: "100", step: "0.5", value: "50", class: "ba-range", "aria-label": "Divider position" });
  const box = h("div", { class: "ba", style: { "--split": "50%" } }, after, before, handle, range);
  const setSplit = (v) => box.style.setProperty("--split", `${v}%`);
  range.addEventListener("input", () => setSplit(range.value));
  wrap.append(box, h("p", { class: "caption" }, "Left: source naively laid over the reference (misaligned). Right: source warped through the estimated homography. Drag the handle."));

  Promise.all([loadImage(img(s, "source_on_reference")), loadImage(img(s, "warped")), loadImage(img(s, "reference"))])
    .then(([naive, warped, ref]) => {
      const w = ref.naturalWidth, hh = ref.naturalHeight;
      const r = pixels(ref).data;
      for (const [canvas, im] of [[before, naive], [after, warped]]) {
        const d = pixels(im, w, hh);
        const p = d.data;
        for (let i = 0; i < p.length; i += 4) {
          p[i] = (p[i] + r[i]) / 2;
          p[i + 1] = (p[i + 1] + r[i + 1]) / 2;
          p[i + 2] = (p[i + 2] + r[i + 2]) / 2;
          p[i + 3] = 255;
        }
        canvas.width = w;
        canvas.height = hh;
        canvas.getContext("2d").putImageData(d, 0, 0);
      }
      box.style.aspectRatio = `${w} / ${hh}`;
    }).catch((e) => wrap.append(note("warn", e.message)));
  return wrap;
}

// ── overlay ─────────────────────────────────────────────────────────────────

function overlay(s) {
  const wrap = h("div", { class: "view" }, h("h3", {}, "Co-registered blend"));
  if (!s.ok) {
    wrap.append(note("warn", "No homography estimated — nothing to compare."));
    return wrap;
  }
  const value = h("output", { class: "slider-value" }, "0.50");
  const slider = h("input", { type: "range", min: "0", max: "1", step: "0.05", value: "0.5", "aria-label": "Source layer opacity" });
  const blend = h("canvas", { class: "canvas-fill" });
  const falseColour = h("canvas", { class: "canvas-fill" });
  wrap.append(
    h("label", { class: "field" }, h("span", { class: "field-label" }, "Source layer opacity", value), slider),
    h("div", { class: "pair" },
      h("figure", { class: "fig" }, h("div", { class: "fig-frame" }, blend), h("figcaption", {}, "Alpha blend (aligned overlay)")),
      h("figure", { class: "fig" }, h("div", { class: "fig-frame" }, falseColour),
        h("figcaption", {}, "False-colour alignment map — red: reference, cyan: warped source. Grey = aligned."))));

  Promise.all([loadImage(img(s, "warped")), loadImage(img(s, "reference"))]).then(([warped, ref]) => {
    const w = ref.naturalWidth, hh = ref.naturalHeight;
    const src = pixels(warped, w, hh).data;
    const r = pixels(ref).data;
    for (const c of [blend, falseColour]) { c.width = w; c.height = hh; }
    // src/registration.py create_blended_overlay: R = ref, G = 0.7 src + 0.3 ref, B = src.
    const fc = new ImageData(w, hh);
    for (let i = 0; i < r.length; i += 4) {
      fc.data[i] = r[i];
      fc.data[i + 1] = src[i + 1] * 0.7 + r[i + 1] * 0.3;
      fc.data[i + 2] = src[i + 2];
      fc.data[i + 3] = 255;
    }
    falseColour.getContext("2d").putImageData(fc, 0, 0);
    const out = new ImageData(w, hh);
    const draw = () => {
      const a = Number(slider.value);
      value.textContent = a.toFixed(2);
      for (let i = 0; i < r.length; i += 4) {
        out.data[i] = (1 - a) * r[i] + a * src[i];
        out.data[i + 1] = (1 - a) * r[i + 1] + a * src[i + 1];
        out.data[i + 2] = (1 - a) * r[i + 2] + a * src[i + 2];
        out.data[i + 3] = 255;
      }
      blend.getContext("2d").putImageData(out, 0, 0);
    };
    slider.addEventListener("input", draw);
    draw();
  }).catch((e) => wrap.append(note("warn", e.message)));
  return wrap;
}

// ── model insights ──────────────────────────────────────────────────────────

function insights(s) {
  const m = s.metrics || {};
  const passes = s.run_config?.mc_dropout_passes ?? 10;
  const top = h("div", { class: "split" },
    h("div", {}, s.has_similarity_map
      ? h("figure", { class: "fig" },
        h("div", { class: "fig-frame" }, h("img", { src: img(s, "similarity"), alt: "DINOv2 similarity heatmap" })),
        h("figcaption", {}, `DINOv2 cross-modal similarity — bright = regions the foundation model recognises in the reference regardless of lighting. Global score ${fx(m.dinov2_similarity ?? 0, 3)}.`))
      : note("info", "DINOv2 similarity map not available for this run.")),
    h("div", { class: "why" },
      h("p", { class: "why-title" }, "Why this matters"),
      h("ul", {},
        h("li", {}, ...rich("**Sun-angle invariance** — DINOv2 embeds crater shape, not shading, so morning and noon passes still correspond.")),
        h("li", {}, ...rich("**Scale invariance** — SuperPoint keypoints plus the optional 256→512→1024 coarse-to-fine stages bridge OHRC, TMC and IIRS resolutions.")),
        h("li", {}, ...rich("**Uniform tie-points** — the 4×4 grid check flags clustered matches that would bias a global transform.")),
        h("li", {}, ...rich(`**Calibrated confidence** — MC Dropout perturbs descriptors ${passes}× and keeps only tie-points that survive every pass.`)))));

  const conf = s.confidence;
  const grid = s.coverage_grid;
  const bottom = h("div", { class: "split" },
    h("div", {}, conf && conf.length ? histogram(conf) : h("p", { class: "caption" }, ...rich("Enable **MC Dropout** in the settings to see per-tie-point confidence."))),
    h("div", {}, grid ? coverage(grid) : h("p", { class: "caption" }, "Tie-point distribution grid unavailable (no inliers).")));

  return h("div", { class: "view" }, h("h3", {}, "Model insights"), top, bottom);
}

function histogram(conf) {
  const bins = new Array(20).fill(0);
  for (const c of conf) bins[Math.min(19, Math.max(0, Math.floor(c * 20)))]++;
  const max = Math.max(1, ...bins);
  const W = 520, H = 300, L = 44, R = 12, T = 34, B = 44;
  const pw = W - L - R, ph = H - T - B;
  const ns = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, text) => {
    const e = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text != null) e.textContent = text;
    return e;
  };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": "Per-tie-point confidence histogram" });
  svg.append(el("text", { x: L, y: 18, class: "chart-title" }, `MC Dropout stability — ${conf.length} consistent tie-points`));
  for (let t = 0; t <= 4; t++) {
    const y = T + ph - (ph * t) / 4;
    svg.append(el("line", { x1: L, x2: L + pw, y1: y, y2: y, class: "chart-grid" }));
    svg.append(el("text", { x: L - 8, y: y + 4, class: "chart-tick", "text-anchor": "end" }, String(Math.round((max * t) / 4))));
  }
  bins.forEach((n, i) => {
    const bh = (n / max) * ph;
    svg.append(el("rect", { x: L + (pw * i) / 20 + 1, y: T + ph - bh, width: pw / 20 - 2, height: bh, class: "chart-bar" }));
  });
  for (let t = 0; t <= 5; t++) {
    svg.append(el("text", { x: L + (pw * t) / 5, y: T + ph + 18, class: "chart-tick", "text-anchor": "middle" }, (t / 5).toFixed(1)));
  }
  const x8 = L + pw * 0.8;
  svg.append(el("line", { x1: x8, x2: x8, y1: T, y2: T + ph, class: "chart-mark" }));
  svg.append(el("text", { x: x8 - 6, y: T + 12, class: "chart-mark-label", "text-anchor": "end" }, "high-confidence ≥ 0.8"));
  svg.append(el("text", { x: L + pw / 2, y: H - 6, class: "chart-axis", "text-anchor": "middle" }, "Per-tie-point confidence  1 / (1 + σ)"));
  return h("figure", { class: "fig" }, svg);
}

function coverage(grid) {
  const flat = grid.flat();
  const max = Math.max(1, ...flat);
  const n = grid.length;
  const cells = h("div", { class: "grid4", style: { gridTemplateColumns: `auto repeat(${n}, 1fr)` }, role: "table", "aria-label": "Inlier tie-points per cell" },
    h("span", {}),
    grid[0].map((_, c) => h("span", { class: "grid4-label" }, `c${c + 1}`)),
    grid.map((row, r) => [
      h("span", { class: "grid4-label" }, `r${r + 1}`),
      row.map((v) => {
        const k = Math.min(GRID_RAMP.length - 1, Math.floor((v / max) * (GRID_RAMP.length - 1) + 0.0001));
        return h("span", { class: "grid4-cell", style: { background: v ? GRID_RAMP[Math.max(1, k)] : GRID_RAMP[0], color: k >= 3 ? "#050505" : "#fafafa" } }, String(Math.round(v)));
      }),
    ]));
  return h("figure", { class: "fig" }, h("p", { class: "chart-title-html" }, "Inlier tie-points per 4×4 cell"), cells);
}

// ── details ─────────────────────────────────────────────────────────────────

function formatMatrix(H) {
  if (!H) return "— no homography —";
  const cells = H.map((row) => row.map((v) => (Math.abs(v) < 1e-6 ? "0." : v.toFixed(6))));
  const width = Math.max(...cells.flat().map((c) => c.length));
  return cells.map((row, i) => `${i === 0 ? "[[" : " ["}${row.map((c) => c.padStart(width + 1)).join("")} ]${i === cells.length - 1 ? "]" : ""}`).join("\n");
}

function details(s) {
  const m = s.metrics || {};
  const rc = s.run_config || {};
  const nIn = m.inlier_match_count || 0, nTot = m.total_matches || 0;
  const px4 = (v) => (finite(v) ? v.toFixed(4) : "—");
  const rows = [
    ["RMSE (px)", px4(m.rmse)],
    ["Mean reprojection error (px)", px4(m.mean_error)],
    ["Median reprojection error (px)", px4(m.median_error)],
    ["Max reprojection error (px)", px4(m.max_error)],
    ["Inliers / candidates", `${nIn} / ${nTot}`],
    ["Grid coverage (4×4)", `${((m.distribution_coverage || 0) * 100).toFixed(1)}%  (${m.distribution_uniform ? "uniform" : "clustered"})`],
    ["Keypoints detected (src / ref)", `${m.source_keypoints_detected || 0} / ${m.reference_keypoints_detected || 0}`],
    ["DINOv2 global similarity", fx(m.dinov2_similarity ?? 0, 3)],
  ];
  if (m.mean_confidence != null) rows.push(["MC high / low confidence tie-points", `${m.high_confidence_count || 0} / ${m.low_confidence_count || 0}`]);
  if (m.gt_rmse != null) rows.push(["Ground-truth error RMSE / max (px)", `${px4(m.gt_rmse)} / ${px4(m.gt_max)}`]);

  return h("div", { class: "view split" },
    h("div", {},
      h("h3", {}, "Estimated homography H (source → reference)"),
      h("pre", { class: "code" }, formatMatrix(s.homography)),
      h("h3", {}, "Run configuration"),
      table(["Setting", "Value"], [
        ["Device", rc.device], ["Model size", rc.model_size], ["DINOv2", rc.dinov2_variant],
        ["Max keypoints", String(rc.max_keypoints)], ["MC passes", String(rc.mc_dropout_passes)], ["Max image size", `${rc.max_image_size} px`],
      ])),
    h("div", {},
      h("h3", {}, "Metrics"),
      table(["Metric", "Value"], rows)));
}

function stagesView(s) {
  return h("div", { class: "view" },
    h("h3", {}, "Hierarchical coarse-to-fine progression"),
    h("p", { class: "caption" }, "Each stage pre-warps the source with the previous estimate and refines at higher resolution — this is how a 0.25 m OHRC tile finds itself inside an 80 m IIRS scene."),
    table(["Stage", "Candidates", "Inliers", "Stage RMSE (px)"],
      s.stages.map((st) => [`${st.name} (${st.resolution})`, String(st.num_matches), String(st.num_inliers), fx(st.rmse, 3)])));
}

const img = (s, kind) => `/api/results/${s.result_id}/image/${kind}.png`;
