// Landing sections below the story: the gallery of real registrations (and,
// later in this file, the pipeline diagram and proof charts).

const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null && c !== false) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return node;
};

// ── gallery ─────────────────────────────────────────────────────────────────
async function initGallery() {
  const track = document.querySelector("#gallery .gallery-track");
  if (!track) return;
  const base = "/static/assets/gallery/";
  let data;
  try {
    data = await (await fetch(base + "gallery.json")).json();
  } catch {
    document.getElementById("gallery").hidden = true;
    return;
  }

  for (const pair of data.pairs) {
    const range = el("input", { type: "range", min: "0", max: "100", step: "1", value: "50",
      "aria-label": `${pair.name}: compare delivered and registered` });
    const compare = el("div", { class: "ba-compare", style: "--split: 50%" },
      el("img", { src: base + pair.after, alt: `${pair.name}, registered`, loading: "lazy", decoding: "async", draggable: "false" }),
      el("img", { class: "ba-before", src: base + pair.before, alt: `${pair.name}, as delivered`, loading: "lazy", decoding: "async", draggable: "false" }),
      el("span", { class: "ba-tag ba-tag-before" }, "Delivered"),
      el("span", { class: "ba-tag ba-tag-after" }, "Registered"),
      el("span", { class: "ba-line", "aria-hidden": "true" }),
      range);
    range.addEventListener("input", () => compare.style.setProperty("--split", `${range.value}%`));
    const gt = pair.gt_rmse != null ? ` · ground truth ${pair.gt_rmse.toFixed(2)} px` : "";
    track.append(el("article", { class: "pair-card", role: "listitem" },
      compare,
      el("div", { class: "pair-meta" },
        el("p", { class: "pair-badge" }, pair.badge),
        el("h3", {}, pair.name),
        el("p", { class: "pair-desc" }, pair.desc),
        el("p", { class: "pair-stats" }, `${pair.inliers} of ${pair.candidates} tie-points${gt}`))));
  }

  document.querySelectorAll("#gallery .gallery-arrow").forEach((btn) => {
    btn.addEventListener("click", () => {
      const card = track.querySelector(".pair-card");
      const stepPx = card ? card.getBoundingClientRect().width + 24 : 500;
      track.scrollBy({ left: Number(btn.dataset.dir) * stepPx, behavior: "smooth" });
    });
  });
}

const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const whenVisible = (node, fn, threshold = 0.35) => {
  if (!node) return;
  if (reduce || !("IntersectionObserver" in window)) { fn(); return; }
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { io.disconnect(); fn(); }
  }, { threshold });
  io.observe(node);
};

// ── pipeline ────────────────────────────────────────────────────────────────
function initPipeline() {
  const list = document.querySelector("#pipeline .stages");
  if (!list) return;
  const nodes = [...list.querySelectorAll(".stage-node")];
  whenVisible(list, () => {
    nodes.forEach((n, i) => setTimeout(() => n.setAttribute("data-lit", ""), reduce ? 0 : 150 + i * 320));
    setTimeout(() => list.classList.add("is-flowing"), reduce ? 0 : 150 + nodes.length * 320);
  }, 0.3);
}

// ── proof ───────────────────────────────────────────────────────────────────
const SVG = "http://www.w3.org/2000/svg";
const svg = (tag, attrs = {}, text) => {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text != null) node.textContent = text;
  return node;
};

async function initProof() {
  const section = document.getElementById("proof");
  if (!section) return;
  let data;
  try {
    data = await (await fetch("/static/assets/benchmarks.json")).json();
  } catch {
    return;
  }

  // Headline numbers, computed from the same data the charts draw.
  const set = (key, text) => { const n = section.querySelector(`[data-bind="${key}"]`); if (n) n.textContent = text; };
  set("accepted", `${data.accepted.accepted} / ${data.accepted.runs}`);
  const same = data.headline.find((h) => /same/i.test(h.kind));
  if (same) set("same", `${same.median_gt_rmse.toFixed(2)} px`);
  const gain = data.scale_gap.reduce((acc, r) => acc + r.flat / r.bridge, 0) / data.scale_gap.length;
  set("bridge", `${gain.toFixed(1)}×`);

  // Bars.
  const bars = section.querySelector(".bars");
  const max = Math.max(...data.headline.map((h) => h.median_gt_rmse));
  const fills = data.headline.map((h) => {
    const fill = el("div", { class: "bar-fill" });
    const value = el("span", { class: "bar-value", style: "bottom: 0" }, `${h.median_gt_rmse.toFixed(2)}`);
    bars.append(el("div", { class: "bar" }, value, fill, el("span", { class: "bar-label" }, `${h.kind} · ${h.runs} runs`)));
    return { fill, value, ratio: h.median_gt_rmse / max };
  });
  const threshold = el("div", { class: "bars-threshold" }, el("span", {}, "sub-pixel 0.5"));
  bars.append(threshold);

  // Line chart: error against resolution ratio.
  const chart = section.querySelector(".line-chart");
  const W = 560, H = 280, L = 44, R = 20, T = 14, B = 36;
  const ratios = data.scale_gap.map((r) => r.ratio);
  const xMax = data.scale_gap_limit;
  const yMax = Math.ceil(Math.max(...data.scale_gap.map((r) => r.flat)) * 10) / 10 + 0.1;
  const x = (r) => L + ((r - 1) / (xMax - 1)) * (W - L - R);
  const y = (v) => T + (1 - v / yMax) * (H - T - B);
  for (let v = 0; v <= yMax + 1e-9; v += 0.25) {
    chart.append(svg("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }));
    chart.append(svg("text", { class: "tick", x: L - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(2)));
  }
  for (const r of [...ratios, xMax]) {
    chart.append(svg("text", { class: "tick", x: x(r), y: H - 12, "text-anchor": "middle" }, `${r}×`));
  }
  chart.append(svg("line", { class: "limit", x1: x(xMax), x2: x(xMax), y1: T, y2: H - B }));
  chart.append(svg("text", { class: "limit-label", x: x(xMax) - 6, y: T + 12, "text-anchor": "end" }, "refused"));
  const path = (key) => data.scale_gap.map((r, i) => `${i ? "L" : "M"} ${x(r.ratio).toFixed(1)} ${y(r[key]).toFixed(1)}`).join(" ");
  chart.append(svg("path", { class: "line-flat", d: path("flat") }));
  const bridge = svg("path", { class: "line-bridge", d: path("bridge") });
  chart.append(bridge);
  for (const r of data.scale_gap) {
    chart.append(svg("circle", { class: "dot-flat", cx: x(r.ratio), cy: y(r.flat), r: 3 }));
    chart.append(svg("circle", { class: "dot", cx: x(r.ratio), cy: y(r.bridge), r: 3.5 }));
  }
  const length = bridge.getTotalLength();
  bridge.style.strokeDasharray = `${length}`;
  bridge.style.strokeDashoffset = `${length}`;

  whenVisible(section.querySelector(".proof-charts"), () => {
    const h = bars.clientHeight - 28;                       // minus the label gutter
    const thresholdPx = (0.5 / max) * h;
    threshold.style.bottom = `${28 + thresholdPx}px`;
    fills.forEach(({ fill, value, ratio }, i) => {
      setTimeout(() => {
        fill.style.height = `${ratio * h}px`;
        // Keep short bars' values clear of the threshold line.
        const top = ratio * h;
        value.style.bottom = `${Math.abs(top - thresholdPx) < 18 ? Math.max(top, thresholdPx) + 22 : top + 8}px`;
      }, reduce ? 0 : i * 140);
    });
    bridge.style.strokeDashoffset = "0";
  }, 0.25);
}

initGallery();
initPipeline();
initProof();
