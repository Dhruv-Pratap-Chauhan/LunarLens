// Hands-on registration: drag the strip, let go, and the baked tie-points from a
// real engine run pull it onto its true position.
//
// Coordinates: the stage shows a square crop of the pole terrain texture. uv is
// texture space (0..1, v down); the stage maps a crop of it to pixels.

const ASSETS = "/static/assets/lunar/";
const stage = document.querySelector("#try .try-stage");
const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

if (stage) init();

async function init() {
  const terrainCanvas = stage.querySelector(".try-terrain");
  const linesCanvas = stage.querySelector(".try-lines");
  const strip = stage.querySelector(".try-strip");
  const reticle = stage.querySelector(".try-reticle");
  const readout = document.querySelector("#try .try-readout");
  const resetBtn = document.querySelector("#try .try-reset");

  const [meta, ties, terrainImg] = await Promise.all([
    fetch(ASSETS + "pole_meta.json").then((r) => r.json()),
    fetch(ASSETS + "story_tiepoints.json").then((r) => r.json()),
    loadImage(ASSETS + "pole_nac_1024.jpg"),
  ]);

  // Crop centred between the true and predicted positions, wide enough for both.
  const CROP = 0.44;
  const midU = (meta.true_uv[0] + meta.nominal_uv[0]) / 2;
  const midV = (meta.true_uv[1] + meta.nominal_uv[1]) / 2;
  const crop = { u0: midU - CROP / 2, v0: midV - CROP / 2 };
  const stripUV = meta.strip_m / meta.scene_m;
  const START_ROT = (11 * Math.PI) / 180;

  let size = 0;
  const pose = { u: meta.nominal_uv[0], v: meta.nominal_uv[1], rot: START_ROT };
  let state = "idle", anim = 0;

  const uvToPx = (u, v) => [((u - crop.u0) / CROP) * size, ((v - crop.v0) / CROP) * size];
  const pxToUv = (x, y) => [crop.u0 + (x / size) * CROP, crop.v0 + (y / size) * CROP];
  // A point on the strip (strip uv 0..1) under the current pose, in stage px.
  const stripPoint = (su, sv, p = pose) => {
    const a = (su - 0.5) * stripUV, b = (sv - 0.5) * stripUV;
    const c = Math.cos(p.rot), s = Math.sin(p.rot);
    return uvToPx(p.u + a * c - b * s, p.v + a * s + b * c);
  };

  function layout() {
    size = Math.round(stage.clientWidth);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    for (const c of [terrainCanvas, linesCanvas]) {
      c.width = size * dpr; c.height = size * dpr;
      c.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    const ctx = terrainCanvas.getContext("2d");
    const iw = terrainImg.naturalWidth;
    ctx.drawImage(terrainImg, crop.u0 * iw, crop.v0 * iw, CROP * iw, CROP * iw, 0, 0, size, size);
    const [tx, ty] = uvToPx(meta.true_uv[0], meta.true_uv[1]);
    stage.dataset.target = `${tx.toFixed(1)},${ty.toFixed(1)}`;
    place();
  }

  function place() {
    const px = stripUV / CROP * size;
    const [cx, cy] = uvToPx(pose.u, pose.v);
    strip.style.width = strip.style.height = `${px}px`;
    strip.style.transform = `translate(${cx - px / 2}px, ${cy - px / 2}px) rotate(${pose.rot}rad)`;
    reticle.style.width = reticle.style.height = `${px * 1.22}px`;
    reticle.style.left = `${cx - px * 0.61}px`;
    reticle.style.top = `${cy - px * 0.61}px`;
  }

  function setState(next) {
    state = next;
    stage.dataset.state = next;
  }

  function drawLines(reveal, judge, fade) {
    const ctx = linesCanvas.getContext("2d");
    ctx.clearRect(0, 0, size, size);
    if (reveal <= 0) return;
    const n = ties.inlier.length;
    ties.inlier.forEach((ok, i) => {
      const r = clamp((reveal - (i / n) * 0.5) / 0.5);
      if (r <= 0) return;
      const [sx, sy] = stripPoint(ties.strip_uv[i][0], ties.strip_uv[i][1]);
      const [ex, ey] = uvToPx(ties.terrain_uv[i][0], ties.terrain_uv[i][1]);
      const x1 = sx + (ex - sx) * r, y1 = sy + (ey - sy) * r;
      const alpha = ok ? (0.55 + 0.35 * judge) * (1 - 0.7 * fade) : 0.6 * (1 - judge);
      if (alpha <= 0.01) return;
      ctx.strokeStyle = ok
        ? `rgba(232,241,255,${alpha})`
        : `rgba(${Math.round(154 + (208 - 154) * judge)},${Math.round(153 - 53 * judge)},${Math.round(153 - 63 * judge)},${alpha})`;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(x1, y1); ctx.stroke();
      ctx.fillStyle = ctx.strokeStyle;
      ctx.beginPath(); ctx.arc(x1, y1, 1.6, 0, Math.PI * 2); ctx.fill();
    });
  }

  function register() {
    if (state === "matching" || state === "registered") return;
    setState("matching");
    readout.textContent = "Matching…";
    const from = { ...pose };
    const to = { u: meta.true_uv[0], v: meta.true_uv[1], rot: 0 };
    const T_REVEAL = 700, T_JUDGE = 450, T_MOVE = 850;
    const total = reduce ? 0 : T_REVEAL + T_JUDGE + T_MOVE;
    const start = performance.now();
    cancelAnimationFrame(anim);
    const step = (now) => {
      const t = reduce ? total : now - start;
      const reveal = clamp(t / T_REVEAL);
      const judge = clamp((t - T_REVEAL) / T_JUDGE);
      const move = clamp((t - T_REVEAL - T_JUDGE) / T_MOVE);
      const e = easeOutBack(move);
      pose.u = from.u + (to.u - from.u) * e;
      pose.v = from.v + (to.v - from.v) * e;
      pose.rot = from.rot + (to.rot - from.rot) * e;
      place();
      drawLines(reveal, judge, move);
      if (t < total) { anim = requestAnimationFrame(step); return; }
      Object.assign(pose, to);
      place();
      drawLines(1, 1, 1);
      setState("registered");
      const moved = Math.hypot(...uvToPx(from.u, from.v).map((v, k) => v - uvToPx(to.u, to.v)[k])) / size * CROP * meta.scene_m;
      readout.textContent = `Registered — ${ties.run.inliers} of ${ties.run.candidates} tie-points verified, moved ${Math.round(moved)} m.`;
    };
    anim = requestAnimationFrame(step);
  }

  function reset() {
    cancelAnimationFrame(anim);
    Object.assign(pose, { u: meta.nominal_uv[0], v: meta.nominal_uv[1], rot: START_ROT });
    drawLines(0, 0, 0);
    place();
    setState("idle");
    readout.textContent = "Drag the strip, or focus it and press Enter.";
  }

  // Pointer drag.
  let drag = null;
  strip.addEventListener("pointerdown", (e) => {
    if (state === "matching") return;
    if (state === "registered") { drawLines(0, 0, 0); pose.rot = START_ROT; setState("idle"); }
    const [px, py] = uvToPx(pose.u, pose.v);
    const s = stage.getBoundingClientRect();
    drag = { dx: e.clientX - s.left - px, dy: e.clientY - s.top - py, moved: 0, x: e.clientX, y: e.clientY };
    strip.setPointerCapture(e.pointerId);
    setState("dragging");
  });
  strip.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const s = stage.getBoundingClientRect();
    const x = clamp01px(e.clientX - s.left - drag.dx), y = clamp01px(e.clientY - s.top - drag.dy);
    [pose.u, pose.v] = pxToUv(x, y);
    drag.moved = Math.max(drag.moved, Math.hypot(e.clientX - drag.x, e.clientY - drag.y));
    place();
  });
  const release = () => {
    if (!drag) return;
    drag = null;
    register();
  };
  strip.addEventListener("pointerup", release);
  strip.addEventListener("pointercancel", release);

  // Keyboard.
  strip.addEventListener("keydown", (e) => {
    const stepPx = e.shiftKey ? 40 : 10;
    const moves = { ArrowLeft: [-stepPx, 0], ArrowRight: [stepPx, 0], ArrowUp: [0, -stepPx], ArrowDown: [0, stepPx] };
    if (moves[e.key] && state !== "matching") {
      e.preventDefault();
      if (state === "registered") reset();
      const [px, py] = uvToPx(pose.u, pose.v);
      [pose.u, pose.v] = pxToUv(clamp01px(px + moves[e.key][0]), clamp01px(py + moves[e.key][1]));
      place();
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      register();
    }
  });
  resetBtn.addEventListener("click", reset);

  function clamp01px(v) { return Math.min(size * 0.95, Math.max(size * 0.05, v)); }

  new ResizeObserver(layout).observe(stage);
  layout();
}

function clamp(v) { return Math.min(1, Math.max(0, v)); }
function easeOutBack(t) { const c1 = 1.5, c3 = c1 + 1; return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2; }
function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}
