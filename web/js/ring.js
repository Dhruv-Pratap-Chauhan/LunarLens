// Six-stage progress ring: one arc per pipeline stage. Completed stages are
// solid, the running stage pulses, pending stages are hairlines. The centre
// shows the stage number and its short name.

import { h } from "./ui.js";

const NS = "http://www.w3.org/2000/svg";
export const STAGES = ["Ingest", "Normalise", "Match", "Verify", "Confidence", "Warp"];

function svg(tag, attrs) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}

function arcPath(cx, cy, r, a0, a1) {
  const p = (a) => [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  const [x0, y0] = p(a0), [x1, y1] = p(a1);
  return `M ${x0.toFixed(2)} ${y0.toFixed(2)} A ${r} ${r} 0 ${a1 - a0 > Math.PI ? 1 : 0} 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`;
}

export function progressRing({ label = "", size = 112, steps = STAGES } = {}) {
  const n = steps.length, c = 60, r = 50, gap = (5 * Math.PI) / 180;
  const root = svg("svg", { viewBox: "0 0 120 120", width: size, height: size, "aria-hidden": "true" });
  const arcs = steps.map((_, i) => {
    const a0 = -Math.PI / 2 + (i * 2 * Math.PI) / n + gap / 2;
    const a1 = -Math.PI / 2 + ((i + 1) * 2 * Math.PI) / n - gap / 2;
    const path = svg("path", { d: arcPath(c, c, r, a0, a1), class: "ring-arc" });
    root.append(path);
    return path;
  });
  const count = h("span", { class: "ring-count" }, "0/6");
  const name = h("span", { class: "ring-name" }, label || "Queued");
  const el = h("div", { class: "ring", "data-step": "0", "data-state": "running" },
    root, h("span", { class: "ring-centre" }, count, name));

  const paint = (step) => {
    arcs.forEach((a, i) => {
      a.classList.toggle("is-done", i < step - 1 || el.dataset.state === "complete");
      a.classList.toggle("is-active", i === step - 1 && el.dataset.state === "running");
    });
  };

  return {
    el,
    set(step, total = n) {
      const s = Math.max(Number(el.dataset.step), Math.min(total, step));   // never runs backwards
      el.dataset.step = String(s);
      count.textContent = `${s}/${total}`;
      name.textContent = steps[s - 1] || "";
      paint(s);
    },
    complete(text = "Done") {
      el.dataset.state = "complete";
      el.dataset.step = String(n);
      count.textContent = `${n}/${n}`;
      name.textContent = text;
      paint(n);
    },
    fail(text = "Failed") {
      el.dataset.state = "error";
      name.textContent = text;
      arcs.forEach((a) => a.classList.remove("is-active"));
    },
  };
}
