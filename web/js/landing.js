// Landing: scroll drives the 3D story; the burger menu follows the template.

import { createScene, webglAvailable } from "./scene.js";

const root = document.documentElement;
const body = document.body;
const stage = document.getElementById("stage");
const burger = document.getElementById("burger");
const menu = document.getElementById("menu");
const canvas = document.querySelector(".plate-canvas");
const chapters = [...document.querySelectorAll(".chapter")];
const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");

// ── menu ──────────────────────────────────────────────────────────────────
function setMenu(open) {
  stage.classList.toggle("is-open", open);
  burger.setAttribute("aria-expanded", String(open));
  burger.setAttribute("aria-label", open ? "Close menu" : "Open menu");
  menu.setAttribute("aria-hidden", String(!open));
}
burger.addEventListener("click", () => setMenu(!stage.classList.contains("is-open")));
menu.addEventListener("click", (e) => { if (e.target.closest("a")) setMenu(false); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") setMenu(false); });
window.addEventListener("resize", () => {
  if (window.innerWidth / window.innerHeight > 1.1) setMenu(false);
});

// ── scene ─────────────────────────────────────────────────────────────────
// Reduced motion and missing WebGL both get still frames per chapter.
const scene = !reduce.matches && webglAvailable()
  ? createScene(canvas, { mode: "story", onReady: () => canvas.classList.add("is-ready") })
  : null;
body.classList.add(scene ? "has-webgl" : "no-webgl");

// ── scroll → progress ─────────────────────────────────────────────────────
function progress() {
  const vh = window.innerHeight;
  const y = window.scrollY;
  if (y < vh) return y / vh;                       // hero scrolls out: 0..1
  for (let i = 0; i < chapters.length; i++) {
    const el = chapters[i];
    const top = el.offsetTop;
    const span = el.offsetHeight - (i === chapters.length - 1 ? vh : 0);
    if (y < top + span || i === chapters.length - 1) {
      return 1 + i + Math.min(1, Math.max(0, (y - top) / span));
    }
  }
  return 7;
}

let ticking = false;
function onScroll() {
  if (ticking) return;
  ticking = true;
  requestAnimationFrame(() => {
    ticking = false;
    const p = progress();
    scene && scene.setProgress(p);
    body.classList.toggle("in-story", p > 0.85);
    body.classList.toggle("at-pole", p >= 2.0);
    // Copy for chapter k is fully visible through the middle of its span.
    chapters.forEach((el, i) => {
      const t = p - (1 + i);
      const vis = Math.min(smoothstep(-0.05, 0.22, t), 1 - smoothstep(0.78, 0.98, t));
      const last = i === chapters.length - 1;
      el.style.setProperty("--vis", (last ? smoothstep(-0.05, 0.22, t) : vis).toFixed(3));
    });
  });
}
function smoothstep(a, b, v) {
  const t = Math.min(1, Math.max(0, (v - a) / (b - a)));
  return t * t * (3 - 2 * t);
}
window.addEventListener("scroll", onScroll, { passive: true });
window.addEventListener("resize", onScroll);
onScroll();

// ── numbers from the baked run, not typed by hand ─────────────────────────
Promise.all([
  fetch("/static/assets/lunar/story_tiepoints.json").then((r) => r.json()),
  fetch("/static/assets/lunar/pole_meta.json").then((r) => r.json()),
]).then(([ties, meta]) => {
  const set = (key, text) => document.querySelectorAll(`[data-bind="${key}"]`).forEach((el) => { el.textContent = text; });
  const km = meta.correction_m / 1000;
  set("offset", `${km.toFixed(2)} km`);
  set("corrected", `${Math.round(meta.correction_m)} m`);
  set("candidates", String(ties.run.candidates));
  set("inliers", String(ties.run.inliers));
  if (ties.run.rmse_px != null) set("rmse", `${ties.run.rmse_px.toFixed(2)} px`);
  set("note", ` (${ties.run.inliers} of ${ties.run.candidates} candidates verified; the strip was rotated 11°, scaled 0.94× and relit before matching)`);
}).catch(() => {});

root.classList.add("js");
