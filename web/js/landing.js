// Landing: scroll drives the 3D story; the burger menu follows the template.

import { createScene, webglAvailable } from "./scene.js";
import { playIntro } from "./intro.js";

const root = document.documentElement;
const body = document.body;
const stage = document.getElementById("stage");
const burger = document.getElementById("burger");
const menu = document.getElementById("menu");
const canvas = document.querySelector(".plate-canvas");
const chapters = [...document.querySelectorAll(".chapter")];
const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
root.classList.add("js");     // gates the hidden starting states in CSS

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
const lockLabel = document.querySelector(".lock-label");
const scene = !reduce.matches && webglAvailable()
  ? createScene(canvas, {
    mode: "story",
    onReady: () => canvas.classList.add("is-ready"),
    // The scene projects the reticle's corner to the screen; the label follows it.
    onLock: ({ x, y, opacity }) => {
      lockLabel.style.setProperty("--lx", `${x + 14}px`);
      lockLabel.style.setProperty("--ly", `${y - 30}px`);
      lockLabel.style.setProperty("--lo", opacity.toFixed(3));
    },
  })
  : null;
body.classList.add(scene ? "has-webgl" : "no-webgl");
playIntro({ scene, ready: scene ? scene.ready : null });

// ── scroll → progress ─────────────────────────────────────────────────────
// Chapter positions in document coordinates, measured once per layout change
// rather than on every scroll event. (offsetTop is relative to .story, not the
// page, so it cannot be used directly.)
let layout = null;
function measure() {
  const y = window.scrollY;
  layout = {
    vh: window.innerHeight,
    maxScroll: document.documentElement.scrollHeight - window.innerHeight,
    spans: chapters.map((el, i) => {
      const r = el.getBoundingClientRect();
      const top = r.top + y;
      return { top, span: r.height - (i === chapters.length - 1 ? window.innerHeight : 0) };
    }),
  };
}

function progress() {
  if (!layout) measure();
  const { vh, spans } = layout;
  const y = window.scrollY;
  if (y < spans[0].top) return Math.min(1, y / Math.max(1, spans[0].top || vh));   // hero scrolls out: 0..1
  for (let i = 0; i < spans.length; i++) {
    const { top, span } = spans[i];
    if (y < top + span || i === spans.length - 1) {
      return 1 + i + Math.min(1, Math.max(0, (y - top) / span));
    }
  }
  return 7;
}

// ── chapter copy, line by line ────────────────────────────────────────────
// Headings and paragraphs are split into their rendered lines (again whenever
// the layout changes). As a chapter enters, the index label, each line and the
// actions rise out of their own masks one after another, driven by scroll.
const copies = chapters.map((el) => {
  const copy = el.querySelector(".chapter-copy");
  const texts = [...copy.querySelectorAll("h2, p:not(.chapter-index)")];
  texts.forEach((t) => { t.dataset.text = t.textContent.replace(/\s+/g, " ").trim(); });
  return { el, copy, texts, items: [], last: [] };
});

function splitLines(el) {
  const words = el.dataset.text.split(" ");
  el.textContent = "";
  const spans = words.map((w, i) => {
    const span = document.createElement("span");
    span.textContent = i < words.length - 1 ? `${w} ` : w;
    el.append(span);
    return span;
  });
  const lines = [];
  let top = null;
  for (const span of spans) {
    if (span.offsetTop !== top) { lines.push(""); top = span.offsetTop; }
    lines[lines.length - 1] += span.textContent;
  }
  el.textContent = "";
  return lines.map((text) => {
    const line = document.createElement("span");
    line.className = "cline";
    const inner = document.createElement("span");
    inner.className = "cline-inner";
    inner.textContent = text;
    line.append(inner);
    el.append(line);
    return line;
  });
}

function splitAll() {
  for (const c of copies) {
    const label = c.copy.querySelector(".chapter-index");
    const actions = c.copy.querySelector(".actions");
    c.items = [label, ...c.texts.flatMap(splitLines), actions].filter(Boolean);
    c.items.forEach((item) => { if (!item.classList.contains("cline")) item.classList.add("reveal"); });
    c.last = [];
  }
}

// ── chapter index on the right edge ───────────────────────────────────────
const rail = document.createElement("nav");
rail.className = "story-rail";
rail.setAttribute("aria-label", "Chapters");
const ticks = chapters.map((ch, i) => {
  const title = ch.querySelector("h2").dataset.text;
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "rail-tick";
  btn.setAttribute("aria-label", `Chapter ${i + 1}: ${title}`);
  const name = document.createElement("span");
  name.className = "rail-title";
  name.textContent = title;
  const num = document.createElement("span");
  num.className = "rail-num";
  num.textContent = String(i + 1).padStart(3, "0");
  const line = document.createElement("i");
  btn.append(name, num, line);
  btn.addEventListener("click", () => {
    measure();
    const { top, span } = layout.spans[i];
    window.scrollTo({ top: top + span * 0.4, behavior: reduce.matches ? "auto" : "smooth" });
  });
  rail.append(btn);
  return btn;
});
document.body.append(rail);
let activeTick = -2;

// ── scroll ────────────────────────────────────────────────────────────────
let ticking = false;
function onScroll() {
  if (ticking) return;
  ticking = true;
  requestAnimationFrame(() => {
    ticking = false;
    const p = progress();
    scene && scene.setProgress(p);
    // The header condenses once the hero has mostly scrolled away, and its
    // hairline fills across the six chapters.
    body.classList.toggle("nav-condensed", p > 0.55);
    root.style.setProperty("--story", Math.min(1, Math.max(0, (p - 1) / 6)).toFixed(4));
    body.classList.toggle("at-pole", p >= 2.0);

    const active = p >= 1 ? Math.min(chapters.length - 1, Math.floor(p - 1)) : -1;
    if (active !== activeTick) {
      activeTick = active;
      ticks.forEach((t, i) => t.setAttribute("aria-current", i === active ? "step" : "false"));
    }

    // Past the end of the story (into the footer), the last chapter's copy
    // fades over the next 40% of a screen instead of hanging over the page.
    const endSpan = layout.spans[layout.spans.length - 1];
    const room = Math.max(1, Math.min(layout.vh * 0.4, layout.maxScroll - (endSpan.top + endSpan.span)));
    const beyond = (window.scrollY - (endSpan.top + endSpan.span)) / room;
    // The chapter index and story scrim belong to the story only.
    body.classList.toggle("in-story", p > 0.85 && beyond < 0.6);
    copies.forEach((c, i) => {
      const t = p - (1 + i);
      const lastChapter = i === copies.length - 1;
      // A pinned chapter releases once it has scrolled (height - viewport); the
      // copy is gone just before, so it never drifts up under the header.
      const release = 1 - layout.vh / Math.max(layout.vh + 1, layout.spans[i].span);
      const exit = lastChapter ? smoothstep(0, 1, beyond) : smoothstep(release - 0.1, release - 0.01, t);
      c.el.style.setProperty("--vis", (1 - exit).toFixed(3));
      c.el.classList.toggle("is-active", t > -0.1 && exit < 1);
      const enter = Math.min(1, Math.max(0, (t + 0.08) / 0.36));
      const n = c.items.length;
      c.items.forEach((item, k) => {
        const start = (k / n) * 0.6;
        const r = reduce.matches ? (enter > 0 ? 1 : 0) : smoothstep(start, start + 0.4, enter);
        const v = r.toFixed(3);
        if (c.last[k] !== v) {
          c.last[k] = v;
          item.style.setProperty("--r", v);
        }
      });
    });
  });
}
function smoothstep(a, b, v) {
  const t = Math.min(1, Math.max(0, (v - a) / (b - a)));
  return t * t * (3 - 2 * t);
}
window.addEventListener("scroll", onScroll, { passive: true });
let resizeTimer = 0;
const relayout = () => { splitAll(); measure(); onScroll(); };
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(relayout, 120);
});
window.addEventListener("load", relayout);
document.fonts && document.fonts.ready.then(relayout);
relayout();

// ── buttons and glass that answer the cursor ──────────────────────────────
// Desktop pointers only. `translate` is used rather than `transform`, which the
// entrance animations own.
const finePointer = window.matchMedia("(hover: hover) and (pointer: fine)");
if (finePointer.matches && !reduce.matches) {
  const capsule = document.querySelector(".capsule");
  const pulls = [...document.querySelectorAll(".pill")]
    .filter((el) => !el.closest(".menu"))
    .map((el) => ({ el, x: 0, y: 0 }));
  let px = -1e4, py = -1e4, frame = 0;
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

  const step = () => {
    frame = 0;
    let moving = false;
    for (const s of pulls) {
      const r = s.el.getBoundingClientRect();
      const cx = r.left + r.width / 2 - s.x, cy = r.top + r.height / 2 - s.y;
      const dx = px - cx, dy = py - cy;
      const near = Math.abs(dx) < r.width / 2 + 36 && Math.abs(dy) < r.height / 2 + 28;
      const tx = near ? clamp(dx * 0.22, -10, 10) : 0;
      const ty = near ? clamp(dy * 0.3, -6, 6) : 0;
      s.x += (tx - s.x) * 0.2;
      s.y += (ty - s.y) * 0.2;
      if (Math.abs(tx - s.x) > 0.05 || Math.abs(ty - s.y) > 0.05) moving = true;
      s.el.style.translate = `${s.x.toFixed(2)}px ${s.y.toFixed(2)}px`;
    }
    const c = capsule.getBoundingClientRect();
    capsule.style.setProperty("--mx", `${(px - c.left).toFixed(0)}px`);
    capsule.style.setProperty("--my", `${(py - c.top).toFixed(0)}px`);
    capsule.classList.toggle("is-lit", px > c.left - 60 && px < c.right + 60 && py > c.top - 50 && py < c.bottom + 50);
    if (moving) frame = requestAnimationFrame(step);
  };
  window.addEventListener("pointermove", (e) => {
    px = e.clientX;
    py = e.clientY;
    if (!frame) frame = requestAnimationFrame(step);
  }, { passive: true });
  document.addEventListener("pointerleave", () => {
    px = py = -1e4;
    if (!frame) frame = requestAnimationFrame(step);
  });
}

// ── navbar: the section in view ───────────────────────────────────────────
// The link for whichever section holds the line a third of the way down the
// viewport is marked current. Measured on resize, read on scroll.
const spyLinks = [...document.querySelectorAll("[data-spy]")];
const spyIds = [...new Set(spyLinks.map((a) => a.dataset.spy))];
let spyTops = [];
let spyCurrent = null;
function measureSpy() {
  spyTops = spyIds.map((id) => {
    const el = document.getElementById(id);
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return { id, top: r.top + window.scrollY, bottom: r.bottom + window.scrollY };
  }).filter(Boolean);
}
function spy() {
  const line = window.scrollY + window.innerHeight / 3;
  const hit = spyTops.find((s) => line >= s.top && line < s.bottom);
  const id = hit ? hit.id : null;
  if (id === spyCurrent) return;
  spyCurrent = id;
  for (const a of spyLinks) {
    const on = a.dataset.spy === id;
    a.classList.toggle("is-current", on);
    if (on) a.setAttribute("aria-current", "location");
    else a.removeAttribute("aria-current");
  }
}
measureSpy();
spy();
window.addEventListener("scroll", spy, { passive: true });
window.addEventListener("resize", () => { measureSpy(); spy(); });
window.addEventListener("load", () => { measureSpy(); spy(); });
new ResizeObserver(() => { measureSpy(); spy(); }).observe(document.body);

// ── account: "Sign in", or straight to the workspace when already signed in ─
fetch("/api/me", { headers: { Accept: "application/json" } })
  .then((r) => (r.ok ? r.json() : null))
  .then((me) => {
    if (!me || !me.user) return;
    for (const a of document.querySelectorAll("[data-account-link]")) {
      const label = a.querySelector("span") || a;
      label.textContent = "Open workspace";
    }
  })
  .catch(() => { /* offline: keep "Sign in" */ });

// ── handoff to the workspace ──────────────────────────────────────────────
// The camera pushes in, the page falls away and the globe dims to where the
// workspace backdrop picks it up — same framing, same turn of the Moon.
document.addEventListener("click", (e) => {
  const link = e.target.closest('a[href^="/app"]');
  if (!link || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  setMenu(false);
  const href = link.getAttribute("href");
  try {
    sessionStorage.setItem("ll-handoff", JSON.stringify({ clock: scene ? scene.clock() : 0, at: Date.now() }));
  } catch { /* private mode: the workspace just fades in normally */ }
  body.classList.add("is-leaving");
  const pushed = scene ? scene.leave(750) : new Promise((r) => setTimeout(r, reduce.matches ? 0 : 450));
  Promise.race([pushed, new Promise((r) => setTimeout(r, 1200))]).then(() => { window.location.href = href; });
});
window.addEventListener("pageshow", (e) => {
  if (!e.persisted) return;                 // back from the workspace via the bfcache
  body.classList.remove("is-leaving");
  scene && scene.resetLeave();
});
