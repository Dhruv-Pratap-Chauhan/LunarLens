// Accessibility: text contrast, visible keyboard focus, accessible names, a
// skip link, and no lingering motion under prefers-reduced-motion.

const CONTRAST = `(() => {
  const parse = (c) => { const m = c.match(/rgba?\\(([^)]+)\\)/); if (!m) return null; const p = m[1].split(',').map(Number); return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 }; };
  const lum = ({ r, g, b }) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b); };
  const over = (top, bottom) => ({ r: top.r * top.a + bottom.r * (1 - top.a), g: top.g * top.a + bottom.g * (1 - top.a), b: top.b * top.a + bottom.b * (1 - top.a), a: 1 });
  const background = (el) => {
    const stack = [];
    for (let n = el; n && n.nodeType === 1; n = n.parentElement) {
      const bg = parse(getComputedStyle(n).backgroundColor);
      if (bg && bg.a > 0) stack.push(bg);
      if (bg && bg.a === 1) break;
    }
    return stack.reverse().reduce((acc, c) => over(c, acc), { r: 5, g: 5, b: 5, a: 1 });
  };
  const failures = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const seen = new Set();
  for (let t = walker.nextNode(); t; t = walker.nextNode()) {
    const el = t.parentElement;
    if (!el || seen.has(el) || !t.textContent.trim()) continue;
    seen.add(el);
    const cs = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0 || cs.visibility === 'hidden' || +cs.opacity === 0) continue;
    if (el.closest('[aria-hidden="true"], [hidden], .intro')) continue;
    if (cs.webkitTextFillColor && parse(cs.webkitTextFillColor)?.a === 0) continue;     // gradient display text
    let fg = parse(cs.color);
    if (!fg || fg.a === 0) continue;
    const bg = background(el);
    fg = over(fg, bg);
    const L1 = lum(fg), L2 = lum(bg);
    const ratio = (Math.max(L1, L2) + 0.05) / (Math.min(L1, L2) + 0.05);
    const size = parseFloat(cs.fontSize), bold = +cs.fontWeight >= 600;
    const need = size >= 24 || (size >= 18.66 && bold) ? 3 : 4.5;
    if (ratio < need) failures.push({ text: t.textContent.trim().slice(0, 40), ratio: +ratio.toFixed(2), need, color: cs.color, cls: el.className });
  }
  return failures;
})()`;

async function focusWalk(b, steps) {
  const problems = [];
  for (let i = 0; i < steps; i++) {
    await b.key("Tab");
    await b.sleep(60);
    const f = await b.eval(`(() => {
      const el = document.activeElement;
      if (!el || el === document.body) return null;
      const cs = getComputedStyle(el), r = el.getBoundingClientRect();
      const ring = (cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) > 0) || cs.boxShadow !== 'none';
      return { tag: el.tagName, cls: String(el.className).slice(0, 40), text: (el.innerText || el.getAttribute('aria-label') || '').slice(0, 30),
               visible: r.width > 0 && r.height > 0 && cs.visibility !== 'hidden', ring };
    })()`);
    if (f && (!f.visible || !f.ring)) problems.push(f);
  }
  return problems;
}

export default async function a11y(b) {
  await b.goto("/", 1200);
  await b.key("Escape");
  await b.sleep(800);
  const landing = {
    contrast: await b.eval(CONTRAST),
    skip: await b.eval(`(() => { const a = document.querySelector('a.skip'); return !!a && !!document.querySelector(a.getAttribute('href')); })()`),
    names: await b.eval(`({ rail: !!document.querySelector('.story-rail[aria-label]'), strip: !!document.querySelector('#try .try-strip[aria-label]'),
                           icons: [...document.querySelectorAll('button, a')].filter((e) => e.offsetParent && !(e.textContent.trim() || e.getAttribute('aria-label'))).map((e) => e.outerHTML.slice(0, 60)) })`),
  };
  await b.eval(`scrollTo(0, 0)`);
  landing.focus = await focusWalk(b, 30);

  await b.goto("/app#quick", 4500);
  const app = {
    contrast: await b.eval(CONTRAST),
    names: await b.eval(`[...document.querySelectorAll('button, a, input, select')].filter((e) => e.offsetParent && !(e.innerText?.trim() || e.getAttribute('aria-label') || (e.id && document.querySelector('label[for="' + e.id + '"]')) || e.closest('label'))).map((e) => e.outerHTML.slice(0, 70))`),
  };
  app.focus = await focusWalk(b, 25);

  await b.send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }] });
  await b.goto("/", 2500);
  const motion = await b.eval(`({
    intro: document.documentElement.classList.contains('intro-pending'),
    webgl: document.body.classList.contains('has-webgl'),
    long: document.getAnimations().filter((a) => a.playState === 'running' && (a.effect?.getTiming().duration || 0) > 10).map((a) => a.animationName || a.constructor.name),
  })`);

  const ok = landing.contrast.length === 0 && landing.skip && landing.names.rail && landing.names.strip && landing.names.icons.length === 0
    && landing.focus.length === 0 && app.contrast.length === 0 && app.names.length === 0 && app.focus.length === 0
    && !motion.intro && !motion.webgl && motion.long.length === 0;
  return { ok, landing, app, motion };
}
