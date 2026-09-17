// Crosshair cursor for the landing page: a dot that tracks the pointer exactly
// and a ring that follows with a little lag, then wraps whatever interactive
// element it is over. Fine pointers only; never with reduced motion.

const fine = window.matchMedia("(hover: hover) and (pointer: fine)").matches;
const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

if (fine && !reduce) {
  const root = document.documentElement;
  const dot = Object.assign(document.createElement("div"), { className: "cursor-dot" });
  const ring = Object.assign(document.createElement("div"), { className: "cursor-ring" });
  dot.setAttribute("aria-hidden", "true");
  ring.setAttribute("aria-hidden", "true");
  document.body.append(dot, ring);
  root.classList.add("has-cursor");

  const INTERACTIVE = "a, button, input, select, textarea, [role='button'], .try-strip";
  const pointer = { x: -100, y: -100 };
  const ringPos = { x: -100, y: -100, w: 34, h: 34 };
  let target = null, raf = 0;

  const loop = () => {
    raf = 0;
    let tx = pointer.x, ty = pointer.y, tw = 34, th = 34, radius = "50%";
    if (target && document.contains(target)) {
      const r = target.getBoundingClientRect();
      const pad = 6;
      tx = r.left + r.width / 2; ty = r.top + r.height / 2;
      tw = r.width + pad * 2; th = r.height + pad * 2;
      const br = parseFloat(getComputedStyle(target).borderTopLeftRadius) || 0;
      radius = `${Math.min(br + pad, Math.min(tw, th) / 2)}px`;
    }
    const k = target ? 0.3 : 0.22;
    ringPos.x += (tx - ringPos.x) * k;
    ringPos.y += (ty - ringPos.y) * k;
    ringPos.w += (tw - ringPos.w) * 0.3;
    ringPos.h += (th - ringPos.h) * 0.3;
    ring.style.width = `${ringPos.w}px`;
    ring.style.height = `${ringPos.h}px`;
    ring.style.borderRadius = radius;
    ring.style.transform = `translate(${ringPos.x - ringPos.w / 2}px, ${ringPos.y - ringPos.h / 2}px)`;
    dot.style.transform = `translate(${pointer.x}px, ${pointer.y}px)`;
    const settled = Math.abs(tx - ringPos.x) + Math.abs(ty - ringPos.y) + Math.abs(tw - ringPos.w) + Math.abs(th - ringPos.h) < 0.5;
    if (!settled || target) raf = requestAnimationFrame(loop);
  };
  const kick = () => { if (!raf) raf = requestAnimationFrame(loop); };

  window.addEventListener("pointermove", (e) => {
    if (e.pointerType && e.pointerType !== "mouse") return;
    pointer.x = e.clientX;
    pointer.y = e.clientY;
    root.classList.add("cursor-visible");
    const hit = e.target instanceof Element ? e.target.closest(INTERACTIVE) : null;
    // Wrap small controls; large ones (the demo stage, sliders) keep the crosshair.
    const r = hit?.getBoundingClientRect();
    target = hit && r.width < 420 && r.height < 160 ? hit : null;
    ring.classList.toggle("is-snapped", !!target);
    kick();
  }, { passive: true });
  window.addEventListener("pointerdown", () => ring.classList.add("is-down"));
  window.addEventListener("pointerup", () => ring.classList.remove("is-down"));
  document.addEventListener("pointerleave", () => root.classList.remove("cursor-visible"));
  window.addEventListener("scroll", kick, { passive: true });
}
