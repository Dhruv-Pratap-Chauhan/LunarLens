// First-visit intro: stars fade in, the Moon rises, a reticle sweeps in and
// locks, then the hero's own entrance plays. Under three seconds, once per
// browser, and any key, click, scroll or touch skips it.
//
// The decision to play is made by an inline script in <head> (class
// "intro-pending" on <html>), so the hero is held back from the first paint.

const root = document.documentElement;
const TOTAL_MS = 2600;
const RISE_MS = 1700;

export function playIntro({ scene, ready }) {
  if (!root.classList.contains("intro-pending")) return { skip() {} };
  let raf = 0, started = 0, finished = false;

  const finish = () => {
    if (finished) return;
    finished = true;
    cancelAnimationFrame(raf);
    scene && scene.intro(1);
    root.classList.add("intro-done");
    try { localStorage.setItem("ll-intro-seen", "1"); } catch { /* private mode */ }
    for (const [type, fn] of listeners) window.removeEventListener(type, fn, true);
  };

  const tick = (now) => {
    const t = now - started;
    scene && scene.intro(t / RISE_MS);
    if (t >= TOTAL_MS) finish();
    else raf = requestAnimationFrame(tick);
  };

  const begin = () => {
    if (finished || started) return;
    started = performance.now();
    root.classList.add("intro-play");                // starts the CSS reticle timeline
    raf = requestAnimationFrame(tick);
  };

  // Skip on intent. Registered in the capture phase so nothing on the page
  // can swallow the gesture first.
  const skip = () => finish();
  const listeners = [["keydown", skip], ["wheel", skip], ["touchstart", skip], ["pointerdown", skip]];
  for (const [type, fn] of listeners) window.addEventListener(type, fn, { capture: true, passive: true });

  scene && scene.intro(0);
  // Wait for the Moon texture, but never let a slow or failed load hold the
  // page: a rejected texture promise must still start the timeline.
  Promise.race([Promise.resolve(ready).catch(() => {}), new Promise((r) => setTimeout(r, 2500))]).then(begin, begin);
  // And whatever happens to the timeline, hand the page over.
  setTimeout(finish, 2500 + TOTAL_MS + 1500);
  return { skip };
}
