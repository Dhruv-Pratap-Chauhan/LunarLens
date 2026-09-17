// Scroll the whole landing page over 14 s at a steady rate and time every frame.
//   node tools/webcheck/bench.mjs [path]
// Passes when no frame interval exceeds 20 ms (i.e. nothing dropped at 60 Hz).

import { withBrowser } from "./cdp.mjs";

const path = process.argv[2] || "/";

const result = await withBrowser(async (b) => {
  await b.goto(path, 3500);
  // b.eval sends an expression to the headless test browser over CDP; it is not JS eval() in this process.
  const timing = await b.eval(`(async () => {
    scrollTo(0, 0);
    await new Promise((r) => setTimeout(r, 600));
    const total = document.documentElement.scrollHeight - innerHeight;
    const D = 14000, t0 = performance.now();
    const intervals = [], slow = [];
    let last = t0;
    await new Promise((done) => {
      (function step(now) {
        intervals.push(now - last);
        if (now - last > 20 && intervals.length > 2) slow.push({ ms: +(now - last).toFixed(0), at: +(scrollY / Math.max(1, total)).toFixed(3) });
        last = now;
        const f = Math.min(1, (now - t0) / D);
        scrollTo(0, f * total);
        f < 1 ? requestAnimationFrame(step) : done();
      })(t0);
    });
    const s = intervals.slice(2).sort((a, b) => a - b);
    const q = (p) => s[Math.min(s.length - 1, Math.floor(p * s.length))];
    return { frames: s.length, p50: +q(0.5).toFixed(1), p95: +q(0.95).toFixed(1),
             max: +s[s.length - 1].toFixed(1), over20ms: s.filter((v) => v > 20).length, slow };
  })()`);
  return { ...timing, consoleErrors: b.errors };
});

const ok = result.over20ms === 0 && result.consoleErrors.length === 0;
console.log(JSON.stringify({ bench: path, ok, ...result }, null, 1));
process.exit(ok ? 0 : 1);
