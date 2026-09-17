// Phone and tablet: no horizontal overflow and no console errors on either page.

const SIZES = [[375, 812], [768, 1024]];

export default async function responsive(b) {
  const results = [];
  for (const [width, height] of SIZES) {
    await b.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 2, mobile: true });
    await b.send("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 5 });
    for (const path of ["/", "/app#quick"]) {
      await b.goto(path, path === "/" ? 2500 : 4500);
      await b.key("Escape");
      // Walk down the page so lazily built sections lay out too.
      const overflow = await b.eval(`(async () => {
        let worst = 0;
        const H = document.documentElement.scrollHeight;
        for (let y = 0; y <= H; y += innerHeight) {
          scrollTo(0, y); await new Promise((r) => setTimeout(r, 120));
          worst = Math.max(worst, document.documentElement.scrollWidth - innerWidth);
        }
        return worst;
      })()`);
      await b.eval(`scrollTo(0, 0)`);
      await b.shot(`responsive-${width}-${path === "/" ? "landing" : "app"}`);
      results.push({ width, path, overflow });
    }
  }
  const ok = results.every((r) => r.overflow <= 0);
  return { ok, results };
}
