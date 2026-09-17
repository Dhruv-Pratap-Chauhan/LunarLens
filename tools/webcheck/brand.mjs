// Render the brand raster assets from their HTML/SVG sources:
//   node tools/webcheck/brand.mjs      (server must be running)
// og-image.png (1200x630) from web/brand/og.html; app icons from favicon.svg.

import { writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { withBrowser } from "./cdp.mjs";

const BRAND = resolve(dirname(fileURLToPath(import.meta.url)), "../../web/brand");

const png = async (b, name, width, height) => {
  const r = await b.send("Page.captureScreenshot", { format: "png", clip: { x: 0, y: 0, width, height, scale: 1 } });
  writeFileSync(resolve(BRAND, name), Buffer.from(r.data, "base64"));
  console.log(`web/brand/${name}  ${width}x${height}`);
};

await withBrowser(async (b) => {
  await b.goto("/static/brand/og.html", 1500);
  await b.eval(`document.fonts.ready.then(() => true)`);
  await png(b, "og-image.png", 1200, 630);
}, { width: 1200, height: 630 });

for (const size of [180, 192, 512]) {
  await withBrowser(async (b) => {
    await b.goto("/static/brand/favicon.svg", 300);
    await b.eval(`(() => { const s = document.querySelector('svg'); s.setAttribute('width', ${size}); s.setAttribute('height', ${size});
      document.documentElement.style.background = '#050505'; return true; })()`);
    await b.send("Emulation.setDefaultBackgroundColorOverride", { color: { r: 5, g: 5, b: 5, a: 1 } });
    await b.sleep(200);
    await png(b, `icon-${size}.png`, size, size);
  }, { width: size, height: size });
}
