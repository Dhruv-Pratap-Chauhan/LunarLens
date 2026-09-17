// The report opens on a 3D view: the registered layer settles onto the
// reference with tie-point arcs; the mode switch swaps naive and registered;
// switching tabs releases the WebGL context.

export default async function results3d(b) {
  await b.goto("/app#quick", 4500);
  await b.eval(`document.querySelector('#ws-quick .pill-run').click()`);
  for (let i = 0; i < 90; i++) {
    await b.sleep(1000);
    if (await b.eval(`!!document.querySelector('#ws-quick .report')`)) break;
  }
  const firstTab = await b.eval(`document.querySelector('#ws-quick .tab[aria-selected="true"]')?.innerText`);
  await b.sleep(2600);
  const view = await b.eval(`(() => {
    const el = document.querySelector('#ws-quick .r3d');
    if (!el) return null;
    el.scrollIntoView({ block: 'center' });
    const r = el.getBoundingClientRect();
    return { x: r.left, y: r.top + scrollY, width: r.width, height: r.height, mode: el.dataset.mode, settled: el.dataset.settled };
  })()`);
  let stdev = 0;
  if (view) {
    await b.sleep(400);
    const shot = await b.send("Page.captureScreenshot", { format: "png", clip: { x: view.x, y: view.y, width: view.width, height: view.height, scale: 1 } });
    await b.shot("results3d", { x: view.x, y: view.y, width: view.width, height: view.height });
    stdev = await b.eval(`(async () => {
      const img = new Image(); img.src = "data:image/png;base64,${shot.data}"; await img.decode();
      const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
      const ctx = c.getContext('2d'); ctx.drawImage(img, 0, 0);
      const d = ctx.getImageData(0, 0, c.width, c.height).data; let s = 0, s2 = 0, n = 0;
      for (let i = 0; i < d.length; i += 16) { const v = (d[i] + d[i + 1] + d[i + 2]) / 3; s += v; s2 += v * v; n++; }
      const m = s / n; return +Math.sqrt(s2 / n - m * m).toFixed(1);
    })()`);
  }
  await b.eval(`[...document.querySelectorAll('#ws-quick .r3d-mode button')].find((x) => /naive/i.test(x.innerText))?.click()`);
  await b.sleep(400);
  const modeAfter = await b.eval(`document.querySelector('#ws-quick .r3d')?.dataset.mode`);
  await b.eval(`[...document.querySelectorAll('#ws-quick .tab')].find((t) => /correspondences/i.test(t.innerText))?.click()`);
  await b.sleep(500);
  const disposed = await b.eval(`!document.querySelector('#ws-quick .r3d canvas') && window.__r3dLive === 0`);

  const ok = firstTab === "3D view" && !!view && view.mode === "registered" && view.settled === "true"
    && stdev > 12 && modeAfter === "naive" && disposed;
  return { ok, firstTab, view, stdev, modeAfter, disposed };
}
