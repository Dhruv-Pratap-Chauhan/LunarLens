// The hero globe reads as the real Moon:
//  - the night side is not pure black (Earthshine), yet stays dark;
//  - the lit limb is about as bright as the lit centre, as on the real Moon,
//    instead of falling off the way a matte (Lambert) ball does.
// Pixels come from a real screenshot, decoded inside the page.

export default async function moon(b) {
  await b.goto("/", 4500);
  await b.eval(`scrollTo(0, 0)`);
  await b.sleep(800);
  const shot = await b.send("Page.captureScreenshot", { format: "png" });
  await b.shot("moon");

  const m = await b.eval(`(async () => {
    const img = new Image();
    img.src = "data:image/png;base64,${shot.data}";
    await img.decode();
    const c = document.createElement("canvas");
    c.width = img.width; c.height = img.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0);
    const px = ctx.getImageData(0, 0, c.width, c.height).data;
    const lum = (x, y) => { const i = (Math.round(y) * c.width + Math.round(x)) * 4; return 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]; };
    const mean = (x0, y0, w, h) => { let s = 0, n = 0; for (let y = y0; y < y0 + h; y++) for (let x = x0; x < x0 + w; x++) { s += lum(x, y); n++; } return s / n; };

    // Row through the globe: find the lit span from the right edge of the screen inward.
    const row = Math.round(c.height * 0.48), LIT = 28;
    let right = -1, term = -1;
    for (let x = c.width - 80; x > c.width * 0.3; x--) { if (lum(x, row) > LIT) { right = x; break; } }
    for (let x = right; x > c.width * 0.3; x--) {
      if (mean(x - 6, row - 3, 6, 6) < LIT) { term = x; break; }
    }
    if (right < 0 || term < 0) return { found: false, right, term };
    const xc = Math.round((term + right) / 2);
    // Walk up the column to the top limb.
    let top = -1;
    for (let y = 12; y < row; y++) { if (mean(xc - 3, y, 6, 3) > LIT * 0.6) { top = y; break; } }
    const centre = mean(xc - 20, row - 20, 40, 40);
    const limb = top > 0 ? mean(xc - 20, top + 6, 40, 14) : 0;
    const night = mean(term - 150, row - 25, 60, 50);
    const space = mean(40, c.height * 0.55, 60, 60);
    // Relief: high-frequency detail in the lit band just past the terminator,
    // where low sun makes topography stand out.
    let detail = 0, dn = 0;
    for (let y = row - 60; y < row + 60; y++) for (let x = term + 20; x < term + 140; x++) {
      detail += Math.abs(4 * lum(x, y) - lum(x - 1, y) - lum(x + 1, y) - lum(x, y - 1) - lum(x, y + 1)); dn++;
    }
    detail /= dn;
    return { found: true, term, right, top, xc, centre: +centre.toFixed(1), limb: +limb.toFixed(1),
             limbToCentre: +(limb / centre).toFixed(2), night: +night.toFixed(1), space: +space.toFixed(1), terminatorDetail: +detail.toFixed(2) };
  })()`);

  // terminatorDetail was 5.88 with the old matte material and no relief map.
  const ok = m.found && m.night >= m.space + 2 && m.night <= 30 && m.limbToCentre >= 0.75 && m.terminatorDetail >= 7.0;
  return { ok, ...m };
}
