// Film finish, crosshair cursor and typography.

export default async function polish(b) {
  await b.goto("/", 1200);
  await b.key("Escape");
  await b.sleep(600);

  const fonts = await b.eval(`(async () => {
    await document.fonts.ready;
    await document.fonts.load('500 12px "IBM Plex Mono"');
    return { plex: document.fonts.check('500 12px "IBM Plex Mono"'),
             readoutFamily: getComputedStyle(document.querySelector('.readout dt')).fontFamily };
  })()`);

  const grain = await b.eval(`(() => {
    const g = document.querySelector('.grain');
    return g ? { opacity: parseFloat(getComputedStyle(g).opacity), pointerEvents: getComputedStyle(g).pointerEvents } : null;
  })()`);

  const cta = await b.eval(`(() => { const r = document.querySelector('.hero .pill-cta').getBoundingClientRect(); return { x: r.left, y: r.top, w: r.width, h: r.height }; })()`);
  await b.mouse(40, 40);
  await b.sleep(200);
  await b.mouse(cta.x + cta.w / 2, cta.y + cta.h / 2);
  await b.sleep(700);
  const snapped = await b.eval(`(() => {
    const c = document.querySelector('.cursor-ring');
    if (!c) return null;
    const r = c.getBoundingClientRect(), t = document.querySelector('.hero .pill-cta').getBoundingClientRect();
    return { snapped: c.classList.contains('is-snapped'),
             encloses: r.left <= t.left + 2 && r.top <= t.top + 2 && r.right >= t.right - 2 && r.bottom >= t.bottom - 2,
             nativeHidden: getComputedStyle(document.documentElement).cursor === 'none' || getComputedStyle(document.body).cursor === 'none' };
  })()`);
  await b.shot("polish-cursor", { x: Math.max(0, cta.x - 80), y: Math.max(0, cta.y - 60), width: cta.w + 160, height: cta.h + 120 });

  // Touch device: no custom cursor.
  await b.send("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 5 });
  await b.send("Emulation.setEmulatedMedia", { features: [{ name: "pointer", value: "coarse" }, { name: "hover", value: "none" }] });
  await b.goto("/", 1200);
  const touch = await b.eval(`(() => { const c = document.querySelector('.cursor-ring'); return !c || getComputedStyle(c).display === 'none'; })()`);

  const ok = fonts.plex && /IBM Plex Mono/.test(fonts.readoutFamily)
    && grain && grain.opacity > 0 && grain.opacity <= 0.08 && grain.pointerEvents === "none"
    && snapped && snapped.snapped && snapped.encloses && touch;
  return { ok, fonts, grain, snapped, touch };
}
