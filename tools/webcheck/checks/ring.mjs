// A run shows a six-stage progress ring that advances in order, reaches the
// last stage and ends complete; fusion shows one ring per sensor.

export default async function ring(b) {
  await b.goto("/app#quick", 4500);
  await b.eval(`document.querySelector('#ws-quick .pill-run').click()`);
  const seen = [];
  let state = null;
  for (let i = 0; i < 600; i++) {
    const r = await b.eval(`(() => { const el = document.querySelector('#ws-quick .ring'); return el ? { step: +el.dataset.step, state: el.dataset.state } : null; })()`);
    if (r) {
      if (!seen.length || seen[seen.length - 1] !== r.step) seen.push(r.step);
      state = r.state;
      if (r.state === "complete" || r.state === "error") break;
    }
    await b.sleep(100);
  }
  await b.shot("ring-quick");
  const monotonic = seen.every((v, i) => i === 0 || v >= seen[i - 1]);

  await b.eval(`location.hash = '#fusion'`);
  await b.sleep(800);
  await b.eval(`document.querySelector('#ws-fusion .pill-run').click()`);
  let fusion = null;
  for (let i = 0; i < 120; i++) {
    await b.sleep(1000);
    fusion = await b.eval(`[...document.querySelectorAll('#ws-fusion .ring')].map((el) => el.dataset.state)`);
    if (fusion.length && fusion.every((s) => s === "complete" || s === "error")) break;
  }
  await b.shot("ring-fusion");

  const ok = monotonic && seen.includes(6) && state === "complete"
    && fusion.length === 3 && fusion.every((s) => s === "complete");
  return { ok, seen, state, fusion };
}
