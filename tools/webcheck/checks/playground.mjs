// Hands-on demo: drag the misplaced strip, let go, and it registers — tie-points
// fly, the strip snaps onto the true position, and the readout shows the run.

export default async function playground(b) {
  await b.goto("/", 1200);
  await b.key("Escape");                                   // skip the intro
  await b.eval(`document.getElementById('try').scrollIntoView({ block: 'center' })`);
  await b.sleep(900);
  const before = await b.eval(`(() => {
    const stage = document.querySelector('#try .try-stage');
    const strip = document.querySelector('#try .try-strip');
    if (!stage || !strip) return null;
    const r = strip.getBoundingClientRect();
    return { state: stage.dataset.state, x: r.left + r.width / 2, y: r.top + r.height / 2 };
  })()`);
  if (!before) return { ok: false, reason: "no #try section" };

  await b.drag([before.x, before.y], [before.x + 180, before.y + 60], 14);
  await b.sleep(150);
  const matching = await b.eval(`document.querySelector('#try .try-stage').dataset.state`);
  await b.shot("playground-matching");
  let state = matching;
  for (let i = 0; i < 40 && state !== "registered"; i++) {
    await b.sleep(100);
    state = await b.eval(`document.querySelector('#try .try-stage').dataset.state`);
  }
  await b.sleep(900);                                       // let the overshoot settle
  const after = await b.eval(`(async () => {
    const stage = document.querySelector('#try .try-stage');
    const strip = document.querySelector('#try .try-strip');
    const s = stage.getBoundingClientRect(), r = strip.getBoundingClientRect();
    const [tx, ty] = stage.dataset.target.split(',').map(Number);
    const ties = await (await fetch('/static/assets/lunar/story_tiepoints.json')).json();
    return {
      dx: +(r.left + r.width / 2 - s.left - tx).toFixed(1),
      dy: +(r.top + r.height / 2 - s.top - ty).toFixed(1),
      readout: document.querySelector('#try .try-readout').innerText,
      expected: [ties.run.inliers, ties.run.candidates],
    };
  })()`);
  await b.shot("playground-registered");

  // Keyboard path: reset, nudge, Enter.
  await b.eval(`document.querySelector('#try .try-reset').click()`);
  await b.sleep(300);
  const reset = await b.eval(`document.querySelector('#try .try-stage').dataset.state`);
  await b.eval(`document.querySelector('#try .try-strip').focus()`);
  await b.key("ArrowRight"); await b.key("ArrowDown");
  await b.key("Enter");
  let keyState = null;
  for (let i = 0; i < 40 && keyState !== "registered"; i++) {
    await b.sleep(100);
    keyState = await b.eval(`document.querySelector('#try .try-stage').dataset.state`);
  }

  const ok = before.state === "idle" && matching === "matching" && state === "registered"
    && Math.hypot(after.dx, after.dy) <= 6
    && after.readout.includes(String(after.expected[0])) && after.readout.includes(String(after.expected[1]))
    && reset === "idle" && keyState === "registered";
  return { ok, before, matching, state, after, reset, keyState };
}
