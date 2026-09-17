// Workspaces shell: sliding workspace indicator, condensing top bar, image
// skeletons while loading, count-up metrics and toasts after a run.

export default async function appShell(b) {
  // Slow the network so image skeletons are observable.
  await b.send("Network.emulateNetworkConditions", {
    offline: false, latency: 400, downloadThroughput: 300 * 1024, uploadThroughput: 300 * 1024,
  });
  await b.goto("/app#quick", 1500);
  let skeletonSeen = false;
  for (let i = 0; i < 40 && !skeletonSeen; i++) {
    skeletonSeen = await b.eval(`!!document.querySelector('#ws-quick .fig-frame.is-loading')`);
    if (!skeletonSeen) await b.sleep(250);
  }
  await b.send("Network.emulateNetworkConditions", { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 });
  await b.sleep(2500);
  const skeletonCleared = await b.eval(`!document.querySelector('#ws-quick .fig-frame.is-loading')`);

  // Sliding indicator sits on the active workspace, and follows a switch.
  const indicator = async () => b.eval(`(() => {
    const ind = document.querySelector('.switcher-indicator');
    const cur = document.querySelector('.switcher a[aria-current="page"]');
    if (!ind || !cur) return null;
    const a = ind.getBoundingClientRect(), c = cur.getBoundingClientRect();
    return { dy: Math.round(Math.abs(a.top - c.top)), dh: Math.round(Math.abs(a.height - c.height)) };
  })()`);
  const onQuick = await indicator();
  await b.eval(`location.hash = '#fusion'`);
  await b.sleep(900);
  const onFusion = await indicator();
  await b.eval(`location.hash = '#quick'`);
  await b.sleep(900);

  // Top bar condenses once the page scrolls.
  const barBefore = await b.eval(`document.querySelector('.app-bar')?.classList.contains('is-condensed')`);
  await b.eval(`scrollTo(0, 400)`);
  await b.sleep(400);
  const barAfter = await b.eval(`document.querySelector('.app-bar')?.classList.contains('is-condensed')`);
  await b.eval(`scrollTo(0, 0)`);

  // Run the quick demo: metrics count up to their final values; a toast appears.
  await b.eval(`document.querySelector('#ws-quick .pill-run').click()`);
  let toast = null, counted = null;
  for (let i = 0; i < 90; i++) {
    await b.sleep(1000);
    toast = toast || await b.eval(`document.querySelector('.toast')?.innerText || null`);
    const done = await b.eval(`!!document.querySelector('#ws-quick .report')`);
    if (done) {
      await b.sleep(1600);
      counted = await b.eval(`[...document.querySelectorAll('#ws-quick .metric-value')].map((v) => ({ counted: v.dataset.counted, text: v.innerText, final: v.dataset.final }))`);
      toast = toast || await b.eval(`document.querySelector('.toast')?.innerText || null`);
      break;
    }
  }
  await b.shot("app-shell");

  const ok = skeletonSeen && skeletonCleared
    && onQuick && onQuick.dy <= 2 && onFusion && onFusion.dy <= 2
    && barBefore === false && barAfter === true
    && Array.isArray(counted) && counted.length >= 4 && counted.every((c) => c.counted === "true" && c.text === c.final)
    && !!toast && /Registered/.test(toast);
  return { ok, skeletonSeen, skeletonCleared, onQuick, onFusion, barBefore, barAfter, counted, toast };
}
