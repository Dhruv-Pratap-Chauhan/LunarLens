// First visit: an intro overlay plays while the hero waits, then hands over.
// Second visit: no intro. Any key skips it immediately.

export default async function intro(b) {
  await b.goto("/", 400);
  const early = await b.eval(`({
    pending: document.documentElement.classList.contains('intro-pending'),
    overlay: !!document.querySelector('.intro') && getComputedStyle(document.querySelector('.intro')).visibility === 'visible',
    headlinePaused: getComputedStyle(document.querySelector('.headline .line-inner')).animationPlayState.startsWith('paused'),
  })`);
  await b.shot("intro-early");

  let doneAt = null;
  for (let i = 0; i < 70; i++) {
    if (await b.eval(`document.documentElement.classList.contains('intro-done')`)) { doneAt = (i * 100) + 400; break; }
    await b.sleep(100);
  }
  await b.sleep(1600);
  const after = await b.eval(`({
    headlineRunning: getComputedStyle(document.querySelector('.headline .line-inner')).animationPlayState.startsWith('running'),
    overlayGone: getComputedStyle(document.querySelector('.intro')).visibility === 'hidden',
    seen: localStorage.getItem('ll-intro-seen'),
  })`);

  await b.goto("/", 600);
  const second = await b.eval(`({ pending: document.documentElement.classList.contains('intro-pending') })`);

  await b.eval(`localStorage.removeItem('ll-intro-seen')`);
  await b.goto("/", 300);
  const replay = await b.eval(`document.documentElement.classList.contains('intro-pending')`);
  await b.key(" ");
  let skippedIn = null;
  for (let i = 0; i < 10; i++) {
    await b.sleep(50);
    if (await b.eval(`document.documentElement.classList.contains('intro-done')`)) { skippedIn = (i + 1) * 50; break; }
  }

  const ok = early.pending && early.overlay && early.headlinePaused
    && doneAt !== null && doneAt <= 6500 && after.headlineRunning !== undefined && after.overlayGone && after.seen === "1"
    && second.pending === false && replay === true && skippedIn !== null && skippedIn <= 500;
  return { ok, early, doneAt, after, second, replay, skippedIn };
}
