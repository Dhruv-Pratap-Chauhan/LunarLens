// Gallery: a horizontally scrolling, snapping row of real before/after pairs;
// dragging a divider or using its keyboard control changes the split.

export default async function gallery(b) {
  await b.goto("/", 1000);
  await b.key("Escape");
  await b.eval(`document.getElementById('gallery')?.scrollIntoView({ block: 'center' })`);
  await b.sleep(900);
  const info = await b.eval(`(() => {
    const track = document.querySelector('#gallery .gallery-track');
    const cards = [...document.querySelectorAll('#gallery .pair-card')];
    const first = cards[0]?.querySelector('.ba-compare');
    const r = first?.getBoundingClientRect();
    return track && first ? {
      cards: cards.length,
      snap: getComputedStyle(track).scrollSnapType,
      split: first.style.getPropertyValue('--split') || getComputedStyle(first).getPropertyValue('--split'),
      box: { x: r.left, y: r.top, w: r.width, h: r.height },
      imagesLoaded: cards.slice(0, 2).every((c) => [...c.querySelectorAll('img')].every((i) => i.complete && i.naturalWidth > 0)),   // later cards lazy-load off screen
    } : null;
  })()`);
  if (!info) return { ok: false, reason: "no #gallery track" };

  const y = info.box.y + info.box.h / 2;
  await b.drag([info.box.x + info.box.w * 0.5, y], [info.box.x + info.box.w * 0.2, y], 10);
  await b.sleep(200);
  const afterDrag = await b.eval(`document.querySelector('#gallery .pair-card .ba-compare').style.getPropertyValue('--split')`);

  await b.eval(`document.querySelector('#gallery .pair-card .ba-compare input').focus()`);
  await b.key("ArrowRight");
  await b.sleep(100);
  const afterKey = await b.eval(`document.querySelector('#gallery .pair-card .ba-compare').style.getPropertyValue('--split')`);

  const scrolled = await b.eval(`(async () => {
    const t = document.querySelector('#gallery .gallery-track');
    t.scrollBy({ left: 300 }); await new Promise((r) => setTimeout(r, 900));
    return t.scrollLeft;
  })()`);
  await b.shot("gallery");

  const pct = (v) => parseFloat(v);
  const ok = info.cards >= 4 && /x/.test(info.snap) && info.imagesLoaded
    && pct(afterDrag) < 30 && pct(afterKey) > pct(afterDrag) && scrolled > 0;
  return { ok, info, afterDrag, afterKey, scrolled };
}
