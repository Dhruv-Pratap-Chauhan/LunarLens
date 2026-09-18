// Landing navbar: public section links only, it stays on top of every section,
// and the link for the section in view is marked current.

export default async function nav(b) {
  await b.goto("/", 400);
  await b.key("Escape");
  await b.sleep(1500);
  const links = await b.eval(`[...document.querySelectorAll('.capsule a')].map((a) => a.getAttribute('href'))`);
  const spy = {};
  const onTop = {};
  for (const id of ["story", "try", "gallery", "pipeline", "proof"]) {
    await b.eval(`scrollTo(0, document.getElementById('${id}').getBoundingClientRect().top + scrollY + 40)`);
    await b.sleep(800);
    spy[id] = await b.eval(`document.querySelector('.capsule-link.is-current')?.dataset.spy || null`);
    onTop[id] = await b.eval(`(() => { const r = document.querySelector('.capsule-link[data-spy="${id}"]').getBoundingClientRect();
      return !!document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)?.closest('.capsule'); })()`);
  }
  await b.shot("nav-proof");
  const ok = links.filter((h) => h.startsWith("/app")).length === 1
    && Object.entries(spy).every(([id, cur]) => id === cur) && Object.values(onTop).every(Boolean);
  return { ok, links, spy, onTop };
}
