// Pipeline diagram lights its stages in order; proof charts draw from the
// benchmark data; the footer carries the wordmark, links and data credits.

export default async function sections(b) {
  await b.goto("/", 1000);
  await b.key("Escape");

  await b.eval(`document.getElementById('pipeline')?.scrollIntoView({ block: 'center' })`);
  const litOrder = [];
  for (let i = 0; i < 35; i++) {
    const lit = await b.eval(`[...document.querySelectorAll('#pipeline .stage-node')].map((n) => n.hasAttribute('data-lit'))`);
    const count = lit.filter(Boolean).length;
    if (count && litOrder[litOrder.length - 1] !== count) litOrder.push(count);
    if (count && count === lit.length) break;
    await b.sleep(100);
  }
  const nodes = await b.eval(`document.querySelectorAll('#pipeline .stage-node').length`);
  const prefixLit = await b.eval(`(() => { const l = [...document.querySelectorAll('#pipeline .stage-node')].map((n) => n.hasAttribute('data-lit')); return l.every((v, i) => !v || l.slice(0, i).every(Boolean)); })()`);
  await b.shot("sections-pipeline");

  await b.eval(`document.getElementById('proof')?.scrollIntoView({ block: 'center' })`);
  await b.sleep(2200);
  const proof = await b.eval(`(async () => {
    const data = await (await fetch('/static/assets/benchmarks.json')).json();
    const bars = [...document.querySelectorAll('#proof .bar-fill')].map((b) => b.getBoundingClientRect().height);
    const max = Math.max(...data.headline.map((h) => h.median_gt_rmse));
    const ratios = data.headline.map((h) => h.median_gt_rmse / max);
    const scale = bars[bars.length - 1] / ratios[ratios.length - 1];
    const off = bars.map((h, i) => Math.abs(h - ratios[i] * scale));
    const line = document.querySelector('#proof .line-bridge');
    return { bars: bars.map((h) => +h.toFixed(1)), maxOff: +Math.max(...off).toFixed(1), lineLength: line ? +line.getTotalLength().toFixed(0) : 0,
             drawn: line ? getComputedStyle(line).strokeDashoffset : null };
  })()`);
  await b.shot("sections-proof");

  await b.eval(`scrollTo(0, document.documentElement.scrollHeight)`);
  await b.sleep(900);
  const footer = await b.eval(`(() => {
    const f = document.querySelector('footer.site-footer');
    if (!f) return null;
    const hrefs = [...f.querySelectorAll('a')].map((a) => a.getAttribute('href'));
    return { wordmark: !!f.querySelector('.footer-wordmark'), hrefs, credits: /Moon Trek/.test(f.innerText) && /No Chandrayaan-2 imagery/.test(f.innerText) };
  })()`);
  await b.shot("sections-footer");
  const overflow = await b.eval(`document.documentElement.scrollWidth - innerWidth`);

  const ok = nodes === 5 && litOrder.length >= 3 && litOrder[litOrder.length - 1] === 5 && prefixLit
    && proof.bars.length === 3 && proof.maxOff <= 2 && proof.lineLength > 0 && parseFloat(proof.drawn) < 1
    && footer && footer.wordmark && footer.credits
    && ["#story", "#try", "#gallery", "#pipeline", "#proof", "/app"].every((h) => footer.hrefs.includes(h))
    && overflow <= 0;
  return { ok, nodes, litOrder, prefixLit, proof, footer, overflow };
}
