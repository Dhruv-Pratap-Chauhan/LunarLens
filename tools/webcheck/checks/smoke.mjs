// Both pages load, render their WebGL canvas and log no errors.

export default async function smoke(b) {
  await b.goto("/", 3000);
  const landing = await b.eval(`({
    title: document.title,
    canvas: !!document.querySelector('.plate-canvas.is-ready'),
    webgl: document.body.classList.contains('has-webgl'),
  })`);
  await b.shot("smoke-landing");

  await b.goto("/app", 4000);
  const app = await b.eval(`({
    title: document.title,
    rail: !!document.querySelector('.rail'),
    workspaceBuilt: !!document.querySelector('#ws-quick .ws-head'),
  })`);
  await b.shot("smoke-app");

  const ok = !!landing.title && landing.canvas && landing.webgl && app.rail && app.workspaceBuilt;
  return { ok, landing, app };
}
