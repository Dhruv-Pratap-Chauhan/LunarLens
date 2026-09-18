// Workspace sign-in, against a server with accounts configured:
//   WEBCHECK_BASE=... WEBCHECK_USER=... WEBCHECK_PASS=... node tools/webcheck/run.mjs auth
// Locked workspace and API, a rejected password, sign-in back to the workspace,
// the account in the top bar, and sign-out.

export default async function auth(b) {
  const user = process.env.WEBCHECK_USER, pass = process.env.WEBCHECK_PASS;
  if (!user || !pass) return { ok: false, skipped: "set WEBCHECK_USER and WEBCHECK_PASS" };
  const res = {};
  await b.goto("/app", 1500);
  res.redirected = await b.eval(`location.pathname + location.search`);
  res.apiLocked = await b.eval(`fetch('/api/datasets').then((r) => r.status)`);
  const submit = (u, p) => b.eval(`(() => { const f = document.getElementById('signin-form');
    f.username.value = ${JSON.stringify(u)}; f.password.value = ${JSON.stringify(p)}; f.requestSubmit(); })()`);
  await submit(user, "not-the-password");
  await b.sleep(900);
  res.rejected = await b.eval(`document.getElementById('signin-error').textContent`);
  await submit(user, pass);
  await b.sleep(3500);
  res.after = await b.eval(`location.pathname`);
  res.account = await b.eval(`document.getElementById('account-who')?.textContent || null`);
  await b.eval(`document.getElementById('account-out').click()`);
  await b.sleep(1200);
  res.signedOut = await b.eval(`fetch('/api/me').then((r) => r.json()).then((m) => m.user === null)`);
  b.errors.length = 0;                       // the rejected sign-in logs a 401 by design
  const ok = res.redirected === "/login?next=/app" && res.apiLocked === 401 && /do not match/.test(res.rejected)
    && res.after === "/app" && res.account === user && res.signedOut;
  return { ok, ...res };
}
