// Run named checks against the local server:
//   node tools/webcheck/run.mjs smoke moon ...
// Each check lives in checks/<name>.mjs and returns {ok, ...details}.
// Exit status is non-zero if any check fails.

import { withBrowser } from "./cdp.mjs";

const names = process.argv.slice(2);
if (!names.length) {
  console.error("usage: node tools/webcheck/run.mjs <check> [check...]");
  process.exit(2);
}

let failed = 0;
for (const name of names) {
  const { default: check, options } = await import(`./checks/${name}.mjs`);
  const started = Date.now();
  let result;
  try {
    result = await withBrowser(async (b) => {
      const r = await check(b);
      return { ...r, consoleErrors: b.errors };
    }, options);
    if (result.consoleErrors.length) result.ok = false;
  } catch (e) {
    result = { ok: false, error: e.stack || String(e) };
  }
  if (!result.ok) failed++;
  console.log(JSON.stringify({ check: name, seconds: ((Date.now() - started) / 1000).toFixed(1), ...result }, null, 1));
}
process.exit(failed ? 1 : 0);
