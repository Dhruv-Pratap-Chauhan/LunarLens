// Minimal headless-Chrome driver over the DevTools Protocol, with no npm
// dependencies (Node's built-in fetch and WebSocket).
//
//   import { withBrowser } from "./cdp.mjs";
//   await withBrowser(async (b) => { await b.goto("http://localhost:8000/"); ... });

import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
export const OUT = resolve(HERE, "../../output/webcheck");
export const BASE = process.env.WEBCHECK_BASE || "http://localhost:8000";
const CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const MODIFIERS = { Alt: 1, Control: 2, Meta: 4, Shift: 8 };

export async function withBrowser(fn, { width = 1487, height = 1058, port = 9300 + Math.floor(Math.random() * 500) } = {}) {
  mkdirSync(OUT, { recursive: true });
  const profile = mkdtempSync(join(tmpdir(), "webcheck-"));
  const chrome = spawn(CHROME, [
    "--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
    "--no-first-run", "--no-default-browser-check", "--hide-scrollbars",
    `--window-size=${width},${height}`, "about:blank",
  ], { stdio: "ignore" });

  let targets;
  for (let i = 0; i < 100 && !targets; i++) {
    try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); } catch { await sleep(100); }
  }
  if (!targets) { chrome.kill(); throw new Error("Chrome did not start"); }
  const ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.addEventListener("open", r); ws.addEventListener("error", j); });

  let id = 0;
  const pending = new Map();
  const errors = [];
  ws.addEventListener("message", (e) => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
    if (m.method === "Runtime.exceptionThrown") {
      const d = m.params.exceptionDetails;
      errors.push(`exception: ${d.exception?.description || d.text}`);
    } else if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") {
      errors.push(`console: ${m.params.args.map((a) => a.value ?? a.description).join(" ")}`);
    } else if (m.method === "Log.entryAdded" && m.params.entry.level === "error") {
      errors.push(`log: ${m.params.entry.text} ${m.params.entry.url || ""}`.trim());
    }
  });
  const send = (method, params = {}) => new Promise((r, j) => {
    const i = ++id;
    pending.set(i, (m) => (m.error ? j(new Error(`${method}: ${m.error.message}`)) : r(m.result)));
    ws.send(JSON.stringify({ id: i, method, params }));
  });
  for (const d of ["Runtime", "Page", "Log", "Network"]) await send(`${d}.enable`);
  await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });

  let mouse = [0, 0];
  const b = {
    send, sleep, errors, width, height,
    async goto(path, wait = 2000) {
      const url = path.startsWith("http") ? path : BASE + path;
      const nav = await send("Page.navigate", { url });
      // Chrome renders its own error page on a refused connection; a check that
      // carried on would be measuring that page, so fail here instead.
      if (nav.errorText) throw new Error(`Could not load ${url}: ${nav.errorText} (is the server running?)`);
      await sleep(wait);
    },
    // b.eval sends an expression to the headless test browser over CDP; it is not eval() in this process.
    async eval(expression) {
      const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
      if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
      return r.result.value;
    },
    async shot(name, clip) {
      const r = await send("Page.captureScreenshot", { format: "png", ...(clip ? { clip: { ...clip, scale: 1 } } : {}) });
      const path = join(OUT, `${name}.png`);
      writeFileSync(path, Buffer.from(r.data, "base64"));
      return path;
    },
    async mouse(x, y) {
      mouse = [x, y];
      await send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
    },
    async click(x, y) {
      await b.mouse(x, y);
      for (const type of ["mousePressed", "mouseReleased"]) {
        await send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: 1 });
      }
    },
    async drag([x0, y0], [x1, y1], steps = 12, stepMs = 16) {
      await b.mouse(x0, y0);
      await send("Input.dispatchMouseEvent", { type: "mousePressed", x: x0, y: y0, button: "left", clickCount: 1 });
      for (let s = 1; s <= steps; s++) {
        const x = x0 + ((x1 - x0) * s) / steps, y = y0 + ((y1 - y0) * s) / steps;
        await send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y, button: "left", buttons: 1 });
        await sleep(stepMs);
      }
      await send("Input.dispatchMouseEvent", { type: "mouseReleased", x: x1, y: y1, button: "left", clickCount: 1 });
      mouse = [x1, y1];
    },
    async key(key, modifiers = []) {
      const mods = modifiers.reduce((m, k) => m | (MODIFIERS[k] || 0), 0);
      const code = key.length === 1 ? `Key${key.toUpperCase()}` : key;
      const text = key.length === 1 && !(mods & (2 | 4)) ? key : undefined;
      await send("Input.dispatchKeyEvent", { type: "keyDown", key, code, modifiers: mods, text,
        windowsVirtualKeyCode: key.length === 1 ? key.toUpperCase().charCodeAt(0) : { Enter: 13, Escape: 27, Tab: 9, " ": 32, ArrowDown: 40, ArrowUp: 38 }[key] });
      await send("Input.dispatchKeyEvent", { type: "keyUp", key, code, modifiers: mods });
    },
    async type(text) {
      for (const ch of text) await send("Input.insertText", { text: ch });
    },
    get pointer() { return mouse; },
  };

  try {
    return await fn(b);
  } finally {
    try { ws.close(); } catch { /* already closed */ }
    chrome.kill();
    await sleep(150);
    try { rmSync(profile, { recursive: true, force: true }); } catch { /* Chrome may still hold files */ }
  }
}
