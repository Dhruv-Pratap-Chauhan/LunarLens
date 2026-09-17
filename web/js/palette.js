// Command palette: ⌘K / Ctrl+K (or "/") opens a searchable list of commands.
// Arrow keys move, Enter runs, Escape closes and returns focus.

import { h, clear } from "./ui.js";

function score(label, query) {
  // Subsequence match; tighter and earlier matches score higher.
  if (!query) return 1;
  const text = label.toLowerCase(), q = query.toLowerCase();
  let pos = -1, gaps = 0, first = -1;
  for (const ch of q) {
    const next = text.indexOf(ch, pos + 1);
    if (next < 0) return 0;
    if (first < 0) first = next;
    gaps += pos < 0 ? 0 : next - pos - 1;
    pos = next;
  }
  return 1000 - gaps * 10 - first + (text.includes(q) ? 500 : 0);
}

export function createPalette(getCommands) {
  const input = h("input", { type: "text", class: "palette-input", placeholder: "Type a command…",
    "aria-label": "Search commands", autocomplete: "off", spellcheck: "false", "aria-controls": "palette-list" });
  const list = h("ul", { class: "palette-list", role: "listbox", id: "palette-list" });
  const box = h("div", { class: "palette-box" }, h("div", { class: "palette-field" }, input), list,
    h("p", { class: "palette-foot" }, h("span", {}, "↑↓ to move"), h("span", {}, "↵ to run"), h("span", {}, "esc to close")));
  const root = h("div", { class: "palette", role: "dialog", "aria-modal": "true", "aria-label": "Command palette", hidden: true }, box);
  document.body.append(root);

  let items = [], active = 0, returnFocus = null;

  const render = () => {
    const q = input.value.trim();
    items = getCommands()
      .map((c) => ({ ...c, s: score(`${c.label} ${c.hint || ""}`, q) }))
      .filter((c) => c.s > 0)
      .sort((a, b) => b.s - a.s);
    active = Math.min(active, Math.max(0, items.length - 1));
    clear(list);
    items.forEach((c, i) => {
      const li = h("li", { role: "option", id: `palette-opt-${i}`, class: "palette-item", "aria-selected": String(i === active),
        onmousemove: () => { if (active !== i) { active = i; paint(); } },
        onclick: () => run(i) },
        h("span", { class: "palette-label" }, c.label),
        c.hint && h("span", { class: "palette-tag" }, c.hint));
      list.append(li);
    });
    if (!items.length) list.append(h("li", { class: "palette-empty" }, "No matching commands"));
    paint();
  };
  const paint = () => {
    [...list.querySelectorAll('[role="option"]')].forEach((li, i) => li.setAttribute("aria-selected", String(i === active)));
    input.setAttribute("aria-activedescendant", items.length ? `palette-opt-${active}` : "");
    list.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
  };
  const open = () => {
    if (!root.hidden) return;
    returnFocus = document.activeElement;
    input.value = "";
    active = 0;
    root.hidden = false;
    render();
    requestAnimationFrame(() => { root.classList.add("is-open"); input.focus(); });
  };
  const close = () => {
    if (root.hidden) return;
    root.classList.remove("is-open");
    root.hidden = true;
    if (returnFocus && document.contains(returnFocus)) returnFocus.focus();
  };
  const run = (i) => {
    const c = items[i];
    if (!c) return;
    close();
    c.run();
  };

  input.addEventListener("input", () => { active = 0; render(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); active = (active + 1) % Math.max(1, items.length); paint(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); active = (active - 1 + items.length) % Math.max(1, items.length); paint(); }
    else if (e.key === "Enter") { e.preventDefault(); run(active); }
    else if (e.key === "Escape") { e.preventDefault(); close(); }
    else if (e.key === "Tab") { e.preventDefault(); }          // keep focus inside the dialog
  });
  root.addEventListener("mousedown", (e) => { if (e.target === root) close(); });

  document.addEventListener("keydown", (e) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || "") || document.activeElement?.isContentEditable;
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      root.hidden ? open() : close();
    } else if (e.key === "/" && !typing && root.hidden) {
      e.preventDefault();
      open();
    }
  });

  return { open, close };
}
