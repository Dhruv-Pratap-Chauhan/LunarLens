// Small DOM and formatting helpers shared by the workspaces.

export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (v === true) el.setAttribute(k, "");
    else el.setAttribute(k, v);
  }
  append(el, children);
  return el;
}

function append(el, children) {
  for (const c of children.flat(Infinity)) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

export const clear = (el) => { while (el.firstChild) el.removeChild(el.firstChild); return el; };
export const mount = (el, ...children) => { clear(el); append(el, children); return el; };

/** Inline emphasis: **bold** and `code` in otherwise plain text, without innerHTML. */
export function rich(text) {
  const out = [];
  const re = /\*\*(.+?)\*\*|`(.+?)`/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(text.slice(last, m.index));
    out.push(m[1] != null ? h("b", {}, m[1]) : h("code", {}, m[2]));
    last = re.lastIndex;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

export const finite = (v) => typeof v === "number" && Number.isFinite(v);
export const fx = (v, d) => (finite(v) ? v.toFixed(d) : "—");

export function note(kind, ...children) {
  return h("div", { class: `note note-${kind}`, role: kind === "error" ? "alert" : null }, ...children);
}

export function figure(src, caption, attrs = {}) {
  return h("figure", { class: "fig", ...attrs },
    h("div", { class: "fig-frame" }, h("img", { src, alt: caption, loading: "lazy", decoding: "async" })),
    h("figcaption", {}, caption));
}

export function table(headers, rows, cls = "") {
  return h("div", { class: `table-wrap ${cls}` },
    h("table", {},
      h("thead", {}, h("tr", {}, headers.map((c) => h("th", { scope: "col" }, c)))),
      h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c) => h("td", {}, c)))))));
}

export function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Could not load ${src}`));
    img.src = src;
  });
}

/** Pixels of an image at a given size, as RGBA bytes. */
export function pixels(img, w = img.naturalWidth, hgt = img.naturalHeight) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = hgt;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, hgt);
  return ctx.getImageData(0, 0, w, hgt);
}

export function segmented(options, value, onChange, label) {
  const group = h("div", { class: "seg", role: "radiogroup", "aria-label": label });
  const render = (current) => {
    clear(group);
    for (const o of options) {
      const on = o.value === current;
      group.append(h("button", {
        type: "button", role: "radio", "aria-checked": String(on), class: on ? "is-on" : "",
        onclick: () => { render(o.value); onChange(o.value); },
      }, o.label));
    }
  };
  render(value);
  return group;
}
