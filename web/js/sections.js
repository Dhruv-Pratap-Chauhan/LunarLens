// Landing sections below the story: the gallery of real registrations (and,
// later in this file, the pipeline diagram and proof charts).

const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null && c !== false) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return node;
};

// ── gallery ─────────────────────────────────────────────────────────────────
async function initGallery() {
  const track = document.querySelector("#gallery .gallery-track");
  if (!track) return;
  const base = "/static/assets/gallery/";
  let data;
  try {
    data = await (await fetch(base + "gallery.json")).json();
  } catch {
    document.getElementById("gallery").hidden = true;
    return;
  }

  for (const pair of data.pairs) {
    const range = el("input", { type: "range", min: "0", max: "100", step: "1", value: "50",
      "aria-label": `${pair.name}: compare delivered and registered` });
    const compare = el("div", { class: "ba-compare", style: "--split: 50%" },
      el("img", { src: base + pair.after, alt: `${pair.name}, registered`, loading: "lazy", decoding: "async", draggable: "false" }),
      el("img", { class: "ba-before", src: base + pair.before, alt: `${pair.name}, as delivered`, loading: "lazy", decoding: "async", draggable: "false" }),
      el("span", { class: "ba-tag ba-tag-before" }, "Delivered"),
      el("span", { class: "ba-tag ba-tag-after" }, "Registered"),
      el("span", { class: "ba-line", "aria-hidden": "true" }),
      range);
    range.addEventListener("input", () => compare.style.setProperty("--split", `${range.value}%`));
    const gt = pair.gt_rmse != null ? ` · ground truth ${pair.gt_rmse.toFixed(2)} px` : "";
    track.append(el("article", { class: "pair-card", role: "listitem" },
      compare,
      el("div", { class: "pair-meta" },
        el("p", { class: "pair-badge" }, pair.badge),
        el("h3", {}, pair.name),
        el("p", { class: "pair-desc" }, pair.desc),
        el("p", { class: "pair-stats" }, `${pair.inliers} of ${pair.candidates} tie-points${gt}`))));
  }

  document.querySelectorAll("#gallery .gallery-arrow").forEach((btn) => {
    btn.addEventListener("click", () => {
      const card = track.querySelector(".pair-card");
      const stepPx = card ? card.getBoundingClientRect().width + 24 : 500;
      track.scrollBy({ left: Number(btn.dataset.dir) * stepPx, behavior: "smooth" });
    });
  });
}

initGallery();
