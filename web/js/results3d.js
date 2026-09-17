// 3D results view: the reference lies flat, the source layer drops onto it and
// settles, and each tie-point is an arc from where the source put it to where
// the reference has it. Registered arcs collapse as the layer lands; rejected
// ones stay long and red. "Naive" shows the unregistered layer for contrast.

import * as THREE from "../vendor/three.module.min.js";
import { h, segmented } from "./ui.js";

window.__r3dLive = window.__r3dLive || 0;          // live WebGL contexts, for checks

const VERIFIED = new THREE.Color("#e8f1ff");
const REJECTED = new THREE.Color("#d0645a");
const clamp01 = (v) => Math.min(1, Math.max(0, v));
const easeOutBack = (t) => { const c1 = 1.4, c3 = c1 + 1; return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2; };

function project(H, x, y) {
  const w = H[2][0] * x + H[2][1] * y + H[2][2];
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w];
}

export function mountResults3D(container, summary) {
  const imgUrl = (kind) => `/api/results/${summary.result_id}/image/${kind}.png`;
  const canvas = h("canvas", { class: "r3d-canvas", "aria-label": "3D view of the registered layer settling onto the reference", role: "img" });
  const el = h("div", { class: "r3d", "data-mode": "registered", "data-settled": "false" }, canvas);
  const controls = h("div", { class: "r3d-bar" },
    segmented([{ value: "registered", label: "Registered" }, { value: "naive", label: "Naive overlay" }], "registered",
      (v) => setMode(v), "Layer"),
    h("span", { class: "r3d-hint" }, "Drag to orbit"));
  controls.querySelector(".seg").classList.add("r3d-mode");
  container.append(el, controls);

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  } catch {
    el.replaceWith(h("p", { class: "caption" }, "3D view needs WebGL, which is not available in this browser."));
    controls.remove();
    return { dispose() {} };
  }
  window.__r3dLive++;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.setClearColor(0x070707, 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const [refW, refH] = summary.sizes?.reference || [1024, 1024];
  const [srcW, srcH] = summary.sizes?.source || [1024, 1024];
  const aspect = refH / refW;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 50);
  const group = new THREE.Group();
  scene.add(group);

  const loader = new THREE.TextureLoader();
  const texture = (kind) => {
    const t = loader.load(imgUrl(kind), () => { dirty = true; });
    t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 4;
    return t;
  };
  const plane = new THREE.PlaneGeometry(1, aspect);
  const base = new THREE.Mesh(plane, new THREE.MeshBasicMaterial({ map: texture("reference") }));
  base.rotation.x = -Math.PI / 2;
  group.add(base);

  const edge = new THREE.LineSegments(new THREE.EdgesGeometry(plane),
    new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.25 }));
  edge.rotation.x = -Math.PI / 2;
  group.add(edge);

  const textures = { registered: summary.ok ? texture("warped") : texture("source_on_reference"), naive: texture("source_on_reference") };
  const layerMat = new THREE.MeshBasicMaterial({ map: textures.registered, transparent: true, opacity: 0.72, depthWrite: false });
  const layer = new THREE.Mesh(plane, layerMat);
  layer.rotation.x = -Math.PI / 2;
  layer.renderOrder = 2;
  group.add(layer);

  // Plane coordinates for reference-frame pixels.
  const toPlane = (x, y) => [x / refW - 0.5, (y / refH - 0.5) * aspect];

  const m = summary.matches || { source: [], reference: [], inlier: [] };
  const H = summary.homography;
  const SEG = 12;
  const lineSets = [true, false].map((verified) => {
    const idx = m.source.map((_, i) => i).filter((i) => !!m.inlier[i] === verified);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(idx.length * SEG * 2 * 3), 3));
    const mat = new THREE.LineBasicMaterial({ color: verified ? VERIFIED : REJECTED, transparent: true, opacity: 0, depthWrite: false });
    const lines = new THREE.LineSegments(geo, mat);
    lines.frustumCulled = false;
    lines.renderOrder = 3;
    group.add(lines);
    return { idx, lines };
  });

  let mode = "registered";
  let dropStart = performance.now(), settled = false, dirty = true;
  const DROP_MS = 1500;

  function setMode(v) {
    mode = v;
    el.dataset.mode = v;
    layerMat.map = textures[v];
    layerMat.needsUpdate = true;
    dropStart = performance.now();
    settled = false;
    el.dataset.settled = "false";
    dirty = true;
  }

  const a = new THREE.Vector3(), bVec = new THREE.Vector3(), p = new THREE.Vector3();
  function layout(now) {
    const t = clamp01((now - dropStart) / DROP_MS);
    const e = easeOutBack(t);
    const lift = 0.32 * (1 - e) + 0.004;
    const twist = (mode === "naive" ? 0 : 0.35) * (1 - e);
    layer.position.set(0, lift, 0);
    layer.rotation.z = twist;
    layerMat.opacity = 0.35 + 0.37 * clamp01(t * 2);

    for (const set of lineSets) {
      const attr = set.lines.geometry.attributes.position;
      let w = 0;
      for (const i of set.idx) {
        const [sx, sy] = m.source[i];
        const [rx, ry] = m.reference[i];
        const [lx, ly] = mode === "registered" && H ? project(H, sx, sy) : [sx * (refW / srcW), sy * (refH / srcH)];
        const [ax, az] = toPlane(lx, ly);
        const [bx, bz] = toPlane(rx, ry);
        // Rotate the layer-side point with the layer's twist.
        const c = Math.cos(-twist), s = Math.sin(-twist);
        a.set(ax * c - az * s, lift + 0.002, ax * s + az * c);
        bVec.set(bx, 0.003, bz);
        const arc = Math.max(0.01, a.distanceTo(bVec) * 0.35);
        let px = a.x, py = a.y, pz = a.z;
        for (let k = 1; k <= SEG; k++) {
          const u = k / SEG;
          p.lerpVectors(a, bVec, u);
          p.y += Math.sin(Math.PI * u) * arc;
          attr.setXYZ(w++, px, py, pz);
          attr.setXYZ(w++, p.x, p.y, p.z);
          px = p.x; py = p.y; pz = p.z;
        }
      }
      attr.needsUpdate = true;
    }
    lineSets[0].lines.material.opacity = 0.55 * clamp01((t - 0.15) * 2);
    lineSets[1].lines.material.opacity = 0.7 * clamp01((t - 0.15) * 2);
    if (t >= 1 && !settled) { settled = true; el.dataset.settled = "true"; }
    return t < 1;
  }

  // Orbit: drag to turn and tilt; slow drift when idle.
  let azimuth = -0.5, elevation = 0.95, dragging = null, lastInput = 0;
  canvas.addEventListener("pointerdown", (e) => { dragging = [e.clientX, e.clientY, azimuth, elevation]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    azimuth = dragging[2] - (e.clientX - dragging[0]) * 0.008;
    elevation = Math.min(1.45, Math.max(0.25, dragging[3] + (e.clientY - dragging[1]) * 0.006));
    lastInput = performance.now();
    dirty = true;
  });
  const endDrag = () => { dragging = null; lastInput = performance.now(); };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);

  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce) dropStart = -1e9;

  let raf = 0, width = 0, height = 0, alive = true, last = performance.now(), wasConnected = false;
  function frame(now) {
    raf = 0;
    if (!alive) return;
    // Built before it is mounted: only a view that was shown and then removed is done.
    if (el.isConnected) wasConnected = true;
    else if (wasConnected) { dispose(); return; }
    else { raf = requestAnimationFrame(frame); return; }
    const w = el.clientWidth, hgt = el.clientHeight;
    if (w !== width || hgt !== height) {
      width = w; height = hgt;
      renderer.setSize(w, hgt, false);
      camera.aspect = w / Math.max(1, hgt);
      camera.updateProjectionMatrix();
      dirty = true;
    }
    const dt = (now - last) / 1000;
    last = now;
    const animating = layout(now);
    if (!dragging && !reduce && now - lastInput > 2500) { azimuth += dt * 0.06; dirty = true; }
    const r = 1.55 + aspect * 0.35;
    camera.position.set(Math.sin(azimuth) * Math.cos(elevation) * r, Math.sin(elevation) * r, Math.cos(azimuth) * Math.cos(elevation) * r);
    camera.lookAt(0, 0.02, 0);
    if (dirty || animating) {
      renderer.render(scene, camera);
      dirty = false;
    }
    raf = requestAnimationFrame(frame);
  }
  raf = requestAnimationFrame(frame);

  function dispose() {
    if (!alive) return;
    alive = false;
    cancelAnimationFrame(raf);
    renderer.dispose();
    renderer.forceContextLoss();
    for (const t of Object.values(textures)) t.dispose();
    base.material.map?.dispose();
    canvas.remove();
    window.__r3dLive = Math.max(0, window.__r3dLive - 1);
  }
  return { dispose };
}
