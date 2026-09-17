// The Moon, drawn from our own public data.
//
// "story" mode acts out the registration pipeline as the page scrolls: a globe
// turns its south pole into view, the camera dives onto LOLA terrain draped with
// the LROC NAC controlled mosaic, a strip arrives 1.3 km from where it belongs,
// tie-points from a real engine run are drawn and verified, and the strip slides
// home. "backdrop" mode is the dimmed, slowly turning globe behind the workspaces.
//
// Progress p runs 0..7: hero, then chapters A-F, one unit each.

import * as THREE from "../vendor/three.module.min.js";
import { createMoonMaterial } from "./moon-material.js";

const ASSETS = "/static/assets/lunar/";
const clamp01 = (v) => Math.min(1, Math.max(0, v));
const smooth = (a, b, v) => { const t = clamp01((v - a) / (b - a)); return t * t * (3 - 2 * t); };
const lerp = (a, b, t) => a + (b - a) * t;
// Settles past its target and back: the reticle "locks" rather than stops.
const easeOutBack = (t) => { const c1 = 1.70158, c3 = c1 + 1; return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2; };
const DEG = Math.PI / 180;

const SILVER = new THREE.Color("#9a9999");
const VERIFIED = new THREE.Color("#e8f1ff");
const REJECTED = new THREE.Color("#d0645a");

let glowTexture = null;
function glowSprite() {
  if (glowTexture) return glowTexture;
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.25, "rgba(255,255,255,.45)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  glowTexture = new THREE.CanvasTexture(c);
  return glowTexture;
}

export function webglAvailable() {
  try {
    const c = document.createElement("canvas");
    return !!(window.WebGLRenderingContext && (c.getContext("webgl2") || c.getContext("webgl")));
  } catch {
    return false;
  }
}

export function createScene(canvas, { mode = "story", onReady, onLock, startClock = 0 } = {}) {
  if (!webglAvailable()) return null;

  const story = mode === "story";
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  } catch {
    return null;
  }
  // The dimmed backdrop behind the workspaces does not need retina sharpness.
  let pixelRatio = Math.min(window.devicePixelRatio || 1, story ? 1.5 : 1);
  renderer.setPixelRatio(pixelRatio);
  renderer.setClearColor(0x050505, 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = story;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, 1, 0.01, 50);
  const loader = new THREE.TextureLoader();
  const maxAniso = renderer.capabilities.getMaxAnisotropy();
  const loadTexture = (name, { linear = false } = {}) => new Promise((resolve, reject) => {
    loader.load(ASSETS + name, (t) => {
      t.colorSpace = linear ? THREE.NoColorSpace : THREE.SRGBColorSpace;   // normal maps are data, not colour
      t.anisotropy = Math.min(8, maxAniso);
      resolve(t);
    }, undefined, reject);
  });

  // ── light ────────────────────────────────────────────────────────────────
  const sun = new THREE.DirectionalLight(0xffffff, story ? 3.2 : 1.6);
  sun.position.set(4, 1.2, 1.8);
  scene.add(sun, sun.target);
  const fill = new THREE.HemisphereLight(0xdfe6f0, 0x050505, story ? 0.05 : 0.03);
  scene.add(fill);

  // ── globe ────────────────────────────────────────────────────────────────
  const globeMat = createMoonMaterial(story
    ? { sunIntensity: 1.3, earthshine: 1.0 }
    : { sunIntensity: 0.65, earthshine: 0.6 });
  let globeReady = false;
  const globe = new THREE.Mesh(new THREE.SphereGeometry(1, 160, 120), globeMat);
  const globePivot = new THREE.Group();
  globePivot.add(globe);
  globe.visible = false;
  scene.add(globePivot);

  // ── stars ────────────────────────────────────────────────────────────────
  // Sparse, fixed-size points on a far sphere: depth for the black, never glow.
  const stars = (() => {
    let seed = 20260917;
    const rand = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
    const N = 1400, R = 30;
    const pos = new Float32Array(N * 3), col = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) {
      const u = rand() * 2 - 1, a = rand() * Math.PI * 2, r = Math.sqrt(1 - u * u);
      pos.set([Math.cos(a) * r * R, u * R, Math.sin(a) * r * R], i * 3);
      const b = 0.25 + 0.75 * rand() ** 3;            // most faint, a few brighter
      col.set([b * 0.92, b * 0.95, b], i * 3);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    const m = new THREE.PointsMaterial({ size: 1.3, sizeAttenuation: false, vertexColors: true,
      transparent: true, opacity: story ? 0.85 : 0.5, depthWrite: false });
    const pts = new THREE.Points(g, m);
    pts.renderOrder = -1;
    scene.add(pts);
    return pts;
  })();

  // Relief is optional: if the normal map fails to load, fall back to a flat
  // normal so the Moon still renders.
  const flatNormal = () => {
    const t = new THREE.DataTexture(new Uint8Array([128, 128, 255, 255]), 1, 1);
    t.needsUpdate = true;
    return t;
  };
  const ready = Promise.all([
    loadTexture("moon_wac_2048.jpg"),
    loadTexture("moon_normal_2048.jpg", { linear: true }).catch((e) => {
      console.warn("LunarLens: relief map unavailable, rendering without relief", e);
      return flatNormal();
    }),
  ]).then(([albedo, relief]) => {
    globeMat.uniforms.map.value = albedo;
    globeMat.uniforms.normalMap.value = relief;
    globeReady = true;
    globe.visible = true;
    onReady && onReady();
  });

  // ── terrain, strip, tie-points (story only; loaded after the globe) ──────
  let pole = null;
  if (story) {
    ready.then(() => loadPole()).then((p) => { pole = p; }).catch((e) => console.warn("terrain unavailable", e));
  }

  async function loadPole() {
    const [nac, stripTex, heightBuf, meta, ties] = await Promise.all([
      loadTexture("pole_nac_1024.jpg"),
      loadTexture("story_strip.jpg"),
      fetch(ASSETS + "pole_height_257.u16").then((r) => r.arrayBuffer()),
      fetch(ASSETS + "pole_meta.json").then((r) => r.json()),
      fetch(ASSETS + "story_tiepoints.json").then((r) => r.json()),
    ]);
    const N = meta.grid;
    const view = new DataView(heightBuf);
    const heights = new Float32Array(N * N);
    const EXAGGERATION = 2.4;
    const vScale = ((meta.height_max_m - meta.height_min_m) / meta.scene_m) * EXAGGERATION;
    for (let i = 0; i < N * N; i++) heights[i] = (view.getUint16(i * 2, true) / 65535) * vScale;

    const heightAt = (u, v) => {
      const x = clamp01(u) * (N - 1), y = clamp01(v) * (N - 1);
      const x0 = Math.floor(x), y0 = Math.floor(y);
      const x1 = Math.min(N - 1, x0 + 1), y1 = Math.min(N - 1, y0 + 1);
      const fx = x - x0, fy = y - y0;
      const h = (r, c) => heights[r * N + c];
      return lerp(lerp(h(y0, x0), h(y0, x1), fx), lerp(h(y1, x0), h(y1, x1), fx), fy);
    };
    const toWorld = (u, v, lift, out = new THREE.Vector3()) => out.set(u - 0.5, heightAt(u, v) + lift, v - 0.5);

    const geo = new THREE.PlaneGeometry(1, 1, N - 1, N - 1);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) pos.setZ(i, heights[i]);
    geo.computeVertexNormals();
    const terrainMat = new THREE.MeshStandardMaterial({ map: nac, roughness: 1, metalness: 0, transparent: true, opacity: 0 });
    const terrain = new THREE.Mesh(geo, terrainMat);
    terrain.rotation.x = -Math.PI / 2;
    terrain.castShadow = terrain.receiveShadow = true;
    terrain.visible = false;
    scene.add(terrain);

    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -0.62, right: 0.62, top: 0.62, bottom: -0.62, near: 0.1, far: 8 });
    sun.shadow.bias = -0.0004;
    sun.shadow.normalBias = 0.002;
    // The terrain never moves, so the shadow map is redrawn only when the Sun does.
    sun.shadow.autoUpdate = false;

    // Strip: a small draped grid whose vertices are recomputed as it moves.
    const SEG = 24;
    const stripSize = meta.strip_m / meta.scene_m;
    const stripGeo = new THREE.PlaneGeometry(1, 1, SEG, SEG);
    const stripUV = stripGeo.attributes.uv;
    const stripMat = new THREE.MeshBasicMaterial({ map: stripTex, transparent: true, opacity: 0, depthWrite: false });
    const strip = new THREE.Mesh(stripGeo, stripMat);
    strip.frustumCulled = false;
    strip.renderOrder = 2;
    scene.add(strip);
    const frameGeo = new THREE.BufferGeometry();
    frameGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(5 * 3), 3));
    const frame = new THREE.Line(frameGeo, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, depthWrite: false }));
    frame.frustumCulled = false;
    frame.renderOrder = 3;
    scene.add(frame);

    // Tie-points, split so verified and rejected can be coloured and faded apart.
    const CURVE = 10;
    const makeSet = (keep) => {
      const idx = ties.inlier.map((ok, i) => (ok === keep ? i : -1)).filter((i) => i >= 0);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(idx.length * CURVE * 2 * 3), 3));
      const m = new THREE.LineBasicMaterial({ color: SILVER.clone(), transparent: true, opacity: 0, depthWrite: false });
      const lines = new THREE.LineSegments(g, m);
      lines.frustumCulled = false;
      lines.renderOrder = 4;
      const pg = new THREE.BufferGeometry();
      pg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(idx.length * 3), 3));
      const pts = new THREE.Points(pg, new THREE.PointsMaterial({ color: SILVER.clone(), size: 3, sizeAttenuation: false, transparent: true, opacity: 0, depthWrite: false }));
      pts.frustumCulled = false;
      pts.renderOrder = 5;
      scene.add(lines, pts);
      // Verified tie-points get a soft additive glow sharing the points' geometry.
      let glow = null;
      if (keep) {
        glow = new THREE.Points(pg, new THREE.PointsMaterial({ map: glowSprite(), size: 16, sizeAttenuation: false,
          color: VERIFIED.clone(), transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }));
        glow.frustumCulled = false;
        glow.renderOrder = 5;
        scene.add(glow);
      }
      // A stable pseudo-random order so lines do not draw left to right.
      const order = idx.map((_, k) => ((k * 7919) % idx.length) / idx.length);
      const ends = idx.map((i) => toWorld(ties.terrain_uv[i][0], ties.terrain_uv[i][1], 0.003));
      return { idx, lines, pts, glow, order, ends };
    };
    // Reticle for the final chapter: four corner brackets and four inward ticks
    // that close in on the strip once it is registered. Drawn over the terrain.
    const reticleGeo = new THREE.BufferGeometry();
    reticleGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(12 * 2 * 3), 3));
    const reticle = new THREE.LineSegments(reticleGeo, new THREE.LineBasicMaterial({
      color: VERIFIED.clone(), transparent: true, opacity: 0, depthTest: false, depthWrite: false }));
    reticle.frustumCulled = false;
    reticle.renderOrder = 6;
    reticle.visible = false;
    scene.add(reticle);

    const verified = makeSet(true);
    const rejected = makeSet(false);

    // Compile shaders and upload textures now, while the hero is on screen, so the
    // first frame of the dive does not stall. Colour and depth writes are off, so
    // this frame looks exactly like the one before it.
    terrain.visible = true;
    terrainMat.colorWrite = terrainMat.depthWrite = false;
    renderer.initTexture(nac);
    renderer.initTexture(stripTex);
    renderer.compile(scene, camera);
    sun.shadow.needsUpdate = true;
    renderer.render(scene, camera);
    terrainMat.colorWrite = terrainMat.depthWrite = true;
    terrain.visible = false;
    sun.shadow.needsUpdate = true;

    const trueUV = meta.true_uv, nominalUV = meta.nominal_uv;
    return { meta, ties, terrain, terrainMat, strip, stripMat, stripUV, stripSize, frame, reticle, verified, rejected, toWorld, trueUV, nominalUV, CURVE };
  }

  // Place the strip for a centre and rotation; returns a mapper from strip uv to world.
  const tmpA = new THREE.Vector3(), tmpB = new THREE.Vector3(), tmpC = new THREE.Vector3();
  function placeStrip(P, cu, cv, rot, lift) {
    const c = Math.cos(rot), s = Math.sin(rot);
    const map = (su, sv, extra = 0, out = new THREE.Vector3()) => {
      const a = (su - 0.5) * P.stripSize, b = (sv - 0.5) * P.stripSize;
      return P.toWorld(cu + a * c - b * s, cv + a * s + b * c, lift + extra, out);
    };
    const posAttr = P.strip.geometry.attributes.position;
    for (let i = 0; i < posAttr.count; i++) {
      map(P.stripUV.getX(i), 1 - P.stripUV.getY(i), 0, tmpA);
      posAttr.setXYZ(i, tmpA.x, tmpA.y, tmpA.z);
    }
    posAttr.needsUpdate = true;
    const f = P.frame.geometry.attributes.position;
    [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]].forEach(([u, v], k) => {
      map(u, v, 0.0015, tmpA);
      f.setXYZ(k, tmpA.x, tmpA.y, tmpA.z);
    });
    f.needsUpdate = true;
    return map;
  }

  // Brackets at scale k around the strip centre, in strip uv (1 = the strip's own edge).
  function placeReticle(P, map, k) {
    const attr = P.reticle.geometry.attributes.position;
    const arm = 0.2, tick = 0.12, lift = 0.012;
    let w = 0;
    const seg = (u0, v0, u1, v1) => {
      map(u0, v0, lift, tmpA); attr.setXYZ(w++, tmpA.x, tmpA.y, tmpA.z);
      map(u1, v1, lift, tmpA); attr.setXYZ(w++, tmpA.x, tmpA.y, tmpA.z);
    };
    const at = (c) => 0.5 + (c - 0.5) * k;
    for (const [cu, cv] of [[0, 0], [1, 0], [1, 1], [0, 1]]) {
      const u = at(cu), v = at(cv), du = cu ? -arm : arm, dv = cv ? -arm : arm;
      seg(u, v, u + du, v);
      seg(u, v, u, v + dv);
    }
    seg(0.5, at(0), 0.5, at(0) + tick);
    seg(0.5, at(1), 0.5, at(1) - tick);
    seg(at(0), 0.5, at(0) + tick, 0.5);
    seg(at(1), 0.5, at(1) - tick, 0.5);
    attr.needsUpdate = true;
  }

  function drawTies(P, set, map, reveal, collapse) {
    const posAttr = set.lines.geometry.attributes.position;
    const ptsAttr = set.pts.geometry.attributes.position;
    const n = set.idx.length;
    let w = 0;
    for (let k = 0; k < n; k++) {
      const i = set.idx[k];
      const r = clamp01((reveal - set.order[k] * 0.55) / 0.45);
      const start = map(P.ties.strip_uv[i][0], P.ties.strip_uv[i][1], 0.004, tmpA);
      const end = set.ends[k];
      const dist = start.distanceTo(end);
      const arc = Math.max(0.01, dist * 0.2) * (1 - collapse);
      let px = start.x, py = start.y, pz = start.z;
      for (let s = 1; s <= P.CURVE; s++) {
        const t = (s / P.CURVE) * r;
        tmpB.lerpVectors(start, end, t);
        tmpB.y += Math.sin(Math.PI * t) * arc;
        posAttr.setXYZ(w++, px, py, pz);
        posAttr.setXYZ(w++, tmpB.x, tmpB.y, tmpB.z);
        px = tmpB.x; py = tmpB.y; pz = tmpB.z;
      }
      tmpC.copy(r >= 1 ? end : start);
      ptsAttr.setXYZ(k, tmpC.x, tmpC.y, tmpC.z);
    }
    posAttr.needsUpdate = true;
    ptsAttr.needsUpdate = true;
  }

  // ── frame loop ───────────────────────────────────────────────────────────
  let target = 0, current = 0;
  const pointer = { x: 0, y: 0, sx: 0, sy: 0 };
  let width = 0, height = 0, running = true, raf = 0, last = performance.now(), clock = startClock;
  let leaveStart = 0, leaveDuration = 0, leaveDone = null, leaveT = 0;
  let lockAnchor = new THREE.Vector3(), lockOpacity = 0, lockKey = "";
  let introT = 1;
  let dirty = true, shadowKey = "", lastRender = 0, frameEma = 16.7, sinceResolutionChange = 0, poleSeen = false, renderedLast = false;
  const camPos = new THREE.Vector3(), camLook = new THREE.Vector3();
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");

  function resize() {
    const w = canvas.clientWidth || window.innerWidth, h = canvas.clientHeight || window.innerHeight;
    if (w === width && h === height) return;
    width = w; height = h;
    dirty = true;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }

  function setSun(azDeg, elDeg, dist = 3) {
    const az = azDeg * DEG, el = elDeg * DEG;
    sun.position.set(Math.cos(el) * Math.cos(az) * dist, Math.sin(el) * dist, Math.cos(el) * Math.sin(az) * dist);
  }

  function update(dt) {
    resize();
    const still = reduce.matches;
    // Nothing to draw when scroll and pointer have settled and the globe is out of view.
    const settling = Math.abs(target - current) > 1e-4 ||
      (!still && Math.abs(pointer.x - pointer.sx) + Math.abs(pointer.y - pointer.sy) > 1e-4);
    current = still || Math.abs(target - current) < 1e-4 ? target : current + (target - current) * (1 - Math.exp(-dt * 5));
    if (!still) clock += dt;
    pointer.sx += (pointer.x - pointer.sx) * (1 - Math.exp(-dt * 3));
    pointer.sy += (pointer.y - pointer.sy) * (1 - Math.exp(-dt * 3));
    if (settling) dirty = true;
    if (pole && !poleSeen) { poleSeen = true; dirty = true; }
    const p = story ? current : 0;
    const wide = camera.aspect > 1.1;

    // Globe: hero framing on the right, then the south pole turns toward us.
    const turn = smooth(0.55, 1.95, p);
    const gx = wide ? lerp(0.92, 0.5, turn) : 0;
    const gy = wide ? 0 : lerp(-0.62, -0.35, turn);
    // First-visit intro: the Moon rises into place and the stars fade in.
    const rise = 1 - (1 - introT) ** 3;
    globePivot.position.set(gx, gy - 0.9 * (1 - rise), 0);
    globePivot.rotation.x = lerp(0.12, -1.32, turn);
    globe.rotation.y = clock * 0.035 + 0.6;
    const dive = smooth(1.7, 2.3, p);
    globePivot.scale.setScalar(lerp(1, 2.4, dive));
    const globeOpacity = story ? 1 - smooth(1.9, 2.2, p) : 0.55;
    globeMat.uniforms.opacity.value = globeOpacity;
    globe.visible = globeReady && globeOpacity > 0.01;
    if (globe.visible && !still) dirty = true;          // it turns

    // Stars drift with scroll and pointer, and recede once we are on the surface.
    stars.rotation.y = p * 0.035 + pointer.sx * 0.012;
    stars.rotation.x = -pointer.sy * 0.008;

    const globeCam = new THREE.Vector3(0, 0, lerp(wide ? 4.4 : 5.6, wide ? 3.5 : 4.6, turn));
    const globeLook = new THREE.Vector3(wide ? lerp(0.25, 0.3, turn) : 0, wide ? 0 : -0.2, 0);

    let sunAz = 20, sunEl = 12;
    if (!story || p < 1.95) {
      sun.position.set(4, 1.2, 1.8);
    }

    const P = story ? pole : null;
    let terrainBlend = 0;
    if (P) {
      terrainBlend = smooth(1.95, 2.3, p);
      P.terrainMat.opacity = terrainBlend;
      P.terrain.visible = terrainBlend > 0.01;

      // Sun: grazing, then sweeping across the terrain in chapter C.
      const sweep = smooth(3.0, 3.9, p);
      sunAz = lerp(205, 330, sweep);
      sunEl = lerp(16, 5, smooth(2.9, 3.35, p)) + lerp(0, 5, smooth(3.9, 4.4, p));
      if (p >= 1.95) setSun(sunAz, sunEl);
      const key = `${sun.position.x.toFixed(4)},${sun.position.y.toFixed(4)},${sun.position.z.toFixed(4)},${P.terrain.visible}`;
      if (key !== shadowKey) {
        shadowKey = key;
        sun.shadow.needsUpdate = true;
      }

      // Strip arrives in B, slides home in F.
      const arrive = smooth(2.3, 2.7, p);
      const slide = smooth(6.05, 6.75, p);
      const cu = lerp(P.nominalUV[0], P.trueUV[0], slide);
      const cv = lerp(P.nominalUV[1], P.trueUV[1], slide);
      const rot = lerp(11 * DEG, 0, slide);
      const lift = 0.006 + 0.22 * (1 - arrive);
      const map = placeStrip(P, cu, cv, rot, lift);
      P.stripMat.opacity = arrive * 0.95;
      P.strip.visible = P.frame.visible = arrive > 0.01;
      P.frame.material.opacity = arrive * lerp(0.9, 0.35, slide);

      // Lock: brackets close in with a small overshoot once the strip is home.
      const lockIn = smooth(6.4, 6.6, p);
      P.reticle.visible = lockIn > 0.01;
      if (P.reticle.visible) {
        const k = lerp(2.4, 1.16, easeOutBack(clamp01((p - 6.4) / 0.45)));
        placeReticle(P, map, k);
        P.reticle.material.opacity = lockIn * 0.95;
        lockAnchor = map(0.5 + 0.5 * k, 0.5 - 0.5 * k, 0.012, lockAnchor);
      }
      lockOpacity = smooth(6.72, 6.9, p);

      const reveal = smooth(4.05, 4.85, p);
      const judge = smooth(5.05, 5.45, p);
      const drop = smooth(5.6, 5.95, p);
      const settle = smooth(6.6, 6.95, p);
      const tiesOn = reveal > 0.001;
      for (const set of [P.verified, P.rejected]) {
        set.lines.visible = set.pts.visible = tiesOn;
        if (tiesOn) drawTies(P, set, map, reveal, slide);
      }
      P.verified.lines.material.color.copy(SILVER).lerp(VERIFIED, judge);
      P.verified.pts.material.color.copy(P.verified.lines.material.color);
      P.verified.lines.material.opacity = reveal * lerp(0.5, 0.95, judge) * (1 - 0.6 * settle);
      P.verified.pts.material.opacity = reveal * lerp(0.6, 1, judge) * (1 - 0.5 * settle);
      P.verified.glow.visible = tiesOn;
      P.verified.glow.material.opacity = reveal * judge * 0.55 * (1 - 0.4 * settle);
      P.rejected.lines.material.color.copy(SILVER).lerp(REJECTED, judge);
      P.rejected.pts.material.color.copy(P.rejected.lines.material.color);
      P.rejected.lines.material.opacity = reveal * lerp(0.5, 0.9, judge) * (1 - drop);
      P.rejected.pts.material.opacity = reveal * (1 - drop);

      // Camera: oblique over both positions, lower for matching, over the true spot at the end.
      const mid = P.toWorld(0.5, 0.5, 0);
      const truth = P.toWorld(P.trueUV[0], P.trueUV[1], 0);
      const orbit = lerp(-0.18, 0.2, smooth(3.0, 3.9, p));
      const low = smooth(3.9, 4.6, p);
      const home = smooth(6.0, 6.9, p);
      const r = lerp(wide ? 1.05 : 1.45, wide ? 0.82 : 1.15, low);
      const el = lerp(0.62, 0.5, low);
      const tc = new THREE.Vector3(Math.sin(orbit) * Math.cos(el) * r, Math.sin(el) * r, Math.cos(orbit) * Math.cos(el) * r).add(mid);
      const tl = mid.clone().setY(mid.y + 0.02);
      const hc = truth.clone().add(new THREE.Vector3(0.1, wide ? 0.62 : 0.85, 0.42));
      tc.lerp(hc, home);
      tl.lerp(truth, home);
      camPos.copy(globeCam).lerp(tc, smooth(1.9, 2.45, p));
      camLook.copy(globeLook).lerp(tl, smooth(1.9, 2.45, p));
    } else {
      camPos.copy(globeCam);
      camLook.copy(globeLook);
    }

    stars.material.opacity = (story ? 0.85 : 0.5) * lerp(1, 0.3, terrainBlend) * smooth(0, 0.35, introT);

    const par = still ? 0 : (story ? lerp(0.08, 0.025, terrainBlend) : 0.05);
    camera.position.set(camPos.x + pointer.sx * par, camPos.y - pointer.sy * par * 0.7, camPos.z);

    // Handoff to the workspace: ease the camera toward what it is looking at.
    if (leaveDuration) {
      leaveT = clamp01((performance.now() - leaveStart) / leaveDuration);
      const e = leaveT * leaveT * (3 - 2 * leaveT);
      camera.position.lerp(camLook, 0.1 * e);
      dirty = true;
      if (leaveT >= 1 && leaveDone) { leaveDone(); leaveDone = null; }
    }
    camera.lookAt(camLook);
    globeMat.uniforms.sunDirection.value.copy(sun.position).normalize();

    if (onLock) {
      let x = 0, y = 0;
      if (lockOpacity > 0) {
        camera.updateMatrixWorld();
        const v = lockAnchor.clone().project(camera);
        x = Math.round((v.x + 1) / 2 * width);
        y = Math.round((1 - v.y) / 2 * height);
      }
      const key = `${x},${y},${lockOpacity.toFixed(3)}`;
      if (key !== lockKey) {
        lockKey = key;
        onLock({ x, y, opacity: lockOpacity });
      }
    }
  }

  function frame(now) {
    raf = 0;
    if (!running) return;
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    update(dt);
    // The backdrop turns slowly enough that 30 fps is indistinguishable.
    const due = story || now - lastRender >= 32;
    const rendered = dirty && due;
    if (rendered) {
      renderer.render(scene, camera);
      if (renderedLast) adaptResolution(now - lastRender);   // only back-to-back frames say anything about speed
      lastRender = now;
      dirty = false;
    }
    renderedLast = rendered;
    raf = requestAnimationFrame(frame);
  }

  // If frames keep arriving late, draw fewer pixels rather than drop frames.
  function adaptResolution(interval) {
    if (!story) return;
    frameEma = frameEma * 0.95 + interval * 0.05;
    sinceResolutionChange++;
    if (frameEma > 21 && pixelRatio > 1 && sinceResolutionChange > 90) {
      pixelRatio = Math.max(1, pixelRatio - 0.25);
      renderer.setPixelRatio(pixelRatio);
      width = 0;                                       // force resize() to re-apply the size
      sinceResolutionChange = 0;
      frameEma = 16.7;
    }
  }

  function start() {
    if (raf || !running) return;
    last = performance.now();
    raf = requestAnimationFrame(frame);
  }
  function onVisibility() {
    if (document.hidden) {
      cancelAnimationFrame(raf);
      raf = 0;
    } else {
      frameEma = 16.7;
      dirty = true;
      start();
    }
  }
  function onPointer(e) {
    pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
    pointer.y = (e.clientY / window.innerHeight) * 2 - 1;
  }
  document.addEventListener("visibilitychange", onVisibility);
  window.addEventListener("pointermove", onPointer, { passive: true });
  start();

  return {
    ready,
    setProgress(p) { target = Math.max(0, Math.min(7, p)); },
    /** Intro progress 0..1: 0 hides the stars and holds the Moon below its place. */
    intro(t) { introT = Math.max(0, Math.min(1, t)); dirty = true; },
    /** Globe rotation clock, so the next page can continue the same turn. */
    clock: () => clock,
    /** Push the camera in over `ms`; resolves when done (immediately if reduced motion). */
    /** Undo a handoff push, for a page restored from the back-forward cache. */
    resetLeave() { leaveDuration = 0; leaveDone = null; dirty = true; },
    leave(ms = 700) {
      if (reduce.matches) return Promise.resolve();
      leaveStart = performance.now();
      leaveDuration = ms;
      return new Promise((resolve) => { leaveDone = resolve; });
    },
    dispose() {
      running = false;
      cancelAnimationFrame(raf);
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("pointermove", onPointer);
      renderer.dispose();
    },
  };
}
