// The demo page: two copies of the gripper side by side, each steered by its
// own controller (control.js) on the same task, with the tip error and the tip
// paths drawn live underneath.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { CONTROLLERS, Run, TASKS, TWINS, target } from "./control.js";

const $ = (s) => document.querySelector(s);
const data = await (await fetch("demo/data/twins.json")).json();

const EX = 25; // bending drawn 25x, as the page says
const SIDES = ["a", "b"];
const SIDE_X = { a: -1.8, b: 1.8 };
const SIDE_CSS = { a: "#66ccee", b: "#ffc45c" };
const FINGER = [0xf2a9b5, 0xf1e2b6, 0xaad6f0];
const BALL = [0xe8606f, 0xf2c14e, 0x52c2ea];
const GRIPPERS = { homo: "Identical fingers", hetero: "Three designs" };

const PRESETS = [
  {
    label: "Why offset-free MPC?",
    a: { ctrl: "MPC", twin: "vision_fm" },
    b: { ctrl: "MPC-OF", twin: "vision_fm" },
    task: "step",
    note: "Same twin, same optimiser. The twin's gain is off, so plain MPC (A) settles beside the target; offset-free MPC (B) estimates that offset as it goes and lands on it.",
  },
  {
    label: "Model or no model",
    a: { ctrl: "PID", twin: "vision_fm" },
    b: { ctrl: "MPC-OF", twin: "vision_fm" },
    task: "lissajous",
    note: "PID (A) only reacts to the error it already has; offset-free MPC (B) plans 0.4 s ahead with a twin identified from camera images and stays on the figure eight.",
  },
  {
    label: "Optimise or sample",
    a: { ctrl: "MPC-OF", twin: "vision_fm" },
    b: { ctrl: "MPPI", twin: "vision_fm" },
    task: "ellipse_fast",
    note: "Same twin, same cost. A solves for the best plan; MPPI (B) tries 256 random variations of its plan and averages the good ones. Watch how close sampling gets.",
  },
  {
    label: "Which twin?",
    a: { ctrl: "MPC", twin: "vision_classic" },
    b: { ctrl: "MPC", twin: "vision_fm" },
    task: "step",
    note: "Plain MPC with the two vision twins: whatever gain error a twin carries shows up directly as a steady offset at the target.",
  },
];

const state = { a: { ...PRESETS[0].a }, b: { ...PRESETS[0].b }, task: PRESETS[0].task, gripper: "homo", speed: 1, playing: true, preset: 0 };
let runs = {};

// ------------------------------------------------------------------ scene
const view = $("#view");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
renderer.outputColorSpace = THREE.SRGBColorSpace;
view.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0x0e1420, 12, 26);
const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
camera.up.set(0, 0, 1);
camera.position.set(0.2, -7.6, 4.0);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, 1.25);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.49;
controls.minDistance = 4;
controls.maxDistance = 16;
controls.update();

scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x0b0f17, 1.0));
const key = new THREE.DirectionalLight(0xffffff, 2.0);
key.position.set(-3, -5, 8);
scene.add(key);
const rim = new THREE.DirectionalLight(0x9fd4ff, 0.9);
rim.position.set(4, 6, 3);
scene.add(rim);

const checker = document.createElement("canvas");
checker.width = checker.height = 64;
const cx = checker.getContext("2d");
cx.fillStyle = "#141a25";
cx.fillRect(0, 0, 64, 64);
cx.fillStyle = "#1b2433";
cx.fillRect(0, 0, 32, 32);
cx.fillRect(32, 32, 32, 32);
const floorTex = new THREE.CanvasTexture(checker);
floorTex.colorSpace = THREE.SRGBColorSpace;
floorTex.wrapS = floorTex.wrapT = THREE.RepeatWrapping;
floorTex.repeat.set(30, 30);
floorTex.magFilter = THREE.NearestFilter;
floorTex.anisotropy = 8;
scene.add(new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.95 })));

const rigs = {};
function buildRig(side) {
  if (rigs[side]) scene.remove(rigs[side].group);
  const G = data.grippers[state.gripper];
  const group = new THREE.Group();
  group.position.x = SIDE_X[side];
  const palm = new THREE.Mesh(new THREE.CylinderGeometry(1.08, 1.2, 0.3, 64), new THREE.MeshStandardMaterial({ color: 0x252b36, roughness: 0.55 }));
  palm.rotation.x = Math.PI / 2;
  palm.position.z = 0.17;
  group.add(palm);
  const ring = new THREE.Mesh(new THREE.TorusGeometry(1.14, 0.012, 8, 96), new THREE.MeshBasicMaterial({ color: SIDE_CSS[side] }));
  ring.position.z = 0.33;
  group.add(ring);
  const fingers = G.fingers.map((f, fi) => {
    const dz = f.z[1] - f.z[0];
    const segGeo = new THREE.BoxGeometry(0.34, 0.34, dz * 0.84);
    const mat = new THREE.MeshPhysicalMaterial({ color: FINGER[fi], roughness: 0.42, clearcoat: 0.6, clearcoatRoughness: 0.3 });
    const segs = f.z.map(() => {
      const m = new THREE.Mesh(segGeo, mat);
      group.add(m);
      return m;
    });
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.17, 32, 20), new THREE.MeshPhysicalMaterial({ color: BALL[fi], roughness: 0.25, clearcoat: 1 }));
    group.add(ball);
    const targetRing = new THREE.Mesh(new THREE.TorusGeometry(0.1, 0.016, 8, 40), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.85 }));
    group.add(targetRing);
    const trail = new Line2(new LineGeometry(), new LineMaterial({ vertexColors: true, linewidth: 3, transparent: true, opacity: 0.95, worldUnits: false }));
    trail.visible = false;
    group.add(trail);
    return { f, segs, ball, targetRing, trail, pts: [], color: new THREE.Color(BALL[fi]), tipZ: f.z[f.z.length - 1] + 0.16 };
  });
  // the reference path of a periodic task, dashed, at the height of each tip
  const refLines = fingers.map((F) => {
    if (state.task === "step") return null;
    const pts = [];
    const T = TASKS[state.task].duration;
    for (let i = 0; i <= 400; i++) {
      const t = (i / 400) * T;
      pts.push(local(F.f, target(state.task, t, 0), target(state.task, t, 1), F.tipZ));
    }
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineDashedMaterial({ color: 0xffffff, dashSize: 0.05, gapSize: 0.04, transparent: true, opacity: 0.45 }));
    line.computeLineDistances();
    group.add(line);
    return line;
  });
  scene.add(group);
  rigs[side] = { group, fingers, refLines };
  setTrailResolution();
}

// a point in the gripper frame from the finger's (major, minor) tip coordinates
function local(f, major, minor, z) {
  const a = (f.yaw_deg * Math.PI) / 180;
  const lx = EX * minor;
  const ly = EX * major;
  return new THREE.Vector3(f.position[0] + Math.cos(a) * lx - Math.sin(a) * ly, f.position[1] + Math.sin(a) * lx + Math.cos(a) * ly, z);
}

const up = new THREE.Vector3(0, 0, 1);
const tmpQ = new THREE.Quaternion();
function drawRig(side) {
  const run = runs[side];
  const rig = rigs[side];
  const t = run.k * run.dt;
  rig.fingers.forEach((F, fi) => {
    const nodes = run.backbone(fi, EX).map((p) => new THREE.Vector3(...p));
    const base = new THREE.Vector3(F.f.position[0], F.f.position[1], F.f.z[0] - (F.f.z[1] - F.f.z[0]));
    nodes.forEach((p, i) => {
      const prev = i === 0 ? base : nodes[i - 1];
      const next = i === nodes.length - 1 ? p.clone().multiplyScalar(2).sub(prev) : nodes[i + 1];
      const dir = next.clone().sub(prev).normalize();
      tmpQ.setFromUnitVectors(up, dir);
      F.segs[i].position.copy(p);
      F.segs[i].quaternion.copy(tmpQ);
    });
    const tip = nodes[nodes.length - 1];
    const dir = tip.clone().sub(nodes[nodes.length - 2]).normalize();
    F.ball.position.copy(tip).addScaledVector(dir, 0.16);
    F.targetRing.position.copy(local(F.f, target(state.task, t, 0), target(state.task, t, 1), F.tipZ));
    // the trail: the last few seconds of the tip, fading out
    F.pts.push(F.ball.position.clone());
    if (F.pts.length > 160) F.pts.shift();
    const n = F.pts.length;
    if (n < 2) return;
    const pos = new Float32Array(n * 3);
    const col = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      pos.set([F.pts[i].x, F.pts[i].y, F.pts[i].z], i * 3);
      const w = Math.pow(i / (n - 1), 1.6);
      col.set([0.06 + (F.color.r - 0.06) * w, 0.08 + (F.color.g - 0.08) * w, 0.12 + (F.color.b - 0.12) * w], i * 3);
    }
    F.trail.geometry.dispose();
    F.trail.geometry = new LineGeometry();
    F.trail.geometry.setPositions(pos);
    F.trail.geometry.setColors(col);
    F.trail.visible = true;
  });
}

function setTrailResolution() {
  for (const rig of Object.values(rigs)) for (const F of rig.fingers) F.trail.material.resolution.set(view.clientWidth, view.clientHeight);
}

function resize() {
  const w = view.clientWidth;
  const h = view.clientHeight;
  renderer.setSize(w, h, false);
  setTrailResolution();
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(view);
resize();

// ------------------------------------------------------------------ charts
function setupCanvas(c) {
  const dpr = Math.min(2, window.devicePixelRatio);
  const w = c.clientWidth;
  const h = c.clientHeight;
  if (c.width !== Math.round(w * dpr)) {
    c.width = Math.round(w * dpr);
    c.height = Math.round(h * dpr);
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
const GRID = "rgba(148,160,180,0.14)";
const TEXT = "rgba(148,160,180,0.9)";

function niceStep(span, n = 4) {
  const raw = span / n;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  return [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw);
}

function drawError() {
  const { ctx, w, h } = setupCanvas($("#err"));
  const pad = { l: 34, r: 8, t: 8, b: 20 };
  const T = TASKS[state.task].duration;
  let ymax = 1;
  for (const s of SIDES) for (const p of runs[s].history) ymax = Math.max(ymax, p.err * 1e3);
  ymax *= 1.12;
  const X = (t) => pad.l + (t / T) * (w - pad.l - pad.r);
  const Y = (v) => h - pad.b - (v / ymax) * (h - pad.t - pad.b);
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillStyle = TEXT;
  ctx.strokeStyle = GRID;
  ctx.lineWidth = 1;
  const ys = niceStep(ymax);
  for (let v = 0; v <= ymax; v += ys) {
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(v));
    ctx.lineTo(w - pad.r, Y(v));
    ctx.stroke();
    ctx.fillText(`${+v.toFixed(2)}`, 2, Y(v) + 4);
  }
  const ts = niceStep(T, 5);
  for (let t = 0; t <= T + 1e-9; t += ts) ctx.fillText(`${t}s`, X(t) - 6, h - 4);
  ctx.fillText("mm", w - pad.r - 18, pad.t + 10);
  for (const s of SIDES) {
    const hist = runs[s].history;
    ctx.strokeStyle = SIDE_CSS[s];
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    hist.forEach((p, i) => (i ? ctx.lineTo(X(p.t), Y(p.err * 1e3)) : ctx.moveTo(X(p.t), Y(p.err * 1e3))));
    ctx.stroke();
  }
}

function drawPaths() {
  const T = TASKS[state.task].duration;
  // the plot range: the reference with a margin, widened to the tips
  let x0 = Infinity;
  let x1 = -Infinity;
  let y0 = Infinity;
  let y1 = -Infinity;
  for (let i = 0; i <= 200; i++) {
    const t = (i / 200) * T;
    const a = target(state.task, t, 0) * 1e3;
    const b = target(state.task, t, 1) * 1e3;
    x0 = Math.min(x0, a, 0);
    x1 = Math.max(x1, a, 0);
    y0 = Math.min(y0, b, 0);
    y1 = Math.max(y1, b, 0);
  }
  for (const s of SIDES) {
    for (const p of runs[s].history) {
      for (const tp of p.tips) {
        x0 = Math.min(x0, tp[0] * 1e3);
        x1 = Math.max(x1, tp[0] * 1e3);
        y0 = Math.min(y0, tp[1] * 1e3);
        y1 = Math.max(y1, tp[1] * 1e3);
      }
    }
  }
  const mx = Math.max(2, (x1 - x0) * 0.12);
  const my = Math.max(2, (y1 - y0) * 0.15);
  x0 -= mx;
  x1 += mx;
  y0 -= my;
  y1 += my;
  for (let fi = 0; fi < 3; fi++) {
    const { ctx, w, h } = setupCanvas($(`#path${fi}`));
    const pad = 16;
    const X = (v) => pad + ((v - x0) / (x1 - x0)) * (w - 2 * pad);
    const Y = (v) => h - pad - ((v - y0) / (y1 - y0)) * (h - 2 * pad);
    ctx.strokeStyle = GRID;
    ctx.strokeRect(pad, pad, w - 2 * pad, h - 2 * pad);
    ctx.font = "10.5px ui-monospace, monospace";
    ctx.fillStyle = TEXT;
    ctx.fillText(`finger ${fi + 1}`, pad + 4, pad + 12);
    ctx.fillText("soft axis →", w - pad - 66, h - 4);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(232,236,243,0.55)";
    ctx.beginPath();
    for (let i = 0; i <= 300; i++) {
      const t = (i / 300) * T;
      const px = X(target(state.task, t, 0) * 1e3);
      const py = Y(target(state.task, t, 1) * 1e3);
      i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
    if (state.task === "step") {
      ctx.strokeStyle = "rgba(232,236,243,0.8)";
      ctx.beginPath();
      ctx.arc(X(12), Y(0), 5, 0, Math.PI * 2);
      ctx.stroke();
    }
    for (const s of SIDES) {
      const hist = runs[s].history;
      if (!hist.length) continue;
      ctx.strokeStyle = SIDE_CSS[s];
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      hist.forEach((p, i) => {
        const px = X(p.tips[fi][0] * 1e3);
        const py = Y(p.tips[fi][1] * 1e3);
        i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
      });
      ctx.stroke();
      const last = hist[hist.length - 1].tips[fi];
      ctx.fillStyle = SIDE_CSS[s];
      ctx.beginPath();
      ctx.arc(X(last[0] * 1e3), Y(last[1] * 1e3), 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function drawMetrics() {
  const m = { a: runs.a.metrics(), b: runs.b.metrics() };
  const put = (id, v, better) => {
    const el = $(id);
    el.textContent = v;
    el.classList.toggle("better", !!better);
  };
  const fmt = (v, d = 2) => (v === null || v === undefined ? "–" : `${v.toFixed(d)} mm`);
  put("#rmse-a", fmt(m.a.rmse), m.a.rmse < m.b.rmse * 0.9);
  put("#rmse-b", fmt(m.b.rmse), m.b.rmse < m.a.rmse * 0.9);
  put("#ss-a", fmt(m.a.steady), m.a.steady !== null && m.a.steady < m.b.steady * 0.9);
  put("#ss-b", fmt(m.b.steady), m.b.steady !== null && m.b.steady < m.a.steady * 0.9);
  put("#ms-a", `${m.a.msPerStep.toFixed(2)} ms`);
  put("#ms-b", `${m.b.msPerStep.toFixed(2)} ms`);
}

// ------------------------------------------------------------------ controls
function label(side) {
  const s = state[side];
  const c = CONTROLLERS[s.ctrl];
  return c.model ? `${c.label} · ${TWINS[s.twin]}` : `${c.label} · no model`;
}

function seg(el, options, current, onPick) {
  el.innerHTML = "";
  for (const [key, text] of Object.entries(options)) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = text;
    b.classList.toggle("is-on", key === current);
    b.addEventListener("click", () => onPick(key));
    el.appendChild(b);
  }
}

function renderControls() {
  for (const side of SIDES) {
    seg(document.querySelector(`.seg[data-side="${side}"][data-kind="ctrl"]`), Object.fromEntries(Object.entries(CONTROLLERS).map(([k, v]) => [k, v.label])), state[side].ctrl, (k) => {
      state[side].ctrl = k;
      changed();
    });
    const tw = document.querySelector(`.seg[data-side="${side}"][data-kind="twin"]`);
    seg(tw, TWINS, state[side].twin, (k) => {
      state[side].twin = k;
      changed();
    });
    tw.classList.toggle("is-off", !CONTROLLERS[state[side].ctrl].model);
    $(`#label-${side}`).textContent = `${side.toUpperCase()} · ${label(side)}`;
  }
  seg($("#tasks"), Object.fromEntries(Object.entries(TASKS).map(([k, v]) => [k, v.label])), state.task, (k) => {
    state.task = k;
    changed();
  });
  seg($("#grippers"), GRIPPERS, state.gripper, (k) => {
    state.gripper = k;
    changed();
  });
  const pr = $("#presets");
  pr.innerHTML = "";
  PRESETS.forEach((p, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = p.label;
    b.classList.toggle("is-on", i === state.preset);
    b.addEventListener("click", () => {
      state.a = { ...p.a };
      state.b = { ...p.b };
      state.task = p.task;
      state.preset = i;
      changed(true);
    });
    pr.appendChild(b);
  });
  $("#preset-note").textContent = state.preset === null ? "" : PRESETS[state.preset].note;
}

function changed(fromPreset = false) {
  if (!fromPreset) state.preset = null;
  start();
}

let doneAt = 0;
let acc = 0;
function start() {
  for (const side of SIDES) {
    runs[side] = new Run(data, state.gripper, state[side].ctrl, state[side].twin, state.task);
    buildRig(side);
  }
  doneAt = 0;
  acc = 0;
  renderControls();
  for (const side of SIDES) drawRig(side);
  drawCharts(true);
}

$("#play").addEventListener("click", () => {
  state.playing = !state.playing;
  $("#play").textContent = state.playing ? "Pause" : "Play";
});
$("#restart").addEventListener("click", start);
$("#poke").addEventListener("click", () => {
  for (const s of SIDES) runs[s].poke(0);
});
document.querySelectorAll("[data-speed]").forEach((b) =>
  b.addEventListener("click", () => {
    state.speed = Number(b.dataset.speed);
    document.querySelectorAll("[data-speed]").forEach((x) => x.classList.toggle("is-on", x === b));
  }),
);

let lastCharts = 0;
function drawCharts(force = false) {
  const now = performance.now();
  if (!force && now - lastCharts < 66) return;
  lastCharts = now;
  drawError();
  drawPaths();
  drawMetrics();
  const T = TASKS[state.task].duration;
  const t = runs.a.k * runs.a.dt;
  $("#clock").textContent = `${t.toFixed(1)} / ${T} s`;
  $("#progress").style.width = `${(100 * t) / T}%`;
}

// ------------------------------------------------------------------ loop
let last = performance.now();
function frame(now) {
  const dtw = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (state.playing) {
    const done = runs.a.done && runs.b.done;
    if (!done) {
      acc += dtw * state.speed;
      let steps = Math.floor(acc / data.dt);
      acc -= steps * data.dt;
      while (steps-- > 0) for (const s of SIDES) runs[s].step();
      for (const s of SIDES) drawRig(s);
      drawCharts();
    } else if (!doneAt) {
      doneAt = now;
      drawCharts(true);
    } else if (now - doneAt > 2500) {
      start();
    }
  }
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}

window.addEventListener("resize", () => drawCharts(true));
start();
document.body.classList.add("is-ready");
requestAnimationFrame(frame);
