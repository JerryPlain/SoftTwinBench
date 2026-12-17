// SoftTwinBench: two copies of the soft gripper, each steered by its own
// controller (control.js) after the same target. Below them, the fingertips seen
// from above, to scale; a path drawn there becomes the target of both.
import * as THREE from "three";
import { AMPLITUDE, CONTROLLERS, Run, TASKS, TWINS, setPath, target } from "./control.js";
import { createStage, fail, fit } from "./stage.js";

const $ = (id) => document.getElementById(id);
const EX = 25; // the bending, drawn 25 times larger
const SIDES = { a: { x: -1.75, css: "#f08394", hex: 0xf08394 }, b: { x: 1.75, css: "#6fabec", hex: 0x6fabec } };
const SHORT = { PID: "PID", MPC: "MPC", "MPC-OF": "Offset-free MPC", MPPI: "MPPI" };
const TWIN_SHORT = { oracle: "true-motion twin", vision_classic: "twin from colour markers", vision_fm: "twin from point tracks" };

try {
  const data = await (await fetch("demo/data/twins.json")).json();
  start(data);
} catch (err) {
  fail($("stage"), err);
}

function start(data) {
  const state = { a: { ctrl: "MPC", twin: "vision_fm" }, b: { ctrl: "MPC-OF", twin: "vision_fm" }, task: "ellipse_fast", gripper: "homo" };
  const box = $("stage");
  const stage = createStage(box, { position: [0.0, -7.9, 3.7], target: [0, 0, 1.2], fov: 29, shadow: 3.6, distance: [3.5, 14], light: [-2.6, -4.2, 7], aspect: 1.7 });
  const { scene, camera, controls } = stage;
  stage.floor({ square: 0.5, radius: 9 });

  // ---------------------------------------------------------------- a soft finger: a ribbed tube
  // along the backbone, rebuilt in place every frame
  const RINGS = 72;
  const AROUND = 28;
  function fingerMesh(material) {
    const g = new THREE.BufferGeometry();
    const n = (RINGS + 1) * AROUND + 1;
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(n * 3), 3).setUsage(THREE.DynamicDrawUsage));
    const idx = [];
    for (let r = 0; r < RINGS; r++)
      for (let k = 0; k < AROUND; k++) {
        const a = r * AROUND + k;
        const b = r * AROUND + ((k + 1) % AROUND);
        idx.push(a, b, a + AROUND, b, b + AROUND, a + AROUND);
      }
    const cap = n - 1; // the rounded tip closes on one vertex
    for (let k = 0; k < AROUND; k++) idx.push(RINGS * AROUND + k, RINGS * AROUND + ((k + 1) % AROUND), cap);
    g.setIndex(idx);
    const m = new THREE.Mesh(g, material);
    m.castShadow = m.receiveShadow = true;
    m.frustumCulled = false;
    return m;
  }
  const curve = new THREE.CatmullRomCurve3([], false, "centripetal");
  const P = new THREE.Vector3();
  const T = new THREE.Vector3();
  const N = new THREE.Vector3();
  const B = new THREE.Vector3();
  const Z = new THREE.Vector3(0, 0, 1);
  function shape(mesh, nodes, ribs, radius) {
    curve.points = nodes;
    const pos = mesh.geometry.attributes.position.array;
    const nor = mesh.geometry.attributes.normal.array;
    for (let r = 0; r <= RINGS; r++) {
      const u = r / RINGS;
      curve.getPointAt(u, P);
      curve.getTangentAt(u, T);
      N.crossVectors(T, Z).normalize(); // the backbone stays near vertical: a stable frame
      if (N.lengthSq() < 1e-6) N.set(1, 0, 0);
      B.crossVectors(T, N);
      // bellows: ribs along the finger, narrowing to the tip, a rounded end
      const end = u > 0.93 ? Math.sqrt(Math.max(0, 1 - ((u - 0.93) / 0.07) ** 2)) : 1;
      const rad = radius * (1 - 0.18 * u) * (1 + 0.075 * Math.cos(2 * Math.PI * ribs * u)) * Math.max(0.05, end);
      for (let k = 0; k < AROUND; k++) {
        const a = (2 * Math.PI * k) / AROUND;
        const c = Math.cos(a);
        const s = Math.sin(a);
        const o = 3 * (r * AROUND + k);
        nor[o] = c * N.x + s * B.x;
        nor[o + 1] = c * N.y + s * B.y;
        nor[o + 2] = c * N.z + s * B.z;
        pos[o] = P.x + rad * nor[o];
        pos[o + 1] = P.y + rad * nor[o + 1];
        pos[o + 2] = P.z + rad * nor[o + 2];
      }
    }
    const o = 3 * (RINGS + 1) * AROUND;
    curve.getPointAt(1, P);
    pos.set([P.x, P.y, P.z], o);
    nor.set([T.x, T.y, T.z], o);
    mesh.geometry.attributes.position.needsUpdate = true;
    mesh.geometry.attributes.normal.needsUpdate = true;
  }

  // ---------------------------------------------------------------- the two rigs
  const silicone = new THREE.MeshPhysicalMaterial({ color: 0xece6dc, roughness: 0.5, clearcoat: 0.35, clearcoatRoughness: 0.45, sheen: 0.4, sheenColor: 0xffffff });
  const rigs = {};
  function build(side) {
    if (rigs[side]) scene.remove(rigs[side].group);
    const G = data.grippers[state.gripper];
    const group = new THREE.Group();
    group.position.x = SIDES[side].x;
    const palm = new THREE.Mesh(new THREE.CylinderGeometry(1.12, 1.22, 0.3, 96).rotateX(Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0x2a313c, roughness: 0.6 }));
    palm.position.z = 0.15;
    palm.castShadow = palm.receiveShadow = true;
    const rim = new THREE.Mesh(new THREE.TorusGeometry(1.17, 0.014, 10, 128), new THREE.MeshBasicMaterial({ color: SIDES[side].hex }));
    rim.position.z = 0.305;
    group.add(palm, rim);
    const fingers = G.fingers.map((f, fi) => {
      const mesh = fingerMesh(silicone);
      mesh.userData.finger = fi;
      const tip = new THREE.Mesh(new THREE.SphereGeometry(0.085, 32, 20), new THREE.MeshStandardMaterial({ color: SIDES[side].hex, roughness: 0.35 }));
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.11, 0.014, 8, 48), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9 }));
      group.add(mesh, tip, ring);
      return { f, mesh, tip, ring, ribs: Math.max(6, f.n || 8), dz: f.z[1] - f.z[0] };
    });
    // the target's path at the height of each tip, dashed
    const paths = fingers.map((F) => {
      const line = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineDashedMaterial({ color: 0xffffff, dashSize: 0.045, gapSize: 0.035, transparent: true, opacity: 0.5 }));
      group.add(line);
      return line;
    });
    scene.add(group);
    rigs[side] = { group, fingers, paths };
    drawPaths(side);
  }
  function local(f, major, minor, z) {
    const a = (f.yaw_deg * Math.PI) / 180;
    const lx = EX * minor;
    const ly = EX * major;
    return new THREE.Vector3(f.position[0] + Math.cos(a) * lx - Math.sin(a) * ly, f.position[1] + Math.sin(a) * lx + Math.cos(a) * ly, z);
  }
  function drawPaths(side) {
    const rig = rigs[side];
    rig.fingers.forEach((F, i) => {
      const pts = [];
      const D = TASKS[state.task].duration;
      const tz = F.f.z.at(-1) + 0.02;
      if (state.task !== "step") for (let k = 0; k <= 300; k++) pts.push(local(F.f, target(state.task, (k / 300) * D, 0), target(state.task, (k / 300) * D, 1), tz));
      rig.paths[i].geometry.dispose();
      rig.paths[i].geometry = new THREE.BufferGeometry().setFromPoints(pts.length ? pts : [new THREE.Vector3(), new THREE.Vector3()]);
      rig.paths[i].computeLineDistances();
      rig.paths[i].visible = pts.length > 0;
    });
  }
  function pose(side, run) {
    const rig = rigs[side];
    const t = run.k * run.dt;
    rig.fingers.forEach((F, fi) => {
      const nodes = run.backbone(fi, EX).map((p) => new THREE.Vector3(...p));
      nodes.unshift(new THREE.Vector3(F.f.position[0], F.f.position[1], 0.3));
      const last = nodes.at(-1);
      nodes.push(last.clone().add(last.clone().sub(nodes.at(-2)).setLength(0.12)));
      shape(F.mesh, nodes, F.ribs, 0.165);
      F.tip.position.copy(nodes.at(-1));
      F.ring.position.copy(local(F.f, target(state.task, t, 0), target(state.task, t, 1), F.f.z.at(-1) + 0.12));
    });
  }

  // ---------------------------------------------------------------- the runs
  let runs = {};
  let hold = 0;
  const trails = { a: [], b: [] };
  function restart() {
    for (const side of ["a", "b"]) {
      runs[side] = new Run(data, state.gripper, state[side].ctrl, state[side].twin, state.task);
      trails[side].length = 0;
      $(`who-${side}`).textContent = `${SHORT[state[side].ctrl]}${CONTROLLERS[state[side].ctrl].model ? `, ${TWIN_SHORT[state[side].twin]}` : ", no model"}`;
    }
    hold = 0;
  }
  restart();
  build("a");
  build("b");

  // ---------------------------------------------------------------- choosing
  const tasks = $("tasks");
  function setTask(task) {
    state.task = task;
    tasks.querySelectorAll("button").forEach((b) => b.classList.toggle("is-on", b.dataset.task === task));
    restart();
    drawPaths("a");
    drawPaths("b");
  }
  tasks.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b && !b.disabled) setTask(b.dataset.task);
  });
  for (const el of document.querySelectorAll(".pick .seg[data-side]")) {
    const { side, what } = el.dataset;
    const options = what === "ctrl" ? Object.keys(CONTROLLERS) : Object.keys(TWINS);
    for (const o of options) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = what === "ctrl" ? SHORT[o] : { oracle: "True motion", vision_classic: "Markers", vision_fm: "Point tracks" }[o];
      b.classList.toggle("is-on", state[side][what] === o);
      b.addEventListener("click", () => {
        state[side][what] = o;
        el.querySelectorAll("button").forEach((x) => x.classList.toggle("is-on", x === b));
        restart();
      });
      el.append(b);
    }
  }
  $("gripper").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    state.gripper = b.dataset.gripper;
    $("gripper").querySelectorAll("button").forEach((x) => x.classList.toggle("is-on", x === b));
    restart();
    build("a");
    build("b");
  });

  // ---------------------------------------------------------------- flicking a finger, on both grippers
  const flick = (fi) => {
    for (const r of Object.values(runs)) r.poke(fi, 0.06, 3); // a tap: some 15-25 mm at the tip
    $("hint").classList.add("is-done");
  };
  $("flick").addEventListener("click", () => flick(Math.floor(Math.random() * rigs.a.fingers.length)));
  const ray = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const canvas = stage.renderer.domElement;
  const aim = (e) => {
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2);
    ray.setFromCamera(ndc, camera);
    return ray.intersectObjects([...rigs.a.fingers, ...rigs.b.fingers].map((F) => F.mesh), false)[0];
  };
  let down = null;
  canvas.addEventListener("pointerdown", (e) => (down = [e.clientX, e.clientY]));
  canvas.addEventListener("pointerup", (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
    const hit = aim(e);
    if (hit) flick(hit.object.userData.finger);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (e.buttons) return;
    canvas.style.cursor = aim(e) ? "pointer" : "";
  });
  controls.addEventListener("start", () => $("hint").classList.add("is-done"));

  // ---------------------------------------------------------------- the top view, where a path can be drawn
  const top = $("top");
  const reach = [AMPLITUDE[0] * 1.35, AMPLITUDE[1] * 1.35]; // the box, in metres either way from rest
  let stroke = null;
  // a tip beyond the box stays on its edge
  const edge = (v) => Math.min(1, Math.max(-1, v));
  const toBox = (w, h, maj, min) => [w / 2 + edge(maj / reach[0]) * (w / 2 - 5), h / 2 - edge(min / reach[1]) * (h / 2 - 5)];
  const fromBox = (e) => {
    const r = top.getBoundingClientRect();
    const x = Math.min(1, Math.max(-1, ((e.clientX - r.left) / r.width) * 2 - 1));
    const y = Math.min(1, Math.max(-1, 1 - ((e.clientY - r.top) / r.height) * 2));
    return [x * reach[0] * 0.92, y * reach[1] * 0.92];
  };
  top.addEventListener("pointerdown", (e) => {
    top.setPointerCapture(e.pointerId);
    stroke = [fromBox(e)];
    $("hint").classList.add("is-done");
  });
  top.addEventListener("pointermove", (e) => {
    if (!stroke) return;
    const p = fromBox(e);
    const q = stroke.at(-1);
    if (Math.hypot(p[0] - q[0], p[1] - q[1]) > 0.0002) stroke.push(p);
  });
  const finish = () => {
    if (!stroke) return;
    const pts = stroke;
    stroke = null;
    if (pts.length < 4) return;
    setPath(pts);
    const b = tasks.querySelector("[data-task=drawn]");
    b.disabled = false;
    setTask("drawn");
  };
  top.addEventListener("pointerup", finish);
  top.addEventListener("pointercancel", finish);

  function drawTop() {
    const { ctx, w, h } = fit(top);
    // the reach, and the rest position
    ctx.strokeStyle = "rgb(255 255 255 / 0.07)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 6; i++) {
      ctx.beginPath();
      ctx.moveTo((w * i) / 6, 0);
      ctx.lineTo((w * i) / 6, h);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();
    // the target's path
    const D = TASKS[state.task].duration;
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgb(255 255 255 / 0.45)";
    ctx.beginPath();
    for (let k = 0; k <= 240; k++) {
      const [x, y] = toBox(w, h, target(state.task, (k / 240) * D, 0), target(state.task, (k / 240) * D, 1));
      k ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    // the last few seconds of the first fingertip of each gripper
    for (const side of ["a", "b"]) {
      const tr = trails[side];
      ctx.lineWidth = 2;
      for (let i = 1; i < tr.length; i++) {
        ctx.strokeStyle = SIDES[side].css;
        ctx.globalAlpha = (i / tr.length) ** 1.5;
        ctx.beginPath();
        ctx.moveTo(...toBox(w, h, ...tr[i - 1]));
        ctx.lineTo(...toBox(w, h, ...tr[i]));
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      if (tr.length) {
        const [x, y] = toBox(w, h, ...tr.at(-1));
        ctx.fillStyle = SIDES[side].css;
        ctx.beginPath();
        ctx.arc(x, y, 4.5, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
    const t = runs.a.k * runs.a.dt;
    const [tx, ty] = toBox(w, h, target(state.task, t, 0), target(state.task, t, 1));
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(tx, ty, 7, 0, 2 * Math.PI);
    ctx.stroke();
    if (stroke && stroke.length > 1) {
      ctx.strokeStyle = "#ecba55";
      ctx.lineWidth = 2.5;
      ctx.lineJoin = ctx.lineCap = "round";
      ctx.beginPath();
      stroke.forEach((p, i) => (i ? ctx.lineTo(...toBox(w, h, ...p)) : ctx.moveTo(...toBox(w, h, ...p))));
      ctx.stroke();
    }
  }

  // ---------------------------------------------------------------- the loop
  let owed = 0;
  let shown = 0;
  const now = { a: 0, b: 0 };
  stage.run((dt, time) => {
    owed += dt;
    let n = 0;
    while (owed >= runs.a.dt && n++ < 4) {
      owed -= runs.a.dt;
      if (runs.a.done && runs.b.done) {
        hold += runs.a.dt;
        if (hold > 1.6) restart();
        continue;
      }
      for (const side of ["a", "b"]) {
        runs[side].step();
        const tip = runs[side].tips()[0];
        trails[side].push([tip[0], tip[1]]);
        if (trails[side].length > 150) trails[side].shift();
      }
    }
    if (n >= 4) owed = 0;
    pose("a", runs.a);
    pose("b", runs.b);
    drawTop();
    for (const side of ["a", "b"]) {
      const h = runs[side].history.at(-1);
      now[side] += ((h ? h.err * 1e3 : 0) - now[side]) * Math.min(1, dt * 8);
    }
    if (time - shown > 0.12) {
      shown = time;
      for (const side of ["a", "b"]) {
        $(`now-${side}`).textContent = now[side].toFixed(1);
        const m = runs[side].metrics();
        $(`rmse-${side}`).textContent = `${m.rmse.toFixed(2)} mm over the run`;
      }
    }
  });
}
