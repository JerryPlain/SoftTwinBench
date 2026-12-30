// SoftTwinBench: two copies of the soft gripper, each steered by one of the
// benchmark's eight controllers. On the four benchmark tasks they replay what the
// benchmark recorded on the SoMo plant (control.js, Replay); on a path drawn in
// the top view they run live in the browser (control.js, Run). Below: how the
// two chosen controllers decide, and all eight on the simulator.
import * as THREE from "three";
import { AMPLITUDE, CONTROLLERS, PolicySet, Replay, Run, setPath } from "./control.js";
import { bytes, createStage, fail, fit } from "./stage.js";

const $ = (id) => document.getElementById(id);
const EX = 25; // the bending, drawn 25 times larger
const SIDES = { a: { x: -1.75, css: "#f08394", hex: 0xf08394 }, b: { x: 1.75, css: "#6fabec", hex: 0x6fabec } };
const BENCH_TASKS = ["step", "ellipse_slow", "ellipse_fast", "lissajous"];
const TWINS = ["oracle", "vision_classic", "vision_fm"];
const TWIN = { oracle: "True motion", vision_classic: "Colour markers", vision_fm: "Point tracks" };
const TWIN_SHORT = { oracle: ["True motion", "Truth"], vision_classic: ["Markers", "Markers"], vision_fm: ["Point tracks", "Tracks"] };
const TWIN_LONG = { oracle: "twin fitted to the true motion", vision_classic: "twin from colour markers", vision_fm: "twin from point tracks" };
const GRIPPER = { homo: "Identical fingers", hetero: "Different fingers" };
const ORDER = ["PID", "PID-GS", "PID-fuzzy", "MPC", "MPC-OF", "MPPI", "PPO", "SAC"];

// what each controller is, in a line and a formula (src/softtwinbench/control)
const INFO = {
  PID: {
    name: "PID",
    kind: "No model",
    line: "PID reacts to the error that is already there. Every finger and axis has its own control loop, and the gains were tuned on the simulator.",
    tex: [String.raw`u_k=\operatorname{sat}\big(k_p\,e_k+I_k+k_d\,D_k\big),\qquad e_k=r_k-z_k`, String.raw`I_{k+1}=I_k+k_i\,e_k\,\Delta t\ \text{(unsaturated)},\qquad D_k=a\,\tfrac{e_k-e_{k-1}}{\Delta t}+(1-a)\,D_{k-1}`],
  },
  "PID-GS": {
    name: "Gain-scheduled PID",
    kind: "No model",
    line: "This PID controller has three sets of gains, which were tuned for small, medium and large targets. It uses the set that is closest to the current target.",
    tex: [String.raw`(k_p,k_i,k_d)_k=K_{j^\ast},\qquad j^\ast=\arg\min_j\,\big|\,s_j-|r_k|\,\big|`, String.raw`s=(4,\,12,\,24)\ \text{mm on the soft axis},\ (2,\,4,\,8)\ \text{on the stiff one}`],
  },
  "PID-fuzzy": {
    name: "Fuzzy PID",
    kind: "No model",
    line: "This controller has the same three sets of gains as gain-scheduled PID. It interpolates between the set below and the set above the current target (Takagi-Sugeno).",
    tex: [String.raw`K(|r_k|)=(1-w)\,K_j+w\,K_{j+1},\qquad w=\frac{|r_k|-s_j}{s_{j+1}-s_j}`],
  },
  MPC: {
    name: "MPC",
    kind: "Plans with the twin",
    line: "MPC plans the next 0.4 seconds with the twin and applies the first torque. If the twin expects too much or too little motion, a steady error remains.",
    tex: [String.raw`\min_{u_0..u_{N-1}}\ \sum_{j=1}^{N-1}\|Cx_j-r_j\|_Q^2+\|x_N-x_s\|_P^2+\sum_{j=0}^{N-1}\|u_j-u_s\|_R^2`, String.raw`x_{j+1}=Ax_j+Bu_j,\qquad |u_j|\le u_{\max},\qquad N=20`],
  },
  "MPC-OF": {
    name: "Offset-free MPC",
    kind: "Plans with the twin",
    line: "Offset-free MPC also estimates the constant offset between the twin and the gripper. It shifts its targets by this offset, so that no steady error remains.",
    tex: [String.raw`\begin{bmatrix}\hat x\\ \hat d\end{bmatrix}\leftarrow\begin{bmatrix}\hat x\\ \hat d\end{bmatrix}+L\,\big(z_k-C\hat x-\hat d\big)`, String.raw`u_s=G^{-1}(r-\hat d),\qquad G=C\,(I-A)^{-1}B`],
  },
  MPPI: {
    name: "MPPI",
    kind: "Plans with the twin",
    line: "MPPI (model predictive path integral control) tries 256 random variations of its plan on the twin and averages them, weighted by their cost. It has the same cost and observer as offset-free MPC.",
    tex: [String.raw`U\leftarrow\sum_{k=1}^{256}w_k\,U_k,\qquad w_k\propto e^{-(J(U_k)-J_{\min})/\lambda}`, String.raw`U_k=\operatorname{clip}(U+\varepsilon_k),\qquad \varepsilon_k\ \text{correlated along the horizon}`],
  },
  PPO: {
    name: "PPO",
    kind: "Trained on the twin",
    line: "PPO (proximal policy optimisation) is a method of reinforcement learning. The neural network was trained for 10 million steps on the twin alone, never on the gripper. It sees the path for the next 0.4 seconds, as MPC does.",
    tex: [String.raw`u_k=u_{\text{scale}}\operatorname{clip}\big(\mu_\theta(o_k),-1,1\big)`, String.raw`\text{reward}=-\big(\|e_k/e_{\max}\|^2+\lambda\|a_k\|^2+\rho\,\|a_k-a_{k-1}\|^2\big)`],
  },
  SAC: {
    name: "SAC",
    kind: "Trained on the twin",
    line: "SAC (soft actor-critic) is an off-policy method of reinforcement learning with entropy regularisation. The network was trained for 1 million steps on the twin alone, with the same observation and reward as PPO.",
    tex: [String.raw`u_k=u_{\text{scale}}\tanh\big(\mu_\theta(o_k)\big)`, String.raw`o_k=\big(r_{k+j}-z_k\big)_{j=0}^{20},\ z_k,\ \Delta z_k,\ \Delta z_{k-1},\ \textstyle\sum e,\ a_{k-1}`],
  },
};
const kindOf = (ctrl) => (CONTROLLERS[ctrl].model ? "twin" : CONTROLLERS[ctrl].policy ? "policy" : "none");
const keyOf = (sel) => (kindOf(sel.ctrl) === "twin" ? `${sel.ctrl}/${sel.twin}` : kindOf(sel.ctrl) === "policy" ? `${sel.ctrl}/vision_classic/s${sel.seed}` : sel.ctrl);
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;

const katex = await import("katex").then((m) => m.default).catch(() => null);

try {
  const [data, index, policies] = await Promise.all(["twins", "bench", "policies"].map((f) => fetch(`demo/data/${f}.json`).then((r) => r.json())));
  start(data, index, policies);
} catch (err) {
  fail($("stage"), err);
}

// ---------------------------------------------------------------- the pipeline's wires: who feeds whom
function wires() {
  const WIRES = [["grip", "kp"], ["cams", "mk"], ["cams", "ct"], ["kp", "tor"], ["mk", "tmk"], ["ct", "tct"], ["tor", "ctw"], ["tmk", "ctw"], ["tct", "ctw"], ["tmk", "crl"]];
  const pipe = $("pipe");
  const svg = $("wires");
  if (!pipe || !svg) return;
  const nodes = Object.fromEntries([...pipe.querySelectorAll(".node")].map((n) => [n.dataset.id, n]));
  const count = (k, i) => WIRES.filter((w) => w[i] === k).length;
  const rank = (w, i) => WIRES.filter((v) => v[i] === w[i]).indexOf(w);
  const NS = "http://www.w3.org/2000/svg";
  const paths = WIRES.map((w) => {
    const line = document.createElementNS(NS, "path");
    const tip = document.createElementNS(NS, "path");
    tip.setAttribute("class", "tip");
    svg.append(line, tip);
    return { w, line, tip };
  });
  function draw() {
    if (getComputedStyle(svg).display === "none") return;
    const o = pipe.getBoundingClientRect();
    for (const { w, line, tip } of paths) {
      const a = nodes[w[0]].getBoundingClientRect();
      const b = nodes[w[1]].getBoundingClientRect();
      const spread = (k, i) => (rank(w, i) - (count(k, i) - 1) / 2) * 12;
      const x1 = a.right - o.left;
      const y1 = a.top + a.height / 2 - o.top + spread(w[0], 0);
      const x2 = b.left - o.left - 7;
      const y2 = b.top + b.height / 2 - o.top + spread(w[1], 1);
      const dx = (x2 - x1) * 0.5;
      line.setAttribute("d", `M${x1} ${y1}C${x1 + dx} ${y1} ${x2 - dx} ${y2} ${x2} ${y2}`);
      tip.setAttribute("d", `M${x2} ${y2 - 4}L${x2 + 7} ${y2}L${x2} ${y2 + 4}Z`);
    }
  }
  // a node lights up everything upstream and downstream of it
  const reach = (k, i, seen = new Set()) => {
    for (const w of WIRES) if (w[1 - i] === k && !seen.has(w)) seen.add(w), reach(w[i], i, seen);
    return seen;
  };
  for (const [k, el] of Object.entries(nodes)) {
    el.addEventListener("pointerenter", () => {
      const on = new Set([...reach(k, 0), ...reach(k, 1)]);
      pipe.classList.add("is-focus");
      for (const { w, line, tip } of paths) [line, tip].forEach((p) => p.classList.toggle("is-on", on.has(w)));
      const lit = new Set([k, ...[...on].flat()]);
      for (const [j, n] of Object.entries(nodes)) n.classList.toggle("is-on", lit.has(j));
    });
    el.addEventListener("pointerleave", () => {
      pipe.classList.remove("is-focus");
      for (const { line, tip } of paths) [line, tip].forEach((p) => p.classList.remove("is-on"));
      for (const n of Object.values(nodes)) n.classList.remove("is-on");
    });
  }
  new ResizeObserver(draw).observe(pipe);
  document.fonts?.ready.then(draw);
  draw();
}

function start(data, index, policies) {
  const state = { a: { ctrl: "MPC", twin: "vision_fm", seed: 0 }, b: { ctrl: "MPC-OF", twin: "vision_fm", seed: 0 }, task: "step", gripper: "homo" };
  const box = $("stage");
  const stage = createStage(box, { position: [0.0, -8.3, 4.0], target: [0, 0, 1.3], fov: 29, shadow: 3.6, distance: [3.5, 14], light: [-2.6, -4.2, 7], aspect: 1.7 });
  const { scene, camera, controls } = stage;
  stage.floor({ square: 0.5, radius: 9 });

  const cache = {};
  const load = (key, file, make) => (cache[key] ??= bytes(`demo/data/${file}`).then(make));
  const bench = (g) => load(`bench/${g}`, index.grippers[g].file, (b) => b);
  const policySet = (g, algo, seed) => {
    const e = policies[`${g}/${algo}/s${seed}`];
    return load(`policy/${g}/${algo}/${seed}`, e.file, (b) => new PolicySet(b, e));
  };

  // ---------------------------------------------------------------- the SoMo gripper, as the simulator builds it
  // (configs/grippers, configs/fingers): a 1.6 x 1.6 palm and, per finger, a column of 0.46 x 0.34 boxes
  // with a half segment at each end and the joints at the twin's nodes, topped by a 0.3 sphere that sits
  // 0.1 up and 0.1 inward of the last segment. Coloured as in the trailer (scripts/render_trailer.py).
  const FINGER_RGB = [[238, 102, 119], [102, 204, 238], [247, 196, 92]];
  const SEG = [0.46, 0.34];
  const TIP_R = 0.3;
  const TIP_OFFSET = new THREE.Vector3(0, 0.1, 0.1); // in the last segment's frame
  const UP = new THREE.Vector3(0, 0, 1);
  const srgb = (r, g, b) => new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace);
  const rigs = {};
  function build(side) {
    if (rigs[side]) scene.remove(rigs[side].group);
    const G = data.grippers[state.gripper];
    const group = new THREE.Group();
    group.position.set(SIDES[side].x, 0, -0.1); // the palm (z 0.1 to 0.3 in the simulator) rests on the floor
    const palm = new THREE.Mesh(new THREE.BoxGeometry(1.6, 1.6, 0.2), new THREE.MeshStandardMaterial({ color: srgb(0.12, 0.13, 0.15), roughness: 0.62 }));
    palm.position.z = 0.2;
    palm.castShadow = palm.receiveShadow = true;
    // which controller this gripper is: a thin frame round the palm, in its colour
    const frame = new THREE.Shape([new THREE.Vector2(-0.8, -0.8), new THREE.Vector2(0.8, -0.8), new THREE.Vector2(0.8, 0.8), new THREE.Vector2(-0.8, 0.8)]);
    frame.holes.push(new THREE.Path([new THREE.Vector2(-0.765, -0.765), new THREE.Vector2(-0.765, 0.765), new THREE.Vector2(0.765, 0.765), new THREE.Vector2(0.765, -0.765)]));
    const rim = new THREE.Mesh(new THREE.ShapeGeometry(frame), new THREE.MeshBasicMaterial({ color: SIDES[side].hex }));
    rim.position.z = 0.302;
    group.add(palm, rim);
    const fingers = G.fingers.map((f, fi) => {
      const n = f.z.length;
      const L = f.z[1] - f.z[0];
      const col = FINGER_RGB[fi].map((v) => v / 255);
      const segs = [L / 2, ...Array(n - 1).fill(L), L / 2].map((len, i) => {
        const w = 0.25 + (0.2 * i) / n;
        const m = new THREE.Mesh(new THREE.BoxGeometry(SEG[0], SEG[1], len), new THREE.MeshStandardMaterial({ color: srgb(...col.map((c) => 0.9 * (1 - w) + c * w)), roughness: 0.55 }));
        m.castShadow = m.receiveShadow = true;
        m.userData.finger = fi;
        group.add(m);
        return m;
      });
      const tip = new THREE.Mesh(new THREE.SphereGeometry(TIP_R, 48, 32), new THREE.MeshStandardMaterial({ color: srgb(...col), roughness: 0.35 }));
      tip.castShadow = true;
      const ring = new THREE.Mesh(new THREE.TorusGeometry(TIP_R + 0.08, 0.016, 10, 64), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.85 }));
      group.add(tip, ring);
      const yaw = new THREE.Quaternion().setFromAxisAngle(UP, (f.yaw_deg * Math.PI) / 180);
      return { f, L, segs, tip, ring, yaw, rest: TIP_OFFSET.clone().applyQuaternion(yaw), top: f.z.at(-1) + L / 2 + TIP_OFFSET.z };
    });
    const paths = fingers.map(() => {
      const line = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineDashedMaterial({ color: 0xffffff, dashSize: 0.05, gapSize: 0.04, transparent: true, opacity: 0.5 }));
      group.add(line);
      return line;
    });
    scene.add(group);
    rigs[side] = { group, fingers, paths };
  }
  // where a tip deflection (major, minor) puts the tip sphere's centre, bending drawn EX times larger
  function local(F, major, minor) {
    const a = (F.f.yaw_deg * Math.PI) / 180;
    const lx = EX * minor;
    const ly = EX * major;
    return new THREE.Vector3(F.f.position[0] + Math.cos(a) * lx - Math.sin(a) * ly + F.rest.x, F.f.position[1] + Math.sin(a) * lx + Math.cos(a) * ly + F.rest.y, F.top);
  }
  // the target's path at the height of each tip, dashed
  let refPath = [];
  function drawPaths() {
    const run = runs.a;
    refPath = [];
    if (state.task !== "step") for (let k = 0; k <= run.steps; k += 2) refPath.push(run.refAt(k));
    for (const side of ["a", "b"]) {
      const rig = rigs[side];
      rig.fingers.forEach((F, i) => {
        const pts = refPath.map(([maj, min]) => local(F, maj, min));
        rig.paths[i].geometry.dispose();
        rig.paths[i].geometry = new THREE.BufferGeometry().setFromPoints(pts.length ? pts : [new THREE.Vector3(), new THREE.Vector3()]);
        rig.paths[i].computeLineDistances();
        rig.paths[i].visible = pts.length > 0;
      });
    }
  }
  const dir = new THREE.Vector3();
  function pose(side, run) {
    const rig = rigs[side];
    const [rmaj, rmin] = run.refAt(run.k);
    rig.fingers.forEach((F, fi) => {
      // the joints, from the base of the first half segment to the end of the last
      const joints = run.backbone(fi, EX).map((p) => new THREE.Vector3(...p));
      const last = joints.at(-1);
      const end = last.clone().addScaledVector(dir.subVectors(last, joints.at(-2)).normalize(), F.L / 2);
      const pts = [new THREE.Vector3(F.f.position[0], F.f.position[1], F.f.z[0] - F.L / 2), ...joints, end];
      F.segs.forEach((m, i) => {
        m.position.addVectors(pts[i], pts[i + 1]).multiplyScalar(0.5);
        m.quaternion.setFromUnitVectors(UP, dir.subVectors(pts[i + 1], pts[i]).normalize()).multiply(F.yaw);
      });
      F.tip.position.copy(TIP_OFFSET).applyQuaternion(F.segs.at(-1).quaternion).add(end);
      F.ring.position.copy(local(F, rmaj, rmin));
    });
  }

  // ---------------------------------------------------------------- the runs: recorded or live
  let runs = null;
  let hold = 0;
  let token = 0;
  const trails = { a: [], b: [] };
  async function restart() {
    const my = ++token;
    const live = state.task === "drawn";
    box.classList.toggle("is-live", live);
    $("note").innerHTML = live
      ? "The path runs live, on the twin fitted to the true motion. <b>Click a finger</b> to flick it."
      : "The runs were recorded in the benchmark. <b>Draw a path in the box</b> to run both live.";
    const made = {};
    try {
      for (const side of ["a", "b"]) {
        const sel = state[side];
        if (live) {
          const ps = CONTROLLERS[sel.ctrl].policy ? await policySet(state.gripper, sel.ctrl, sel.seed) : null;
          made[side] = new Run(data, state.gripper, sel.ctrl, sel.twin, "drawn", ps);
        } else made[side] = new Replay(index, await bench(state.gripper), data, state.gripper, keyOf(sel), state.task);
      }
    } catch (err) {
      return fail(box, err);
    }
    if (my !== token) return;
    runs = made;
    hold = 0;
    trails.a.length = trails.b.length = 0;
    drawPaths();
  }
  function rebuild() {
    build("a");
    build("b");
    restart();
  }

  // ---------------------------------------------------------------- choosing: task, gripper, controllers
  const tasks = $("tasks");
  function setTask(task) {
    state.task = task;
    tasks.querySelectorAll("button").forEach((b) => b.classList.toggle("is-on", b.dataset.task === task));
    restart();
  }
  tasks.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b && !b.disabled) setTask(b.dataset.task);
  });
  $("gripper").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.dataset.gripper === state.gripper) return;
    state.gripper = b.dataset.gripper;
    $("gripper").querySelectorAll("button").forEach((x) => x.classList.toggle("is-on", x === b));
    rebuild();
    explain();
  });

  const closeMenus = () => {
    for (const s of ["a", "b"]) {
      $(`menu-${s}`).hidden = true;
      $(`who-${s}`).setAttribute("aria-expanded", "false");
    }
  };
  function choose(side) {
    const sel = state[side];
    $(`name-${side}`).textContent = INFO[sel.ctrl].name;
    $(`menu-${side}`).querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", b.dataset.ctrl === sel.ctrl));
    const vary = $(`vary-${side}`);
    const k = kindOf(sel.ctrl);
    vary.innerHTML = "";
    const opts = k === "twin" ? TWINS.map((t) => [t, TWIN_SHORT[t]]) : k === "policy" ? [0, 1, 2].map((s) => [s, [`Seed ${s}`, `Seed ${s}`]]) : [];
    vary.hidden = !opts.length;
    for (const [v, [long, short]] of opts) {
      const b = document.createElement("button");
      b.type = "button";
      b.innerHTML = long === short ? long : `<span class="long">${long}</span><span class="short">${short}</span>`;
      b.classList.toggle("is-on", (k === "twin" ? sel.twin : sel.seed) === v);
      b.addEventListener("click", () => {
        if (k === "twin") sel.twin = v;
        else sel.seed = v;
        choose(side);
        restart();
        explain();
      });
      vary.append(b);
    }
  }
  for (const side of ["a", "b"]) {
    const btn = $(`who-${side}`);
    const menu = $(`menu-${side}`);
    for (const c of ORDER) {
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("role", "option");
      b.dataset.ctrl = c;
      b.innerHTML = `<b>${INFO[c].name}</b><span>${INFO[c].kind}</span>`;
      b.addEventListener("click", () => {
        state[side].ctrl = c;
        closeMenus();
        choose(side);
        restart();
        explain();
        btn.focus();
      });
      menu.append(b);
    }
    btn.addEventListener("click", () => {
      const open = menu.hidden;
      closeMenus();
      menu.hidden = !open;
      btn.setAttribute("aria-expanded", String(open));
    });
    choose(side);
  }
  addEventListener("click", (e) => !e.target.closest(".who") && closeMenus());
  addEventListener("keydown", (e) => e.key === "Escape" && closeMenus());

  // ---------------------------------------------------------------- flicking a finger, on both grippers (live only)
  const flick = (fi) => {
    if (!runs || !box.classList.contains("is-live")) return;
    for (const r of Object.values(runs)) r.poke(fi, 0.06, 3); // a tap: some 15-25 mm at the tip
  };
  $("flick").addEventListener("click", () => flick(Math.floor(Math.random() * rigs.a.fingers.length)));
  const ray = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const canvas = stage.renderer.domElement;
  const aim = (e) => {
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2);
    ray.setFromCamera(ndc, camera);
    return ray.intersectObjects([...rigs.a.fingers, ...rigs.b.fingers].flatMap((F) => F.segs), false)[0];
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
    canvas.style.cursor = box.classList.contains("is-live") && aim(e) ? "pointer" : "";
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
    tasks.querySelector("[data-task=drawn]").disabled = false;
    setTask("drawn");
  };
  top.addEventListener("pointerup", finish);
  top.addEventListener("pointercancel", finish);

  function drawTop() {
    const { ctx, w, h } = fit(top);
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
    if (!runs) return;
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgb(255 255 255 / 0.45)";
    ctx.beginPath();
    refPath.forEach(([maj, min], k) => (k ? ctx.lineTo(...toBox(w, h, maj, min)) : ctx.moveTo(...toBox(w, h, maj, min))));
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
    const [tx, ty] = toBox(w, h, ...runs.a.refAt(runs.a.k));
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(tx, ty, 7, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.font = "13px 'Source Serif 4', Georgia, serif";
    ctx.fillStyle = "rgb(255 255 255 / 0.45)";
    ctx.textAlign = "right";
    ctx.fillText(`${(runs.a.k * runs.a.dt).toFixed(1)} / ${(runs.a.steps * runs.a.dt).toFixed(0)} s`, w - 10, 18);
    if (stroke && stroke.length > 1) {
      ctx.strokeStyle = "#ecba55";
      ctx.lineWidth = 2.5;
      ctx.lineJoin = ctx.lineCap = "round";
      ctx.beginPath();
      stroke.forEach((p, i) => (i ? ctx.lineTo(...toBox(w, h, ...p)) : ctx.moveTo(...toBox(w, h, ...p))));
      ctx.stroke();
    }
  }

  // ---------------------------------------------------------------- how the two decide, and all eight
  const score = (g, key) => {
    const s = index.grippers[g].scores[key];
    return { rmse: mean(BENCH_TASKS.map((t) => s[t].rmse_mm)), sse: s.step.sse_mm };
  };
  const tex = (src) => (katex ? katex.renderToString(src, { displayMode: true, throwOnError: false }) : `<code>${src}</code>`);
  function explain() {
    for (const side of ["a", "b"]) {
      const sel = state[side];
      const info = INFO[sel.ctrl];
      const key = keyOf(sel);
      const [h, e] = ["homo", "hetero"].map((g) => score(g, key));
      const here = state.gripper === "homo" ? h : e;
      const variant = kindOf(sel.ctrl) === "twin" ? `with the ${TWIN_LONG[sel.twin]}` : kindOf(sel.ctrl) === "policy" ? `trained on the twin from colour markers, seed ${sel.seed}` : "";
      $(`how-${side}`).innerHTML = `
        <p class="how__kind">${info.kind}</p>
        <h3>${info.name}</h3>
        ${variant ? `<p class="how__variant">${variant}</p>` : ""}
        <p class="how__line">${info.line}</p>
        <div class="how__tex">${info.tex.map(tex).join("")}</div>
        <dl class="how__stats">
          <div><dt>Average error,<br />identical fingers</dt><dd>${h.rmse.toFixed(2)}<small>mm</small></dd></div>
          <div><dt>Average error,<br />different fingers</dt><dd>${e.rmse.toFixed(2)}<small>mm</small></dd></div>
          <div><dt>Steady state,<br />${GRIPPER[state.gripper].toLowerCase()}</dt><dd>${here.sse.toFixed(2)}<small>mm</small></dd></div>
        </dl>`;
    }
    board();
  }
  const ROWS = [["PID"], ["PID-GS"], ["PID-fuzzy"], ...["MPC", "MPC-OF", "MPPI"].flatMap((c) => TWINS.map((t) => [c, t])), ["PPO"], ["SAC"]];
  function board() {
    const g = state.gripper;
    const rows = ROWS.map(([c, t]) => {
      const kind = kindOf(c);
      const keys = kind === "policy" ? [0, 1, 2].map((s) => `${c}/vision_classic/s${s}`) : [t ? `${c}/${t}` : c];
      const v = mean(keys.map((k) => score(g, k).rmse));
      const on = ["a", "b"].filter((s) => state[s].ctrl === c && (kind !== "twin" || state[s].twin === t));
      return { label: INFO[c].name, sub: t ? TWIN[t] : kind === "policy" ? "average of 3 seeds" : "", v, on };
    });
    const max = Math.max(...rows.map((r) => r.v));
    $("board-title").textContent = GRIPPER[g].toLowerCase();
    $("board").innerHTML = rows
      .map(({ label, sub, v, on }) => {
        const c = on.includes("b") ? "ours" : on.includes("a") ? "other" : "";
        return `<div class="board__row ${c}"><span class="board__name">${label}${sub ? ` <em>${sub}</em>` : ""}</span><span class="board__bar"><i style="width:${(100 * v) / max}%"></i></span><b>${v.toFixed(2)}<small>mm</small></b></div>`;
      })
      .join("");
  }
  explain();
  document.querySelectorAll(".tex[data-tex]").forEach((el) => {
    el.innerHTML = katex ? katex.renderToString(el.dataset.tex, { throwOnError: false }) : el.dataset.tex;
  });
  wires();

  // ---------------------------------------------------------------- the loop
  let owed = 0;
  let shown = 0;
  const now = { a: 0, b: 0 };
  rebuild();
  stage.run((dt, time) => {
    if (!runs) return;
    owed += dt;
    let n = 0;
    const step = runs.a.dt;
    while (owed >= step && n++ < 4) {
      owed -= step;
      if (runs.a.done && runs.b.done) {
        hold += step;
        if (hold > 1.6) {
          hold = 0;
          runs.a.reset();
          runs.b.reset();
          trails.a.length = trails.b.length = 0;
        }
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
        $(`rmse-${side}`).textContent = `RMSE so far: ${runs[side].metrics().rmse.toFixed(2)} mm`;
      }
    }
  });
}
