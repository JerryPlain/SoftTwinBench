// The benchmark in the browser. `Run` is scripts/benchmark.py --plant twin: the
// oracle twin is the plant, and the eight controllers drive it, ported from
// src/softtwinbench/control (pid.py, tracking.py, mpc.py, mppi.py, rl.py).
// Every finger axis is an independent chain, so each model-based controller
// runs one small problem per axis; scripts/export_web_demo.py builds the
// matrices and exports the trained policies. `Replay` plays back what the
// benchmark recorded on the SoMo plant, through the same interface.

export const AMPLITUDE = [0.012, 0.004]; // m, [major, minor]
export const TASKS = {
  step: { label: "Step", duration: 8 },
  ellipse_slow: { label: "Slow ellipse", duration: 20, freq: [0.1, 0.1], phase: [0, 90] },
  ellipse_fast: { label: "Fast ellipse", duration: 10, freq: [0.4, 0.4], phase: [0, 90] },
  lissajous: { label: "Figure eight", duration: 20, freq: [0.15, 0.3], phase: [90, 0] },
  drawn: { label: "Your path", duration: 8 },
};

// a path drawn by the visitor: points [major, minor] in metres, walked at an even speed
const drawn = { pts: [[0, 0]], s: [0] };
export function setPath(points, speed = 0.008) {
  drawn.pts = points;
  drawn.s = [0];
  for (let i = 1; i < points.length; i++) drawn.s.push(drawn.s[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
  TASKS.drawn.duration = Math.min(24, Math.max(4, drawn.s.at(-1) / speed));
}

// tasks.py: every finger tracks the same target, starting at the rest tip
export function target(task, t, axis) {
  const T = TASKS[task];
  if (task === "step") return axis === 0 ? AMPLITUDE[0] : 0;
  if (task === "drawn") {
    const at = (Math.min(t, T.duration) / T.duration) * drawn.s.at(-1);
    let i = 1;
    while (i < drawn.s.length - 1 && drawn.s[i] < at) i++;
    const a = drawn.pts[i - 1];
    const b = drawn.pts[i] || a;
    const f = drawn.s[i] > drawn.s[i - 1] ? Math.min(1, Math.max(0, (at - drawn.s[i - 1]) / (drawn.s[i] - drawn.s[i - 1]))) : 0;
    return a[axis] + (b[axis] - a[axis]) * f;
  }
  const tt = Math.min(t, T.duration);
  const phi = (T.phase[axis] * Math.PI) / 180;
  return AMPLITUDE[axis] * (Math.sin(2 * Math.PI * T.freq[axis] * tt + phi) - Math.sin(phi));
}

function matvec(M, x, out, rows, cols, add = false) {
  for (let i = 0; i < rows; i++) {
    let s = add ? out[i] : 0;
    const o = i * cols;
    for (let j = 0; j < cols; j++) s += M[o + j] * x[j];
    out[i] = s;
  }
  return out;
}

// a seeded normal generator (xorshift128+ and Box-Muller), so runs repeat
function rng(seed) {
  let s0 = (seed ^ 0x9e3779b9) >>> 0 || 1;
  let s1 = (seed * 2654435761) >>> 0 || 2;
  let spare = null;
  const uni = () => {
    let x = s0;
    const y = s1;
    s0 = y;
    x ^= x << 23;
    x ^= x >>> 17;
    x ^= y ^ (y >>> 26);
    s1 = x >>> 0;
    return ((s0 + s1) >>> 0) / 4294967296 + 1e-12;
  };
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    const r = Math.sqrt(-2 * Math.log(uni()));
    const a = 2 * Math.PI * uni();
    spare = r * Math.sin(a);
    return r * Math.cos(a);
  };
}

const f64 = (a) => Float64Array.from(a);

// one bending axis of the plant: x_{k+1} = A x_k + B u_k, tip = x[n-1]
class PlantAxis {
  constructor(p) {
    this.A = f64(p.A);
    this.B = f64(p.B);
    this.m = this.B.length;
    this.n = this.m / 2;
    this.x = new Float64Array(this.m);
    this.tmp = new Float64Array(this.m);
  }
  reset() {
    this.x.fill(0);
  }
  step(u) {
    matvec(this.A, this.x, this.tmp, this.m, this.m);
    for (let i = 0; i < this.m; i++) this.x[i] = this.tmp[i] + this.B[i] * u;
  }
  get tip() {
    return this.x[this.n - 1];
  }
}

// tracking.py on one axis: the condensed QP terms and the steady-state Kalman observer
class TwinAxis {
  constructor(m, observer, N) {
    this.A = f64(m.A);
    this.B = f64(m.B);
    this.H = f64(m.H);
    this.Fx = f64(m.Fx);
    this.Fr = f64(m.Fr);
    this.Fu = f64(m.Fu);
    this.Lx = f64(m.Lx[observer]);
    this.Ld = m.Ld[observer];
    this.lip = m.lip;
    this.N = N;
    this.m = this.B.length;
    this.n = this.m / 2;
    this.xh = new Float64Array(this.m);
    this.tmp = new Float64Array(this.m);
    this.f = new Float64Array(N);
    this.r = new Float64Array(N + 1);
    this.reset();
  }
  reset() {
    this.xh.fill(0);
    this.d = 0;
    this.uPrev = 0;
    this.U = new Float64Array(this.N);
  }
  correct(z) {
    const innov = z - this.xh[this.n - 1] - this.d;
    for (let i = 0; i < this.m; i++) this.xh[i] += this.Lx[i] * innov;
    this.d += this.Ld * innov;
  }
  predict(u) {
    matvec(this.A, this.xh, this.tmp, this.m, this.m);
    for (let i = 0; i < this.m; i++) this.xh[i] = this.tmp[i] + this.B[i] * u;
    this.uPrev = u;
  }
  // f = Fx x + Fr (r_0..r_N - d) + Fu u_prev
  linear(win) {
    for (let j = 0; j <= this.N; j++) this.r[j] = win[j] - this.d;
    matvec(this.Fx, this.xh, this.f, this.N, this.m);
    matvec(this.Fr, this.r, this.f, this.N, this.N + 1, true);
    for (let i = 0; i < this.N; i++) this.f[i] += this.Fu[i] * this.uPrev;
    return this.f;
  }
}

// min U^T H U + f^T U on |U| <= u_max: accelerated projected gradient (FISTA),
// warm-started from the shifted previous plan
function solveBoxQP(H, f, U, lip, umax, iters = 200) {
  const N = f.length;
  const Y = Float64Array.from(U);
  let prev = Float64Array.from(U);
  const g = new Float64Array(N);
  let t = 1;
  for (let it = 0; it < iters; it++) {
    matvec(H, Y, g, N, N);
    const next = new Float64Array(N);
    for (let i = 0; i < N; i++) next[i] = Math.max(-umax, Math.min(umax, Y[i] - (2 * g[i] + f[i]) / lip));
    const tn = (1 + Math.sqrt(1 + 4 * t * t)) / 2;
    for (let i = 0; i < N; i++) Y[i] = next[i] + ((t - 1) / tn) * (next[i] - prev[i]);
    prev = next;
    t = tn;
  }
  return prev;
}

export const CONTROLLERS = {
  PID: { label: "PID", model: false },
  "PID-GS": { label: "PID, gain-scheduled", model: false, schedule: "constant" },
  "PID-fuzzy": { label: "PID, fuzzy schedule", model: false, schedule: "linear" },
  MPC: { label: "MPC", model: true, observer: "nominal" },
  "MPC-OF": { label: "Offset-free MPC", model: true, observer: "offset_free" },
  MPPI: { label: "MPPI", model: true, observer: "offset_free" },
  PPO: { label: "PPO", model: false, policy: true },
  SAC: { label: "SAC", model: false, policy: true },
};
export const TWINS = {
  oracle: "Oracle twin",
  vision_classic: "Vision twin · colour markers",
  vision_fm: "Vision twin · CoTracker3",
};

// ---------------------------------------------------------------- the trained policies (rl.py)
function half(buffer, at, n) {
  const h = new Uint16Array(buffer, at, n);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const e = (h[i] >> 10) & 31;
    const f = h[i] & 1023;
    out[i] = (h[i] >> 15 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + f / 1024) : 2 ** -14 * (f / 1024));
  }
  return out;
}

/** One finger's actor: normalise the observation, two hidden layers, the action in [-1, 1]. */
class Actor {
  constructor(buffer, m) {
    this.m = m;
    this.mean = new Float32Array(buffer, m.obs_mean, m.obs_size);
    this.scale = Float32Array.from(new Float32Array(buffer, m.obs_var, m.obs_size), (v) => 1 / Math.sqrt(v + m.epsilon));
    this.layers = m.layers.map(({ shape: [rows, cols], w, b }) => ({ rows, cols, W: half(buffer, w, rows * cols), b: new Float32Array(buffer, b, rows), out: new Float32Array(rows) }));
    this.x = new Float32Array(m.obs_size);
  }
  act(obs) {
    const { x, mean, scale, m } = this;
    for (let i = 0; i < x.length; i++) x[i] = Math.max(-m.clip_obs, Math.min(m.clip_obs, (obs[i] - mean[i]) * scale[i]));
    let h = x;
    this.layers.forEach(({ rows, cols, W, b, out }, l) => {
      for (let i = 0, k = 0; i < rows; i++) {
        let v = b[i];
        for (let j = 0; j < cols; j++, k++) v += W[k] * h[j];
        out[i] = l === 2 ? v : m.activation === "tanh" ? Math.tanh(v) : Math.max(0, v);
      }
      h = out;
    });
    return m.output === "tanh" ? [Math.tanh(h[0]), Math.tanh(h[1])] : [Math.max(-1, Math.min(1, h[0])), Math.max(-1, Math.min(1, h[1]))];
  }
}

/** rl.TipFeatures: what a policy sees, from the measured tip and the reference preview. */
class TipFeatures {
  constructor(m) {
    this.e = m.e_max;
    this.dt = m.dt;
    this.leak = Math.exp(-m.dt / m.integral_tau_s);
    this.H = m.horizon;
    this.obs = new Float32Array(2 * (this.H + 1) + 10);
  }
  reset(z) {
    this.z1 = [z[0] / this.e[0], z[1] / this.e[1]];
    this.z2 = [...this.z1];
    this.integral = [0, 0];
    this.aPrev = [0, 0];
  }
  observe(z, wins) {
    const zn = [z[0] / this.e[0], z[1] / this.e[1]];
    const o = this.obs;
    for (let j = 0; j <= this.H; j++) for (let ax = 0; ax < 2; ax++) o[2 * j + ax] = wins[ax][j] / this.e[ax] - zn[ax];
    for (let ax = 0; ax < 2; ax++) this.integral[ax] = Math.max(-10, Math.min(10, this.leak * this.integral[ax] + this.dt * (wins[ax][0] / this.e[ax] - zn[ax])));
    o.set([zn[0], zn[1], zn[0] - this.z1[0], zn[1] - this.z1[1], this.z1[0] - this.z2[0], this.z1[1] - this.z2[1], ...this.integral, ...this.aPrev], 2 * (this.H + 1));
    this.z2 = this.z1;
    this.z1 = zn;
    return o;
  }
}

/** The actors of one gripper, algorithm and seed (policies.json + its .bin.gz). */
export class PolicySet {
  constructor(buffer, entry) {
    this.fingers = entry.fingers.map((m) => ({ m, actor: new Actor(buffer, m) }));
  }
}

// one episode: a plant, a controller and a task, stepped at the control period
export class Run {
  constructor(data, gripper, ctrl, twin, task, policies = null) {
    const G = data.grippers[gripper];
    this.data = data;
    this.G = G;
    this.dt = data.dt;
    this.N = data.horizon;
    this.umax = data.u_max;
    this.ctrl = ctrl;
    this.task = task;
    this.fingers = G.fingers.map((f) => ({ major: new PlantAxis(f.plant.major), minor: new PlantAxis(f.plant.minor) }));
    const spec = CONTROLLERS[ctrl];
    if (spec.model) {
      this.model = G.twins[twin].map((f) => ({ major: new TwinAxis(f.major, spec.observer, this.N), minor: new TwinAxis(f.minor, spec.observer, this.N) }));
    }
    if (ctrl.startsWith("PID")) {
      const p = G.pid;
      this.pid = { kp: p.kp, ki: p.ki, kd: p.kd, a: p.d_filter, schedule: spec.schedule, s: G.pid_schedule };
    }
    if (ctrl === "MPPI") this.mppi = G.mppi;
    if (spec.policy) {
      if (!policies) throw new Error(`${ctrl} needs its trained policies`);
      this.policy = policies.fingers.map(({ m, actor }) => ({ m, actor, feat: new TipFeatures(m) }));
    }
    this.steps = Math.round(TASKS[task].duration / this.dt);
    this.reset();
  }

  reset() {
    this.k = 0;
    for (const f of this.fingers) {
      f.major.reset();
      f.minor.reset();
    }
    if (this.model) for (const f of this.model) for (const a of [f.major, f.minor]) a.reset();
    const nl = this.fingers.length * 2;
    this.integral = new Float64Array(nl);
    this.deriv = new Float64Array(nl);
    this.ePrev = null;
    this.rand = rng(0);
    this.disturb = new Float64Array(nl);
    this.history = []; // per step: { t, tips: [[maj, min] per finger], ref: [maj, min], err }
    this.fresh = true;
    this.sq = 0;
    this.count = 0;
    this.ms = 0;
    this.done = false;
  }

  window(axis) {
    const w = new Float64Array(this.N + 1);
    for (let j = 0; j <= this.N; j++) w[j] = target(this.task, Math.min(this.k + j, this.steps) * this.dt, axis);
    return w;
  }

  tips() {
    return this.fingers.map((f) => [f.major.tip, f.minor.tip]);
  }

  // a pebble strike: a short torque pulse on the plant only
  poke(finger = 0, mag = 0.5, steps = 6) {
    this.pokeLeft = steps;
    this.pokeFinger = finger;
    this.pokeMag = mag * this.umax;
  }

  control() {
    const tips = this.tips();
    const nF = this.fingers.length;
    const u = new Float64Array(nF * 2);
    const r = [target(this.task, this.k * this.dt, 0), target(this.task, this.k * this.dt, 1)];
    if (this.pid) {
      const { a } = this.pid;
      const prev = this.ePrev;
      const e = new Float64Array(nF * 2);
      for (let f = 0; f < nF; f++) {
        for (let ax = 0; ax < 2; ax++) {
          const i = f * 2 + ax;
          const [kp, ki, kd] = this.gains(f, ax, r[ax]);
          e[i] = r[ax] - tips[f][ax];
          if (prev) this.deriv[i] = a * ((e[i] - prev[i]) / this.dt) + (1 - a) * this.deriv[i];
          const raw = kp * e[i] + this.integral[i] + kd * this.deriv[i];
          const v = Math.max(-this.umax, Math.min(this.umax, raw));
          if (v === raw) this.integral[i] += ki * e[i] * this.dt;
          u[i] = v;
        }
      }
      this.ePrev = e;
      return u;
    }
    const wins = [this.window(0), this.window(1)];
    if (this.policy) {
      this.policy.forEach(({ m, actor, feat }, f) => {
        if (this.fresh) feat.reset(tips[f]);
        const act = actor.act(feat.observe(tips[f], wins));
        feat.aPrev = act;
        u[f * 2] = m.u_scale[0] * act[0];
        u[f * 2 + 1] = m.u_scale[1] * act[1];
      });
      this.fresh = false;
      return u;
    }
    for (let f = 0; f < nF; f++) {
      const axes = [this.model[f].major, this.model[f].minor];
      axes.forEach((m, ax) => m.correct(tips[f][ax]));
      const fs = axes.map((m, ax) => Float64Array.from(m.linear(wins[ax])));
      if (this.ctrl === "MPPI") this.mppiFinger(axes, fs, u, f);
      else {
        axes.forEach((m, ax) => {
          const U = solveBoxQP(m.H, fs[ax], m.U, m.lip, this.umax);
          u[f * 2 + ax] = Math.max(-this.umax, Math.min(this.umax, U[0]));
          m.U = Float64Array.from([...U.slice(1), U[U.length - 1]]);
        });
      }
      axes.forEach((m, ax) => m.predict(u[f * 2 + ax]));
    }
    return u;
  }

  // pid.py: the gains of one loop, constant or scheduled on the reference magnitude |r|
  gains(f, ax, r) {
    const { kp, ki, kd, schedule, s } = this.pid;
    const i = f * 2 + ax;
    if (!schedule) return [kp[i], ki[i], kd[i]];
    const K = s.knots.length / 2;
    const knot = (j) => s.knots[j * 2 + ax];
    const at = (g, j) => g[j * this.fingers.length * 2 + i];
    const m = Math.abs(r);
    if (schedule === "constant") {
      let best = 0;
      for (let j = 1; j < K; j++) if (Math.abs(knot(j) - m) < Math.abs(knot(best) - m)) best = j;
      return [at(s.kp, best), at(s.ki, best), at(s.kd, best)];
    }
    const c = Math.min(Math.max(m, knot(0)), knot(K - 1));
    let j = 0;
    while (j < K - 2 && knot(j + 1) <= c) j++;
    const w = (c - knot(j)) / (knot(j + 1) - knot(j));
    return [s.kp, s.ki, s.kd].map((g) => (1 - w) * at(g, j) + w * at(g, j + 1));
  }

  // mppi.py for one finger: K perturbed plans scored with the condensed cost of both axes
  mppiFinger(axes, fs, u, f) {
    const { samples: K, sigma, temperature, beta } = this.mppi;
    const N = this.N;
    const plans = axes.map((m) => m.U);
    const Us = [new Float64Array(K * N), new Float64Array(K * N)];
    const J = new Float64Array(K);
    const tmp = new Float64Array(N);
    const sb = Math.sqrt(1 - beta * beta);
    for (let k = 0; k < K; k++) {
      for (let ax = 0; ax < 2; ax++) {
        let e = 0;
        const off = k * N;
        for (let j = 0; j < N; j++) {
          e = k === 0 ? 0 : j === 0 ? this.rand() : beta * e + sb * this.rand();
          Us[ax][off + j] = Math.max(-this.umax, Math.min(this.umax, plans[ax][j] + sigma[ax] * e));
        }
        const Uk = Us[ax].subarray(off, off + N);
        matvec(axes[ax].H, Uk, tmp, N, N);
        let c = 0;
        for (let j = 0; j < N; j++) c += Uk[j] * (tmp[j] + fs[ax][j]);
        J[k] += c;
      }
    }
    let jmin = Infinity;
    for (let k = 0; k < K; k++) if (J[k] < jmin) jmin = J[k];
    const w = new Float64Array(K);
    let ws = 0;
    for (let k = 0; k < K; k++) ws += w[k] = Math.exp(-(J[k] - jmin) / temperature);
    for (let ax = 0; ax < 2; ax++) {
      const plan = new Float64Array(N);
      for (let k = 0; k < K; k++) {
        const wk = w[k] / ws;
        if (wk < 1e-12) continue;
        for (let j = 0; j < N; j++) plan[j] += wk * Us[ax][k * N + j];
      }
      u[f * 2 + ax] = Math.max(-this.umax, Math.min(this.umax, plan[0]));
      axes[ax].U = Float64Array.from([...plan.slice(1), plan[N - 1]]);
    }
  }

  step() {
    if (this.done) return;
    const t0 = performance.now();
    const u = this.control();
    this.ms += performance.now() - t0;
    this.fingers.forEach((f, i) => {
      let dm = 0;
      if (this.pokeLeft > 0 && i === this.pokeFinger) dm = this.pokeMag;
      f.major.step(u[i * 2] + dm);
      f.minor.step(u[i * 2 + 1] + (dm ? -0.6 * dm : 0));
    });
    if (this.pokeLeft > 0) this.pokeLeft--;
    this.k++;
    const tips = this.tips();
    const r = [target(this.task, this.k * this.dt, 0), target(this.task, this.k * this.dt, 1)];
    let e2 = 0;
    for (const tp of tips) e2 += (tp[0] - r[0]) ** 2 + (tp[1] - r[1]) ** 2;
    this.sq += e2;
    this.count += tips.length; // metrics.py: RMS of the Euclidean tip error over steps and fingers
    this.history.push({ t: this.k * this.dt, tips, ref: r, err: Math.sqrt(e2 / tips.length) });
    if (this.k >= this.steps) this.done = true;
  }

  // RMSE so far, and the steady-state error over the last second of a step task (mm)
  metrics() {
    const rmse = this.count ? Math.sqrt(this.sq / this.count) * 1e3 : 0;
    let steady = null;
    if (this.task === "step" && this.k * this.dt >= TASKS.step.duration - 1e-9) {
      const last = this.history.slice(-Math.round(1 / this.dt));
      let s = 0;
      let c = 0;
      for (const h of last) for (const tp of h.tips) {
        s += Math.hypot(tp[0] - h.ref[0], tp[1] - h.ref[1]);
        c++;
      }
      steady = (s / c) * 1e3;
    }
    return { rmse, steady, msPerStep: this.k ? this.ms / this.k : 0 };
  }

  refAt(k) {
    return [target(this.task, k * this.dt, 0), target(this.task, k * this.dt, 1)];
  }

  // node positions of a finger in the world, bending scaled by `ex` for the eye
  backbone(fi, ex) {
    const geo = this.G.fingers[fi];
    const { major, minor } = this.fingers[fi];
    const a = (geo.yaw_deg * Math.PI) / 180;
    const c = Math.cos(a);
    const s = Math.sin(a);
    const pts = [];
    for (let i = 0; i < major.n; i++) {
      const lx = ex * minor.x[i];
      const ly = ex * major.x[i];
      pts.push([geo.position[0] + c * lx - s * ly, geo.position[1] + s * lx + c * ly, geo.position[2] + geo.z[i]]);
    }
    return pts;
  }
}

// ---------------------------------------------------------------- the benchmark, as recorded on the SoMo plant
/** One recorded run (bench.json + bench_<gripper>.bin.gz): the same interface as Run. */
export class Replay {
  constructor(index, buffer, data, gripper, key, task) {
    const G = index.grippers[gripper];
    const T = G.tasks[task];
    this.G = data.grippers[gripper];
    this.dt = index.dt;
    this.unit = index.tip_unit;
    this.steps = T.steps - 1;
    this.nF = this.G.fingers.length;
    this.ref = new Int16Array(buffer, T.ref, T.steps * 2);
    this.tip = new Int16Array(buffer, T.tips[key], T.steps * this.nF * 2);
    this.score = G.scores[key][task];
    this.task = task;
    this.recorded = true;
    this.reset();
  }
  reset() {
    this.k = 0;
    this.sq = 0;
    this.count = 0;
    this.history = [];
    this.done = false;
  }
  refAt(k) {
    const i = Math.min(k, this.steps) * 2;
    return [this.ref[i] * this.unit, this.ref[i + 1] * this.unit];
  }
  tipsAt(k) {
    const o = Math.min(k, this.steps) * this.nF * 2;
    return Array.from({ length: this.nF }, (_, f) => [this.tip[o + f * 2] * this.unit, this.tip[o + f * 2 + 1] * this.unit]);
  }
  tips() {
    return this.tipsAt(this.k);
  }
  step() {
    if (this.done) return;
    this.k++;
    const tips = this.tips();
    const r = this.refAt(this.k);
    let e2 = 0;
    for (const tp of tips) e2 += (tp[0] - r[0]) ** 2 + (tp[1] - r[1]) ** 2;
    this.sq += e2;
    this.count += tips.length;
    this.history.push({ t: this.k * this.dt, tips, ref: r, err: Math.sqrt(e2 / tips.length) });
    if (this.k >= this.steps) this.done = true;
  }
  poke() {}
  metrics() {
    return { rmse: this.count ? Math.sqrt(this.sq / this.count) * 1e3 : 0, steady: this.done ? this.score.sse_mm : null, msPerStep: this.score.compute_ms };
  }
  // the whole finger from its recorded tip, along the finger's static deflection shape
  backbone(fi, ex) {
    const geo = this.G.fingers[fi];
    const [maj, min] = this.tips()[fi];
    const a = (geo.yaw_deg * Math.PI) / 180;
    const c = Math.cos(a);
    const s = Math.sin(a);
    return geo.z.map((z, i) => {
      const lx = ex * min * geo.shape.minor[i];
      const ly = ex * maj * geo.shape.major[i];
      return [geo.position[0] + c * lx - s * ly, geo.position[1] + s * lx + c * ly, geo.position[2] + z];
    });
  }
}
