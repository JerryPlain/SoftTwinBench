/* The twin or the settings? Offset-free MPC with the same settings for all three twins (lines), and with the settings that
   were tuned for each twin (dots), from scripts/swap_weights.py. */
import { lineChart } from "./chart.js?v=0e323163ae";

const TWINS = { oracle: ["fitted to the true motion", "#ffffff"], vision_classic: ["from colour markers", "var(--gold)"], vision_fm: ["from point tracks", "var(--ours)"] };
const PID = { homo: 2.74, hetero: 3.48 };
const host = document.getElementById("weightsChart");
const seg = document.getElementById("weightsGripper");
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;

const rows = (await fetch("demo/data/weights.json").then((r) => r.json())).rows;
const error = (gripper, twin, what) => mean(rows.filter((r) => r.gripper === gripper && r.twin === twin && what(r)).map((r) => r.rmse_mm));
const gains = [...new Set(rows.filter((r) => r.what === "sweep").map((r) => r.weights.q_d))].sort((a, b) => a - b);

const spec = (gripper) => ({
  label: "Mean tip error of offset-free MPC over the speed of its observer, one line per twin. The lines lie close together; the settings tuned for each twin lie far apart.",
  x: { log: true, from: 0.0028, to: 3.6, ticks: [[0.01, "0.01"], [0.1, "0.1"], [1, "1"]], title: "how fast the observer corrects: slow on the left, fast on the right", short: "observer: slow on the left, fast on the right" },
  y: { log: true, from: 0.5, to: 6.2, ticks: [[0.5, "0.5"], [1, "1"], [2, "2"], [4, "4"]], text: (v) => `${v.toFixed(2)} mm` },
  start: 1,
  lines: Object.entries(TWINS).map(([twin, [name, color]]) => ({ name, color, points: gains.map((q) => [q, error(gripper, twin, (r) => r.what === "sweep" && r.weights.q_d === q)]) })),
  flat: [{ name: "PID, no twin", color: "var(--other)", y: PID[gripper] }],
  dots: Object.entries(TWINS).map(([twin, [, color]]) => ({ color, x: rows.find((r) => r.what === "swap" && r.gripper === gripper && r.twin === twin && r.weights_of === twin).weights.q_d, y: error(gripper, twin, (r) => r.what === "swap" && r.weights_of === twin) })),
});
const draw = lineChart(host, spec("homo"));
seg.onclick = ({ target }) => {
  const button = target.closest("button");
  if (!button) return;
  for (const b of seg.children) b.classList.toggle("is-on", b === button);
  draw(spec(button.dataset.gripper));
};
