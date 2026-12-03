"""Tune the PID baselines on a plant: fixed gains and the gain schedule.

Every finger and axis is an independent loop, tuned on its own step with the protocol of
``softtwinbench.control.tuning``. The sign of the gains is the sign of the measured DC gain ``g``.
The seed is ``kp = 4 / |g|``, ``ki = kp / 20``, ``kd = kp / 200``, with the loop gain halved
until the closed loop is feasible; ``(kp, ki, kd)`` are then searched by coordinate descent in the
box ``kp in [0.02, 20] kp0``, ``ki in [0, 200] ki0``, ``kd in [0, 50] kd0``. The fixed PID is tuned
at the task amplitude, the gain schedule at every knot amplitude (``pid.knots_mm``).

    python scripts/tune_pid.py --plant somo --gripper homo --jobs 6 --out results/tuning

writes ``<out>/pid_<plant>_<gripper>.yaml``; pass it to ``scripts/benchmark.py --config``. The step
problems (one per axis and amplitude) are independent; ``--jobs`` solves them in parallel processes,
each with its own plant, with the same result as a serial run.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from softtwinbench.control.build import load_config, make_plant
from softtwinbench.control.evaluate import run
from softtwinbench.control.pid import PID
from softtwinbench.control.tasks import AMPLITUDE
from softtwinbench.control.tuning import axis_step, coordinate_descent, dc_gain, step_cost

ROOT = Path(__file__).resolve().parents[1]
AXES = ("major", "minor")


def tune_loops(plant, axis: int, amplitude: float, g: np.ndarray, d_filter: float, max_iter: int,
               tag: str = ""):
    """Gains ``(F, 3)`` (signed kp, ki, kd) and costs ``(F,)`` for every finger on one axis."""
    nf, sign = len(plant.fingers), np.sign(g)
    task = axis_step(axis, amplitude, plant.dt, nf)
    lo = hi = None

    def cost(mag: np.ndarray) -> np.ndarray:
        K = np.zeros((3, nf, 2))
        K[:, :, axis] = (sign[:, None] * mag).T
        c = step_cost(run(plant, PID(*K, d_filter=d_filter), task), axis)
        return np.where(np.all((mag >= lo) & (mag <= hi), axis=1), c, np.inf)

    target = np.full(nf, 4.0)
    for _ in range(14):
        kp0 = target / np.abs(g)
        seed = np.stack([kp0, kp0 / 20.0, kp0 / 200.0], axis=1)
        lo, hi = seed * [0.02, 0.0, 0.0], seed * [20.0, 200.0, 50.0]
        bad = ~np.isfinite(cost(seed))
        if not bad.any():
            break
        target[bad] *= 0.5
    else:
        raise RuntimeError(f"{AXES[axis]}: no feasible seed")

    def log(it, x, best):
        print(f"{tag}    iter {it:2d}  J = {np.array2string(best, precision=5)}", flush=True)

    best, J = coordinate_descent(cost, seed, 0.5 * seed, 1e-3 * seed.sum(axis=1), max_iter, log)
    return sign[:, None] * best, J


def solve(plant_kind: str, gripper: str, config: list, axis: int, amplitude: float, g: np.ndarray,
          max_iter: int):
    """One step problem on a fresh plant (a worker process)."""
    cfg = load_config(*config)
    plant = make_plant(plant_kind, gripper, cfg, ROOT / "twins")
    tag = f"[{AXES[axis]} {1e3 * amplitude:g} mm]"
    print(f"{tag} start", flush=True)
    try:
        return tune_loops(plant, axis, amplitude, g, cfg["pid"]["d_filter"], max_iter, tag)
    finally:
        if hasattr(plant, "close"):
            plant.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plant", default="twin", choices=["twin", "somo"])
    ap.add_argument("--gripper", default="homo", choices=["homo", "hetero"])
    ap.add_argument("--config", nargs="+", default=[ROOT / "configs" / "benchmark.yaml"])
    ap.add_argument("--max-iter", type=int, default=40)
    ap.add_argument("--no-schedule", action="store_true", help="tune the fixed PID only")
    ap.add_argument("--jobs", type=int, default=1, help="step problems solved in parallel")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "tuning")
    args = ap.parse_args()

    config = [str(c) for c in args.config]
    cfg = load_config(*config)
    knots = 1e-3 * np.asarray(cfg["pid"]["knots_mm"], float)           # (K, 2)
    plant = make_plant(args.plant, args.gripper, cfg, ROOT / "twins")
    gains_dc, info = {}, {}
    try:
        for axis in (0, 1):
            gains_dc[axis] = g = dc_gain(plant, axis)
            info[AXES[axis]] = {"dc_gain_m_per_nm": g.tolist()}
            print(f"[{AXES[axis]}] DC gain per finger: {np.array2string(g, precision=5)} m/Nm", flush=True)
    finally:
        if hasattr(plant, "close"):
            plant.close()
    problems = []                                                      # unique (axis, amplitude)
    for axis in (0, 1):
        for a in [AMPLITUDE[axis]] + ([] if args.no_schedule else list(knots[:, axis])):
            if (axis, round(float(a), 9)) not in [(ax, round(float(b), 9)) for ax, b in problems]:
                problems.append((axis, float(a)))
    with ProcessPoolExecutor(max(1, args.jobs)) as pool:
        futures = [pool.submit(solve, args.plant, args.gripper, config, axis, a, gains_dc[axis], args.max_iter)
                   for axis, a in problems]
        cache = {(axis, round(a, 9)): f.result() for (axis, a), f in zip(problems, futures)}
    for (axis, a), (_, J) in cache.items():
        info[AXES[axis]][f"cost_{1e3 * a:g}mm"] = J.tolist()

    def gains(amplitude_per_axis) -> dict:               # {kp, ki, kd} each (F, 2)
        G = np.stack([cache[(ax, round(float(a), 9))][0] for ax, a in enumerate(amplitude_per_axis)], axis=-1)
        return {k: G[:, i].tolist() for i, k in enumerate(("kp", "ki", "kd"))}

    result = {"pid": gains(AMPLITUDE)}
    if not args.no_schedule:
        per_knot = [gains(k) for k in knots]
        result["pid_schedule"] = {"knots_mm": (1e3 * knots).tolist(),
                                  **{k: [g[k] for g in per_knot] for k in ("kp", "ki", "kd")}}
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"pid_{args.plant}_{args.gripper}"
    stem.with_suffix(".yaml").write_text(yaml.safe_dump({"tuned": {args.plant: {args.gripper: result}}},
                                                       default_flow_style=None, sort_keys=False))
    stem.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"wrote {stem}.yaml")


if __name__ == "__main__":
    main()
