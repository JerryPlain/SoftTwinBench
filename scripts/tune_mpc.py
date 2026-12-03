"""Tune the weights of a twin-based controller on a plant, for one predictor twin.

Same protocol as the PID (``softtwinbench.control.tuning``): both axis steps, the Khan cost summed
over fingers and axes, saturated rollouts rejected, coordinate descent, here in ``log10`` of the
parameters. Every predictor twin is tuned separately with the same protocol and budget, as the
PID is: the twin itself stays as identified, only the controller weights adapt to the plant. (A
weight set shared by all twins would be tuned for one of them; with a 2x gain error, the
disturbance observer that suits the oracle twin destabilises a vision twin.) Parameters are names
from the ``mpc`` or ``mppi`` block of the configuration; list-valued ones are tuned per entry.
MPPI shares the cost and observer of the ``mpc`` block, so tune MPC-OF first and pass its file:

    python scripts/tune_mpc.py --plant somo --gripper hetero --twin vision_classic \
        --controller MPC-OF --params lam q_d
    python scripts/tune_mpc.py --plant somo --gripper hetero --twin vision_classic \
        --controller MPPI --params temperature sigma \
        --config configs/benchmark.yaml results/tuning/MPC-OF_vision_classic_somo_hetero.yaml

writes ``<out>/<controller>_<twin>_<plant>_<gripper>.yaml`` (under ``tuned.<plant>.<gripper>.twins.
<twin>``); pass it to ``scripts/benchmark.py --config``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from softtwinbench.control.build import load_config, load_twin, make_controller, make_plant, merge
from softtwinbench.control.evaluate import run
from softtwinbench.control.tuning import axis_step, coordinate_descent, step_cost

ROOT = Path(__file__).resolve().parents[1]
LOG10_RANGE = 4.0        # each parameter stays within 10^(+-4) of its initial value


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plant", default="twin", choices=["twin", "somo"])
    ap.add_argument("--gripper", default="homo", choices=["homo", "hetero"])
    ap.add_argument("--config", nargs="+", default=[ROOT / "configs" / "benchmark.yaml"])
    ap.add_argument("--controller", default="MPC-OF")
    ap.add_argument("--twin", default="oracle")
    ap.add_argument("--params", nargs="+", default=["lam", "q_d"])
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "tuning")
    args = ap.parse_args()

    cfg = load_config(*args.config)
    blocks = {p: next(b for b in ("mppi", "mpc") if p in cfg[b]) for p in args.params}
    init = {p: np.atleast_1d(np.asarray(cfg[blocks[p]][p], float)) for p in args.params}
    sizes = [len(init[p]) for p in args.params]
    z0 = np.log10(np.concatenate([init[p] for p in args.params]))

    def unpack(z: np.ndarray) -> dict:
        values, i = {}, 0
        for p, n in zip(args.params, sizes):
            v = (10.0 ** z[i:i + n]).tolist()
            values.setdefault(blocks[p], {})[p] = v if np.ndim(cfg[blocks[p]][p]) else v[0]
            i += n
        return values

    twin = load_twin(ROOT / "twins", args.gripper, args.twin)
    plant = make_plant(args.plant, args.gripper, cfg, ROOT / "twins")
    tasks = [axis_step(axis, None, plant.dt, len(plant.fingers)) for axis in (0, 1)]

    def cost(z: np.ndarray) -> np.ndarray:
        z = z[0]
        if np.any(np.abs(z - z0) > LOG10_RANGE):
            return np.array([np.inf])
        trial = merge(cfg, {"tuned": {args.plant: {args.gripper: {"twins": {args.twin: unpack(z)}}}}})
        c = make_controller(args.controller, trial, args.plant, args.gripper, twin)
        return np.array([sum(step_cost(run(plant, c, task), axis).sum() for axis, task in enumerate(tasks))])

    def log(it, z, best):
        print(f"  iter {it:2d}  J = {best[0]:.6g}  {unpack(z[0])}", flush=True)

    try:
        z, J = coordinate_descent(cost, z0[None], np.full((1, len(z0)), 0.5), 0.01 * len(z0), args.max_iter, log)
    finally:
        if hasattr(plant, "close"):
            plant.close()
    tuned = unpack(z[0])
    print(f"J = {J[0]:.6g}  {tuned}")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.controller}_{args.twin}_{args.plant}_{args.gripper}.yaml"
    path.write_text(yaml.safe_dump({"tuned": {args.plant: {args.gripper: {"twins": {args.twin: tuned}}}}},
                                   default_flow_style=None, sort_keys=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
