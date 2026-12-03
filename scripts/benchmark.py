"""Run the controller benchmark on a plant and save traces and scores.

    python scripts/benchmark.py --plant twin --gripper homo --out results/benchmark
    python scripts/benchmark.py --plant somo --gripper hetero --out results/benchmark

Tuned weights are read from ``--tuned`` (default ``configs/tuned``): every
``*_<plant>_<gripper>.yaml`` there, as written by ``scripts/tune_pid.py`` and ``scripts/tune_mpc.py``,
is merged after ``--config``.

Every configured controller runs every task once (twin-based controllers once per predictor
twin, labelled ``<controller>/<twin>``). Per task, ``<out>/<plant>_<gripper>_<task>.npz`` holds
``t``, ``ref`` and, per label, ``<label>/tip``, ``<label>/u`` and ``<label>/compute_s``;
``<out>/<plant>_<gripper>_metrics.json`` holds every score.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from softtwinbench.control.build import load_config, make_controllers, make_plant
from softtwinbench.control.evaluate import run
from softtwinbench.control.metrics import score
from softtwinbench.control.tasks import make_task

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plant", default="twin", choices=["twin", "somo"])
    ap.add_argument("--gripper", default="homo", choices=["homo", "hetero"])
    ap.add_argument("--config", nargs="+", default=[ROOT / "configs" / "benchmark.yaml"],
                    help="configuration files, merged in order (later ones override)")
    ap.add_argument("--tasks", nargs="+", help="subset of the configured tasks")
    ap.add_argument("--controllers", nargs="+", help="subset of the configured controller labels")
    ap.add_argument("--tuned", type=Path, default=ROOT / "configs" / "tuned",
                    help="directory of tuned weights (*_<plant>_<gripper>.yaml)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "benchmark")
    args = ap.parse_args()

    tuned = sorted(args.tuned.glob(f"*_{args.plant}_{args.gripper}.yaml")) if args.tuned.is_dir() else []
    cfg = load_config(*args.config, *tuned)
    tasks = args.tasks or cfg["tasks"]
    stem = f"{args.plant}_{args.gripper}"
    plant = make_plant(args.plant, args.gripper, cfg, ROOT / "twins")
    metrics: dict[str, dict] = {}
    try:
        controllers = make_controllers(cfg, args.plant, args.gripper, ROOT / "twins", args.controllers,
                                       policy_root=ROOT / cfg["rl"]["root"] if "rl" in cfg else None)
        args.out.mkdir(parents=True, exist_ok=True)
        for name in tasks:
            task = make_task(name, cfg["dt"], len(plant.fingers))
            arrays = {"t": task.t, "ref": task.ref}
            metrics[name] = {}
            for label, controller in controllers.items():
                r = run(plant, controller, task)
                metrics[name][label] = s = score(r)
                arrays.update({f"{label}/tip": r.tip, f"{label}/u": r.u, f"{label}/compute_s": r.compute_s})
                print(f"{stem}  {name:<13} {label:<24} RMSE {s['rmse_mm']:8.3f} mm  "
                      f"SSE {s['sse_mm']:8.3f} mm  {s['compute_ms']:6.2f} ms/step", flush=True)
            np.savez_compressed(args.out / f"{stem}_{name}.npz", **arrays)
    finally:
        if hasattr(plant, "close"):
            plant.close()

    (args.out / f"{stem}_metrics.json").write_text(json.dumps(
        {"plant": args.plant, "gripper": args.gripper, "dt": cfg["dt"], "twins": cfg["twins"],
         "metrics": metrics}, indent=1) + "\n")
    labels = list(next(iter(metrics.values())))
    print(f"\nRMSE (mm), {stem}\n{'':<24}" + "".join(f"{t:>14}" for t in tasks))
    for label in labels:
        print(f"{label:<24}" + "".join(f"{metrics[t][label]['rmse_mm']:>14.3f}" for t in tasks))


if __name__ == "__main__":
    main()
