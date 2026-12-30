"""Is it the twin, or is it the weights that came with it? Every twin with the weights of every other twin.

In the benchmark each predictor twin brings its own weights, tuned with the same protocol (``scripts/tune_mpc.py``). That
is fair, but two things change at once: the model and the settings. Here they are taken apart, for offset-free MPC on the
simulated gripper:

* ``swap``: the three twins, each with the weights tuned for each of the three (nine pairs; the diagonal is the benchmark);
* ``sweep``: the three twins over a range of observer gains ``q_d``, with one input weight ``lam`` for all of them.

    python scripts/swap_weights.py --jobs 12 --out results/weights          # both grippers, all four tasks; CPU only

Writes ``<out>/weights.json``: one row per gripper, twin, weights and task, with every score of the benchmark.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from softtwinbench.control.build import load_config, load_twin, make_controller, make_plant, merge
from softtwinbench.control.evaluate import run
from softtwinbench.control.metrics import score
from softtwinbench.control.tasks import make_task

ROOT = Path(__file__).resolve().parents[1]
CONTROLLER = "MPC-OF"
Q_D = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]        # the tuned gains lie between 0.036 and 0.69


def one(job: dict) -> list[dict]:
    """One twin with one set of weights, on every task."""
    cfg = load_config(ROOT / "configs" / "benchmark.yaml")
    plant_name, gripper, twin, weights = job["plant"], job["gripper"], job["twin"], job["weights"]
    cfg = merge(cfg, {"tuned": {plant_name: {gripper: {"twins": {twin: {"mpc": weights}}}}}})
    plant, rows = make_plant(plant_name, gripper, cfg, ROOT / "twins"), []
    try:
        controller = make_controller(CONTROLLER, cfg, plant_name, gripper, load_twin(ROOT / "twins", gripper, twin))
        for task in job["tasks"]:
            result = score(run(plant, controller, make_task(task, cfg["dt"], len(plant.fingers))))
            rows.append({k: v for k, v in job.items() if k != "tasks"} | {"task": task} | result)
    finally:
        if hasattr(plant, "close"):
            plant.close()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plant", default="somo", choices=["twin", "somo"])
    ap.add_argument("--grippers", nargs="+", default=["homo", "hetero"], choices=["homo", "hetero"])
    ap.add_argument("--tasks", nargs="+", help="subset of the benchmark's tasks")
    ap.add_argument("--tuned", type=Path, default=ROOT / "configs" / "tuned")
    ap.add_argument("--lam", type=float, default=1.0, help="input weight of the sweep, the same for every twin")
    ap.add_argument("--what", nargs="+", default=["swap", "sweep"], choices=["swap", "sweep"])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "weights")
    args = ap.parse_args()

    cfg = load_config(ROOT / "configs" / "benchmark.yaml")
    base = {"plant": args.plant, "tasks": args.tasks or cfg["tasks"]}
    jobs = []
    for gripper in args.grippers:
        tuned = {twin: load_config(args.tuned / f"{CONTROLLER}_{twin}_{args.plant}_{gripper}.yaml")
                 ["tuned"][args.plant][gripper]["twins"][twin]["mpc"] for twin in cfg["twins"]}
        for twin in cfg["twins"]:
            if "swap" in args.what:
                jobs += [base | {"what": "swap", "gripper": gripper, "twin": twin, "weights_of": owner, "weights": w}
                         for owner, w in tuned.items()]
            if "sweep" in args.what:
                jobs += [base | {"what": "sweep", "gripper": gripper, "twin": twin, "weights": {"lam": args.lam, "q_d": q}}
                         for q in Q_D]
    began, rows = time.time(), []
    with ProcessPoolExecutor(args.jobs) as pool:
        waiting = {pool.submit(one, job): job for job in jobs}
        for done, future in enumerate(as_completed(waiting), 1):
            job, result = waiting[future], future.result()
            rows += result
            mean = sum(r["rmse_mm"] for r in result) / len(result)
            weights = job.get("weights_of") or f"q_d {job['weights']['q_d']:g}"
            print(f"[{done}/{len(jobs)}  {time.time() - began:4.0f} s] {job['what']:5s} {job['gripper']:6s} {job['twin']:14s} "
                  f"weights {weights:14s} mean RMSE {mean:8.3f} mm", flush=True)
    rows.sort(key=lambda r: (r["what"], r["gripper"], r["twin"], r.get("weights_of", ""), r["weights"]["q_d"], r["task"]))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "weights.json").write_text(json.dumps({"controller": CONTROLLER, "plant": args.plant, "rows": rows}, indent=1) + "\n")
    print(f"wrote {args.out / 'weights.json'}")


if __name__ == "__main__":
    main()
