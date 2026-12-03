#!/usr/bin/env python
"""Train PPO / SAC policies on a gripper twin (one policy per distinct finger).

    python scripts/train_rl.py --gripper homo --twin vision_classic --algo PPO --seed 0

Each finger with a distinct twin gets its own policy (the homogeneous gripper needs one, the
heterogeneous gripper three). Policies are written to
``<root>/<gripper>/<twin>/<algo>/seed<seed>/f<k>/{model.zip, normalize.pkl, policy.json}`` and
picked up by ``scripts/benchmark.py`` through the ``rl`` block of ``configs/benchmark.yaml``.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from softtwinbench.control.build import load_config, load_twin
from softtwinbench.control.rl import ALGORITHMS, policy_dirs_for, train

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gripper", choices=("homo", "hetero"), required=True)
    ap.add_argument("--twin", default="vision_classic", help="twin the policy is trained on")
    ap.add_argument("--algo", choices=ALGORITHMS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment steps per policy")
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--finger", type=int, default=None, help="train this finger's policy only")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "benchmark.yaml")
    ap.add_argument("--twins", type=Path, default=ROOT / "twins")
    ap.add_argument("--root", type=Path, default=None, help="policy directory (default: rl.root)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    rl = cfg["rl"]
    steps = args.steps or int(rl["steps"][args.algo])
    twin = load_twin(args.twins, args.gripper, args.twin)
    dirs = policy_dirs_for(twin, args.root or ROOT / rl["root"], args.gripper, args.twin, args.algo, args.seed)
    todo = sorted({int(d.name[1:]) for d in dirs})
    if args.finger is not None:
        if args.finger not in todo:
            raise SystemExit(f"finger {args.finger} shares the policy of another finger; train one of {todo}")
        todo = [args.finger]
    for k in todo:
        t0 = time.time()
        out = train(twin.fingers[k], args.algo, dirs[k], steps, seed=args.seed, n_envs=args.n_envs,
                    dt=cfg["dt"], horizon=int(rl["horizon"]), lam=float(rl["lam"]),
                    rate=float(rl["rate"]), gain_spread=float(rl["gain_spread"]))
        print(f"{args.gripper} f{k} {args.algo} seed {args.seed}: {steps} steps in {time.time() - t0:.0f} s "
              f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
