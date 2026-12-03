"""Generate simulated datasets listed in configs/datasets.yaml.

    python scripts/generate_dataset.py homo_f0_mt2_major          # one dataset -> data/homo_f0_mt2_major/
    python scripts/generate_dataset.py identification holdout     # whole groups
    python scripts/generate_dataset.py all --jobs 8               # everything, 8 in parallel
    python scripts/generate_dataset.py --list

Rendering the cameras dominates the run time (minutes per identification dataset); ``--no-frames``
writes keypoints, inputs and ground truth only. ``--steps`` shortens a run for smoke tests; the
chirp then sweeps faster, so the result is a different recording.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from softtwinbench.sim.excitation import Excitation
from softtwinbench.sim.generator import generate
from softtwinbench.sim.gripper import CONFIGS

EXCITATION_KEYS = ("signal", "mode", "max_torque", "axis_gains", "chirp_f0", "chirp_f1", "freq", "seed")
RUN_KEYS = ("gripper", "steps", "record_every", "markers", "frames")


def load_datasets(path: Path) -> dict[str, dict[str, dict]]:
    """``{group: {dataset name: generator arguments}}``."""
    cfg = yaml.safe_load(path.read_text())
    groups = {g: d for g, d in cfg.items() if g != "templates"}
    for datasets in groups.values():
        for name, spec in datasets.items():
            unknown = set(spec) - set(EXCITATION_KEYS) - set(RUN_KEYS)
            if unknown:
                raise ValueError(f"{name}: unknown generator arguments {sorted(unknown)}")
    return groups


def run(job: tuple) -> str:
    name, spec, out, steps, frames = job
    start = time.time()
    excitation = Excitation(**{k: spec[k] for k in EXCITATION_KEYS if k in spec})
    generate(spec["gripper"], excitation, steps or spec["steps"], out, record_every=spec["record_every"],
             frames=frames and spec["frames"], markers=spec["markers"])
    return f"{name} -> {out} ({time.time() - start:.0f} s)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="dataset names, group names, or 'all'")
    parser.add_argument("--config", type=Path, default=CONFIGS / "datasets.yaml")
    parser.add_argument("--data-root", type=Path, default=CONFIGS.parent / "data")
    parser.add_argument("--list", action="store_true", help="list the datasets and exit")
    parser.add_argument("--no-frames", action="store_true", help="skip camera rendering")
    parser.add_argument("--steps", type=int, help="override the number of simulation steps")
    parser.add_argument("--jobs", type=int, default=1, help="datasets generated in parallel")
    args = parser.parse_args()

    groups = load_datasets(args.config)
    datasets = {name: spec for group in groups.values() for name, spec in group.items()}
    if args.list or not args.names:
        for group, members in groups.items():
            print(f"{group}: {' '.join(members)}")
        return
    selected = []
    for name in args.names:
        if name == "all":
            selected += list(datasets)
        elif name in groups:
            selected += list(groups[name])
        elif name in datasets:
            selected.append(name)
        else:
            parser.error(f"unknown dataset or group {name!r} (see --list)")
    jobs = [(n, datasets[n], args.data_root / n, args.steps, not args.no_frames) for n in dict.fromkeys(selected)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for line in pool.map(run, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
