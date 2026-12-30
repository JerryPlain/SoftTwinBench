"""Figure of ``scripts/swap_weights.py``: how much of the tracking error is the twin, and how much the controller's weights?

    python scripts/plot_weights.py docs/demo/data/weights.json --benchmark results/benchmark --out docs/assets

One panel per gripper: the tip error of offset-free MPC over the observer gain, one line per twin, all with the same input
weight; the ringed markers are the twins with the weights tuned for each of them, as in the benchmark. Also prints the
table of every twin with every other twin's weights.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from softtwinbench.control.build import load_config
from softtwinbench.viz.style import C, figure, save

ROOT = Path(__file__).resolve().parents[1]
TWINS = {"oracle": ("true motion", C["dark"], "o"), "vision_classic": ("colour markers", C["yellow"], "s"),
         "vision_fm": ("CoTracker3", C["ours"], "^")}
GRIPPERS = {"homo": "homogeneous gripper", "hetero": "heterogeneous gripper"}


def mean_error(rows: list[dict], **which) -> float:
    """Mean tip RMSE (mm) over the tasks of the rows with these values."""
    values = [r["rmse_mm"] for r in rows if all(r.get(k) == v for k, v in which.items())]
    if not values:
        raise ValueError(f"no rows with {which}")
    return float(np.mean(values))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows", type=Path, nargs="?", default=ROOT / "docs" / "demo" / "data" / "weights.json")
    ap.add_argument("--benchmark", type=Path, help="output of scripts/benchmark.py, for the line of the PID")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "assets")
    args = ap.parse_args()
    rows = json.loads(args.rows.read_text())["rows"]
    swap, sweep = ([r for r in rows if r["what"] == what] for what in ("swap", "sweep"))

    fig, axes = figure(ncols=2, width="text", height=2.25, sharey=True)
    for k, (ax, gripper) in enumerate(zip(axes, GRIPPERS)):
        print(f"{GRIPPERS[gripper]}: mean RMSE in mm; one row per twin, one column per set of weights")
        for twin, (name, color, marker) in TWINS.items():
            line = [mean_error(swap, gripper=gripper, twin=twin, weights_of=owner) for owner in TWINS]
            print(f"  {name:15s}" + "".join(f"{v:7.2f}" for v in line))
            gains = sorted({r["weights"]["q_d"] for r in sweep})
            ax.plot(gains, [np.mean([r["rmse_mm"] for r in sweep if r["gripper"] == gripper and r["twin"] == twin
                                     and r["weights"]["q_d"] == q]) for q in gains], color=color, lw=1.2, label=name)
            tuned = next(r["weights"]["q_d"] for r in swap if r["gripper"] == gripper and r["twin"] == twin and r["weights_of"] == twin)
            ax.plot(tuned, mean_error(swap, gripper=gripper, twin=twin, weights_of=twin), ls="none", marker=marker, ms=6.5,
                    color=color, markeredgecolor="white", markeredgewidth=0.8, zorder=5)
        if args.benchmark:
            metrics = json.loads((args.benchmark / f"somo_{gripper}_metrics.json").read_text())["metrics"]
            pid = float(np.mean([metrics[task]["PID"]["rmse_mm"] for task in metrics]))
            ax.axhline(pid, color=C["red"], lw=0.9, ls=(0, (4, 2)), label="PID, no twin")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_yticks([0.6, 1, 2, 4], ["0.6", "1", "2", "4"])
        ax.minorticks_off()
        ax.set_xlabel(r"observer gain $q_d$ (small: slow, large: fast)")
        ax.set_title(f"({'ab'[k]}) {GRIPPERS[gripper]}", loc="left")
    axes[0].set_ylabel("mean tip RMSE (mm)")
    handles, labels = axes[0].get_legend_handles_labels()
    dots = [axes[0].plot([], [], ls="none", marker="o", ms=6.5, color=C["grey"], markeredgecolor="white")[0]]
    fig.legend(handles + dots, labels + ["each twin with its own tuned weights"], ncol=5, loc="outside lower center", columnspacing=1.4)
    save(fig, args.out / "weights")
    cfg = load_config(ROOT / "configs" / "benchmark.yaml")
    print(f"wrote {args.out / 'weights.png'} (lines: input weight {next(r['weights']['lam'] for r in sweep):g}, tasks {', '.join(cfg['tasks'])})")


if __name__ == "__main__":
    main()
