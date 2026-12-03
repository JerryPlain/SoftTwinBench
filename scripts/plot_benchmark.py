"""Paper figures of a benchmark run (Computer Modern, PDF + PNG).

    python scripts/plot_benchmark.py results/benchmark --plant twin --gripper homo

``<stem>_rmse``           tracking RMSE per task and controller (log scale)
``<plant>_rmse``          with ``--gripper homo hetero``: one panel per gripper, a shared legend
``<stem>_<task>_tracking`` one task: finger-0 tip path in the (major, minor) plane (a), and the tip
                          error over time (b), for a few controllers (``--labels``)

Colour encodes the controller, marker shape (RMSE) or line style (traces) the predictor twin.
Policies trained with several seeds (labels ``<controller>/<twin>/s<k>``) are drawn as the seed mean
with a bar over the seed range.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from softtwinbench.viz.style import C, figure, save

ROOT = Path(__file__).resolve().parents[1]
COLOR = {"PID": C["dark"], "PID-GS": C["yellow"], "PID-fuzzy": C["cyan"], "MPC": C["ours"],
         "MPC-OF": C["green"], "MPPI": C["red"], "PPO": C["purple"], "SAC": "#AA7744"}
TWIN = {"oracle": ("oracle", "o", "-"), "vision_classic": ("classic", "s", "--"),
        "vision_fm": ("FM", "^", ":")}
DEFAULT_TRACES = ["PID", "MPC/oracle", "MPC-OF/oracle", "MPC-OF/vision_fm", "MPPI/oracle"]


def split(label: str) -> tuple[str, str, str]:
    """``(controller, twin, seed)`` of ``PID``, ``MPC-OF/oracle`` or ``PPO/vision_classic/s0``."""
    parts = label.split("/")
    return parts[0], parts[1] if len(parts) > 1 else "", parts[2] if len(parts) > 2 else ""


def display(label: str) -> str:
    base, twin, _ = split(label)
    return f"{base} ({TWIN[twin][0]})" if twin else base


def style(label: str) -> tuple[str, str, str]:
    """Colour (the controller), marker and line style (the predictor twin) of a label."""
    base, twin, _ = split(label)
    marker, ls = TWIN[twin][1:] if twin else ("D", "-")
    return COLOR.get(base, C["grey"]), marker, ls


def seed_groups(labels: list[str]) -> dict[str, list[str]]:
    """Labels grouped over their seed: ``{"PPO/vision_classic": [".../s0", ".../s1"], "PID": ["PID"]}``."""
    groups: dict[str, list[str]] = {}
    for label in labels:
        base, twin, _ = split(label)
        groups.setdefault("/".join(x for x in (base, twin) if x), []).append(label)
    return groups


def rmse_panel(ax, metrics: dict) -> list:
    """RMSE markers of every controller on one axes; returns the legend handles."""
    tasks = list(metrics)
    groups = seed_groups(list(metrics[tasks[0]]))
    w = 0.8 / len(groups)
    handles = []
    for i, (label, members) in enumerate(groups.items()):
        x = np.arange(len(tasks)) + (i - (len(groups) - 1) / 2) * w
        color, marker, _ = style(label)
        r = np.array([[metrics[t][m]["rmse_mm"] for m in members] for t in tasks])     # (tasks, seeds)
        if r.shape[1] > 1:
            ax.vlines(x, r.min(axis=1), r.max(axis=1), color=color, lw=0.8, alpha=0.7)
        name = display(label) + (f", {r.shape[1]} seeds" if r.shape[1] > 1 else "")
        handles += ax.plot(x, r.mean(axis=1), ls="none", marker=marker, ms=4.0, color=color,
                           markeredgecolor="white", markeredgewidth=0.4, label=name)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(tasks)), [t.replace("_", " ") for t in tasks])
    ax.set_xlim(-0.5, len(tasks) - 0.5)
    for k in range(1, len(tasks)):
        ax.axvline(k - 0.5, color=C["grey"], lw=0.4)
    ax.set_ylabel("tip RMSE (mm)")
    return handles


def plot_rmse_grid(metrics: dict[str, dict], path: Path) -> None:
    """One RMSE panel per gripper, stacked, with one legend."""
    fig, axes = figure(nrows=len(metrics), width="text", height=1.75 * len(metrics) + 0.9, sharex=True)
    axes = np.atleast_1d(axes)
    for k, (ax, (gripper, m)) in enumerate(zip(axes, metrics.items())):
        handles = rmse_panel(ax, m)
        name = {"homo": "homogeneous gripper", "hetero": "heterogeneous gripper"}.get(gripper, gripper)
        ax.set_title(f"({'abcd'[k]}) {name}", loc="left")
        if k < len(axes) - 1:
            ax.tick_params(axis="x", length=0)
    fig.legend(handles=handles, ncol=5, loc="outside lower center", handletextpad=0.3, columnspacing=1.0)
    save(fig, path)


def plot_rmse(metrics: dict, path: Path) -> None:
    tasks = list(metrics)
    groups = seed_groups(list(metrics[tasks[0]]))
    fig, ax = figure(width="text", height=2.2)
    w = 0.8 / len(groups)
    for i, (label, members) in enumerate(groups.items()):
        x = np.arange(len(tasks)) + (i - (len(groups) - 1) / 2) * w
        color, marker, _ = style(label)
        r = np.array([[metrics[t][m]["rmse_mm"] for m in members] for t in tasks])     # (tasks, seeds)
        if r.shape[1] > 1:
            ax.vlines(x, r.min(axis=1), r.max(axis=1), color=color, lw=0.8, alpha=0.7)
        name = display(label) + (f", {r.shape[1]} seeds" if r.shape[1] > 1 else "")
        ax.plot(x, r.mean(axis=1), ls="none", marker=marker, ms=4.5,
                color=color, markeredgecolor="white", markeredgewidth=0.4, label=name)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(tasks)), [t.replace("_", " ") for t in tasks])
    ax.set_xlim(-0.5, len(tasks) - 0.5)
    for k in range(1, len(tasks)):
        ax.axvline(k - 0.5, color=C["grey"], lw=0.4)
    ax.set_ylabel("tip RMSE (mm)")
    ax.legend(ncol=int(np.ceil(len(groups) / 3)), loc="upper center", bbox_to_anchor=(0.5, -0.12),
              handletextpad=0.3, columnspacing=1.2)
    save(fig, path)


def plot_tracking(z, task: str, labels: list[str], path: Path) -> None:
    t, ref = z["t"], 1e3 * z["ref"]
    fig, (a, b) = figure(ncols=2, width="text", height=2.4, gridspec_kw={"width_ratios": [1, 1.6]})
    for label in labels:
        tip = 1e3 * z[f"{label}/tip"]
        color, _, ls = style(label)
        a.plot(tip[:, 0, 0], tip[:, 0, 1], color=color, ls=ls, lw=0.9)
        err = np.linalg.norm(tip[1:] - ref[1:], axis=-1).mean(axis=1)
        b.plot(t[1:], err, color=color, ls=ls, lw=0.9, label=display(label))
    a.plot(ref[:, 0, 0], ref[:, 0, 1], color=C["dark"], ls=(0, (2, 1.5)), lw=0.8)
    b.plot([], [], color=C["dark"], ls=(0, (2, 1.5)), lw=0.8, label="reference")
    a.set_xlabel("major tip deflection (mm)")
    a.set_ylabel("minor tip deflection (mm)")
    a.grid(True, axis="both")
    b.set_yscale("log")
    b.set_xlabel("time (s)")
    b.set_ylabel("tip error (mm), finger mean")
    b.set_xlim(t[0], t[-1])
    a.set_title("(a) finger 0 tip path", loc="left")
    b.set_title(f"(b) {task.replace('_', ' ')}: tip error", loc="left")
    fig.legend(*b.get_legend_handles_labels(), ncol=len(labels) + 1, loc="outside lower center")
    save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="output directory of scripts/benchmark.py")
    ap.add_argument("--plant", default="twin")
    ap.add_argument("--gripper", nargs="+", default=["homo"], help="one or more grippers")
    ap.add_argument("--tasks", nargs="+", help="tasks for the tracking figure (default: all)")
    ap.add_argument("--labels", nargs="+", default=DEFAULT_TRACES, help="controllers in the tracking figure")
    ap.add_argument("--out", type=Path, help="figure directory (default: <results>/figures)")
    args = ap.parse_args()

    out = args.out or args.results / "figures"
    every = {}
    for gripper in args.gripper:
        stem = f"{args.plant}_{gripper}"
        metrics = json.loads((args.results / f"{stem}_metrics.json").read_text())["metrics"]
        every[gripper] = metrics
        plot_rmse(metrics, out / f"{stem}_rmse")
        for task in args.tasks or list(metrics):
            z = np.load(args.results / f"{stem}_{task}.npz")
            labels = [lab for lab in args.labels if f"{lab}/tip" in z.files]
            plot_tracking(z, task, labels, out / f"{stem}_{task}_tracking")
    if len(every) > 1:
        plot_rmse_grid(every, out / f"{args.plant}_rmse")
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
