"""Paper figures of the twin identification (PDF + PNG).

    parameter_recovery    identified / design stiffness ratio of all 18 twins, with the gate
    rollout_frf           homogeneous finger 0: open-loop major rollout and frequency response
    perception_fidelity   one backbone node seen by the oracle and both vision channels
    hetero_rollout        open-loop major rollouts of the three heterogeneous designs
    heldout_gain          tip gain on held-out single-sine recordings, plant vs twins
    observation_snr       vision trust check: per finger and axis SNR of both channels

    python scripts/plot_identification.py --twins twins --data-root data --obs observations --out figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from softtwinbench.identify.evaluate import (
    chain_frf,
    empirical_frf,
    holdout_gain,
    rollout,
    tip_vaf,
)
from softtwinbench.identify.pipeline import load_config, load_observed
from softtwinbench.identify.trust import axis_snr
from softtwinbench.twin import load_finger
from softtwinbench.viz.style import TYPE, C, figure, panel_label, save

CHANNELS = [("oracle", C["ours"], "oracle"), ("vision_classic", C["green"], "vision-classic"),
            ("vision_fm", C["red"], "vision-FM")]
PLANT = C["dark"]
WINDOW = slice(120, 300)          # 1.2 - 3.0 s of the chirp: large, well-resolved motion


class Data:
    def __init__(self, args):
        self.args = args
        self.cfg = load_config(args.config)
        self._recordings: dict = {}

    def twin(self, gripper: str, k: int, sup: str):
        return load_finger(self.args.twins / gripper / f"f{k}_{sup}.json")

    def pair(self, gripper: str, k: int) -> dict:
        return self.cfg["grippers"][gripper][k]

    def recording(self, name: str, sup: str = "oracle"):
        if (name, sup) not in self._recordings:
            self._recordings[name, sup] = load_observed(self.args.data_root, name, sup, self.args.obs)
        return self._recordings[name, sup]

    def design(self, gripper: str, k: int) -> str:
        """Short design label, e.g. ``A ($n{=}6$)``."""
        f = self.recording(self.pair(gripper, k)["major"]).fingers[k]
        return f"{f.design.split('_')[0]} ($n{{=}}{f.n}$)"


def _plain_log_ticks(axis, limits) -> None:
    """Log axis labelled in plain numbers; spans under two decades also get 2 and 5 ticks."""
    subs = (1.0, 2.0, 5.0) if np.log10(limits[1] / limits[0]) < 2 else (1.0,)
    axis.set_major_locator(LogLocator(base=10, subs=subs))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def _gate_band(ax, gate_pct: float) -> None:
    lo, hi = 1 - gate_pct / 100, 1 + gate_pct / 100
    ax.axhspan(lo, hi, color=C["grey"], alpha=0.18, lw=0, zorder=0)
    for y in (lo, hi):
        ax.axhline(y, color=C["grey"], ls="--", lw=0.7, zorder=1)
    ax.axhline(1.0, color=PLANT, ls="--", lw=0.8, zorder=1)
    ax.text(-0.45, hi + 0.004, rf"$\pm{gate_pct:.0f}\%$ gate", fontsize=TYPE["tiny"], color=PLANT,
            va="bottom", ha="left")


def fig_parameter_recovery(d: Data, out: Path) -> None:
    fig, axes = figure(ncols=2, width="text", height=2.2)
    gate = float(d.cfg["gate_pct"])
    for ax, gripper, title, letter in zip(axes, ("homo", "hetero"), ("homogeneous gripper", "heterogeneous gripper"),
                                          "ab"):
        ks = sorted(d.cfg["grippers"][gripper])
        x, w = np.arange(len(ks)), 0.26
        for j, (sup, col, lab) in enumerate(CHANNELS):
            vals = [d.twin(gripper, k, sup).meta["validation"] for k in ks]
            bars = ax.bar(x + (j - 1) * w, [v["stiffness_ratio"] / v["stiffness_ratio_true"] for v in vals],
                          width=w, color=col, edgecolor="white", linewidth=0.4, label=lab, zorder=3)
            for b, v in zip(bars, vals):
                h, inside = b.get_height(), b.get_height() + 0.035 > 1 + gate / 100
                ax.text(b.get_x() + b.get_width() / 2, h - 0.01 if inside else h + 0.006, f"{v['error_pct']:.1f}",
                        ha="center", va="top" if inside else "bottom", fontsize=5,
                        color="white" if inside else col, zorder=4)
        _gate_band(ax, gate)
        true = [d.twin(gripper, k, "oracle").meta["validation"]["stiffness_ratio_true"] for k in ks]
        names = [f"finger {k}" for k in ks] if gripper == "homo" else [d.design(gripper, k) for k in ks]
        ax.set_xticks(x, [f"{n}\ndesign {r:.2f}" for n, r in zip(names, true)], fontsize=TYPE["small"])
        ax.set_ylim(0.8, 1.28)
        ax.set_ylabel(r"identified / design $k_x/k_y$")
        ax.set_title(title)
        ax.legend(loc="upper center", ncol=3, columnspacing=0.8, handlelength=1.0, handletextpad=0.3,
                  fontsize=TYPE["tiny"])
        panel_label(ax, letter, x=-0.12, y=1.06, color=PLANT)
    save(fig, out / "parameter_recovery")


def _rollout_panel(ax, d: Data, gripper: str, k: int, below: bool) -> None:
    rec = d.recording(d.pair(gripper, k)["major"])
    f = rec.fingers[k]
    t = np.arange(len(f.u)) * rec.dt
    ax.plot(t[WINDOW], f.y_major[WINDOW, -1] * 1e3, color=PLANT, lw=1.4, label="plant", zorder=2)
    for sup, col, lab in CHANNELS:
        pred = rollout(d.twin(gripper, k, sup), f, rec.dt, "major")
        ax.plot(t[WINDOW], pred[WINDOW, -1] * 1e3, color=col, lw=0.9, alpha=0.85,
                label=f"{lab} (VAF {tip_vaf(pred, f.y_major):.0f})", zorder=3)
    ax.set_xlabel("time (s)")
    if below:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=TYPE["tiny"],
                  columnspacing=0.8, handlelength=1.2)
    else:
        ax.legend(loc="upper right", fontsize=TYPE["tiny"])


def _log_binned(freqs, mag, fmin: float, fmax: float, nbins: int = 40):
    edges = np.logspace(np.log10(fmin), np.log10(fmax), nbins + 1)
    keep = (freqs >= fmin) & (freqs <= fmax)
    idx = np.digitize(freqs[keep], edges)
    fb, mb = [], []
    for i in range(1, nbins + 1):
        sel = idx == i
        if sel.any():
            fb.append(np.sqrt(edges[i - 1] * edges[i]))
            mb.append(np.median(mag[keep][sel]))
    return np.array(fb), np.array(mb)


def fig_rollout_frf(d: Data, out: Path) -> None:
    fig, (ax, bx) = figure(ncols=2, width="text", height=2.3, gridspec_kw={"width_ratios": [1.25, 1.0]})
    _rollout_panel(ax, d, "homo", 0, below=False)
    ax.set_ylabel("major tip deflection (mm)")
    panel_label(ax, "a", x=-0.14, y=1.02, color=PLANT)

    fmin, fmax = 1.5, 45.0
    rec = d.recording(d.pair("homo", 0)["major"])
    curves = []
    for f in rec.fingers:
        freqs, H = empirical_frf(f, rec.dt, "major")
        curves.append(_log_binned(freqs, np.abs(H), fmin, fmax))
    fb = curves[0][0]
    plant = np.mean([np.interp(fb, c[0], c[1]) for c in curves], axis=0)
    bx.plot(fb, plant, color=PLANT, lw=1.3, marker="o", ms=2.5, label="plant (chirp)", zorder=4)
    grid = np.logspace(np.log10(fmin), np.log10(fmax), 200)
    for sup, col, lab in CHANNELS:
        bx.plot(grid, np.abs(chain_frf(d.twin("homo", 0, sup).major, grid)), color=col, lw=1.0, alpha=0.85,
                label=lab, zorder=3)
    bx.set_xscale("log")
    bx.set_yscale("log")
    _plain_log_ticks(bx.xaxis, (fmin, fmax))
    bx.set_xlabel("frequency (Hz)")
    bx.set_ylabel(r"$|H(f)|$ tip / torque (m/N$\cdot$m)")
    bx.legend(loc="lower left", fontsize=TYPE["tiny"])
    bx.grid(True, which="both", alpha=0.2)
    panel_label(bx, "b", x=-0.18, y=1.02, color=PLANT)
    save(fig, out / "rollout_frf")


def fig_perception_fidelity(d: Data, out: Path) -> None:
    name = d.pair("homo", 0)["major"]
    y = {sup: d.recording(name, sup).fingers[0].y_major for sup, _, _ in CHANNELS}
    # the best-observed moving node: >= 80 % coverage in both vision channels, largest signal
    cover = np.minimum(np.isfinite(y["vision_classic"]).mean(0), np.isfinite(y["vision_fm"]).mean(0))
    score = np.where(cover >= 0.8, np.nanstd(y["oracle"], 0), -np.inf)
    score[0] = -np.inf
    node = int(np.argmax(score))
    t = np.arange(len(y["oracle"])) * d.recording(name).dt
    window = slice(120, 240)
    fig, ax = figure(width="column", height=2.1)
    for sup, col, lab in CHANNELS:
        ax.plot(t[window], y[sup][window, node] * 1e3, color=PLANT if sup == "oracle" else col,
                lw=1.2 if sup == "oracle" else 0.9, label=lab)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(f"major deflection, node {node} (mm)")
    ax.legend(loc="upper right", fontsize=TYPE["tiny"])
    save(fig, out / "perception_fidelity")


def fig_hetero_rollout(d: Data, out: Path) -> None:
    ks = sorted(d.cfg["grippers"]["hetero"])
    fig, axes = figure(ncols=len(ks), width="text", height=2.5)
    for i, (ax, k) in enumerate(zip(axes, ks)):
        _rollout_panel(ax, d, "hetero", k, below=True)
        ax.set_title(d.design("hetero", k))
        if i == 0:
            ax.set_ylabel("major tip deflection (mm)")
    save(fig, out / "hetero_rollout")


def fig_heldout_gain(d: Data, out: Path) -> None:
    cols = [("homo", 0)] + [("hetero", k) for k in sorted(d.cfg["grippers"]["hetero"])]
    fig, axes = figure(ncols=len(cols), nrows=2, width="text", height=3.4)
    tags = d.cfg["holdout"]["tags"]
    for j, (gripper, k) in enumerate(cols):
        pattern = d.cfg["holdout"][gripper][k]
        for i, (axis, short) in enumerate((("major", "maj"), ("minor", "min"))):
            ax = axes[i, j]
            recs = [d.recording(pattern.format(axis=short, tag=tag)) for tag in tags]
            pts = [holdout_gain(d.twin(gripper, k, "oracle"), r, k, axis) for r in recs]
            f = [p["f_hz"] for p in pts]
            ax.plot(f, [p["plant"] for p in pts], lw=0, marker="o", ms=4, color=PLANT, markeredgecolor="white",
                    markeredgewidth=0.5, label="plant (held out)", zorder=5)
            for sup, col, lab in CHANNELS:
                tw = d.twin(gripper, k, sup)
                ax.plot(f, [holdout_gain(tw, r, k, axis)["twin"] for r in recs], color=col, lw=0.9, marker="x",
                        ms=3, alpha=0.85, label=f"{lab} twin", zorder=3)
            ax.set_yscale("log")
            _plain_log_ticks(ax.yaxis, ax.get_ylim())
            if i == 0:
                ax.set_title(f"finger {k}, {d.design(gripper, k)}" if gripper == "homo" else d.design(gripper, k))
            else:
                ax.set_xlabel("sine frequency (Hz)")
            if j == 0:
                ax.set_ylabel(f"{axis} tip gain (m/N$\\cdot$m)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=4,
               fontsize=TYPE["small"])
    save(fig, out / "heldout_gain")


def fig_observation_snr(d: Data, out: Path) -> None:
    fig, axes = figure(ncols=2, width="text", height=2.3)
    snr_min = float(d.cfg["snr_min"])
    for ax, gripper, title in zip(axes, ("homo", "hetero"), ("homogeneous gripper", "heterogeneous gripper")):
        ks = sorted(d.cfg["grippers"][gripper])
        labels, x = [], np.arange(2 * len(ks))
        for j, (sup, col, lab) in enumerate(CHANNELS[1:]):
            snr = []
            for k in ks:
                for axis in ("major", "minor"):
                    rec = d.pair(gripper, k)[axis]
                    o, v = d.recording(rec).fingers[k], d.recording(rec, sup).fingers[k]
                    attr = "y_major" if axis == "major" else "y_minor"
                    snr.append(axis_snr(getattr(o, attr), getattr(v, attr))["snr"])
            ax.bar(x + (j - 0.5) * 0.38, snr, width=0.38, color=col, edgecolor="white", linewidth=0.4,
                   label=lab, zorder=3)
        for k in ks:
            name = f"f{k}" if gripper == "homo" else d.design(gripper, k).split(" ")[0]
            labels += [f"{name}\nmajor", f"{name}\nminor"]
        ax.axhline(snr_min, color=PLANT, ls="--", lw=0.8, zorder=4, label=f"trust threshold ({snr_min:g})")
        ax.set_yscale("log")
        _plain_log_ticks(ax.yaxis, ax.get_ylim())
        ax.set_xticks(x, labels, fontsize=TYPE["tiny"])
        ax.set_ylabel("SNR (signal / noise)")
        ax.set_title(title)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, fontsize=TYPE["small"])
    save(fig, out / "observation_snr")


FIGURES = {"parameter_recovery": fig_parameter_recovery, "rollout_frf": fig_rollout_frf,
           "perception_fidelity": fig_perception_fidelity, "hetero_rollout": fig_hetero_rollout,
           "heldout_gain": fig_heldout_gain, "observation_snr": fig_observation_snr}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/identification.yaml"))
    ap.add_argument("--twins", type=Path, default=Path("twins"), help="twin directory (<gripper>/f<k>_<sup>.json)")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--obs", type=Path, required=True, help="vision observation cache")
    ap.add_argument("--out", type=Path, required=True, help="figure directory")
    ap.add_argument("--only", nargs="+", choices=list(FIGURES), default=list(FIGURES))
    args = ap.parse_args()
    d = Data(args)
    for name in args.only:
        FIGURES[name](d, args.out)
        print(f"{args.out / name}.pdf / .png")


if __name__ == "__main__":
    main()
