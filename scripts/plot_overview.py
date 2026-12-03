#!/usr/bin/env python
"""The overview figure of the README (PDF + PNG): simulate -> observe -> identify -> control.

    1 Simulate   the heterogeneous gripper in a recorded chirp pose (PyBullet OpenGL render)
    2 Observe    a recording camera re-rendered at 4x with the CoTracker3 point tracks of that
                 recording drawn as trails
    3 Identify   the clamped mass-spring chain of one bending axis, and a twin identified from
                 vision driven open-loop by a chirp, against the plant
    4 Control    tip paths of three controllers on the simulator, against the reference

Every image and curve is computed from the recordings, the twins and the benchmark results:

    python scripts/plot_overview.py --data-root data --obs observations \\
        --results results/benchmark --out docs/assets/overview

Rendering uses PyBullet's OpenGL renderer through EGL (Mesa's software rasteriser works headless).
"""
from __future__ import annotations

import argparse
import json
import os
import pkgutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p
import pybullet_data
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, Rectangle

from softtwinbench.identify.dataset import load_recording
from softtwinbench.identify.evaluate import rollout, tip_vaf
from softtwinbench.sim.cameras import Camera
from softtwinbench.sim.gripper import GripperSpec, load_assembly
from softtwinbench.sim.markers import SurfaceMarkers
from softtwinbench.twin import load_finger
from softtwinbench.viz.style import TYPE, C, apply_style

ROOT = Path(__file__).resolve().parents[1]
BOLD = FontProperties(fname=str(Path(mpl.get_data_path()) / "fonts" / "ttf" / "cmb10.ttf"))
INK, MUTED = "#1f2430", "#5b6270"
CHAIN = "#8e44ad"                               # node colour of the chain schematic
TRACES = [("PID", "PID", "#a5abb5", 0.9), ("PPO/vision_classic/s0", "PPO", C["purple"], 0.9),
          ("MPC-OF/vision_classic", "MPC-OF", C["ours"], 1.3)]


# ---- rendering -----------------------------------------------------------------------------------
def egl_world(gripper: GripperSpec):
    os.environ.setdefault("EGL_PLATFORM", "surfaceless")
    client = p.connect(p.DIRECT)
    p.loadPlugin(pkgutil.get_loader("eglRenderer").get_filename(), "_eglRendererPlugin", physicsClientId=client)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
    p.loadURDF("plane.urdf", physicsClientId=client)
    joints = load_assembly(gripper, client)
    markers = SurfaceMarkers(joints, [f.half_extents for f in gripper.fingers], client)
    markers.create_bodies()
    return client, joints, markers


def set_pose(client, joints, angles: np.ndarray, markers) -> None:
    """Joint angles in the generator's log order (fingers, then segments)."""
    flat = [(fj.body, j) for fj in joints for j in fj.joints]
    for (body, jid), q in zip(flat, angles):
        p.resetJointState(body, jid, float(q), 0.0, physicsClientId=client)
    markers.update()


def render(client, cfg: dict, scale: float = 1.0) -> np.ndarray:
    w, h = int(cfg.get("width", 640) * scale), int(cfg.get("height", 480) * scale)
    cam = Camera.from_config({**cfg, "width": w, "height": h})
    img = p.getCameraImage(w, h, cam.view, cam.proj, renderer=p.ER_BULLET_HARDWARE_OPENGL,
                           physicsClientId=client)[2]
    return np.asarray(img, np.uint8).reshape(h, w, 4)[..., :3]


def crop_to(img: np.ndarray, aspect: float, cx: float, cy: float, half_h: float) -> tuple[int, int, int, int]:
    """Pixel box ``(x0, x1, y0, y1)`` of width / height ``aspect`` around ``(cx, cy)``, inside ``img``."""
    H, Wd = img.shape[:2]
    half_h = min(half_h, H / 2, Wd / (2 * aspect))
    half_w = half_h * aspect
    cx, cy = np.clip(cx, half_w, Wd - half_w), np.clip(cy, half_h, H - half_h)
    return int(cx - half_w), int(cx + half_w), int(cy - half_h), int(cy + half_h)


# ---- figure helpers ------------------------------------------------------------------------------
def chain_schematic(ax, n: int = 9) -> None:
    """A clamped, bent mass-spring chain with the actuator torque at its base (data coordinates)."""
    s = np.linspace(0.0, 1.0, n + 1)
    x, y = 0.42 * s ** 1.8, 2.1 * s
    ax.add_patch(Rectangle((-0.3, -0.15), 0.6, 0.15, facecolor="#e6e8ee", edgecolor=INK, hatch="/////", lw=0.5))
    for i in range(n):
        p0, p1 = np.array([x[i], y[i]]), np.array([x[i + 1], y[i + 1]])
        d = p1 - p0
        nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        t = np.linspace(0.15, 0.85, 9)
        z = 0.05 * np.array([0, 1, -1, 1, -1, 1, -1, 1, 0])
        pts = np.vstack([p0, p0[None] + t[:, None] * d + z[:, None] * nrm, p1])
        ax.plot(pts[:, 0], pts[:, 1], color="#7d8492", lw=0.55, zorder=1, solid_joinstyle="round")
    ax.scatter(x[1:-1], y[1:-1], s=15, color=CHAIN, edgecolor="white", lw=0.4, zorder=3)
    ax.scatter(x[-1:], y[-1:], s=26, color="#e0457b", edgecolor="white", lw=0.45, zorder=4)
    ax.add_patch(FancyArrowPatch((-0.24, 0.14), (0.23, 0.14), connectionstyle="arc3,rad=-0.6", arrowstyle="-|>",
                                 mutation_scale=5.5, color=INK, lw=0.65))
    ax.text(-0.34, 0.33, "$u$", fontsize=7, color=INK, ha="center")
    ax.text(x[-1] - 0.02, y[-1] + 0.17, "tip", fontsize=5.5, color="#e0457b", ha="center")
    ax.text(x[5] + 0.11, y[5] - 0.04, "$m$", fontsize=6.5, color=CHAIN, va="center")
    ax.text(x[3] - 0.09, y[3] - 0.04, r"$\alpha$", fontsize=6.5, color="#7d8492", ha="right", va="center")
    ax.set_xlim(-0.45, 0.7)
    ax.set_ylim(-0.2, 2.5)
    ax.set_aspect("equal", anchor="C")
    ax.set_axis_off()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=ROOT / "data")
    ap.add_argument("--obs", type=Path, default=ROOT / "observations")
    ap.add_argument("--recording", default="hetero_mt1_closeup_major", help="pose, tracks and camera")
    ap.add_argument("--gripper-config", default="hetero", help="gripper of --recording")
    ap.add_argument("--camera", default="cam0", help="recording camera whose CoTracker tracks are drawn")
    ap.add_argument("--frame", type=int, default=66)
    ap.add_argument("--trail", type=int, default=45, help="track history drawn (frames)")
    ap.add_argument("--fit", default="homo_f0_mt2_major", help="recording of the chirp and the open-loop rollout")
    ap.add_argument("--twin", type=Path, default=ROOT / "twins" / "homo" / "f0_vision_classic.json")
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "benchmark")
    ap.add_argument("--plant", default="somo")
    ap.add_argument("--gripper", default="homo")
    ap.add_argument("--task", default="lissajous")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "assets" / "overview")
    args = ap.parse_args()

    rec_dir = args.data_root / args.recording
    traj = json.loads((rec_dir / "trajectory.json").read_text())
    gt = json.loads((rec_dir / "groundtruth.json").read_text())
    angles = np.load(rec_dir / "actuator_log.npz")["joint_angle"]

    client, joints, markers = egl_world(GripperSpec.load(args.gripper_config))
    set_pose(client, joints, angles[args.frame], markers)
    hero = render(client, {"cameraTargetPosition": [0.0, 0.0, 1.15], "distance": 5.0, "yaw": 40, "pitch": -27,
                           "roll": 0, "upAxisIndex": 2, "fov": 42, "width": 1500, "height": 1500})
    scale = 4.0
    view = render(client, next(c for c in traj["cameras"] if c["name"] == args.camera), scale)
    p.disconnect(client)
    tdir = args.obs / "fm" / args.recording / "tracks"
    tracks = np.load(tdir / f"tracks_{args.camera}.npy") * scale             # (T, N, 2) pixels
    vis = np.load(tdir / f"vis_{args.camera}.npy").astype(float)
    colors = np.asarray(gt["surface_markers"]["colors_rgba"])[np.load(tdir / f"seeds_ids_{args.camera}.npy"), :3]

    fit = load_recording(args.data_root / args.fit)
    twin = load_finger(args.twin)
    finger = fit.fingers[int(twin.meta.get("finger", 0))]
    pred = rollout(twin, finger, fit.dt, "major")
    vaf = tip_vaf(pred, finger.y_major)
    t_fit = np.arange(len(pred)) * fit.dt

    apply_style()
    mpl.rcParams.update({"axes.grid": False})
    W = 6.875
    widths = [1.55, 1.55, 1.75, 1.45]
    gap = (W - 0.02 - sum(widths)) / 3
    ih, lab_h, top = 1.32, 0.42, 0.06
    H = top + ih + lab_h
    fig = plt.figure(figsize=(W, H))

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    xs = np.cumsum([0.01] + [w_ + gap for w_ in widths[:-1]])
    y0 = lab_h
    aspect = ih / widths[0]

    # 1 Simulate: the gripper in a recorded chirp pose
    ax = fig.add_axes(rect(xs[0], y0, widths[0], ih))
    bx = crop_to(hero, aspect, hero.shape[1] / 2, 0.5 * hero.shape[0], 0.47 * hero.shape[0])
    ax.imshow(hero[bx[2]:bx[3], bx[0]:bx[1]], interpolation="lanczos")
    ax.set_axis_off()

    # 2 Observe: a recording camera with its CoTracker3 tracks
    ax = fig.add_axes(rect(xs[1], y0, widths[1], ih))
    k, k0 = args.frame, max(0, args.frame - args.trail)
    span_y = np.nanmax(tracks[:, :, 1]) - np.nanmin(tracks[:, :, 1])
    cx, cy = np.nanmean(tracks[k0:k + 1].reshape(-1, 2), axis=0)
    bx = crop_to(view, ih / widths[1], cx, cy - 0.04 * span_y, 0.78 * span_y)
    ax.imshow(view[bx[2]:bx[3], bx[0]:bx[1]], extent=(bx[0], bx[1], bx[3], bx[2]))
    pts = tracks[k0:k + 1]
    for j in range(pts.shape[1]):
        seg = np.stack([pts[:-1, j], pts[1:, j]], axis=1)
        alpha = np.linspace(0.08, 1.0, len(seg)) * vis[k0 + 1:k + 1, j]
        ax.add_collection(LineCollection(seg, colors=np.column_stack([np.tile(colors[j], (len(seg), 1)), alpha]),
                                         linewidths=1.0, capstyle="round", zorder=4))
        if vis[k, j] > 0:
            ax.scatter(*pts[-1, j], s=6, color=colors[j], edgecolor="white", lw=0.35, zorder=5)
    ax.set_xlim(bx[0], bx[1])
    ax.set_ylim(bx[3], bx[2])
    ax.set_axis_off()

    # 3 Identify: the chain and an open-loop prediction of the identified twin
    x, w_ = xs[2], widths[2]
    ax = fig.add_axes(rect(x - 0.02, y0, 0.62, ih))
    chain_schematic(ax)
    ax_r = fig.add_axes(rect(x + 0.68, y0 + 0.36, w_ - 0.68, ih - 0.5))
    win = (t_fit >= 1.2) & (t_fit <= 2.6)
    ax_r.plot(t_fit[win], finger.y_major[win, -1] * 1e3, color=INK, lw=1.0, label="plant")
    ax_r.plot(t_fit[win], pred[win, -1] * 1e3, color=C["green"], lw=0.8, label="twin")
    ax_r.set_xticks([]), ax_r.set_yticks([])
    for side, sp in ax_r.spines.items():
        sp.set_visible(side in ("left", "bottom"))
        sp.set_linewidth(0.5)
    ax_r.set_xlabel("time", fontsize=TYPE["tiny"], labelpad=1)
    ax_r.set_ylabel("tip", fontsize=TYPE["tiny"], labelpad=1)
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=TYPE["tiny"] - 0.5,
                handlelength=1.0, columnspacing=0.8, handletextpad=0.3)
    fig.text((x + 0.68 + (w_ - 0.68) / 2) / W, (y0 + ih - 0.06) / H, f"open loop, VAF {vaf:.0f}%",
             ha="center", va="center", fontsize=TYPE["tiny"] - 0.5, color=MUTED)

    # 4 Control: closed-loop tip paths on the simulator
    x, w_ = xs[3], widths[3]
    d = np.load(args.results / f"{args.plant}_{args.gripper}_{args.task}.npz")
    ax = fig.add_axes(rect(x + 0.34, y0 + 0.5, w_ - 0.36, ih - 0.52))
    ref = d["ref"][:, 0] * 1e3
    handles = []
    for key, label, color, lw in TRACES:
        if f"{key}/tip" not in d:
            continue
        tip = d[f"{key}/tip"][:, 0] * 1e3
        rmse = np.sqrt(np.mean(np.sum((d[f"{key}/tip"][1:] - d["ref"][1:]) ** 2, axis=-1))) * 1e3
        handles += ax.plot(tip[:, 1], tip[:, 0], color=color, lw=lw, solid_capstyle="round",
                           label=f"{label} {rmse:.1f} mm")
    handles += ax.plot(ref[:, 1], ref[:, 0], color=INK, lw=0.6, dashes=(2.4, 1.5), label="reference", zorder=5)
    ax.set_xlabel("minor (mm)", fontsize=TYPE["tiny"], labelpad=0.5)
    ax.set_ylabel("major (mm)", fontsize=TYPE["tiny"], labelpad=0.5)
    ax.tick_params(labelsize=TYPE["tiny"] - 0.8, length=1.6, pad=0.8, width=0.4)
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
    fig.legend(handles=handles[::-1], loc="upper left", bbox_to_anchor=((x + 0.03) / W, (y0 + 0.22) / H), ncol=2,
               fontsize=TYPE["tiny"] - 0.9, handlelength=0.9, columnspacing=0.6, handletextpad=0.3,
               labelspacing=0.2, borderaxespad=0)

    # labels and arrows
    caps = [("(1) Simulate", "SoMo gripper, chirp drive, 4 cameras"),
            ("(2) Observe", "colour markers, CoTracker3 tracks"),
            ("(3) Identify", r"$M\ddot y + \gamma K\dot y + K y = b\,e_1 u$ per axis"),
            ("(4) Control", f"{args.task} task on the simulator")]
    for (head, sub), x, w_ in zip(caps, xs, widths):
        fig.text((x + w_ / 2) / W, (y0 - 0.12) / H, head, ha="center", va="top", fontsize=TYPE["small"], color=INK)
        fig.text((x + w_ / 2) / W, (y0 - 0.26) / H, sub, ha="center", va="top", fontsize=TYPE["tiny"], color=MUTED)
    for i in range(3):
        xa, xb = xs[i] + widths[i], xs[i + 1]
        fig.add_artist(FancyArrowPatch(((xa + 0.03) / W, (y0 + ih / 2) / H), ((xb - 0.03) / W, (y0 + ih / 2) / H),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=6, lw=0.6,
                                       color=INK))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300, bbox_inches=None)
    plt.close(fig)
    print(f"wrote {args.out}.pdf / .png  (rollout VAF {vaf:.1f}%)")


if __name__ == "__main__":
    main()
