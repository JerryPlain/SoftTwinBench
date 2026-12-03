#!/usr/bin/env python
"""Render the README animation: a twin-based controller steering the simulated soft gripper.

The controller drives the SoMo plant exactly as in the benchmark; the recorded joint angles are
then replayed on the full gripper assembly (palm and fingers at their palm angles) and rendered
with PyBullet's OpenGL renderer (headless EGL; Mesa's software rasteriser works without a GPU).
The left panel overlays each finger's reference path (dashed) and recent tip trail; the right
panel shows the tip displacements against their references as a scrolling trace.

    python scripts/render_hero.py --config configs/benchmark.yaml results/tuning/MPC-OF_somo_homo.yaml

The fingers trace phase-shifted ellipses, larger than the benchmark amplitudes so the motion reads
at a glance. Writes ``docs/assets/hero.gif`` (and the first frame as ``hero.png``).
"""
from __future__ import annotations

import argparse
import os
import pkgutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image

from softtwinbench.control.build import load_config, load_twin, make_controller
from softtwinbench.control.evaluate import run
from softtwinbench.control.tasks import Task
from softtwinbench.sim.cameras import Camera
from softtwinbench.sim.gripper import GripperSpec, load_assembly
from softtwinbench.sim.plant import GripperPlant
from softtwinbench.viz.style import C, apply_style

ROOT = Path(__file__).resolve().parents[1]
FINGER_COLORS = [C["red"], C["cyan"], C["yellow"]]
BACKGROUND = "#0f1117"


def reference(seconds: float, dt: float, amplitude, freq: float, n_fingers: int, ramp_s: float = 1.5):
    """Phase-shifted ellipses ``(T + 1, F, 2)`` around the rest tip, spiralling out from rest."""
    t = np.arange(int(round(seconds / dt)) + 1) * dt
    env = np.where(t < ramp_s, 0.5 * (1.0 - np.cos(np.pi * t / ramp_s)), 1.0)[:, None]
    ref = np.empty((len(t), n_fingers, 2))
    for f in range(n_fingers):
        phase = 2.0 * np.pi * f / n_fingers
        w = 2.0 * np.pi * freq * t[:, None] + phase
        ref[:, f] = env * np.asarray(amplitude) * np.hstack([np.sin(w), np.cos(w)])
    return ref


class Recorder:
    """Wraps the plant to log the joint angles after every reset and step."""

    def __init__(self, plant: GripperPlant):
        self.plant, self.angles = plant, []
        self.dt, self.fingers = plant.dt, plant.fingers

    def reset(self):
        x = self.plant.reset()
        self.angles = [self.plant.joint_angles()]
        return x

    def step(self, u):
        x = self.plant.step(u)
        self.angles.append(self.plant.joint_angles())
        return x


def egl_client(gripper: GripperSpec):
    """A headless world with the OpenGL renderer: the plugin goes first so it sees every body."""
    os.environ.setdefault("EGL_PLATFORM", "surfaceless")
    client = p.connect(p.DIRECT)
    p.loadPlugin(pkgutil.get_loader("eglRenderer").get_filename(), "_eglRendererPlugin",
                 physicsClientId=client)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
    p.loadURDF("plane.urdf", physicsClientId=client)
    joints = load_assembly(gripper, client)
    return client, joints


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gripper", default="homo")
    ap.add_argument("--controller", default="MPC-OF")
    ap.add_argument("--twin", default="vision_classic")
    ap.add_argument("--config", nargs="+", default=[ROOT / "configs" / "benchmark.yaml"])
    ap.add_argument("--seconds", type=float, default=9.0)
    ap.add_argument("--amplitude", type=float, nargs=2, default=[0.25, 0.05], help="[major, minor] (m)")
    ap.add_argument("--freq", type=float, default=0.3, help="ellipse frequency (Hz)")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--size", type=int, nargs=2, default=[960, 432], help="GIF width height (px)")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "assets" / "hero.gif")
    args = ap.parse_args()

    cfg = load_config(*args.config)
    spec = GripperSpec.load(args.gripper)
    nf = len(spec.fingers)
    task = Task("hero", cfg["dt"], reference(args.seconds, cfg["dt"], args.amplitude, args.freq, nf))
    controller = make_controller(args.controller, cfg, "somo", args.gripper,
                                 load_twin(ROOT / "twins", args.gripper, args.twin))
    plant = GripperPlant(spec, dt=cfg["dt"], **cfg.get("plant", {}))
    rec = Recorder(plant)
    rollout = run(rec, controller, task)
    plant.close()
    err = np.linalg.norm(rollout.tip - rollout.ref, axis=-1)[1:]
    print(f"tip RMSE {np.sqrt(np.mean(err ** 2)) * 1e3:.2f} mm over {task.steps} steps")

    # ---- replay on the assembly ------------------------------------------------------------
    client, joints = egl_client(spec)
    W, H = args.size
    header = 0.11                                           # title band, figure fraction
    render_h = int(round(H * (1 - header)))
    render_w = int(round(render_h * 1.25))
    cam = Camera.from_config({"cameraTargetPosition": [0.0, 0.0, 1.45], "distance": 4.3, "yaw": 38,
                              "pitch": -38, "roll": 0, "upAxisIndex": 2, "fov": 42,
                              "width": render_w * 2, "height": render_h * 2})
    yaw = [f.yaw for f in spec.fingers]
    length = spec.fingers[0].definition.actuator_definitions[0].actuator_length

    def set_pose(angles):
        for fj, a in zip(joints, angles):
            for jid, q in zip(fj.joints, a):
                p.resetJointState(fj.body, jid, q, 0.0, physicsClientId=client)

    def tip_world():
        return np.array([p.getLinkState(fj.body, fj.links[-1], physicsClientId=client)[4] for fj in joints])

    set_pose(rec.angles[0])
    rest_world = tip_world()

    def local_to_world(f, d):            # d = [major, minor] -> world: local x minor, local y major
        c, s = np.cos(yaw[f]), np.sin(yaw[f])
        off = np.array([c * d[..., 1] - s * d[..., 0], s * d[..., 1] + c * d[..., 0]])
        return np.stack([rest_world[f, 0] + off[0], rest_world[f, 1] + off[1],
                         np.full(off.shape[1:], rest_world[f, 2])], axis=-1)

    period = int(round(1.0 / (args.freq * cfg["dt"])))
    ref_path = [np.array(cam.project(local_to_world(f, task.ref[-period - 1:, f]))) / 2 for f in range(nf)]

    apply_style()
    plt.rcParams.update({"text.color": "#d8dbe2", "axes.labelcolor": "#d8dbe2", "xtick.color": "#9aa0ab",
                         "ytick.color": "#9aa0ab", "axes.edgecolor": "#5a606b", "grid.color": "#5a606b"})
    dpi = 100
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor=BACKGROUND)
    ax_img = fig.add_axes([0.0, 0.0, render_w / W, 1.0 - header])
    right = render_w / W
    ax_maj = fig.add_axes([right + 0.075, 0.5, 1 - right - 0.1, 0.27], facecolor=BACKGROUND)
    ax_min = fig.add_axes([right + 0.075, 0.15, 1 - right - 0.1, 0.27], facecolor=BACKGROUND)
    y_head = 1.0 - header / 2
    fig.text(0.015, y_head, "SoMo / PyBullet plant", fontsize=10.5, color="#eef0f4", va="center")
    fig.text(0.19, y_head, r"3 soft fingers $\times$ 10 segments $\times$ 2 bending axes", fontsize=7.5,
             color="#9aa0ab", va="center")
    fig.text(right + 0.02, y_head, f"tip tracking: {args.controller} on the vision-identified twin",
             fontsize=9, color="#eef0f4", va="center")
    fig.text(right + 0.075, 0.035, "dashed: reference   solid: measured tip   (% of finger length)",
             fontsize=7, color="#9aa0ab")
    window_s, trail = 4.0, int(round(1.2 / cfg["dt"]))
    stride = max(1, int(round(1.0 / (args.fps * cfg["dt"]))))
    t = task.t
    scale = 100.0 / length                                  # % of the finger length
    lim = [1.3 * a * scale for a in args.amplitude]

    frames = []
    for k in range(0, len(t), stride):
        set_pose(rec.angles[k])
        img = p.getCameraImage(cam.width, cam.height, cam.view, cam.proj,
                               renderer=p.ER_BULLET_HARDWARE_OPENGL, physicsClientId=client)[2]
        img = np.asarray(img, np.uint8).reshape(cam.height, cam.width, 4)[..., :3]
        img = np.asarray(Image.fromarray(img).resize((render_w, render_h), Image.LANCZOS))
        tips = tip_world()

        ax_img.clear()
        ax_img.imshow(img)
        ax_img.set_axis_off()
        for f in range(nf):
            path = ref_path[f]
            ax_img.plot(path[:, 0], path[:, 1], "--", color="white", lw=0.9, alpha=0.75, dashes=(3, 2))
            k0 = max(0, k - trail)
            seg = np.array(cam.project(local_to_world(f, rollout.tip[k0:k + 1, f]))) / 2
            if len(seg) > 1:
                ax_img.plot(seg[:, 0], seg[:, 1], color=FINGER_COLORS[f], lw=2.0, solid_capstyle="round")
            tip_px = np.array(cam.project([tips[f]]))[0] / 2
            ax_img.plot(*tip_px, "o", ms=4.5, color=FINGER_COLORS[f], mec="white", mew=0.8)

        lo = max(0.0, t[k] - window_s)
        for ax, axis, name in ((ax_maj, 0, "major axis"), (ax_min, 1, "minor axis")):
            ax.clear()
            sel = slice(int(lo / cfg["dt"]), k + 1)
            future = slice(int(lo / cfg["dt"]), min(len(t), k + 1 + int(0.4 / cfg["dt"])))
            for f in range(nf):
                ax.plot(t[future], task.ref[future, f, axis] * scale, "--", color=FINGER_COLORS[f],
                        lw=0.9, alpha=0.6, dashes=(3, 2))
                ax.plot(t[sel], rollout.tip[sel, f, axis] * scale, color=FINGER_COLORS[f], lw=1.6)
            ax.axvline(t[k], color="#9aa0ab", lw=0.6, alpha=0.6)
            ax.set_xlim(lo, lo + window_s + 0.4)
            ax.set_ylim(-lim[axis], lim[axis])
            ax.set_ylabel(f"{name} (\\%)" if plt.rcParams["text.usetex"] else f"{name} (%)", fontsize=8)
            ax.grid(True, axis="both", alpha=0.25)
            ax.tick_params(labelsize=7)
        ax_maj.set_xticklabels([])
        ax_min.set_xlabel("time (s)", fontsize=8)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        if k % (stride * 25) == 0:
            print(f"frame {len(frames)}  t = {t[k]:.2f} s", flush=True)
    p.disconnect(client)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frames[len(frames) // 2]).save(args.out.with_suffix(".png"))
    imgs = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=160, dither=Image.NONE) for f in frames]
    imgs[0].save(args.out, save_all=True, append_images=imgs[1:], duration=int(1000 / args.fps), loop=0,
                 optimize=True, disposal=1)
    print(f"{args.out}  {len(frames)} frames  {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
