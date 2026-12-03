#!/usr/bin/env python
"""Render the trailer: what SoftTwinBench does, in about 30 seconds.

Every frame is a simulated state of the homogeneous gripper (``sim/scene.py``: palm and fingers as
one SoMo / PyBullet multibody, exactly as the identification recordings simulate it), rendered after
the run. The fingers are driven by offset-free MPC whose only model is the twin identified from
camera images (``twins/homo/gripper_vision_classic.json``, tuned in ``configs/tuned``); objects are
unknown to it. The shots:

    1  the gripper, fingers in a travelling wave
    2  identification: the first seconds of the major-axis recording (``homo_f0_mt2_major`` in
       ``configs/datasets.yaml``, a 1-45 Hz chirp) seen by the four rig cameras, with the surface
       markers, rendered as the dataset renders them at 3x its resolution and cropped to the
       gripper (half speed)
    3  tracking: tip trails against the reference path; a pebble hits one finger (half speed)
    4  a ball dropped on the three fingertips and rolled around by the wave
    5  a ball pinched between the fingertips; its stand is removed and friction alone holds it
    6  the gripper again, title

Slow motion shows more simulated states per second (the rollouts are logged at 100 Hz); nothing is
interpolated. Display-only changes: finger, palm and floor colours, smooth meshes in place of the
faceted fingertip spheres (same centres and radius), white stripes on the balls (so that
rolling shows), shadows on the floor only, the dark backdrop with
depth fog, and the tip trails and reference paths, drawn from the logged tip points. Captions sit in the
letterbox bars, never over the picture.

    python scripts/render_trailer.py --out docs/assets/trailer               # CPU: --workers 16
    python scripts/render_trailer.py --renderer gl --out docs/assets/trailer  # GPU node (EGL)

writes ``<out>.mp4`` (1920 x 1080, 50 fps), ``<out>.gif`` (the picture only, for the README) and a
still ``<out>.png``.
"""
from __future__ import annotations

import argparse
import math
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
import numpy as np
import pybullet as p
import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from softtwinbench.control.build import load_config, load_twin, make_controller
from softtwinbench.control.tasks import Task
from softtwinbench.sim.cameras import Camera
from softtwinbench.sim.excitation import Excitation
from softtwinbench.sim.gripper import SIM_DT
from softtwinbench.sim.markers import SurfaceMarkers
from softtwinbench.sim.scene import ScenePlant, sphere_mesh

ROOT = Path(__file__).resolve().parents[1]
W, H, BAR = 1920, 1080, 132                  # frame and letterbox bars: picture 1920 x 816
PH = H - 2 * BAR
FPS = 50
LOG_DT = 0.01                                # rollouts logged at 100 Hz
FINGER_RGB = [(238, 102, 119), (102, 204, 238), (247, 196, 92)]
BALL_RGBA = (0.93, 0.45, 0.20, 1.0)
RIG_RECORDING = "homo_f0_mt2_major"
BALL_STRIPES = ((84, 96), (37, 43), (137, 143))   # latitude bands (deg) of the white stripes
RIG_CROP = [0.5, 0.5, 0.5, 0.75]             # centre crop of each rig camera (side, side, side, top)


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def ramp(t, t0, t1):
    return smooth((t - t0) / (t1 - t0))


# ---- rollouts ------------------------------------------------------------------------------------
def controller(cfg):
    twin = load_twin(ROOT / "twins", "homo", "vision_classic")
    return make_controller("MPC-OF", cfg, "somo", "homo", twin)


def run(plant: ScenePlant, ctrl, ref: np.ndarray) -> dict:
    task = Task("trailer", plant.dt, ref)
    x = plant.reset()
    ctrl.reset(plant, task)
    for k in range(task.steps):
        x = plant.step(ctrl.act(x, task.window(k, ctrl.horizon)))
    snap = plant.snapshot()
    snap["ref"] = ref
    snap["rest_tips"] = np.array(plant.log[0][2])          # tip points at rest (logged at reset)
    snap["local_to_world"] = [plant.local_to_world(f, np.eye(2)) for f in range(len(plant.fingers))]
    return snap


def wave_rollout(cfg, ctrl) -> dict:
    """Travelling wave, radial (major) with a little minor swirl; a pebble at 7 s."""
    plant = ScenePlant("homo", dt=cfg["dt"], sim_dt=cfg["plant"]["sim_dt"], log_dt=LOG_DT)
    t = np.arange(int(round(12.0 / plant.dt)) + 1) * plant.dt
    ph = 2 * np.pi * np.arange(3) / 3
    w = 2 * np.pi * 0.32 * t[:, None] + ph
    env = ramp(t, 0.2, 1.6)[:, None]
    ref = np.stack([env * (0.04 + 0.26 * np.sin(w)), env * 0.045 * np.cos(w)], -1)

    def pebble(pl):
        tip = pl.tip_points()[0]
        start = tip + np.array([2.2, -0.6, -0.55])
        aim = tip + np.array([0.0, 0.0, -0.55])
        v = 9.0 * (aim - start) / np.linalg.norm(aim - start)
        pl.add_sphere("pebble", 0.11, 0.03, start, (0.95, 0.95, 0.97, 1.0), velocity=v)
    plant.events[int(round(7.0 / plant.dt))] = [pebble]
    return run(plant, ctrl, ref)


def ball_rollout(cfg, ctrl, amplitude: float = 0.12) -> dict:
    """A 0.75-radius ball dropped on the fingertips, then rolled by the wave."""
    plant = ScenePlant("homo", dt=cfg["dt"], sim_dt=cfg["plant"]["sim_dt"], log_dt=LOG_DT)
    t = np.arange(int(round(11.0 / plant.dt)) + 1) * plant.dt
    ph = 2 * np.pi * np.arange(3) / 3
    w = 2 * np.pi * 0.28 * (t[:, None] - 2.0) + ph
    env = ramp(t, 2.0, 3.6)[:, None]
    ref = np.stack([env * amplitude * np.sin(w), env * 0.045 * np.cos(w)], -1)

    def drop(pl):
        c, r = pl.tip_centres(), pl.tip_radius()
        rho = np.linalg.norm(c[:, :2], axis=1).mean()
        z = c[:, 2].mean() + math.sqrt((0.75 + r) ** 2 - rho ** 2) + 0.35
        pl.add_sphere("ball", 0.75, 0.04, [0.0, 0.0, z], BALL_RGBA, friction=0.9, rolling_friction=0.001)
    plant.on_reset = drop
    return run(plant, ctrl, ref)


def grasp_rollout(cfg, ctrl) -> dict:
    """A small ball on a stand between the fingertips: close, remove the stand at 3.4 s, move."""
    plant = ScenePlant("homo", dt=cfg["dt"], sim_dt=cfg["plant"]["sim_dt"], log_dt=LOG_DT)
    t = np.arange(int(round(11.0 / plant.dt)) + 1) * plant.dt
    ph = 2 * np.pi * np.arange(3) / 3
    close, wave = ramp(t, 0.6, 2.2)[:, None], ramp(t, 4.5, 6.0)[:, None]
    w = 2 * np.pi * 0.3 * (t[:, None] - 4.5) + ph
    ref = np.stack([close * 0.12 + wave * 0.05 * np.sin(w), wave * 0.04 * np.cos(w)], -1)

    def setup(pl):
        zc, R = pl.tip_centres()[:, 2].mean(), 0.24            # pinched at its equator
        base = pl.gripper.palm_height + 0.1
        pl.add_cylinder("stand", 0.09, zc - R - base, [0, 0, base + (zc - R - base) / 2])
        # finger contact friction is the benchmark's 0.5; Bullet multiplies: 2.0 x 0.5 = 1.0
        pl.add_sphere("ball", R, 0.02, [0, 0, zc + 0.005], BALL_RGBA, friction=2.0, rolling_friction=0.002)
    plant.on_reset = setup
    plant.events[int(round(3.4 / plant.dt))] = [lambda pl: pl.remove("stand")]
    return run(plant, ctrl, ref)


def rig_rollout() -> dict:
    """The identification recording's first seconds, simulated as the generator does (1 ms steps)."""
    cfg = yaml.safe_load((ROOT / "configs" / "datasets.yaml").read_text())
    entry = next(g[RIG_RECORDING] for g in cfg.values() if isinstance(g, dict) and RIG_RECORDING in g)
    keys = ("signal", "mode", "max_torque", "axis_gains", "chirp_f0", "chirp_f1", "freq", "seed")
    exc = Excitation(**{k: entry[k] for k in keys if k in entry})
    n = int(round(2.6 / SIM_DT))
    plant = ScenePlant(entry["gripper"], dt=0.01, sim_dt=SIM_DT, log_dt=0.01)
    plant.run_torques(exc.torques(int(entry["steps"]), len(plant.fingers))[:n], log_every=10)
    return plant.snapshot()


# ---- timeline ------------------------------------------------------------------------------------
#: shots: (rollout, [(sim t0, sim t1, playback speed), ...], camera keys, captions); camera keys are
#: (screen time in the shot, distance, yaw, pitch, look-at height, field of view)
SHOTS = [
    ("wave", [(1.0, 4.4, 1.0)],
     [(0.0, 7.5, 15, -42, 1.6, 36), (3.4, 4.6, 70, -16, 1.7, 38)],
     [(0.15, 3.3, "a soft three-finger gripper  ·  each finger 10 segments, 2 bending axes")]),
    ("rig", [(0.0, 2.4, 0.5)], None,
     [(0.1, 4.7, "identification: four cameras film coloured markers while the fingers are excited  ·  half speed")]),
    ("wave", [(4.6, 6.8, 1.0), (6.8, 7.6, 0.5), (7.6, 9.4, 1.0)],
     [(0.0, 4.4, 95, -38, 2.0, 40), (1.9, 3.9, 150, -16, 1.8, 42), (3.5, 3.7, 175, -10, 1.8, 42),
      (5.9, 4.4, 215, -30, 1.9, 40)],
     [(0.1, 2.3, "offset-free MPC on the camera-identified twin: tip paths against the reference"),
      (2.3, 3.9, "hit by a pebble  ·  half speed"), (4.0, 5.9, "and back on its path")]),
    ("ball", [(0.0, 1.6, 1.0), (4.2, 8.6, 1.0)],
     [(0.0, 5.6, 35, -14, 2.4, 40), (1.6, 4.8, 60, -22, 2.6, 40), (6.0, 4.9, 140, -34, 2.6, 40)],
     [(0.1, 1.6, "a ball dropped on the fingertips"),
      (1.7, 6.0, "rolled around by the fingers  ·  the twin knows nothing about it")]),
    ("grasp", [(0.4, 4.6, 1.0), (5.6, 8.8, 1.0)],          # camera looks through the gaps between fingers
     [(0.0, 3.9, 345, -22, 2.1, 40), (2.4, 3.1, 30, -12, 2.2, 42), (4.2, 3.0, 25, -10, 2.25, 42),
      (7.4, 2.5, 40, -4, 2.35, 46)],
     [(0.1, 2.9, "a ball on a stand, pinched between three fingertips"),
      (3.0, 4.2, "the stand is removed: friction alone holds it"), (4.4, 7.3, "and moved while held")]),
    ("wave", [(9.4, 12.0, 1.0)],
     [(0.0, 4.8, 20, -22, 1.8, 40), (2.6, 8.2, 70, -45, 1.5, 34)],
     [(0.3, 2.6, "SoftTwinBench  ·  vision-identified twins  ·  PID · MPC · MPPI · PPO · SAC")]),
]
CROSSFADE = 0.25                              # s, between shots
TRAIL_S = [1.2, 0.0, 3.2, 1.0, 0.8, 1.6]      # length of the tip trails per shot (s)


def frame_list() -> list[tuple[int, str, int, float, float]]:
    """Every output frame: (shot, rollout, log index, screen time in the shot, sim time)."""
    out = []
    for s, (name, pieces, _, _) in enumerate(SHOTS):
        tau = 0.0
        for t0, t1, speed in pieces:
            n = int(round((t1 - t0) / speed * FPS))
            for i in range(n):
                t_sim = t0 + i * speed / FPS
                out.append((s, name, int(round(t_sim / LOG_DT)), tau + i / FPS, t_sim))
            tau += n / FPS
    return out


def shot_length(s: int) -> float:
    return sum(int(round((t1 - t0) / sp * FPS)) for t0, t1, sp in SHOTS[s][1]) / FPS


# ---- rendering -----------------------------------------------------------------------------------
def camera_at(t: float, keys) -> np.ndarray:
    times = [k[0] for k in keys]
    if t <= times[0]:
        return np.array(keys[0][1:], float)
    i = min(len(keys) - 2, int(np.searchsorted(times, t)) - 1)
    a, b = np.array(keys[i][1:], float), np.array(keys[i + 1][1:], float)
    return a + (b - a) * smooth((t - keys[i][0]) / (keys[i + 1][0] - keys[i][0]))


def style(plant: ScenePlant) -> None:
    """Display colours: graphite palm, fingers tinted per finger, coloured tips, dark floor."""
    c = plant.client
    p.changeVisualShape(plant.plane, -1, rgbaColor=[0.16, 0.17, 0.20, 1], physicsClientId=c)
    segments = {link for fj in plant.joints for link in fj.links}
    for j in range(-1, p.getNumJoints(plant.body, physicsClientId=c)):
        if j not in segments and j not in plant.tip_links:
            p.changeVisualShape(plant.body, j, rgbaColor=[0.12, 0.13, 0.15, 1], physicsClientId=c)
    for f, fj in enumerate(plant.joints):
        col = np.array(FINGER_RGB[f]) / 255
        for i, link in enumerate(fj.links):
            w = 0.25 + 0.2 * i / (len(fj.links) - 1)
            p.changeVisualShape(plant.body, link, rgbaColor=[*(0.9 * (1 - w) + col * w), 1],
                                specularColor=[0.3, 0.3, 0.3], physicsClientId=c)
        p.changeVisualShape(plant.body, plant.tip_links[f], rgbaColor=[*col, 1], physicsClientId=c)


class Renderer:
    def __init__(self, snaps: dict, renderer: str, ss: int):
        self.renderer = p.ER_BULLET_HARDWARE_OPENGL if renderer == "gl" else p.ER_TINY_RENDERER
        self.ss, self.snaps, self.plants = ss, snaps, {}
        for name, snap in snaps.items():
            plant = ScenePlant.replay(snap, egl=renderer == "gl")
            if name == "rig":
                spec = plant.gripper
                self.markers = SurfaceMarkers(plant.joints, [f.half_extents for f in spec.fingers], plant.client)
                self.markers.create_bodies()
                self.rig_cams = [Camera.from_config({**cam, "width": 3 * cam.get("width", 640),
                                                     "height": 3 * cam.get("height", 480)}) for cam in spec.cameras]
            else:
                style(plant)
                self._smooth_tips(plant)
                self._stripes(plant)
            self.plants[name] = plant
        self.background = (np.linspace(0.11, 0.025, PH)[:, None, None] * np.array([0.78, 0.86, 1.0]) * 255
                           * np.ones((PH, W, 3)))

    def _smooth_tips(self, plant: ScenePlant) -> None:
        """Display the fingertip spheres with a smooth mesh: same centre and radius (PyBullet's sphere
        primitive renders faceted); the physical tips are hidden."""
        r = plant.tip_radius()
        plant.tip_overlays = []
        for f, j in enumerate(plant.tip_links):
            p.changeVisualShape(plant.body, j, rgbaColor=[0, 0, 0, 0], physicsClientId=plant.client)
            vis = p.createVisualShape(p.GEOM_MESH, fileName=str(sphere_mesh(r)),
                                      rgbaColor=[*(np.array(FINGER_RGB[f]) / 255), 1], specularColor=[0.5] * 3,
                                      physicsClientId=plant.client)
            plant.tip_overlays.append(p.createMultiBody(0, -1, vis, physicsClientId=plant.client))

    def _stripes(self, plant: ScenePlant) -> None:
        """White latitude stripes laid over the ball, turning with it, so that rolling shows."""
        plant.stripes = None
        if "ball" in plant.objects:
            r = plant.object_specs["ball"][1]["radius"]
            vis = p.createVisualShape(p.GEOM_MESH, fileName=str(sphere_mesh(1.006 * r, bands=BALL_STRIPES)),
                                      rgbaColor=[0.97, 0.96, 0.93, 1], specularColor=[0.4] * 3,
                                      physicsClientId=plant.client)
            plant.stripes = p.createMultiBody(0, -1, vis, physicsClientId=plant.client)

    def rig(self, k: int) -> np.ndarray:
        """The four identification cameras, as the dataset renders them, in a 2 x 2 grid."""
        plant = self.plants["rig"]
        plant.show(k)
        self.markers.update()
        th = (PH - 12) // 2
        tw = th * 4 // 3
        canvas = Image.fromarray(self.background.astype(np.uint8))
        x0 = (W - 2 * tw - 12) // 2
        for i, cam in enumerate(self.rig_cams):
            rgb = cam.capture(plant.client)[0]                  # the rig camera, at 3x its resolution
            crop = RIG_CROP[i]
            h, w = rgb.shape[:2]
            ch, cw = int(h * crop), int(w * crop)
            rgb = rgb[(h - ch) // 2:(h + ch) // 2, (w - cw) // 2:(w + cw) // 2]
            tile = Image.fromarray(rgb).resize((tw, th), Image.LANCZOS)
            canvas.paste(tile, (x0 + (i % 2) * (tw + 12), 4 + (i // 2) * (th + 4)))
        return np.asarray(canvas)

    def scene(self, name: str, k: int, cam: np.ndarray, trail_s: float = 1.4, show_ref: bool = False) -> np.ndarray:
        plant, snap = self.plants[name], self.snaps[name]
        plant.show(k)
        for body, x in zip(plant.tip_overlays, plant.tip_centres()):
            p.resetBasePositionAndOrientation(body, x.tolist(), [0, 0, 0, 1], physicsClientId=plant.client)
        if plant.stripes is not None:
            pos, orn = p.getBasePositionAndOrientation(plant.objects["ball"], physicsClientId=plant.client)
            p.resetBasePositionAndOrientation(plant.stripes, pos, orn, physicsClientId=plant.client)
        dist, yaw, pitch, tz, fov = cam
        view = p.computeViewMatrixFromYawPitchRoll([0, 0, tz], dist, yaw, pitch, 0, 2)
        near, far = 0.05, 60.0
        proj = p.computeProjectionMatrixFOV(fov, W / PH, near, far)
        ss = self.ss
        light = dict(lightDirection=[0.6, 0.9, 1.6], lightColor=[1.0, 0.97, 0.92], lightAmbientCoeff=0.45,
                     lightDiffuseCoeff=0.7, lightSpecularCoeff=0.25)
        shots = [p.getCameraImage(W * ss, PH * ss, view, proj, renderer=self.renderer, shadow=sh, **light,
                                  physicsClientId=plant.client) for sh in (0, 1)]
        seg_full = np.asarray(shots[0][4], np.int32).reshape(PH * ss, W * ss)
        plain, shadowed = (np.asarray(sh[2], np.uint8).reshape(PH * ss, W * ss, 4)[..., :3] for sh in shots)
        # shadows on the floor only: the shadow map stripes the fingers themselves (shadow acne)
        rgb = np.where((seg_full == plant.plane)[..., None], shadowed, plain)
        rgb = np.asarray(Image.fromarray(rgb).resize((W, PH), Image.LANCZOS), float)
        depth = np.asarray(shots[0][3], np.float32).reshape(PH * ss, W * ss)[::ss, ::ss]
        seg = seg_full[::ss, ::ss]
        z = far * near / (far - (far - near) * depth)
        fog = np.clip((z - (dist + 1.5)) / 9.0, 0, 1)[..., None]
        fog[seg < 0] = 1.0
        img = rgb * (1 - fog) + self.background * fog

        mvp = np.array(proj).reshape(4, 4, order="F") @ np.array(view).reshape(4, 4, order="F")

        def px(points):
            h = np.c_[points, np.ones(len(points))] @ mvp.T
            return np.c_[(h[:, 0] / h[:, 3] + 1) / 2 * W, (1 - (h[:, 1] / h[:, 3] + 1) / 2) * PH]

        layer = Image.new("RGB", (W, PH))
        draw = ImageDraw.Draw(layer)
        n = int(round(trail_s / snap["log_dt"]))
        hist = np.array([e[2] for e in snap["log"][max(0, k - n):k + 1]])         # (n, fingers, 3)
        for f in range(hist.shape[1]):
            pts = px(hist[:, f])
            for i in range(1, len(pts)):
                a = i / len(pts)
                draw.line([tuple(pts[i - 1]), tuple(pts[i])], fill=tuple(int(c * a) for c in FINGER_RGB[f]), width=6)
        if show_ref:                                    # dashed: the reference over the last period
            ref, rest = snap["ref"], snap["rest_tips"]
            j = min(len(ref) - 1, int(round(k * snap["log_dt"] / snap["dt"])))
            for f in range(ref.shape[1]):
                seg_ref = ref[max(0, j - 160):j + 1, f]
                world = rest[f] + np.c_[seg_ref @ snap["local_to_world"][f], np.zeros(len(seg_ref))]
                pts = px(world)
                for i in range(0, len(pts) - 3, 6):
                    draw.line([tuple(pts[i]), tuple(pts[i + 3])], fill=(205, 210, 220), width=3)
        glow = np.asarray(layer.filter(ImageFilter.GaussianBlur(7)), float)
        img = np.clip(img + 0.9 * glow + 0.75 * np.asarray(layer, float), 0, 255)
        return img.astype(np.uint8)


def compose(picture: np.ndarray, captions: list[str], alpha: list[float], fade: float, fonts) -> np.ndarray:
    canvas = Image.new("RGB", (W, H), (6, 7, 10))
    canvas.paste(Image.fromarray((picture * fade).astype(np.uint8)), (0, BAR))
    d = ImageDraw.Draw(canvas)
    d.text((48, (BAR - 30) / 2), "SoftTwinBench", font=fonts["title"], fill=(236, 238, 242))
    sub = "SoMo / PyBullet  ·  offset-free MPC on a vision-identified twin"
    d.text((W - 48 - d.textlength(sub, font=fonts["small"]), (BAR - 22) / 2), sub, font=fonts["small"],
           fill=(140, 146, 158))
    for text, a in zip(captions, alpha):
        x = (W - d.textlength(text, font=fonts["caption"])) / 2
        d.text((x, H - BAR + (BAR - 30) / 2), text, font=fonts["caption"], fill=tuple(int(228 * a) for _ in range(3)))
    return np.asarray(canvas)


def render_pictures(snap: dict, name: str, indices: list[int], renderer: str, ss: int, out_dir: Path) -> None:
    """The pictures (no bars, no fades) of frames ``indices``, all of rollout ``name``. One rollout per
    process: PyBullet's OpenGL plugin mixes up bodies of different clients in one process."""
    frames = frame_list()
    r = Renderer({name: snap}, renderer, ss)
    t_clock = time.time()
    for done, i in enumerate(indices, 1):
        s, rollout, k, tau, _ = frames[i]
        assert rollout == name
        img = r.rig(k) if name == "rig" else r.scene(name, k, camera_at(tau, SHOTS[s][2]), trail_s=TRAIL_S[s],
                                                     show_ref=(s == 2 and tau < 2.3))
        Image.fromarray(img).save(out_dir / f"{i:05d}.png")
        if done % 50 == 0:
            print(f"{name}: {done}/{len(indices)}  {(time.time() - t_clock) / done:.2f} s/frame", flush=True)


def tasks(n_workers: int) -> list[tuple[str, list[int]]]:
    """Frames grouped by rollout and cut into chunks, about two per worker."""
    frames = frame_list()
    by_name: dict[str, list[int]] = {}
    for i, f in enumerate(frames):
        by_name.setdefault(f[1], []).append(i)
    size = max(1, math.ceil(len(frames) / (2 * n_workers)))
    return [(name, idx[j:j + size]) for name, idx in by_name.items() for j in range(0, len(idx), size)]


def render_all(snaps: dict, tmp: Path, args) -> None:
    (tmp / "snaps.pkl").write_bytes(pickle.dumps(snaps))
    todo = tasks(args.workers)
    (tmp / "tasks.pkl").write_bytes(pickle.dumps(todo))
    running: list[subprocess.Popen] = []
    for k in range(len(todo)):
        while len(running) >= args.workers:
            time.sleep(1.0)
            for pr in [pr for pr in running if pr.poll() is not None]:
                if pr.returncode:
                    raise SystemExit(f"a rendering process failed; pictures so far in {tmp}")
                running.remove(pr)
        running.append(subprocess.Popen([sys.executable, __file__, "--renderer", args.renderer, "--supersample",
                                         str(args.supersample), "--worker", str(tmp), str(k)]))
    if any(pr.wait() for pr in running):
        raise SystemExit(f"a rendering process failed; pictures so far in {tmp}")


def ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise SystemExit("MP4 encoding needs ffmpeg: pip install -e '.[render]'") from None
        return exe


def encode(tmp: Path, args) -> None:
    """Crossfades, fades, bars and captions over the pictures; ``<out>.mp4``, the README GIF (picture
    only) and a still."""
    frames = frame_list()
    n, total = len(frames), len(frames) / FPS
    starts = np.cumsum([0] + [int(round(shot_length(s) * FPS)) for s in range(len(SHOTS))])
    font = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf")
    bold = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")
    fonts = {"title": ImageFont.truetype(bold, 28), "small": ImageFont.truetype(font, 20),
             "caption": ImageFont.truetype(font, 26)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
                             "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                             str(args.out.with_suffix(".mp4"))], stdin=subprocess.PIPE)
    step, gh = max(1, round(FPS / args.gif_fps)), round(args.gif_width * PH / W)
    gif = []
    for i, (s, _, _, tau, _) in enumerate(frames):
        img = np.asarray(Image.open(tmp / f"{i:05d}.png"), float)
        if s > 0 and tau < CROSSFADE:                    # crossfade from the previous shot's last frame
            w = smooth(tau / CROSSFADE)
            img = w * img + (1 - w) * np.asarray(Image.open(tmp / f"{starts[s] - 1:05d}.png"), float)
        texts, alphas = [], []
        for c0, c1, text in SHOTS[s][3]:
            if c0 <= tau <= c1:
                texts.append(text)
                alphas.append(float(min(1.0, (tau - c0) / 0.25, (c1 - tau) / 0.25)))
        fade = float(min(1.0, i / FPS / 0.5, (total - i / FPS) / 0.6))
        frame = compose(img, texts, alphas, fade, fonts)
        proc.stdin.write(frame.tobytes())
        if i % step == 0 and i >= FPS // 2:                # the GIF starts after the fade-in
            gif.append(Image.fromarray(frame[BAR:H - BAR]).resize((args.gif_width, gh), Image.LANCZOS))
        if i == int(n * 0.62):
            Image.fromarray(frame).save(args.out.with_suffix(".png"))
    proc.stdin.close()
    if proc.wait():
        raise SystemExit("ffmpeg failed")
    pal = [g.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(args.out.with_suffix(".gif"), save_all=True, append_images=pal[1:], duration=int(1000 / args.gif_fps),
                loop=0, optimize=True, disposal=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "assets" / "trailer")
    ap.add_argument("--renderer", choices=["tiny", "gl"], default="tiny",
                    help="tiny: CPU (TinyRenderer); gl: OpenGL through EGL, for a GPU node")
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1, help="rendering processes")
    ap.add_argument("--gif-width", type=int, default=540)
    ap.add_argument("--gif-fps", type=float, default=10.0)
    ap.add_argument("--tmp", type=Path, default=None, help="directory for the frame pictures (a few GB)")
    ap.add_argument("--worker", nargs=2, metavar=("DIR", "TASK"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:                                     # a rendering process started by render_all()
        tmp, k = Path(args.worker[0]), int(args.worker[1])
        name, indices = pickle.loads((tmp / "tasks.pkl").read_bytes())[k]
        snap = pickle.loads((tmp / "snaps.pkl").read_bytes())[name]
        render_pictures(snap, name, indices, args.renderer, args.supersample, tmp)
        return

    cfg = load_config(ROOT / "configs" / "benchmark.yaml",
                      ROOT / "configs" / "tuned" / "MPC-OF_vision_classic_somo_homo.yaml")
    ctrl = controller(cfg)
    t0 = time.time()
    snaps = {"wave": wave_rollout(cfg, ctrl), "ball": ball_rollout(cfg, ctrl), "grasp": grasp_rollout(cfg, ctrl),
             "rig": rig_rollout()}
    print(f"rollouts {time.time() - t0:.0f} s", flush=True)
    for name in ("ball", "grasp"):
        z = snaps[name]["log"][-1][1]["ball"][0][2]
        print(f"{name}: ball height at the end {z:.2f}", flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="trailer_", dir=args.tmp))       # kept if anything below fails
    render_all(snaps, tmp, args)
    encode(tmp, args)
    shutil.rmtree(tmp)
    n = len(frame_list())
    print(f"wrote {args.out}.mp4 / .gif / .png  ({n} frames, {n / FPS:.1f} s)")


if __name__ == "__main__":
    main()
