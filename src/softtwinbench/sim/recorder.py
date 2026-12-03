"""Dataset writer of the generator: keypoints, camera frames, inputs and ground truth.

A dataset directory holds::

    keypoints.npy         (T, F, N, 3) float32   world positions of the backbone keypoints (segment link
                                                 frames); fingers with n < N = max n are NaN-padded
    keypoints_2d.npy      (T, C, F, N, 2) float32 their pixel coordinates in each camera
    trajectory.json       per recorded frame: step, time, actuator torques u[finger][axis], keypoints
    groundtruth.json      gripper geometry and physics per finger, excitation, log schemas
    actuator_log.npz      per-joint torques, angles, friction saturation (see diagnostics.py)
    surface_markers.npz   marker positions, projections, visibility and depth (with markers)
    frames/<camera>/{rgb,masked}/frame_XXXX.png, frames/<camera>/depth/frame_XXXX.npy   (with frames)

``masked`` is the RGB frame with everything but the gripper (and markers) set to black.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .cameras import Camera
from .excitation import Excitation
from .gripper import SIM_DT, GripperSpec
from .markers import SurfaceMarkers, depth_at, visibility


class Recorder:
    def __init__(self, out_dir: Path, gripper: GripperSpec, cameras: list[Camera], client: int,
                 frames: bool = True, markers: SurfaceMarkers | None = None):
        self.out_dir = Path(out_dir)
        self.gripper, self.cameras, self._client = gripper, cameras, client
        self.frames, self.markers = frames, markers
        self._n = [f.n for f in gripper.fingers]
        self.trajectory, self._kp, self._kp2d = [], [], []
        self._marker_rows = {"markers_3d": [], "markers_2d": [], "visible": [], "depth": []}
        if frames:
            for cam in cameras:
                for kind in ("rgb", "depth", "masked"):
                    (self.out_dir / "frames" / cam.name / kind).mkdir(parents=True, exist_ok=True)

    def record(self, step: int, u: np.ndarray, keypoints: list[list[list[float]]], dt: float = SIM_DT) -> None:
        """One frame: ``u`` (F, 2) actuator torques, ``keypoints[finger]`` the world backbone points."""
        index = len(self.trajectory)
        marker_xyz = self.markers.update() if self.markers is not None else None
        kp2d, m2d, m_vis, m_depth = [], [], [], []
        for cam in self.cameras:
            seg = depth = None
            if self.frames:
                rgb, depth, seg = cam.capture(self._client)
                self._save_frame(cam.name, index, rgb, depth, seg)
            kp2d.append([cam.project(points) for points in keypoints])
            if marker_xyz is not None:
                pixels = cam.project(marker_xyz)
                m2d.append(pixels)
                if seg is not None:
                    m_vis.append(visibility(pixels, self.markers.body_ids, seg))
                    m_depth.append(depth_at(pixels, depth))
                else:                                   # not rendered: visibility unknown
                    m_vis.append(np.zeros(len(self.markers), dtype=np.uint8))
                    m_depth.append(np.full(len(self.markers), np.nan, np.float32))
        self._kp.append(self._pad(keypoints))
        self._kp2d.append(np.stack([self._pad(k) for k in kp2d]))
        if marker_xyz is not None:
            for key, value in zip(self._marker_rows, (marker_xyz, m2d, m_vis, m_depth)):
                self._marker_rows[key].append(value)
        self.trajectory.append({
            "step": step,
            "frame_index": index,
            "t": round(step * dt, 6),
            "u": [[round(float(v), 6) for v in uf] for uf in u],
            "backbone_positions": keypoints,
            "keypoints_2d": kp2d,
        })

    def _save_frame(self, camera: str, index: int, rgb: np.ndarray, depth: np.ndarray, seg: np.ndarray) -> None:
        root, name = self.out_dir / "frames" / camera, f"frame_{index:04d}"
        Image.fromarray(rgb).save(root / "rgb" / f"{name}.png")
        np.save(root / "depth" / f"{name}.npy", depth)
        Image.fromarray(rgb * (seg > 0).astype(np.uint8)[:, :, None]).save(root / "masked" / f"{name}.png")

    def _pad(self, per_finger: list) -> np.ndarray:
        """``(F, N, d)`` float32 from per-finger point lists, NaN-padded to ``N = max n``."""
        out = np.full((len(per_finger), max(self._n), len(per_finger[0][0])), np.nan, dtype=np.float32)
        for f, points in enumerate(per_finger):
            out[f, :len(points)] = np.asarray(points, dtype=np.float32)
        return out

    def save(self, excitation: Excitation, n_steps: int, record_every: int, log_schema: dict,
             dt: float = SIM_DT) -> None:
        """Write keypoints, markers, trajectory.json and groundtruth.json."""
        np.save(self.out_dir / "keypoints.npy", np.stack(self._kp))
        np.save(self.out_dir / "keypoints_2d.npy", np.stack(self._kp2d))
        if self.markers is not None:
            dtypes = {"markers_3d": np.float32, "markers_2d": np.float32, "visible": np.uint8, "depth": np.float32}
            np.savez(self.out_dir / "surface_markers.npz",
                     **{k: np.asarray(v, dtype=dtypes[k]) for k, v in self._marker_rows.items()})
        planar_flag = self.gripper.fingers[0].actuator.planar_flag
        trajectory = {
            "timestep_s": dt,
            "record_every_n_steps": record_every,
            "fps": 1.0 / (record_every * dt),
            "signal_type": excitation.signal,
            "signal_freq_rad_s": excitation.freq if excitation.signal == "sinusoidal" else None,
            "planar_flag": planar_flag,
            "mode": excitation.mode,
            "n_fingers": len(self.gripper.fingers),
            "n_axes": 2,
            "n_cameras": len(self.cameras),
            "cameras": self.gripper.cameras,
            "frames": self.trajectory,
        }
        (self.out_dir / "trajectory.json").write_text(json.dumps(trajectory, indent=2))
        gt = groundtruth(self.gripper, excitation, n_steps, dt)
        gt["diagnostics"] = {**log_schema, "record_every": record_every}
        if self.markers is not None:
            gt["surface_markers"] = self.markers.schema()
        (self.out_dir / "groundtruth.json").write_text(json.dumps(gt, indent=2))


def _finger_record(index: int, finger) -> dict:
    n, act = finger.n, finger.actuator
    return {
        "index": index,
        "angle_deg": finger.angle_deg,
        "position": [float(x) for x in finger.position],
        "yaw_deg": float(math.degrees(finger.yaw)),
        "yaml_file": finger.config,
        "n_segments": n,
        "actuator_length": act.actuator_length,
        "M_mass_per_segment": [finger.link_mass] * n,
        "tip_mass": finger.tip_mass,
        "axes": [{"axis": j.axis, "K_spring_stiffness": [j.spring_stiffness] * n,
                  "D_damping_limit_force": [j.joint_control_limit_force] * n} for j in act.joint_definitions],
    }


def groundtruth(gripper: GripperSpec, excitation: Excitation, n_steps: int, dt: float = SIM_DT) -> dict:
    """Ground-truth physics of the gripper and the excitation. The top-level ``n_segments_per_finger``,
    ``actuator_length``, ``M_mass_per_segment``, ``axes`` and ``yaml_file`` repeat finger 0."""
    fingers = [_finger_record(i, f) for i, f in enumerate(gripper.fingers)]
    f0 = fingers[0]

    def signature(f: dict) -> tuple:
        return f["n_segments"], tuple(tuple(a["K_spring_stiffness"]) for a in f["axes"]), tuple(f["M_mass_per_segment"])

    return {
        "planar_flag": gripper.fingers[0].actuator.planar_flag,
        "signal_type": excitation.signal,
        "mode": excitation.mode,
        "n_fingers": len(fingers),
        "heterogeneous": any(signature(f) != signature(f0) for f in fingers),
        "n_segments_per_finger": f0["n_segments"],
        "actuator_length": f0["actuator_length"],
        "palm": {"shape": gripper.palm["shape_type"], "dimensions": gripper.palm["dimensions"],
                 "mass": gripper.palm["mass"], "radius": gripper.palm_radius},
        "fingers": fingers,
        "M_mass_per_segment": f0["M_mass_per_segment"],
        "axes": f0["axes"],
        "sim_timestep_s": dt,
        "total_steps": n_steps,
        "yaml_file": f0["yaml_file"],
        "excitation": excitation.to_dict(n_steps, dt),
    }
