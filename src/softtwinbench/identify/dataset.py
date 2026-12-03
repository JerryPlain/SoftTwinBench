"""Recordings: one generated dataset directory, read as per-finger local-frame motion.

A recording directory holds

    keypoints.npy       (T, F, N_max, 3) world backbone nodes, NaN-padded for shorter fingers
    trajectory.json     per frame: time ``t`` and input ``u`` (F, 2) = [major, minor] torque
    groundtruth.json    finger designs: base position, yaw, segment count, mass, joint stiffness
    frames/<cam>/rgb/   rendered camera images (only needed by the vision front-ends)

Every finger is expressed in its own local frame (base at the origin, yaw removed): local
``y`` is the major bending axis, local ``x`` the minor one and local ``z`` runs along the
backbone. The transverse displacements of the nodes are their local ``y`` / ``x``
coordinates, so a straight finger at rest sits at zero.

Observations come either from the simulator (oracle keypoints) or from vision; vision
keypoints use the same ``(T, F, N_max, 3)`` world layout and simply replace the oracle ones.
The design rest pose ``nominal_z`` is always read from the first oracle frame, which is the
undeformed design geometry (no dynamics), and the segment mass ``m`` is the design mass of
the finger configuration: the twin identifies stiffness, damping and input gain, not mass.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Recordings stored before the finger configurations were renamed carry the old names.
RENAMED_DESIGNS = {"finger_2axis": "B_base", "finger_A_soft": "A_soft", "finger_D_heavy": "D_heavy",
                   "finger_E_mixed": "E_mixed"}


@dataclass
class FingerRecord:
    """One finger of a recording, in its local frame."""

    index: int
    design: str               # finger configuration the generator used
    n: int                    # backbone nodes (= segments)
    m: float                  # design mass per segment
    length: float             # actuator length (same units as the keypoints)
    position: tuple[float, float, float]
    yaw_deg: float
    k_ratio_true: float       # design joint stiffness, minor / major
    u: np.ndarray             # (T, 2) input torque [major, minor]
    y_major: np.ndarray       # (T, n) local-y displacement (NaN = not observed)
    y_minor: np.ndarray       # (T, n) local-x displacement
    nominal_z: np.ndarray     # (n,) rest heights along the backbone


@dataclass
class Recording:
    name: str
    path: Path
    dt: float
    fingers: list[FingerRecord]
    groundtruth: dict


def rotate_z(points: np.ndarray, angle_deg: float) -> np.ndarray:
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return points @ R.T


def to_local(points: np.ndarray, position, yaw_deg: float) -> np.ndarray:
    """World points ``(..., 3)`` -> the finger's local frame (base origin, yaw removed)."""
    return rotate_z(points - np.asarray(position), -yaw_deg)


def _design(gt: dict, finger: dict, key: str, gripper_key: str | None = None):
    """A finger's design value, falling back to the gripper-wide one."""
    return finger[key] if key in finger else gt[gripper_key or key]


def finger_design(gt: dict, finger: dict) -> str:
    """Finger configuration under ``configs/fingers``, e.g. ``A_soft`` or ``probes/n6``."""
    name = Path(_design(gt, finger, "yaml_file")).with_suffix("").as_posix()
    return RENAMED_DESIGNS.get(name, name)


def finger_segments(gt: dict, finger: dict) -> int:
    return int(_design(gt, finger, "n_segments", "n_segments_per_finger"))


def design_stiffness_ratio(gt: dict, finger: dict) -> float:
    """Design joint stiffness ratio minor / major (axis 1 = local x, axis 0 = local y)."""
    axes = _design(gt, finger, "axes")
    return float(axes[1]["K_spring_stiffness"][0]) / float(axes[0]["K_spring_stiffness"][0])


def load_recording(path, keypoints: np.ndarray | None = None) -> Recording:
    """Read ``path``; ``keypoints`` (world, ``(T, F, N_max, 3)``) replaces the oracle ones."""
    path = Path(path)
    traj = json.loads((path / "trajectory.json").read_text())
    gt = json.loads((path / "groundtruth.json").read_text())
    u = np.array([f["u"] for f in traj["frames"]])
    if u.ndim != 3 or u.shape[-1] != 2:
        raise ValueError(f"{path.name}: expected a two-axis input (T, F, 2), got {u.shape}")
    ts = np.array([f["t"] for f in traj["frames"]])
    oracle = np.load(path / "keypoints.npy")
    kp = oracle if keypoints is None else keypoints
    T = min(kp.shape[0], u.shape[0])
    kp, u = kp[:T], u[:T]

    fingers = []
    for k, fg in enumerate(gt["fingers"]):
        n = finger_segments(gt, fg)
        local = to_local(kp[:, k, :n], fg["position"], fg["yaw_deg"])
        rest = to_local(oracle[0, k, :n], fg["position"], fg["yaw_deg"])
        fingers.append(FingerRecord(
            index=k, design=finger_design(gt, fg), n=n,
            m=float(_design(gt, fg, "M_mass_per_segment")[0]),
            length=float(_design(gt, fg, "actuator_length")),
            position=tuple(float(v) for v in fg["position"]), yaw_deg=float(fg["yaw_deg"]),
            k_ratio_true=design_stiffness_ratio(gt, fg), u=u[:, k],
            y_major=local[:, :, 1], y_minor=local[:, :, 0], nominal_z=rest[:, 2]))
    return Recording(name=path.name, path=path, dt=float(ts[1] - ts[0]), fingers=fingers,
                     groundtruth=gt)
