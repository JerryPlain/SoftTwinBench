"""From recordings to twin files: observation loading, per-finger identification, assembly.

Supervision channels::

    oracle          simulator keypoints (the reference)
    vision_classic  colour-marker detection + triangulation   (:mod:`.markers`)
    vision_fm       CoTracker3 marker tracks + triangulation  (:mod:`.cotracker`)

Vision observations are cached as ``<obs_root>/<classic|fm>/<recording>/keypoints.npy`` (world
frame, same layout as the oracle ``keypoints.npy``) next to a ``qa.json``; the CoTracker
tracks live in ``<obs_root>/fm/<recording>/tracks/``.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from ..twin import FingerGeometry, FingerTwin, GripperTwin, save
from .cotracker import observe_tracked_markers
from .dataset import Recording, load_recording
from .fit import PROTOCOL, fit_major, fit_minor, ratio_gate, structure_factor
from .markers import observe_markers
from .trust import axis_snr

SUPERVISIONS = ("oracle", "vision_classic", "vision_fm")
CHANNEL = {"vision_classic": "classic", "vision_fm": "fm"}


def load_config(path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def observation_dir(obs_root, supervision: str, recording: str) -> Path:
    return Path(obs_root) / CHANNEL[supervision] / recording


def observe(data_root, obs_root, recording: str, supervision: str, cfg: dict, workers: int = 0) -> dict:
    """Run the vision front-end of ``supervision`` on one recording and cache it; returns the QA.

    ``vision_fm`` triangulates cached CoTracker tracks (``<obs>/fm/<recording>/tracks``); the
    tracking itself is the GPU step of ``scripts/track_markers_cotracker.py``.
    """
    vis = cfg["vision"]
    path = Path(data_root) / recording
    out = observation_dir(obs_root, supervision, recording)
    if supervision == "vision_classic":
        kp, qa = observe_markers(path, vis["cameras"], vis["body_colors"], vis["exclude_cameras"], workers)
    else:
        kp, qa = observe_tracked_markers(path, out / "tracks", vis["cameras"], vis["body_colors"],
                                         vis["cotracker_visibility_min"])
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "keypoints.npy", kp)
    (out / "qa.json").write_text(json.dumps(qa, indent=2) + "\n")
    return qa


def load_observed(data_root, recording: str, supervision: str, obs_root=None) -> Recording:
    """A recording as seen through ``supervision`` (vision needs the cached observation)."""
    path = Path(data_root) / recording
    if supervision == "oracle":
        return load_recording(path)
    if supervision not in CHANNEL:
        raise ValueError(f"unknown supervision {supervision!r}; expected one of {SUPERVISIONS}")
    kp = observation_dir(obs_root, supervision, recording) / "keypoints.npy"
    if not kp.exists():
        raise FileNotFoundError(f"{kp} missing: run the {CHANNEL[supervision]} observation first")
    return load_recording(path, np.load(kp))


def identify_finger(major: Recording, minor: Recording, finger: int, *, gripper: str, supervision: str,
                    cfg: dict, oracle: tuple[Recording, Recording] | None = None) -> tuple[FingerTwin, dict]:
    """Axis-dedicated fit of one finger -> twin (gate verdict in ``meta['validation']``) and fit record.

    ``oracle`` (the same two recordings, oracle keypoints) enables the vision trust check.
    """
    fM, fX = major.fingers[finger], minor.fingers[finger]
    ax_major = fit_major(fM.y_major, fM.u[:, 0], major.dt, fM.m)
    ax_minor = fit_minor(fX.y_minor, fX.u[:, 1], minor.dt, fX.m, ax_major.gamma)
    validation = ratio_gate(ax_major.alpha, ax_minor.alpha, structure_factor(fM.n, cfg["structure_factor"]),
                            fM.k_ratio_true, float(cfg["gate_pct"]))
    meta = {"name": f"{gripper}_f{finger}_{supervision}", "gripper": gripper, "finger": finger,
            "supervision": supervision,
            "fit": {"protocol": PROTOCOL, "dataset_major": major.name, "dataset_minor": minor.name,
                    "rel_rmse_major": ax_major.rel_rmse, "rel_rmse_minor": ax_minor.rel_rmse},
            "validation": validation}
    if oracle is not None:
        snr_min = float(cfg["snr_min"])
        snr_major = axis_snr(oracle[0].fingers[finger].y_major, fM.y_major)["snr"]
        snr_minor = axis_snr(oracle[1].fingers[finger].y_minor, fX.y_minor)["snr"]
        meta["trust"] = {"snr_major": snr_major, "snr_minor": snr_minor, "snr_min": snr_min,
                         "trusted": bool(min(snr_major, snr_minor) >= snr_min)}
    twin = FingerTwin(m=fM.m, gamma=ax_major.gamma, alpha_major=ax_major.alpha, b_major=ax_major.b,
                      alpha_minor=ax_minor.alpha, b_minor=ax_minor.b, n=fM.n, L=fM.length / fM.n,
                      geometry=FingerGeometry(fM.position, fM.yaw_deg), nominal_z=fM.nominal_z, meta=meta)
    record = {**{k: meta[k] for k in ("name", "validation")}, "trust": meta.get("trust"),
              "major": asdict(ax_major), "minor": asdict(ax_minor)}
    return twin, record


def gripper_twin(fingers: list[FingerTwin], gripper: str, supervision: str) -> GripperTwin:
    return GripperTwin(sorted(fingers, key=lambda f: f.meta["finger"]),
                       meta={"name": f"{gripper}_{supervision}", "gripper": gripper, "supervision": supervision})


def save_twin(path, twin: FingerTwin | GripperTwin, overwrite: bool = False) -> Path:
    """Write a twin file; refuses to replace an existing one unless ``overwrite``."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists (pass overwrite to replace it)")
    return save(path, twin)
