"""Twin files (JSON).

``softtwinbench.finger_twin.v1``::

    {"schema": "softtwinbench.finger_twin.v1", "name": "homo_f0_vision_classic",
     "gripper": "homo", "finger": 0, "supervision": "vision_classic",
     "n": 10, "L": 0.2, "m": 0.00294, "gamma": 0.00506,
     "axes": {"major": {"alpha": ..., "b": ...}, "minor": {"alpha": ..., "b": ...}},
     "geometry": {"position": [x, y, z], "yaw_deg": 90.0},
     "nominal_backbone_z": [...],
     "fit": {...}, "validation": {...}}

``softtwinbench.gripper_twin.v1``::

    {"schema": "softtwinbench.gripper_twin.v1", "name": "homo_vision_classic",
     "gripper": "homo", "supervision": "vision_classic", "fingers": [<finger twin>, ...]}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .finger import FingerGeometry, FingerTwin, GripperTwin

FINGER_SCHEMA = "softtwinbench.finger_twin.v1"
GRIPPER_SCHEMA = "softtwinbench.gripper_twin.v1"


def finger_from_dict(d: dict) -> FingerTwin:
    ax = d["axes"]
    g = d.get("geometry", {})
    return FingerTwin(
        m=d["m"], gamma=d["gamma"],
        alpha_major=ax["major"]["alpha"], b_major=ax["major"]["b"],
        alpha_minor=ax["minor"]["alpha"], b_minor=ax["minor"]["b"],
        n=d["n"], L=d["L"],
        geometry=FingerGeometry(tuple(g.get("position", (0.0, 0.0, 0.0))), g.get("yaw_deg", 0.0)),
        nominal_z=d.get("nominal_backbone_z"), meta=d,
    )


def finger_to_dict(t: FingerTwin) -> dict:
    head = {k: t.meta[k] for k in ("name", "gripper", "finger", "supervision") if k in t.meta}
    tail = {k: v for k, v in t.meta.items() if k not in head and k not in ("schema", "axes", "geometry")}
    return {"schema": FINGER_SCHEMA, **head, "n": t.n, "L": t.L, "m": t.m, "gamma": t.gamma,
            "axes": {"major": {"alpha": t.alpha_major, "b": t.b_major},
                     "minor": {"alpha": t.alpha_minor, "b": t.b_minor}},
            "geometry": {"position": list(t.geometry.position), "yaw_deg": t.geometry.yaw_deg},
            "nominal_backbone_z": np.asarray(t.nominal_z, float).tolist(), **tail}


def load_finger(path) -> FingerTwin:
    d = json.loads(Path(path).read_text())
    if d.get("schema") != FINGER_SCHEMA:
        raise ValueError(f"{path}: not a {FINGER_SCHEMA} file")
    return finger_from_dict(d)


def load_gripper(path) -> GripperTwin:
    d = json.loads(Path(path).read_text())
    if d.get("schema") != GRIPPER_SCHEMA:
        raise ValueError(f"{path}: not a {GRIPPER_SCHEMA} file")
    return GripperTwin([finger_from_dict(f) for f in d["fingers"]],
                       meta={k: v for k, v in d.items() if k != "fingers"})


def save(path, obj: FingerTwin | GripperTwin) -> Path:
    if isinstance(obj, GripperTwin):
        d = {"schema": GRIPPER_SCHEMA, **{k: v for k, v in obj.meta.items() if k != "schema"},
             "fingers": [finger_to_dict(f) for f in obj.fingers]}
    else:
        d = finger_to_dict(obj)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=2) + "\n")
    return path
