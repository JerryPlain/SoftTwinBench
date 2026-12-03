"""Per-joint actuator and contact log of a generator run (``actuator_log.npz``).

``accumulate()`` runs after every simulation step, ``snapshot(commanded)`` at every recorded frame:
each row holds the joint state at the frame plus peaks since the previous frame. Columns follow the
joints of finger 0, 1, ... in backbone order. ``saturation_flag`` marks joints whose motor torque
reached the friction cap, i.e. joints that slid; a joint that never slides is held by friction.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pybullet as p

from .gripper import FingerJoints

FIELDS = {
    "commanded_torque": "N*m (sim 20x); passive spring + actuation set per joint",
    "applied_torque": "N*m; appliedJointMotorTorque at the frame",
    "applied_torque_peak": "N*m; max|applied| between frames",
    "joint_angle": "rad; theta at the frame",
    "joint_velocity": "rad/s; theta_dot at the frame",
    "velocity_peak": "rad/s; max|theta_dot| between frames",
    "saturation_flag": "uint8; |applied| reached force limit between frames",
    "contact_count": "int; contacts on the body between frames",
    "contact_max_force": "N; max contact normal force between frames",
}


class ActuatorLog:
    def __init__(self, fingers: list[FingerJoints], friction: list[float], client: int):
        self._client = client
        self._body = fingers[0].body
        self._joints = [j for fj in fingers for j in fj.joints]
        self._limit = np.array([c for fj, c in zip(fingers, friction) for _ in fj.joints], dtype=float)
        self.joint_order = [{"finger": f, "segment": s, "axis": int(a)}
                            for f, fj in enumerate(fingers) for s, a in enumerate(fj.axes)]
        self.friction = [float(c) for c in friction]
        self._rows = {k: [] for k in FIELDS}
        self._reset()

    def _reset(self) -> None:
        n = len(self._joints)
        self._applied_peak, self._vel_peak = np.zeros(n), np.zeros(n)
        self._saturated = np.zeros(n, dtype=np.uint8)
        self._contacts, self._contact_force = 0, 0.0
        self._angle, self._vel, self._applied = np.zeros(n), np.zeros(n), np.zeros(n)

    def accumulate(self) -> None:
        states = [p.getJointState(self._body, j, physicsClientId=self._client) for j in self._joints]
        self._angle = np.array([s[0] for s in states], float)
        self._vel = np.array([s[1] for s in states], float)
        self._applied = np.array([s[3] for s in states], float)
        self._applied_peak = np.maximum(self._applied_peak, np.abs(self._applied))
        self._vel_peak = np.maximum(self._vel_peak, np.abs(self._vel))
        self._saturated |= (np.abs(self._applied) >= self._limit * (1 - 1e-6)).astype(np.uint8)
        contacts = p.getContactPoints(bodyA=self._body, physicsClientId=self._client)
        self._contacts += len(contacts)
        self._contact_force = max(self._contact_force, max((c[9] for c in contacts), default=0.0))

    def snapshot(self, commanded) -> None:
        row = {"commanded_torque": np.asarray(commanded, float), "applied_torque": self._applied,
               "applied_torque_peak": self._applied_peak, "joint_angle": self._angle,
               "joint_velocity": self._vel, "velocity_peak": self._vel_peak,
               "saturation_flag": self._saturated, "contact_count": self._contacts,
               "contact_max_force": self._contact_force}
        for k, v in row.items():
            self._rows[k].append(np.copy(v))
        self._reset()

    def save(self, path: Path) -> None:
        arrays = {k: np.asarray(v) for k, v in self._rows.items()}
        arrays["contact_count"] = arrays["contact_count"].astype(int)
        arrays["contact_max_force"] = arrays["contact_max_force"].astype(float)
        np.savez(path, **arrays)

    def schema(self) -> dict:
        return {"actuator_log_file": "actuator_log.npz", "n_joints": len(self._joints),
                "joint_order": self.joint_order, "force_limit_per_finger": self.friction, "fields": dict(FIELDS)}
