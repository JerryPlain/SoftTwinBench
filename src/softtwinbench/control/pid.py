"""PID on the tip error: one independent loop per finger and axis.

    e_k = r_k - tip(x_k)
    u_k = sat(kp e_k + I_k + kd D_k)

``D_k`` is the backward difference of ``e`` through a first-order low-pass,
``D_k = a (e_k - e_{k-1}) / dt + (1 - a) D_{k-1}`` with ``D_0 = 0``. The integral term ``I_k``
accumulates ``ki e_k dt`` after each step, only on loops whose output is not saturated
(conditional-integration anti-windup). Integrating ``ki e`` rather than ``e`` makes a gain change
bumpless: a scheduled ``ki`` that jumps does not rescale the error already integrated (with ``ki``
outside the integral, the switch between knots of the gain schedule kicks the torque and
destabilised the heterogeneous gripper). Gains carry the sign of the plant's DC gain (the major
axis deflects against a positive torque).

:class:`ScheduledPID` evaluates the gains at the magnitude of each loop's current reference,
``s = |r_k|``, from gain sets tuned at a few operating points (knots):

``schedule="constant"``  gains of the nearest knot (piecewise constant)
``schedule="linear"``    linear interpolation between knots, held beyond the outer knots. This is
                         a fuzzy (Takagi-Sugeno) gain scheduler with triangular membership
                         functions centred on the knots.
"""
from __future__ import annotations

import numpy as np

from .base import U_MAX, Controller, Plant, tips


class PID(Controller):
    """Gains broadcast to ``(n_fingers, 2)``: give ``[major, minor]`` or one row per finger."""

    def __init__(self, kp, ki, kd, d_filter: float = 0.35):
        self.kp, self.ki, self.kd = (np.asarray(g, float) for g in (kp, ki, kd))
        self.d_filter = float(d_filter)

    def reset(self, plant: Plant, task=None) -> None:
        self._fingers, self._dt = plant.fingers, plant.dt
        self.prepare_gains(len(plant.fingers))
        self._integral = np.zeros((len(plant.fingers), 2))
        self._derivative = np.zeros_like(self._integral)
        self._e_prev: np.ndarray | None = None

    def prepare_gains(self, n_fingers: int) -> None:
        self._K = tuple(np.broadcast_to(g, (n_fingers, 2)) for g in (self.kp, self.ki, self.kd))

    def gains(self, r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._K

    def act(self, x: np.ndarray, ref: np.ndarray) -> np.ndarray:
        r = ref[0]
        kp, ki, kd = self.gains(r)
        e = r - tips(x, self._fingers)
        if self._e_prev is not None:
            a = self.d_filter
            self._derivative = a * ((e - self._e_prev) / self._dt) + (1.0 - a) * self._derivative
        self._e_prev = e
        u_raw = kp * e + self._integral + kd * self._derivative
        u = np.clip(u_raw, -U_MAX, U_MAX)
        self._integral += np.where(u == u_raw, ki * e * self._dt, 0.0)
        return u


class ScheduledPID(PID):
    """Gain-scheduled PID; ``knots`` (m) and gains have a leading knot axis, ``(K, 2)`` or ``(K, n_fingers, 2)``."""

    def __init__(self, knots, kp, ki, kd, schedule: str = "linear", d_filter: float = 0.35):
        if schedule not in ("constant", "linear"):
            raise ValueError(f"schedule must be 'constant' or 'linear', got {schedule!r}")
        super().__init__(kp, ki, kd, d_filter)
        self.knots = np.asarray(knots, float)
        self.schedule = schedule
        if len(self.knots) < 2 or np.any(np.diff(self.knots, axis=0) <= 0):
            raise ValueError("need at least two knots, strictly increasing along the first axis")

    @staticmethod
    def _per_loop(a: np.ndarray, K: int, n_fingers: int) -> np.ndarray:
        a = a[:, None, :] if a.ndim == 2 else a
        return np.broadcast_to(a, (K, n_fingers, 2))

    def prepare_gains(self, n_fingers: int) -> None:
        K = len(self.knots)
        self._knots = self._per_loop(self.knots, K, n_fingers)
        self._G = np.stack([self._per_loop(g, K, n_fingers) for g in (self.kp, self.ki, self.kd)])

    def gains(self, r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        knots, s = self._knots, np.abs(r)
        fi, ai = np.indices(s.shape)

        def at(a: np.ndarray, i: np.ndarray) -> np.ndarray:            # a[..., i[f, j], f, j]
            return a[..., i, fi, ai]

        if self.schedule == "constant":
            i = np.argmin(np.abs(knots - s), axis=0)
            return tuple(at(self._G, i))
        s = np.clip(s, knots[0], knots[-1])
        i = np.minimum(np.sum(knots[1:-1] <= s, axis=0), len(knots) - 2)
        lo, hi = at(knots, i), at(knots, i + 1)
        w = (s - lo) / (hi - lo)
        return tuple((1.0 - w) * at(self._G, i) + w * at(self._G, i + 1))
