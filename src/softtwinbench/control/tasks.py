"""The four benchmark tasks: fingertip targets in each finger's local ``(major, minor)`` frame.

Every finger tracks the same target. Amplitudes are 12 mm on the soft major axis and 4 mm on
the stiff minor axis. Each periodic axis is offset so the target starts at the rest tip, so no
controller faces a jump at ``t = 0``::

    r_i(t) = A_i (sin(2 pi f_i t + phi_i) - sin(phi_i))

    step           constant (12, 0) mm from t = 0                         8 s
    ellipse_slow   f = (0.10, 0.10) Hz, phi = (0, 90) deg                 20 s
    ellipse_fast   f = (0.40, 0.40) Hz, phi = (0, 90) deg                 10 s
    lissajous      f = (0.15, 0.30) Hz, phi = (90, 0) deg (figure eight)  20 s

A task of duration ``D`` at control period ``dt`` has ``T = D / dt`` control steps and
``T + 1`` reference samples ``r_0 .. r_T`` at ``t_k = k dt``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Target amplitude (m) on the ``[major, minor]`` axes.
AMPLITUDE = np.array([0.012, 0.004])

_PERIODIC = {          # frequency (Hz) and phase (deg) per axis, duration (s)
    "ellipse_slow": ((0.10, 0.10), (0.0, 90.0), 20.0),
    "ellipse_fast": ((0.40, 0.40), (0.0, 90.0), 10.0),
    "lissajous": ((0.15, 0.30), (90.0, 0.0), 20.0),
}
TASK_NAMES = ("step", *_PERIODIC)


@dataclass(frozen=True)
class Task:
    name: str
    dt: float
    ref: np.ndarray                  # (T + 1, n_fingers, 2) tip targets (m)

    @property
    def steps(self) -> int:
        return len(self.ref) - 1

    @property
    def t(self) -> np.ndarray:
        return np.arange(len(self.ref)) * self.dt

    def window(self, k: int, horizon: int) -> np.ndarray:
        """``r_k .. r_{k + horizon}``, holding the last sample past the end."""
        idx = np.minimum(np.arange(k, k + horizon + 1), len(self.ref) - 1)
        return self.ref[idx]


def _samples(duration: float, dt: float) -> int:
    return int(round(duration / dt)) + 1


def step_task(target, duration: float = 8.0, dt: float = 0.02, n_fingers: int = 3,
              name: str = "step") -> Task:
    """Constant target ``[major, minor]`` (m) from ``t = 0``."""
    ref = np.broadcast_to(np.asarray(target, float), (_samples(duration, dt), n_fingers, 2))
    return Task(name, float(dt), ref.copy())


def periodic_task(name: str, freq_hz, phase_deg, duration: float, dt: float = 0.02,
                  n_fingers: int = 3, amplitude=AMPLITUDE) -> Task:
    """Per-axis sinusoids offset to start at the rest tip."""
    t = np.arange(_samples(duration, dt))[:, None] * dt
    w, phi = 2.0 * np.pi * np.asarray(freq_hz, float), np.deg2rad(np.asarray(phase_deg, float))
    r = np.asarray(amplitude, float) * (np.sin(w * t + phi) - np.sin(phi))
    return Task(name, float(dt), np.repeat(r[:, None, :], n_fingers, axis=1))


def make_task(name: str, dt: float = 0.02, n_fingers: int = 3) -> Task:
    """One of :data:`TASK_NAMES`."""
    if name == "step":
        return step_task((AMPLITUDE[0], 0.0), 8.0, dt, n_fingers)
    if name not in _PERIODIC:
        raise KeyError(f"unknown task {name!r}; choose from {TASK_NAMES}")
    freq, phase, duration = _PERIODIC[name]
    return periodic_task(name, freq, phase, duration, dt, n_fingers)
