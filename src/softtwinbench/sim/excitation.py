"""Actuator excitation for dataset generation: a torque per finger, bending axis and simulation step.

Axis 0 (major) carries the chosen signal of amplitude ``A = max_torque * axis_gains[0]``; axis 1
(minor, amplitude ``max_torque * axis_gains[1]``) carries a decorrelated variant so that the tip
leaves the plane. With ``mode = "independent"`` finger ``i`` of ``F`` is additionally staggered;
``"synced"`` drives all fingers alike. Over a run of ``T = n_steps * dt`` seconds::

    chirp        A sin(2 pi (f0 t + (f1 - f0) t^2 / (2 T)) - phi_i)   linear sweep f0 -> f1 (Hz);
                                                                       axis 1 sweeps f1 -> f0
    sinusoidal   A sin(w t - phi_i + psi)                              w in rad/s; axis 1: psi = pi / 2
    step         0 before the onset (0.2 + 0.1 i) T, then A            axis 1: onset 0.1 T later
    random       sum of sines at MULTISINE_FREQS with seeded random     axis 1: seed + 1000
                 phases, peak-normalised to A; finger i: seed + i

with ``phi_i = 2 pi i / F`` (independent) or 0 (synced); synced steps all start at 0.2 T.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .gripper import SIM_DT

SIGNALS = ("chirp", "sinusoidal", "step", "random")
MODES = ("independent", "synced")
MULTISINE_FREQS = (1.0, 2.0, 3.5, 6.0, 10.0, 15.0)     # rad/s, non-harmonic, spanning the finger band


def multisine(n_steps: int, amplitude: float, seed: int, dt: float = SIM_DT) -> np.ndarray:
    """Sum of unit sines at ``MULTISINE_FREQS`` with random phases, scaled to peak ``amplitude``."""
    phases = np.random.default_rng(seed).uniform(0.0, 2 * math.pi, size=len(MULTISINE_FREQS))
    t = np.arange(n_steps) * dt
    sig = np.zeros(n_steps)
    for w, phi in zip(MULTISINE_FREQS, phases):
        sig += np.sin(w * t + phi)
    peak = float(np.max(np.abs(sig)))
    if peak > 0:
        sig *= amplitude / peak
    return sig


@dataclass(frozen=True)
class Excitation:
    signal: str = "chirp"
    mode: str = "independent"
    max_torque: float = 2.0
    axis_gains: tuple[float, float] = (1.0, 1.0)
    chirp_f0: float = 1.0                # Hz
    chirp_f1: float = 45.0               # Hz
    freq: float = 5.0                    # sinusoidal, rad/s
    seed: int = 42                       # random

    def __post_init__(self):
        if self.signal not in SIGNALS:
            raise ValueError(f"unknown signal {self.signal!r}; use one of {SIGNALS}")
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}; use one of {MODES}")
        if len(self.axis_gains) != 2:
            raise ValueError("axis_gains needs one gain per bending axis (major, minor)")
        for name in ("max_torque", "chirp_f0", "chirp_f1", "freq"):
            object.__setattr__(self, name, float(getattr(self, name)))
        object.__setattr__(self, "axis_gains", tuple(float(g) for g in self.axis_gains))

    def torques(self, n_steps: int, n_fingers: int, dt: float = SIM_DT) -> np.ndarray:
        """Actuator torques ``u[step, finger, axis]``, shape ``(n_steps, n_fingers, 2)``."""
        u = np.empty((n_steps, n_fingers, 2))
        for axis in (0, 1):
            amplitude = self.max_torque * self.axis_gains[axis]
            for i in range(n_fingers):
                u[:, i, axis] = self._signal(n_steps, amplitude, axis, i if self.mode == "independent" else 0,
                                             n_fingers, dt)
        return u

    def _signal(self, n: int, amplitude: float, axis: int, i: int, n_fingers: int, dt: float):
        phase = i * 2 * math.pi / n_fingers
        if self.signal == "chirp":
            f0, f1 = (self.chirp_f1, self.chirp_f0) if axis == 1 else (self.chirp_f0, self.chirp_f1)
            rate = (f1 - f0) / (2.0 * (n * dt))
            return [amplitude * math.sin(2 * math.pi * (f0 * (k * dt) + rate * (k * dt) ** 2) - phase)
                    for k in range(n)]
        if self.signal == "sinusoidal":
            psi = math.pi / 2 if axis == 1 else 0.0
            return [amplitude * math.sin(self.freq * k * dt - phase + psi) for k in range(n)]
        if self.signal == "step":
            onset = int(((2 + i) / 10 + (0.1 if axis == 1 else 0.0)) * n)
            return [0.0 if k < onset else amplitude for k in range(n)]
        return multisine(n, amplitude, self.seed + (1000 if axis == 1 else 0) + i, dt)

    def to_dict(self, n_steps: int, dt: float = SIM_DT) -> dict:
        """Everything needed to regenerate the input (``groundtruth.json`` "excitation")."""
        return {
            "signal_type": self.signal,
            "mode": self.mode,
            "seed": self.seed,
            "max_torque": self.max_torque,
            "sin_freq_rad_s": self.freq if self.signal == "sinusoidal" else None,
            "multisine_freqs_rad_s": list(MULTISINE_FREQS) if self.signal == "random" else None,
            "axis_gains": list(self.axis_gains),
            "chirp_f0_hz": self.chirp_f0 if self.signal == "chirp" else None,
            "chirp_f1_hz": self.chirp_f1 if self.signal == "chirp" else None,
            "n_steps": n_steps,
            "sim_dt_s": dt,
        }
