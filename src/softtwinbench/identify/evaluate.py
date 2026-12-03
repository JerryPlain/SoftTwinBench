"""Validation metrics of identified twins against the plant recordings.

* rollout   the twin driven open-loop by a recording's input, from rest, vs the oracle motion;
            scored at the tip by the variance accounted for, ``VAF = 100 (1 - var(e) / var(y))``;
* FRF       the plant's empirical tip frequency response from a chirp recording (cross-spectrum
            over input spectrum, one Hann window) vs the twin's analytic transfer function;
* held-out  steady-state tip gain on single-sine recordings the twins were never fitted on.
"""
from __future__ import annotations

import numpy as np

from ..twin import Chain, FingerTwin
from .dataset import FingerRecord, Recording


def _axis(finger: FingerRecord, axis: str) -> tuple[np.ndarray, np.ndarray]:
    """``(u (T,), y (T, n))`` of one axis."""
    return (finger.u[:, 0], finger.y_major) if axis == "major" else (finger.u[:, 1], finger.y_minor)


def rollout(twin: FingerTwin, finger: FingerRecord, dt: float, axis: str) -> np.ndarray:
    """Twin displacements ``(T, n)`` driven by the recorded input of ``axis``, from rest."""
    u, _ = _axis(finger, axis)
    return getattr(twin, axis).simulate(u[:-1], dt)


def tip_vaf(pred: np.ndarray, truth: np.ndarray) -> float:
    """Variance accounted for (%) of the tip (last node) trajectory."""
    e = pred[:, -1] - truth[:, -1]
    return float(100.0 * (1.0 - np.nanvar(e) / np.nanvar(truth[:, -1])))


def empirical_frf(finger: FingerRecord, dt: float, axis: str) -> tuple[np.ndarray, np.ndarray]:
    """Tip frequency response ``H(f)`` (complex) of the plant from a swept-sine recording."""
    u, y = _axis(finger, axis)
    u = u - np.mean(u)
    y = np.nan_to_num(y[:, -1] - np.nanmean(y[:, -1]))
    w = np.hanning(len(u))
    U, Y = np.fft.rfft(u * w), np.fft.rfft(y * w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.fft.rfftfreq(len(u), dt), U.conj() * Y / (U.conj() * U).real


def chain_frf(chain: Chain, freqs_hz: np.ndarray) -> np.ndarray:
    """Analytic tip transfer function ``C (sI - A)^-1 B`` of one axis at ``freqs_hz``."""
    A, B = chain.continuous()
    C = np.zeros(len(A))
    C[chain.n - 1] = 1.0
    eye = np.eye(len(A))
    return np.array([C @ np.linalg.solve(2j * np.pi * f * eye - A, B) for f in freqs_hz])


def sine_amplitude(sig: np.ndarray, t: np.ndarray, f_hz: float) -> float:
    """Amplitude of the ``f_hz`` component on the second (steady-state) half of ``sig``."""
    half = len(sig) // 2
    s, tt = sig[half:], t[half:]
    ok = np.isfinite(s)
    w = 2 * np.pi * f_hz
    M = np.c_[np.cos(w * tt[ok]), np.sin(w * tt[ok]), np.ones(ok.sum())]
    coef = np.linalg.lstsq(M, s[ok], rcond=None)[0]
    return float(np.hypot(coef[0], coef[1]))


def sine_frequency_hz(rec: Recording) -> float:
    """Excitation frequency of a single-sine recording (from its ground truth)."""
    return float(rec.groundtruth["excitation"]["sin_freq_rad_s"]) / (2 * np.pi)


def holdout_gain(twin: FingerTwin, rec: Recording, finger: int, axis: str) -> dict:
    """Steady-state tip gain (displacement per unit torque) of plant and twin on a sine recording."""
    f = rec.fingers[finger]
    u, y = _axis(f, axis)
    t = np.arange(len(u)) * rec.dt
    f_hz = sine_frequency_hz(rec)
    u_amp = sine_amplitude(u, t, f_hz)
    pred = rollout(twin, f, rec.dt, axis)
    return {"f_hz": f_hz, "plant": sine_amplitude(y[:, -1], t, f_hz) / u_amp,
            "twin": sine_amplitude(pred[:, -1], t, f_hz) / u_amp}
