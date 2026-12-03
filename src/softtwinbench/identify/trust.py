"""Trust check of a vision observation against the oracle, per finger and bending axis.

    noise  = RMSE(vision displacement - oracle displacement)
    signal = std(oracle displacement)
    SNR    = signal / noise

An axis with SNR near 1 is tracking noise and cannot be identified from that camera rig,
however good the optimiser. Twins fitted from an axis below ``snr_min`` are still produced
(the stiffness-ratio gate decides PASS / FAIL), but the SNR is stored with the twin and the
low-SNR axes are reported.
"""
from __future__ import annotations

import warnings

import numpy as np

from .dataset import Recording


def axis_snr(oracle: np.ndarray, vision: np.ndarray) -> dict:
    """Noise, signal and SNR of one axis' displacements ``(T, n)`` (whole backbone and tip)."""
    T = min(len(oracle), len(vision))
    o, v = oracle[:T], vision[:T]
    d = v - o
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        noise, tip_noise = float(np.sqrt(np.nanmean(d ** 2))), float(np.sqrt(np.nanmean(d[:, -1] ** 2)))
    signal, tip_signal = float(np.nanstd(o)), float(np.nanstd(o[:, -1]))
    return dict(noise=noise, signal=signal, snr=signal / noise if noise > 0 else float("inf"),
                tip_noise=tip_noise, tip_signal=tip_signal,
                tip_snr=tip_signal / tip_noise if tip_noise > 0 else float("inf"),
                missing_fraction=float(np.mean(~np.isfinite(v))))


def trust_report(oracle: Recording, vision: Recording, snr_min: float) -> dict:
    """SNR of both axes of every finger of one recording."""
    fingers = []
    for fo, fv in zip(oracle.fingers, vision.fingers):
        rep = {"finger": fo.index,
               "major": axis_snr(fo.y_major, fv.y_major),
               "minor": axis_snr(fo.y_minor, fv.y_minor)}
        for ax in ("major", "minor"):
            rep[ax]["trusted"] = bool(rep[ax]["snr"] >= snr_min)
        fingers.append(rep)
    return {"recording": oracle.name, "snr_min": snr_min, "fingers": fingers}
