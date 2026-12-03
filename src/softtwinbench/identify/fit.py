"""Axis-dedicated identification of a finger twin, and the stiffness-ratio gate.

Each bending axis is one :class:`~softtwinbench.twin.Chain` (``M y'' + gamma K y' + K y = b e_1 u``,
``K = alpha J^T J``) with the design mass ``m`` per node, simulated from rest with the exact
zero-order hold. The axes are fitted on separate recordings that drive one axis each:

1. major: Levenberg-Marquardt over ``(alpha, gamma, b)`` on the major-only drive, started at
   ``MAJOR_INIT``;
2. minor: ``gamma`` pinned to the major value (Rayleigh damping is shared, and the weak minor
   signal cannot separate ``alpha`` from ``gamma``), LM over ``(alpha, b)`` from every
   ``alpha`` start in ``MINOR_ALPHA_STARTS``; the lowest cost wins.

The loss is the displacement error of every observed node. Missing observations (NaN)
contribute nothing; a non-finite prediction (a diverging, e.g. negative-stiffness, model)
is penalised with ``BLOWUP_PENALTY`` so divergence never looks like a perfect fit.

``alpha`` depends on the lumped-mass discretisation, so it is not comparable across segment
counts. The anchor-free quantity is the stiffness ratio: the fitted ``alpha_minor / alpha_major``
equals the true joint-stiffness ratio times a structure factor ``F(n)`` measured once per
segment count. A twin PASSes when ``(alpha_minor / alpha_major) / F(n)`` is within
``gate_pct`` of the design ratio and ``alpha_minor > 0``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ..twin import Chain

MAJOR_INIT = (1106.0, 0.033, -8.67)               # (alpha, gamma, b)
MAJOR_MAX_NFEV = 300
MINOR_ALPHA_STARTS = (300.0, 1e3, 3e3, 1e4, 3e4, 1e5)
MINOR_B_INIT = 8.0
MINOR_MAX_NFEV = 400
BLOWUP_PENALTY = 1e3
PROTOCOL = ("axis-dedicated: major (alpha, gamma, b) on the major-only drive, "
            "then minor (alpha, b) with gamma fixed")


def rollout(alpha: float, gamma: float, b: float, u: np.ndarray, dt: float, n: int, m: float) -> np.ndarray:
    """Displacements ``(T, n)`` of one axis for the recorded input ``u`` ``(T,)``, from rest."""
    return Chain(np.full(n, m), alpha, gamma, b, n).simulate(u[:-1], dt)


def residual(pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    r = pred - obs
    r[np.isnan(obs)] = 0.0
    r[~np.isfinite(r)] = BLOWUP_PENALTY
    return r.ravel()


@dataclass
class AxisFit:
    alpha: float
    gamma: float
    b: float
    cost: float
    nfev: int
    rmse: float               # over all observed nodes
    rel_rmse: float           # rmse / std(observation)


def _axis_fit(res, gamma: float | None, y: np.ndarray, u: np.ndarray, dt: float, n: int, m: float) -> AxisFit:
    alpha, g, b = (res.x if gamma is None else (res.x[0], gamma, res.x[1]))
    err = rollout(alpha, g, b, u, dt, n, m)[:, :y.shape[1]] - y
    rmse = float(np.sqrt(np.nanmean(err ** 2)))
    sig = float(np.nanstd(y))
    return AxisFit(float(alpha), float(g), float(b), float(res.cost), int(res.nfev), rmse,
                   rmse / sig if sig > 0 else float("inf"))


def _loss(y: np.ndarray, u: np.ndarray, dt: float, m: float):
    n = y.shape[1]

    def loss(alpha, gamma, b):
        with np.errstate(over="ignore", invalid="ignore"):         # diverging trial models
            return residual(rollout(alpha, gamma, b, u, dt, n, m), y)
    return loss


def fit_major(y: np.ndarray, u: np.ndarray, dt: float, m: float) -> AxisFit:
    """LM over ``(alpha, gamma, b)``; ``y`` ``(T, n)`` displacements, ``u`` ``(T,)`` input."""
    loss = _loss(y, u, dt, m)
    res = least_squares(lambda th: loss(*th), MAJOR_INIT, method="lm", max_nfev=MAJOR_MAX_NFEV, x_scale="jac")
    return _axis_fit(res, None, y, u, dt, y.shape[1], m)


def fit_minor(y: np.ndarray, u: np.ndarray, dt: float, m: float, gamma: float) -> AxisFit:
    """Multi-start LM over ``(alpha, b)`` with ``gamma`` pinned."""
    loss = _loss(y, u, dt, m)
    best = None
    for a0 in MINOR_ALPHA_STARTS:
        res = least_squares(lambda th: loss(th[0], gamma, th[1]), [a0, MINOR_B_INIT], method="lm",
                            max_nfev=MINOR_MAX_NFEV, x_scale="jac")
        if best is None or res.cost < best.cost:
            best = res
    return _axis_fit(best, gamma, y, u, dt, y.shape[1], m)


def structure_factor(n: int, table: dict) -> float:
    """``F(n)`` from the calibration table (keys: segment counts)."""
    F = {int(k): float(v) for k, v in table.items()}
    if n not in F:
        raise KeyError(f"no structure factor F(n) for n = {n}; calibrated: {sorted(F)}")
    return F[n]


def ratio_gate(alpha_major: float, alpha_minor: float, F: float, ratio_true: float, gate_pct: float) -> dict:
    """The validation block of a twin: identified vs design stiffness ratio."""
    alpha_ratio = alpha_minor / alpha_major
    ratio = alpha_ratio / F
    err = abs(ratio - ratio_true) / ratio_true * 100.0
    passed = err < gate_pct and alpha_minor > 0
    return {"alpha_ratio": alpha_ratio, "structure_factor_F": F, "stiffness_ratio": ratio,
            "stiffness_ratio_true": ratio_true, "error_pct": err, "gate_pct": gate_pct,
            "gate": "PASS" if passed else "FAIL"}
