"""Hyperparameter tuning on the plant: one protocol for every controller.

Each axis is tuned on its own step (major or minor amplitude from ``t = 0``, 8 s, the other axis
held at zero). A rollout is scored per finger with the cost of Khan et al. (IEEE/CAA JAS 2020,
Eq. 5), ``M = mean(|e| + |de/dt|)`` over the scored samples of the tuned axis, and rejected
(``inf``) when its settled half sits on the torque bound more than 2 % of the time. Parameters
are searched by coordinate descent: probe ``+step``, then ``-step``; on a strict improvement grow
the step by 1.2 (capped at twice its initial size), otherwise shrink it by 0.8, so parameters the
cost does not depend on stay put. The search is batched so that independent problems (one per
finger) share every rollout.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .base import U_MAX, Plant, tips
from .evaluate import Rollout
from .tasks import AMPLITUDE, Task, step_task

SAT_TOL = 0.999          # |u| >= SAT_TOL * U_MAX counts as saturated
MAX_SAT_FRAC = 0.02      # allowed saturated fraction of the settled half


def axis_step(axis: int, amplitude: float | None = None, dt: float = 0.02, n_fingers: int = 3,
              duration: float = 8.0) -> Task:
    """Step of ``amplitude`` (m; default the task amplitude) on one axis only."""
    target = np.zeros(2)
    target[axis] = AMPLITUDE[axis] if amplitude is None else amplitude
    return step_task(target, duration, dt, n_fingers, name=f"step_{('major', 'minor')[axis]}")


def dc_gain(plant: Plant, axis: int, torque: float = 0.05 * U_MAX, settle_s: float = 8.0) -> np.ndarray:
    """Static tip deflection per unit torque on ``axis``, per finger, sign included."""
    n = int(round(settle_s / plant.dt))
    u = np.zeros((len(plant.fingers), 2))
    u[:, axis] = torque
    plant.reset()
    tail = []
    for k in range(n):
        x = plant.step(u)
        if k >= n - max(1, n // 4):
            tail.append(tips(x, plant.fingers)[:, axis])
    return np.mean(tail, axis=0) / torque


def step_cost(r: Rollout, axis: int) -> np.ndarray:
    """Khan cost per finger on ``axis``; ``inf`` where the settled half saturates."""
    e = r.error[:, :, axis]
    cost = np.mean(np.abs(e) + np.abs(np.gradient(e, r.dt, axis=0)), axis=0)
    u = r.u[len(r.u) // 2:, :, axis]
    saturated = np.mean(np.abs(u) >= SAT_TOL * U_MAX, axis=0) > MAX_SAT_FRAC
    return np.where(saturated | ~np.isfinite(cost), np.inf, cost)


def coordinate_descent(cost: Callable[[np.ndarray], np.ndarray], x0, steps, k_stop, max_iter: int = 40,
                       log: Callable[[int, np.ndarray, np.ndarray], None] | None = None):
    """Minimise a batch of independent problems; ``cost`` maps ``(B, P)`` to ``(B,)``.

    Returns the best parameters ``(B, P)`` and their costs ``(B,)``. Problem ``b`` stops when
    ``sum |steps_b| < k_stop_b``.
    """
    x = np.array(x0, float, ndmin=2)
    step = np.array(steps, float, ndmin=2)
    cap = 2.0 * np.abs(step)
    k_stop = np.broadcast_to(np.asarray(k_stop, float), len(x))
    best = np.asarray(cost(x), float)
    if not np.all(np.isfinite(best)):
        raise ValueError("initial parameters give a non-finite cost")
    for it in range(max_iter):
        active = np.sum(np.abs(step), axis=1) >= k_stop
        if not active.any():
            break
        if log is not None:
            log(it, x, best)
        for i in range(x.shape[1]):
            todo = active.copy()
            for move in (1.0, -1.0):
                trial = x.copy()
                trial[todo, i] += move * step[todo, i]
                c = np.asarray(cost(trial), float)
                ok = todo & np.isfinite(c) & (c < best)
                x[ok], best[ok] = trial[ok], c[ok]
                step[ok, i] = np.minimum(1.2 * step[ok, i], cap[ok, i])
                todo &= ~ok
                if not todo.any():
                    break
            step[todo, i] *= 0.8
    return x, best
