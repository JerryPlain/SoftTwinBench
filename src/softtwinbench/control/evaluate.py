"""Closed-loop runner with one timing convention for every controller.

For ``k = 0 .. T-1``: measure ``x_k``, compute ``u_k = act(x_k, r_k .. r_{k+H})`` (timed), apply
it for one period to get ``x_{k+1}``. The tracking error is ``e_k = tip(x_k) - r_k`` and is
scored over ``k = 1 .. T``: the first state any input can influence is ``x_1``, and it is
compared with the reference at its own time.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .base import U_MAX, Controller, Plant, tips
from .tasks import Task


@dataclass
class Rollout:
    dt: float
    ref: np.ndarray          # (T + 1, n_fingers, 2) targets r_0 .. r_T (m)
    tip: np.ndarray          # (T + 1, n_fingers, 2) measured tips (m)
    u: np.ndarray            # (T, n_fingers, 2) applied torques
    compute_s: np.ndarray    # (T,) wall time of each ``act`` call (s)

    @property
    def error(self) -> np.ndarray:
        """Scored tracking error ``e_1 .. e_T`` (m), shape ``(T, n_fingers, 2)``."""
        return self.tip[1:] - self.ref[1:]


def run(plant: Plant, controller: Controller, task: Task) -> Rollout:
    if abs(plant.dt - task.dt) > 1e-12:
        raise ValueError(f"plant dt {plant.dt} != task dt {task.dt}")
    T, nf = task.steps, len(plant.fingers)
    tip, u, compute = np.empty((T + 1, nf, 2)), np.empty((T, nf, 2)), np.empty(T)
    x = plant.reset()
    controller.reset(plant, task)
    for k in range(T):
        tip[k] = tips(x, plant.fingers)
        window = task.window(k, controller.horizon)
        t0 = time.perf_counter()
        uk = controller.act(x, window)
        compute[k] = time.perf_counter() - t0
        u[k] = np.clip(uk, -U_MAX, U_MAX)
        x = plant.step(u[k])
    tip[T] = tips(x, plant.fingers)
    return Rollout(task.dt, task.ref, tip, u, compute)
