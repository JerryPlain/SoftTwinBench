"""Plant and controller interfaces of the benchmark, and the twin self-plant.

A *plant* is what the controller drives (the SoMo gripper, or a twin acting as its own plant).
It runs at a fixed control period ``dt`` and exposes its full state in the twin layout: per
finger ``[y_major(n), v_major(n), y_minor(n), v_minor(n)]`` (local frame, rest removed),
fingers stacked. The tip of finger ``f`` is ``(x_f[n-1], x_f[3n-1])``.

A *controller* maps the measured state and a window of the reference, starting at the current
sample, to one torque pair per finger::

    controller.reset(plant, task)
    u_k = controller.act(x_k, ref[k : k + controller.horizon + 1])     # (n_fingers, 2)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Protocol

import numpy as np

from softtwinbench.twin import FingerTwin, GripperTwin

if TYPE_CHECKING:
    from .tasks import Task

#: Actuator torque bound, ``|u| <= U_MAX`` on every axis.
U_MAX = 6.0


class Plant(Protocol):
    dt: float                       # control period (s)
    fingers: list[FingerTwin]       # per-finger geometry (``n``, placement)

    def reset(self) -> np.ndarray:
        """Bring the plant to rest; return the measured state."""

    def step(self, u: np.ndarray) -> np.ndarray:
        """Apply ``u`` (n_fingers, 2) for one period; return the next measured state."""


class Controller(ABC):
    """Base class of every benchmark controller."""

    #: Number of future reference samples the controller looks at (0 = current sample only).
    horizon: int = 0

    @abstractmethod
    def reset(self, plant: Plant, task: Task) -> None:
        """Clear the internal state before an episode on ``plant``."""

    @abstractmethod
    def act(self, x: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """Torques ``(n_fingers, 2)`` for state ``x`` and reference window ``(horizon + 1, n_fingers, 2)``."""


def tips(x: np.ndarray, fingers: list[FingerTwin]) -> np.ndarray:
    """Tip displacements ``(n_fingers, 2)`` ``[major, minor]`` of a stacked state."""
    out, i = np.empty((len(fingers), 2)), 0
    for f, finger in enumerate(fingers):
        n = finger.n
        out[f] = x[i + n - 1], x[i + 3 * n - 1]
        i += 4 * n
    return out


class TwinPlant:
    """A gripper twin acting as the plant: its exact zero-order-hold dynamics, from rest."""

    def __init__(self, twin: GripperTwin, dt: float = 0.02):
        self.dt = float(dt)
        self.fingers = twin.fingers
        self._A, self._B = twin.discretize(self.dt)
        self._x = np.zeros(twin.nx)

    def reset(self) -> np.ndarray:
        self._x = np.zeros_like(self._x)
        return self._x.copy()

    def step(self, u: np.ndarray) -> np.ndarray:
        self._x = self._A @ self._x + self._B @ np.asarray(u, float).ravel()
        return self._x.copy()
