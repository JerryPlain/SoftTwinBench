"""Two-axis finger twin and the three-finger gripper twin.

A finger bends about two transverse axes. Each axis is an independent :class:`Chain`
(the axes share the mass ``m`` and damping ``gamma``; stiffness ``alpha`` and input gain
``b`` are per axis) driven by its own actuator torque::

    x = [ y_major ; v_major | y_minor ; v_minor ]   (4n)        u = [ u_major, u_minor ]

``major`` is the finger's local y axis, ``minor`` its local x axis; the finger's local z axis
runs along the backbone. A gripper stacks its fingers block-diagonally (fingers may have
different ``n``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import block_diag

from .chain import Chain


@dataclass
class FingerGeometry:
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)   # finger base in the world (m)
    yaw_deg: float = 0.0                                      # rotation of the local frame about z


@dataclass
class FingerTwin:
    """Identified twin of one finger."""

    m: float
    gamma: float
    alpha_major: float
    b_major: float
    alpha_minor: float
    b_minor: float
    n: int = 10
    L: float = 0.2
    geometry: FingerGeometry = field(default_factory=FingerGeometry)
    nominal_z: np.ndarray | None = None                       # backbone node heights (m)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.major = Chain(self.m, self.alpha_major, self.gamma, self.b_major, self.n, self.L)
        self.minor = Chain(self.m, self.alpha_minor, self.gamma, self.b_minor, self.n, self.L)
        if self.nominal_z is None:
            self.nominal_z = np.zeros(self.n)
        self.nominal_z = np.asarray(self.nominal_z, float)
        self._cache: tuple[float, np.ndarray, np.ndarray] | None = None

    # ---- state space ----------------------------------------------------------------------
    @property
    def nx(self) -> int:
        return 4 * self.n

    nu = 2

    def discretize(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Exact ZOH ``(A_d (4n x 4n), B_d (4n x 2))``."""
        if self._cache is None or self._cache[0] != dt:
            (Aa, Ba), (Ai, Bi) = self.major.discretize(dt), self.minor.discretize(dt)
            B = np.zeros((self.nx, 2))
            B[: 2 * self.n, 0], B[2 * self.n:, 1] = Ba, Bi
            self._cache = (dt, block_diag(Aa, Ai), B)
        return self._cache[1], self._cache[2]

    @property
    def C_tip(self) -> np.ndarray:
        """Output matrix of the tip displacement ``[major, minor]`` (2 x 4n)."""
        C = np.zeros((2, self.nx))
        C[0, self.n - 1] = 1.0
        C[1, 3 * self.n - 1] = 1.0
        return C

    def step(self, x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        A, B = self.discretize(dt)
        return A @ x + B @ np.asarray(u, float)

    def rollout(self, U: np.ndarray, dt: float, x0: np.ndarray | None = None) -> np.ndarray:
        """States ``(T + 1, 4n)`` for inputs ``U (T, 2)``."""
        A, B = self.discretize(dt)
        x = np.zeros(self.nx) if x0 is None else np.asarray(x0, float).copy()
        xs = [x]
        for u in np.asarray(U, float).reshape(-1, 2):
            x = A @ x + B @ u
            xs.append(x)
        return np.stack(xs)

    def dc_gain(self) -> np.ndarray:
        """Static tip displacement per unit input, ``diag([major, minor])`` (m per unit torque)."""
        return np.array([self.major.dc_gain()[-1], self.minor.dc_gain()[-1]])

    # ---- geometry --------------------------------------------------------------------------
    def tip(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        return np.array([x[self.n - 1], x[3 * self.n - 1]])

    def backbone_world(self, x: np.ndarray) -> np.ndarray:
        """Node positions ``(n, 3)`` in the world frame."""
        x = np.asarray(x, float)
        local = np.stack([x[2 * self.n:3 * self.n], x[: self.n], self.nominal_z], axis=1)
        a = np.deg2rad(self.geometry.yaw_deg)
        R = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        return local @ R.T + np.asarray(self.geometry.position, float)


@dataclass
class GripperTwin:
    """One :class:`FingerTwin` per finger, stacked block-diagonally."""

    fingers: list[FingerTwin]
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.fingers)

    @property
    def nx(self) -> int:
        return sum(f.nx for f in self.fingers)

    @property
    def nu(self) -> int:
        return 2 * len(self.fingers)

    def discretize(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        mats = [f.discretize(dt) for f in self.fingers]
        return block_diag(*[A for A, _ in mats]), block_diag(*[B for _, B in mats])

    @property
    def C_tip(self) -> np.ndarray:
        return block_diag(*[f.C_tip for f in self.fingers])

    def split(self, x: np.ndarray) -> list[np.ndarray]:
        """Per-finger state slices of a stacked gripper state."""
        out, i = [], 0
        for f in self.fingers:
            out.append(x[i:i + f.nx])
            i += f.nx
        return out
