"""Linear mass-spring-damper chain: the model of one bending axis of a soft finger.

The finger backbone is discretised into ``n`` point masses. Their transverse displacements
``y`` obey

    M y'' + D y' + K y = B u,        M = diag(m),   K = J^T diag(alpha) J,
                                     D = gamma K,   B = b e_1,

where ``J`` maps displacements to (small) joint bending angles with a clamped base (rows 0
and 1 see ``y_0 = 0``, the remaining rows are the 3-point curvature stencil), ``alpha`` is
the bending stiffness per joint, ``gamma`` a Rayleigh damping coefficient and ``b`` the gain
with which the actuator torque ``u`` enters at the first mass.

State ``x = [y; y']`` (length ``2n``). Discretisation is the exact zero-order hold.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm


def curvature_operator(n: int) -> np.ndarray:
    """``J`` with ``(J y)_i`` proportional to the bending angle at joint ``i`` (clamped base)."""
    J = np.zeros((n, n))
    J[0, 0] = 1.0
    J[1, 0], J[1, 1] = -2.0, 1.0
    for i in range(2, n):
        J[i, i - 2], J[i, i - 1], J[i, i] = 1.0, -2.0, 1.0
    return J


class Chain:
    """One bending axis: ``n`` masses, stiffness ``alpha``, damping ``gamma``, input gain ``b``."""

    def __init__(self, m, alpha, gamma: float, b: float, n: int = 10, L: float = 0.2):
        self.n, self.L = int(n), float(L)
        self.m = self._per_mass(m)
        self.alpha = self._per_mass(alpha)
        self.gamma, self.b = float(gamma), float(b)
        J = curvature_operator(self.n)
        self.M = np.diag(self.m)
        self.K = J.T @ (self.alpha[:, None] * J)
        self.D = self.gamma * self.K
        self.B = self.b * np.eye(self.n)[:, 0]

    def _per_mass(self, x) -> np.ndarray:
        a = np.atleast_1d(np.asarray(x, dtype=float))
        if a.size == 1:
            return np.full(self.n, float(a[0]))
        if a.size != self.n:
            raise ValueError(f"expected a scalar or {self.n} values, got {a.size}")
        return a

    def continuous(self) -> tuple[np.ndarray, np.ndarray]:
        """``x' = A_c x + B_c u`` with ``x = [y; y']``."""
        n = self.n
        Minv = 1.0 / self.m
        A = np.zeros((2 * n, 2 * n))
        A[:n, n:] = np.eye(n)
        A[n:, :n] = -Minv[:, None] * self.K
        A[n:, n:] = -Minv[:, None] * self.D
        B = np.zeros(2 * n)
        B[n:] = Minv * self.B
        return A, B

    def discretize(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Exact zero-order-hold ``x_{k+1} = A_d x_k + B_d u_k``."""
        A, B = self.continuous()
        Ad = expm(A * dt)
        try:
            Bd = np.linalg.solve(A, Ad - np.eye(len(A))) @ B
        except np.linalg.LinAlgError:          # singular A (zero stiffness): first-order fallback
            Bd = dt * B
        return Ad, Bd

    def simulate(self, u: np.ndarray, dt: float, x0: np.ndarray | None = None) -> np.ndarray:
        """Displacements ``(T + 1, n)`` for inputs ``u`` of length ``T`` (ZOH), starting at rest."""
        Ad, Bd = self.discretize(dt)
        x = np.zeros(2 * self.n) if x0 is None else np.asarray(x0, float).copy()
        out = np.empty((len(u) + 1, self.n))
        out[0] = x[: self.n]
        for k, uk in enumerate(np.asarray(u, float).ravel()):
            x = Ad @ x + Bd * uk
            out[k + 1] = x[: self.n]
        return out

    def natural_frequencies_hz(self) -> np.ndarray:
        """Undamped natural frequencies, ascending."""
        w2 = np.linalg.eigvals(np.diag(1.0 / self.m) @ self.K).real
        return np.sort(np.sqrt(np.maximum(w2, 0.0))) / (2.0 * np.pi)

    def dc_gain(self) -> np.ndarray:
        """Static displacement per unit input, ``K^-1 B``."""
        return np.linalg.solve(self.K, self.B)
