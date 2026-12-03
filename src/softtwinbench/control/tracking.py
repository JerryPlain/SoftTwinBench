"""Twin-based tip tracking: the optimal-control problem and observer shared by MPC and MPPI.

Prediction model: the stacked gripper twin ``x_{k+1} = A x_k + B u_k`` with tip output
``z = C x + d``, where ``d`` is an output disturbance (zero for the nominal observer).

Targets. The equilibrium that holds the tip at ``r - d`` (one input per tip coordinate):
``u_s = G^-1 (r - d)``, ``x_s = (I - A)^-1 B u_s`` with the DC gain ``G = C (I - A)^-1 B``.

Cost over a horizon ``N`` for the reference window ``r_0 .. r_N`` (``r_0`` = now)::

    J = sum_{j=1}^{N-1} |C x_j + d - r_j|_Q^2 + |x_N - x_s(r_N)|_P^2
      + sum_{j=0}^{N-1} |u_j - u_s(r_j)|_R^2 + |u_j - u_{j-1}|_S^2

with Bryson scaling ``Q = diag(1 / e_max^2)``, ``R = lam / u_max^2 I``, ``S = rate / u_max^2 I``
and ``P`` the LQR cost-to-go (control DARE on ``(A, B, C^T Q C, R)``), which prices the tail
beyond the horizon as if the last target were held. Condensed in ``U = (u_0 .. u_{N-1})`` this is
``J = U^T H U + f^T U + const`` with a constant ``H`` and ``f`` linear in ``(x_0, r - d, u_{-1})``.

Observer. A steady-state Kalman filter in current-estimator form on the tip measurement only:
*nominal* on ``(A, C)``; *offset-free* on the output-disturbance-augmented pair
``(blkdiag(A, I), [C, I])``. Its constant-disturbance estimate shifts the targets, which removes
the steady-state error that a mismatched twin leaves on a constant reference (Pannocchia and
Rawlings, 2003). No plant information enters the predictor: twins are used as identified.
"""
from __future__ import annotations

from abc import abstractmethod

import numpy as np
from scipy.linalg import block_diag, solve_discrete_are

from softtwinbench.twin import GripperTwin

from .base import U_MAX, Controller, Plant, tips

OBSERVERS = ("nominal", "offset_free")


class TrackingProblem:
    """Condensed quadratic program of the tracking cost (see the module docstring)."""

    def __init__(self, A, B, C, horizon: int, e_max, lam: float, rate: float, u_max: float = U_MAX):
        A, B, C = (np.asarray(M, float) for M in (A, B, C))
        n_x, n_u = B.shape
        n_z = C.shape[0]
        if n_u != n_z:
            raise ValueError(f"target solve needs one input per output (n_u={n_u}, n_z={n_z})")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.A, self.B, self.C, self.N = A, B, C, int(horizon)
        self.n_x, self.n_u, self.n_z = n_x, n_u, n_z
        self.u_max = float(u_max)
        self.q = 1.0 / np.broadcast_to(np.asarray(e_max, float), (n_z,)) ** 2
        self.r = float(lam) / self.u_max ** 2
        self.s = float(rate) / self.u_max ** 2

        IAB = np.linalg.solve(np.eye(n_x) - A, B)
        self.Ku = np.linalg.inv(C @ IAB)                 # u_s = Ku (r - d)
        self.Kx = IAB @ self.Ku                          # x_s = Kx (r - d)
        self.P = self.terminal_weight()
        self._condense()

    def terminal_weight(self) -> np.ndarray:
        """LQR cost-to-go ``P`` of the stage cost (positive semi-definite)."""
        P = solve_discrete_are(self.A, self.B, self.C.T @ (self.q[:, None] * self.C), self.r * np.eye(self.n_u))
        return 0.5 * (P + P.T)

    def _condense(self) -> None:
        A, B, C, N = self.A, self.B, self.C, self.N
        n_x, n_u, n_z = self.n_x, self.n_u, self.n_z
        Apow = [np.eye(n_x)]
        for _ in range(N):
            Apow.append(A @ Apow[-1])
        CAB = [C @ Apow[m] @ B for m in range(N)]
        Theta = np.zeros(((N - 1) * n_z, N * n_u))        # outputs of stages 1 .. N-1
        for j in range(1, N):
            for i in range(j):
                Theta[(j - 1) * n_z:j * n_z, i * n_u:(i + 1) * n_u] = CAB[j - 1 - i]
        Psi = np.vstack([C @ Apow[j] for j in range(1, N)]) if N > 1 else np.zeros((0, n_x))
        Gamma = np.hstack([Apow[N - 1 - i] @ B for i in range(N)])      # x_N = A^N x_0 + Gamma U
        qbar = np.tile(self.q, N - 1)
        D = np.eye(N * n_u) - np.eye(N * n_u, k=-n_u)                    # input differences
        ThQ, GaP = Theta.T * qbar, Gamma.T @ self.P
        self.H = ThQ @ Theta + GaP @ Gamma + self.r * np.eye(N * n_u) + self.s * D.T @ D
        self.H = 0.5 * (self.H + self.H.T)
        # f = Fx x_0 + Fr vec(r_0 .. r_N - d) + Fu u_{-1}
        self.Fx = 2.0 * (ThQ @ Psi + GaP @ Apow[N])
        Fr = np.zeros((N * n_u, (N + 1) * n_z))
        Fr[:, n_z:N * n_z] = -2.0 * ThQ
        Fr[:, N * n_z:] = -2.0 * GaP @ self.Kx
        for j in range(N):
            Fr[j * n_u:(j + 1) * n_u, j * n_z:(j + 1) * n_z] -= 2.0 * self.r * self.Ku
        self.Fr = Fr
        self.Fu = np.zeros((N * n_u, n_u))
        self.Fu[:n_u] = -2.0 * self.s * np.eye(n_u)

    def linear_term(self, x0: np.ndarray, r_shifted: np.ndarray, u_prev: np.ndarray) -> np.ndarray:
        """``f`` for the state estimate, the window ``r_0 .. r_N`` minus ``d``, and the last input."""
        return self.Fx @ x0 + self.Fr @ np.ravel(r_shifted) + self.Fu @ u_prev


class TipObserver:
    """Steady-state Kalman filter on the tip (current-estimator form)."""

    def __init__(self, A, B, C, offset_free: bool, q_x: float = 1.0, q_d: float = 1.0, r_z: float = 1.0):
        self.A, self.B, self.C = A, B, C
        n_x, n_z = A.shape[0], C.shape[0]
        if offset_free:
            Aa, Ca = block_diag(A, np.eye(n_z)), np.hstack([C, np.eye(n_z)])
            Qa = block_diag(q_x * np.eye(n_x), q_d * np.eye(n_z))
        else:
            Aa, Ca, Qa = A, C, q_x * np.eye(n_x)
        R = r_z * np.eye(n_z)
        S = solve_discrete_are(Aa.T, Ca.T, Qa, R)
        L = S @ Ca.T @ np.linalg.inv(Ca @ S @ Ca.T + R)
        rho = np.max(np.abs(np.linalg.eigvals(Aa @ (np.eye(len(Aa)) - L @ Ca))))
        if rho >= 1.0:
            raise ValueError(f"observer error dynamics unstable (spectral radius {rho:.4f})")
        self.Lx = L[:n_x]
        self.Ld = L[n_x:] if offset_free else np.zeros((n_z, n_z))
        self.reset()

    def reset(self) -> None:
        self.x = np.zeros(self.A.shape[0])
        self.d = np.zeros(self.C.shape[0])

    def correct(self, z: np.ndarray) -> None:
        innov = z - self.C @ self.x - self.d
        self.x = self.x + self.Lx @ innov
        self.d = self.d + self.Ld @ innov

    def predict(self, u: np.ndarray) -> None:
        self.x = self.A @ self.x + self.B @ u


class TwinController(Controller):
    """Receding-horizon tracking with a gripper twin as predictor; subclasses choose the optimiser.

    Each step: correct the observer with the measured tips, build ``f`` for the reference window,
    optimise ``U``, apply ``u_0`` and propagate the observer with it.
    """

    def __init__(self, twin: GripperTwin, horizon: int = 20, e_max=(0.012, 0.004), lam: float = 1.0,
                 rate: float = 0.0, observer: str = "offset_free", q_x: float = 1.0, q_d: float = 1.0,
                 r_z: float = 1.0):
        if observer not in OBSERVERS:
            raise ValueError(f"observer must be one of {OBSERVERS}, got {observer!r}")
        self.twin, self.horizon = twin, int(horizon)
        self.e_max = np.tile(np.asarray(e_max, float), len(twin))
        self.lam, self.rate = float(lam), float(rate)
        self.observer_kind, self.kf = observer, (float(q_x), float(q_d), float(r_z))
        self._dt: float | None = None

    def build(self, dt: float) -> None:
        A, B = self.twin.discretize(dt)
        C = self.twin.C_tip
        self.problem = TrackingProblem(A, B, C, self.horizon, self.e_max, self.lam, self.rate)
        self.observer = TipObserver(A, B, C, self.observer_kind == "offset_free", *self.kf)
        self._dt = dt

    def reset(self, plant: Plant, task=None) -> None:
        if [f.n for f in plant.fingers] != [f.n for f in self.twin.fingers]:
            raise ValueError("twin and plant fingers differ in the number of nodes")
        if self._dt != plant.dt:
            self.build(plant.dt)
        self._fingers = plant.fingers
        self.observer.reset()
        self._u_prev = np.zeros(self.problem.n_u)
        self.reset_optimizer()

    def act(self, x: np.ndarray, ref: np.ndarray) -> np.ndarray:
        obs, n_u = self.observer, self.problem.n_u
        obs.correct(tips(x, self._fingers).ravel())
        r = np.reshape(ref, (self.horizon + 1, -1)) - obs.d
        U = self.optimize(self.problem.linear_term(obs.x, r, self._u_prev))
        u = np.clip(U[:n_u], -U_MAX, U_MAX)
        obs.predict(u)
        self._u_prev = u
        return u.reshape(-1, 2)

    @abstractmethod
    def reset_optimizer(self) -> None:
        """Clear warm starts before an episode."""

    @abstractmethod
    def optimize(self, f: np.ndarray) -> np.ndarray:
        """Input sequence ``U`` (``N n_u``) approximately minimising ``U^T H U + f^T U`` on the box."""
