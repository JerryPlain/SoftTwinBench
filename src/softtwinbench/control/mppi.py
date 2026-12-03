"""Model predictive path integral control (MPPI) with a gripper twin as predictor.

Each step samples ``K`` input sequences around the current plan, ``U_k = clip(U + eps_k)``, with
Gaussian noise of per-axis scale ``sigma`` that is AR(1)-correlated along the horizon
(coefficient ``beta``; the first sample is the unperturbed plan). Every sequence is rolled out
through the twin and scored with the tracking cost of :mod:`.tracking`; for a linear twin the
rollout and its cost collapse into the condensed quadratic ``U^T H U + f^T U``, so all samples
are scored with one matrix product. The fingers are dynamically independent, so the cost splits
into one term per finger and each finger's plan becomes its own softmin-weighted average,
``w_k ~ exp(-(J_k - min J) / temperature)``. The first input is applied and the plan is shifted
for the next step.
"""
from __future__ import annotations

import numpy as np

from .tracking import TwinController


class MPPI(TwinController):
    def __init__(self, *args, samples: int = 256, sigma=(0.1, 0.1), temperature: float = 0.1,
                 beta: float = 0.5, seed: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.samples, self.temperature, self.beta = int(samples), float(temperature), float(beta)
        self.sigma = np.tile(np.asarray(sigma, float), len(self.twin))
        self.seed = int(seed)

    def reset_optimizer(self) -> None:
        n_u = self.problem.n_u
        self._rng = np.random.default_rng(self.seed)
        self._U = np.zeros((self.horizon, n_u))
        finger = np.tile(np.arange(n_u) // 2, self.horizon)                 # finger of each entry of U
        self._split = (finger[None, :] == np.arange(n_u // 2)[:, None]).astype(float)   # (F, N n_u)

    def optimize(self, f: np.ndarray) -> np.ndarray:
        K, N, b, u_max = self.samples, self.horizon, self.beta, self.problem.u_max
        eps = self._rng.standard_normal((K, N, self.problem.n_u))
        for j in range(1, N):
            eps[:, j] = b * eps[:, j - 1] + np.sqrt(1.0 - b * b) * eps[:, j]
        eps[0] = 0.0
        U = np.clip(self._U + self.sigma * eps, -u_max, u_max).reshape(K, -1)
        J = (U * (U @ self.problem.H + f)) @ self._split.T                  # (K, F) per-finger cost
        w = np.exp(-(J - J.min(axis=0)) / self.temperature)
        w /= w.sum(axis=0)
        plan = np.sum((w @ self._split) * U, axis=0).reshape(N, -1)
        self._U = np.concatenate([plan[1:], plan[-1:]])
        return plan.ravel()
