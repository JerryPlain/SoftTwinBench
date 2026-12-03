"""Linear MPC with a gripper twin as predictor.

Solves the condensed tracking QP of :mod:`.tracking` exactly at every step: a dense, constant
Hessian with box constraints ``|u| <= u_max``, solved by OSQP (through CasADi) and warm-started
from the shifted previous solution. ``observer="nominal"`` uses the twin as is, so its
steady-state error measures the twin's gain error; ``observer="offset_free"`` adds the
output-disturbance estimate that removes it.
"""
from __future__ import annotations

import casadi as ca
import numpy as np

from .tracking import TwinController


class MPC(TwinController):
    def __init__(self, *args, tol: float = 1e-8, **kwargs):
        super().__init__(*args, **kwargs)
        self.tol = float(tol)

    def build(self, dt: float) -> None:
        super().build(dt)
        n = self.problem.N * self.problem.n_u
        opts = {"error_on_fail": False, "print_time": False,
                "osqp": {"verbose": False, "eps_abs": self.tol, "eps_rel": self.tol, "polish": False,
                         "max_iter": 20000}}
        self._solver = ca.conic("mpc", "osqp", {"h": ca.Sparsity.dense(n, n), "a": ca.Sparsity(0, n)}, opts)
        self._H2 = ca.DM(2.0 * self.problem.H)                 # OSQP minimises 1/2 U^T P U + g^T U
        self._bound = np.full(n, self.problem.u_max)

    def reset_optimizer(self) -> None:
        self._U = np.zeros(len(self._bound))

    def optimize(self, f: np.ndarray) -> np.ndarray:
        sol = self._solver(h=self._H2, g=ca.DM(f), lbx=ca.DM(-self._bound), ubx=ca.DM(self._bound),
                           x0=ca.DM(self._U))
        U = np.asarray(sol["x"], float).ravel()
        n_u = self.problem.n_u
        self._U = np.concatenate([U[n_u:], U[-n_u:]])
        return U
