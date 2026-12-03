"""Scores of one closed-loop rollout.

==================  =====================================================================
``rmse_mm``         RMS of the Euclidean tip error ``|e_k|`` over ``k = 1..T`` and fingers
``rmse_major_mm``   RMS tip error on the major axis only
``rmse_minor_mm``   RMS tip error on the minor axis only
``sse_mm``          steady-state error: mean ``|e_k|`` over the final second
``effort_nm``       RMS torque over steps, fingers and axes (Nm)
``smoothness_nm_s`` RMS torque rate ``(u_k - u_{k-1}) / dt`` (Nm/s)
``compute_ms``      mean controller wall time per step
``compute_p95_ms``  95th percentile controller wall time per step
==================  =====================================================================
"""
from __future__ import annotations

import numpy as np

from .evaluate import Rollout

METRIC_NAMES = ("rmse_mm", "rmse_major_mm", "rmse_minor_mm", "sse_mm", "effort_nm",
                "smoothness_nm_s", "compute_ms", "compute_p95_ms")


def score(r: Rollout, final_s: float = 1.0) -> dict[str, float]:
    e = 1e3 * r.error                                    # (T, n_fingers, 2) mm
    tail = max(1, int(round(final_s / r.dt)))
    rate = np.diff(r.u, axis=0) / r.dt
    ms = 1e3 * r.compute_s
    return {
        "rmse_mm": float(np.sqrt(np.mean(np.sum(e ** 2, axis=-1)))),
        "rmse_major_mm": float(np.sqrt(np.mean(e[..., 0] ** 2))),
        "rmse_minor_mm": float(np.sqrt(np.mean(e[..., 1] ** 2))),
        "sse_mm": float(np.mean(np.linalg.norm(e[-tail:], axis=-1))),
        "effort_nm": float(np.sqrt(np.mean(r.u ** 2))),
        "smoothness_nm_s": float(np.sqrt(np.mean(rate ** 2))) if len(rate) else 0.0,
        "compute_ms": float(np.mean(ms)),
        "compute_p95_ms": float(np.percentile(ms, 95)),
    }
