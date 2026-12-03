"""Pinhole cameras of the rendering rig: projection, back-projection rays, triangulation.

A camera is configured exactly like the renderer's PyBullet camera: a yaw / pitch / roll
view of ``cameraTargetPosition`` from ``distance`` (``upAxisIndex`` 2 = z up), plus optional
``width``, ``height`` and vertical ``fov`` in degrees (default 640 x 480, 60 deg).

Triangulation is the closed-form weighted least-squares point closest to a set of rays
``(o_i, d_i)``::

    x = argmin_x  sum_i w_i || (I - d_i d_i^T) (x - o_i) ||^2 .

A one-pixel angular error moves a ray laterally by ``range / focal_px``, so the
inverse-variance weight is ``focal_px^2``; it keeps high-resolution close-up views from
being diluted by the wide ones.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WIDTH, HEIGHT, FOV_DEG = 640, 480, 60.0
NEAR, FAR = 0.1, 100.0
_INTRINSICS = ("width", "height", "fov")


@dataclass
class Camera:
    name: str
    V: np.ndarray            # world -> camera view matrix (4 x 4, OpenGL convention)
    P: np.ndarray            # projection matrix (4 x 4)
    width: int = WIDTH
    height: int = HEIGHT
    fov_deg: float = FOV_DEG

    @classmethod
    def from_config(cls, name: str, cfg: dict) -> Camera:
        import pybullet as pb

        w, h = int(cfg.get("width", WIDTH)), int(cfg.get("height", HEIGHT))
        fov = float(cfg.get("fov", FOV_DEG))
        view = {k: v for k, v in cfg.items() if k not in _INTRINSICS and k != "name"}
        V = np.array(pb.computeViewMatrixFromYawPitchRoll(**view)).reshape(4, 4, order="F")
        P = np.array(pb.computeProjectionMatrixFOV(fov=fov, aspect=w / h, nearVal=NEAR,
                                                   farVal=FAR)).reshape(4, 4, order="F")
        return cls(name, V, P, w, h, fov)

    @property
    def V_inv(self) -> np.ndarray:
        return np.linalg.inv(self.V)

    @property
    def focal_px(self) -> float:
        """Vertical focal length in pixels."""
        return self.height / (2.0 * np.tan(np.radians(self.fov_deg) / 2.0))

    def project(self, xyz: np.ndarray) -> np.ndarray:
        """World points ``(..., 3)`` -> pixels ``(..., 2)`` (u right, v down)."""
        xyz = np.asarray(xyz, float)
        homog = np.concatenate([xyz, np.ones(xyz.shape[:-1] + (1,))], axis=-1)
        clip = homog @ (self.P @ self.V).T
        ndc = clip[..., :2] / clip[..., 3:]
        return np.stack([(ndc[..., 0] + 1) / 2 * self.width,
                         (1 - (ndc[..., 1] + 1) / 2) * self.height], axis=-1)

    def rays(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels ``(..., 2)`` -> world ray origin ``(3,)`` and unit directions ``(..., 3)``."""
        uv = np.asarray(uv, float)
        x_ndc = 2.0 * uv[..., 0] / self.width - 1.0
        y_ndc = 1.0 - 2.0 * uv[..., 1] / self.height
        tan_fy = np.tan(np.radians(self.fov_deg) / 2.0)
        tan_fx = tan_fy * (self.width / self.height)
        d = np.stack([x_ndc * tan_fx, y_ndc * tan_fy, -np.ones_like(x_ndc)], axis=-1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        V_inv = self.V_inv
        return V_inv[:3, 3], d @ V_inv[:3, :3].T


def rig_cameras(catalogue: dict, names) -> dict[str, Camera]:
    """Cameras ``names`` (sorted) built from a ``{name: config}`` catalogue."""
    missing = sorted(set(names) - set(catalogue))
    if missing:
        raise KeyError(f"no calibration for camera(s) {missing}")
    return {c: Camera.from_config(c, catalogue[c]) for c in sorted(names)}


def triangulate_rays(origins: np.ndarray, directions: np.ndarray, weights=None) -> np.ndarray:
    """Weighted least-squares point closest to rays ``origins, directions`` (``(N, 3)``)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    if weights is None:
        weights = np.ones(len(origins))
    for o, d, w in zip(origins, directions, weights):
        proj = (np.eye(3) - np.outer(d, d)) * float(w)
        A += proj
        b += proj @ o
    return np.linalg.solve(A, b)


def triangulate(uv: dict[str, np.ndarray], cameras: dict[str, Camera], min_views: int = 2) -> np.ndarray:
    """Per-camera pixel observations ``{cam: (T, K, 2)}`` (NaN = unseen) -> points ``(T, K, 3)``.

    A point seen by fewer than ``min_views`` cameras, or by degenerate (parallel) rays,
    stays NaN. Rays are weighted by ``focal_px^2``.
    """
    names = [c for c in cameras if c in uv]
    T, K = uv[names[0]].shape[:2]
    rays = {c: cameras[c].rays(uv[c]) for c in names}
    weight = {c: cameras[c].focal_px ** 2 for c in names}
    out = np.full((T, K, 3), np.nan)
    for t in range(T):
        for k in range(K):
            seen = [c for c in names if np.isfinite(uv[c][t, k, 0])]
            if len(seen) < min_views:
                continue
            o = np.stack([rays[c][0] for c in seen])
            d = np.stack([rays[c][1][t, k] for c in seen])
            try:
                out[t, k] = triangulate_rays(o, d, [weight[c] for c in seen])
            except np.linalg.LinAlgError:
                pass
    return out
