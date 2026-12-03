"""Pinhole cameras of a gripper rig: rendering with PyBullet's software renderer and projection of
world points to pixels.

A camera config holds PyBullet ``computeViewMatrixFromYawPitchRoll`` arguments plus a ``name`` and
optional ``width`` / ``height`` / ``fov`` (vertical field of view, deg). With ``M = P V`` (projection
times view), a world point ``x`` maps to ``c = M [x, 1]``, ``n = c[:3] / c[3]`` and pixel
``(u, v) = ((n_x + 1) / 2 W, (1 - (n_y + 1) / 2) H)``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pybullet as p

NEAR, FAR = 0.1, 100.0                   # clipping planes
WIDTH, HEIGHT, FOV = 640, 480, 60        # defaults for cameras without intrinsics
_INTRINSICS = ("name", "width", "height", "fov")


@dataclass(frozen=True)
class Camera:
    name: str
    width: int
    height: int
    view: tuple                          # 4 x 4 view matrix, column-major
    proj: tuple                          # 4 x 4 projection matrix, column-major

    @classmethod
    def from_config(cls, cfg: dict) -> Camera:
        width, height = cfg.get("width", WIDTH), cfg.get("height", HEIGHT)
        view = p.computeViewMatrixFromYawPitchRoll(**{k: v for k, v in cfg.items() if k not in _INTRINSICS})
        proj = p.computeProjectionMatrixFOV(fov=cfg.get("fov", FOV), aspect=width / height,
                                            nearVal=NEAR, farVal=FAR)
        return cls(cfg.get("name", "camera"), width, height, view, proj)

    def project(self, points) -> list[list[float]]:
        """Pixel coordinates ``[[u, v], ...]`` of world points ``[[x, y, z], ...]``."""
        mvp = np.array(self.proj).reshape(4, 4, order="F") @ np.array(self.view).reshape(4, 4, order="F")
        pixels = []
        for x in points:
            clip = mvp @ np.array([x[0], x[1], x[2], 1.0])
            ndc = clip[:3] / clip[3]
            pixels.append([float((ndc[0] + 1) / 2 * self.width), float((1 - (ndc[1] + 1) / 2) * self.height)])
        return pixels

    def capture(self, client: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render ``(rgb uint8 (H, W, 3), depth in m float32 (H, W), segmentation int32 (H, W))``.

        The segmentation holds the body unique id of the front-most surface (-1: background).
        """
        _, _, rgba, depth, seg = p.getCameraImage(self.width, self.height, self.view, self.proj,
                                                  renderer=p.ER_TINY_RENDERER, physicsClientId=client)
        rgb = np.array(rgba, dtype=np.uint8).reshape(self.height, self.width, 4)[:, :, :3]
        depth = np.array(depth, dtype=np.float32).reshape(self.height, self.width)
        depth_m = FAR * NEAR / (FAR - (FAR - NEAR) * depth)
        return rgb, depth_m, np.array(seg, dtype=np.int32).reshape(self.height, self.width)
