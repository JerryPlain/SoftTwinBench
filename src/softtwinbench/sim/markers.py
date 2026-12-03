"""Surface markers: coloured, visual-only spheres on the finger side faces.

A camera sees the smooth finger surface move along the minor axis only at its edges; markers give
the vision front-ends identifiable points on the side faces. Each marker is rigidly attached to a
segment at the centre of one of its local +-y faces and has its own hue. The markers are separate
bodies without mass or collision shape that are moved to their attachment points before every
render, so they leave the physics untouched while appearing in the RGB and segmentation images.
"""
from __future__ import annotations

import colorsys

import numpy as np
import pybullet as p

from .gripper import FingerJoints

FACES = {"+x": (np.array([1.0, 0.0, 0.0]), 0), "-x": (np.array([-1.0, 0.0, 0.0]), 0),
         "+y": (np.array([0.0, 1.0, 0.0]), 1), "-y": (np.array([0.0, -1.0, 0.0]), 1)}


def quat_matrix(q) -> np.ndarray:
    """Rotation matrix of a PyBullet quaternion ``[x, y, z, w]``."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def marker_colors(n: int) -> list[list[float]]:
    """``n`` saturated RGBA colours with evenly spaced hues."""
    return [list(colorsys.hsv_to_rgb(i / max(n, 1), 0.95, 1.0)) + [1.0] for i in range(n)]


def visibility(pixels, body_ids, seg: np.ndarray, window: int = 1) -> np.ndarray:
    """uint8 per marker: 1 if its own body is the front-most surface within ``window`` pixels of its
    projection in the segmentation image (PyBullet keeps the body id in the low 24 bits)."""
    h, w = seg.shape
    uid = seg & 0xFFFFFF
    out = np.zeros(len(pixels), dtype=np.uint8)
    for i, (u, v) in enumerate(pixels):
        ui, vi = int(round(u)), int(round(v))
        if 0 <= ui < w and 0 <= vi < h:
            patch = uid[max(0, vi - window):min(h, vi + window + 1), max(0, ui - window):min(w, ui + window + 1)]
            out[i] = (patch == body_ids[i]).any()
    return out


def depth_at(pixels, depth: np.ndarray) -> np.ndarray:
    """float32 rendered depth (m) at each pixel; NaN outside the image."""
    h, w = depth.shape
    out = np.full(len(pixels), np.nan, dtype=np.float32)
    for i, (u, v) in enumerate(pixels):
        ui, vi = int(round(u)), int(round(v))
        if 0 <= ui < w and 0 <= vi < h:
            out[i] = depth[vi, ui]
    return out


class SurfaceMarkers:
    """Markers on every segment but the first of every finger, on ``faces`` of the segment box."""

    def __init__(self, fingers: list[FingerJoints], half_extents: list[list[float]], client: int,
                 faces: tuple[str, ...] = ("-y", "+y"), radius: float = 0.04):
        self._client = client
        self.faces = tuple(faces)
        self.radius = float(radius)
        self.order, self._attach = [], []          # (finger, segment, face); (body, link, local offset)
        for f, (fj, half) in enumerate(zip(fingers, half_extents)):
            for s in range(1, len(fj.links)):
                for face in self.faces:
                    normal, axis = FACES[face]
                    self.order.append({"finger": f, "segment": s, "face": face})
                    self._attach.append((fj.body, fj.links[s], normal * half[axis]))
        self.colors = marker_colors(len(self.order))
        self.body_ids: list[int] = []

    def __len__(self) -> int:
        return len(self.order)

    def world_positions(self) -> np.ndarray:
        """Current marker positions ``(n_markers, 3)``."""
        out = np.empty((len(self), 3))
        for i, (body, link, offset) in enumerate(self._attach):
            state = p.getLinkState(body, link, physicsClientId=self._client)
            out[i] = np.asarray(state[4], float) + quat_matrix(state[5]) @ np.asarray(offset, float)
        return out

    def create_bodies(self) -> None:
        for xyz, rgba in zip(self.world_positions(), self.colors):
            shape = p.createVisualShape(p.GEOM_SPHERE, radius=self.radius, rgbaColor=rgba,
                                        physicsClientId=self._client)
            self.body_ids.append(p.createMultiBody(baseMass=0.0, baseCollisionShapeIndex=-1,
                                                   baseVisualShapeIndex=shape, basePosition=xyz.tolist(),
                                                   physicsClientId=self._client))

    def update(self) -> np.ndarray:
        """Move the marker bodies to their attachment points; returns the positions."""
        xyz = self.world_positions()
        for body, x in zip(self.body_ids, xyz):
            p.resetBasePositionAndOrientation(body, x.tolist(), [0, 0, 0, 1], physicsClientId=self._client)
        return xyz

    def schema(self) -> dict:
        return {
            "surface_markers_file": "surface_markers.npz",
            "n_markers": len(self),
            "radius": self.radius,
            "faces": list(self.faces),
            "marker_order": [dict(m) for m in self.order],
            "colors_rgba": [list(c) for c in self.colors],
            "fields": {
                "markers_3d": "world-frame marker positions (T, n_markers, 3), sim units",
                "markers_2d": "per-camera pixel projections (T, n_cameras, n_markers, 2)",
                "visible": "uint8 (T, n_cameras, n_markers): 1 if the marker's own body is the front-most "
                           "surface at its pixel in the segmentation image",
                "depth": "rendered depth at each marker pixel (T, n_cameras, n_markers), metres",
            },
        }
