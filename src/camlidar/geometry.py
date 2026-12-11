"""Pinhole camera model and the lidar-to-camera transform.

Frames: the lidar frame is x forward, y left, z up. The camera frame is the OpenCV one:
x right, y down, z forward (depth).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    rotation: F64  # 3x3, lidar frame -> camera frame
    position: F64  # camera origin expressed in the lidar frame, shape (3,)

    def to_camera(self, points: F64) -> F64:
        return (points - self.position) @ self.rotation.T

    def project(self, points: F64) -> tuple[F64, F64]:
        """Project lidar-frame points. Returns (uv, depth); uv is NaN for points behind the camera."""
        cam = self.to_camera(points)
        depth = np.ascontiguousarray(cam[:, 2])
        safe = np.where(depth > 1e-6, depth, np.nan)
        u = self.fx * cam[:, 0] / safe + self.cx
        v = self.fy * cam[:, 1] / safe + self.cy
        return np.stack([u, v], axis=1), depth


def default_camera() -> Camera:
    """A front camera with roughly the geometry of a 1600x900 automotive camera (~64 deg HFOV)."""
    rotation = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    return Camera(
        fx=1266.0,
        fy=1266.0,
        cx=800.0,
        cy=450.0,
        width=1600,
        height=900,
        rotation=rotation,
        position=np.array([0.2, 0.0, -0.3]),
    )


def project_cylinder_box(
    camera: Camera, xy: F64, ground_z: float, height: float, radius: float
) -> tuple[float, float, float, float] | None:
    """2D box (x1, y1, x2, y2) of an upright cylinder, or None if any corner is behind the camera."""
    corners = np.array(
        [
            [xy[0] + dx, xy[1] + dy, z]
            for dx in (-radius, radius)
            for dy in (-radius, radius)
            for z in (ground_z, ground_z + height)
        ]
    )
    uv, depth = camera.project(corners)
    if np.any(depth < 0.5):
        return None
    return (
        float(np.min(uv[:, 0])),
        float(np.min(uv[:, 1])),
        float(np.max(uv[:, 0])),
        float(np.max(uv[:, 1])),
    )
