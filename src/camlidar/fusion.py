"""Camera-lidar fusion: lift a 2D box to a 3D position using the lidar points inside its frustum.

The frustum of a pedestrian box contains more than the pedestrian: ground, the wall behind,
parked vehicles in front or beside. Two ways to pick the depth are implemented so the choice can
be measured (``camlidar demo`` prints both):

* ``nearest`` (default): drop ground points, keep points in the shrunk box, split them into
  clusters wherever sorted depths jump by more than ``cluster_gap`` and take the nearest cluster
  with enough points. It is not fooled by background returns behind the pedestrian; it can be
  fooled by a closer object that overlaps the box.
* ``median``: take the median of every point in the box. Simple, and wrong whenever background
  points outnumber pedestrian points, which happens at range.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from camlidar.geometry import Camera

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class FusionConfig:
    box_shrink: float = 0.8  # use the central fraction of the box, edges are mostly background
    ground_clearance: float = 0.25  # metres above the ground plane below which points are dropped
    cluster_gap: float = 0.6  # metres between consecutive depths that separates two clusters
    min_points: int = 3
    mode: Literal["nearest", "median"] = "nearest"


@dataclass(frozen=True)
class Fused:
    index: int  # index of the detection this came from
    position: F64  # (3,) lidar frame
    n_points: int
    depth: float


def fuse(
    points: F64,
    camera: Camera,
    boxes: F64,
    ground_z: float,
    cfg: FusionConfig | None = None,
) -> list[Fused | None]:
    """One entry per box: the fused 3D position, or None if the frustum had too few points."""
    cfg = cfg or FusionConfig()
    pts = points[points[:, 2] > ground_z + cfg.ground_clearance]
    uv, depth = camera.project(pts)
    in_front = depth > 1.0
    out: list[Fused | None] = []
    for i, (x1, y1, x2, y2) in enumerate(np.asarray(boxes, dtype=np.float64).reshape(-1, 4)):
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        hw, hh = (x2 - x1) * cfg.box_shrink / 2, (y2 - y1) * cfg.box_shrink / 2
        inside = (
            in_front
            & (uv[:, 0] >= cx - hw)
            & (uv[:, 0] <= cx + hw)
            & (uv[:, 1] >= cy - hh)
            & (uv[:, 1] <= cy + hh)
        )
        idx = np.flatnonzero(inside)
        if idx.size < cfg.min_points:
            out.append(None)
            continue
        if cfg.mode == "median":
            chosen = idx
        else:
            order = idx[np.argsort(depth[idx])]
            breaks = np.flatnonzero(np.diff(depth[order]) > cfg.cluster_gap) + 1
            clusters = np.split(order, breaks)
            found = next((c for c in clusters if c.size >= cfg.min_points), None)
            if found is None:
                out.append(None)
                continue
            chosen = found
        out.append(
            Fused(
                i, np.median(pts[chosen], axis=0), int(chosen.size), float(np.median(depth[chosen]))
            )
        )
    return out
