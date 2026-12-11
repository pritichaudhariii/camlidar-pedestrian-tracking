"""Synthetic camera + lidar scenes with ground truth.

No camera-lidar dataset ships with this repo, so scenes are simulated: pedestrians walk on a
ground plane in front of a static sensor, in a world that also contains a back wall and parked
boxes whose lidar returns fall inside pedestrians' image boxes. Pedestrians (and the clutter)
occlude what is behind them, so a box is only partly "clean".

What this is for: exercising fusion and tracking decisions against known truth. What it is not:
a stand-in for real sensor data. Lidar is sampled with a range-dependent density and Gaussian
noise; there is no sensor motion, no rolling shutter and no timing offset between sensors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from camlidar.geometry import Camera, default_camera, project_cylinder_box

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]


@dataclass(frozen=True)
class SceneConfig:
    n_frames: int = 100
    dt: float = 0.1
    n_peds: int = 6
    ground_z: float = -1.8  # ground height in the lidar frame (sensor mounted 1.8 m up)
    ped_height: float = 1.7
    ped_radius: float = 0.25
    points_at_1m2: float = 6000.0  # expected pedestrian returns = this / range^2 (~15 at 20 m)
    point_noise: float = 0.03
    n_ground: int = 2500
    n_wall: int = 1200
    n_boxes: int = 3
    wall_x: float = 42.0
    area_x: tuple[float, float] = (7.0, 32.0)
    area_y: tuple[float, float] = (-10.0, 10.0)
    min_range: float = 6.0
    max_range: float = 40.0


@dataclass
class Frame:
    index: int
    t: float
    points: F64  # (N, 3) lidar frame
    gt_ids: I64  # (G,)
    gt_xy: F64  # (G, 2) pedestrian centre on the ground plane
    gt_boxes: F64  # (G, 4) image boxes, NaN where not projectable
    gt_visible: npt.NDArray[np.bool_]  # (G,) in the camera's view and in range


@dataclass
class Scene:
    seed: int
    config: SceneConfig
    camera: Camera
    frames: list[Frame] = field(default_factory=list)


def _box_surface_points(
    rng: np.random.Generator,
    center: tuple[float, float],
    size: tuple[float, float, float],
    n: int,
    ground_z: float,
) -> F64:
    """Points on the faces of an axis-aligned box that face the sensor (at the origin)."""
    length, width, height = size
    half = np.array([length / 2, width / 2, height / 2])
    c = np.array([center[0], center[1], ground_z + height / 2])
    normals = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float64)
    areas = np.array(
        [width * height, width * height, length * height, length * height, length * width]
    )
    face = rng.choice(5, size=n, p=areas / areas.sum())
    pts = rng.uniform(-1.0, 1.0, size=(n, 3)) * half
    nrm = normals[face]
    axis = np.argmax(np.abs(nrm), axis=1)
    pts[np.arange(n), axis] = nrm[np.arange(n), axis] * half[axis]
    pts = pts + c
    visible = np.einsum("ij,ij->i", nrm, -pts) > 0
    return np.asarray(pts[visible], dtype=np.float64)


def _cull_occluded(points: F64, ped_xy: F64, cfg: SceneConfig) -> F64:
    """Drop points hidden behind a pedestrian, as seen from the sensor at the origin."""
    if len(points) == 0:
        return points
    az = np.arctan2(points[:, 1], points[:, 0])
    rng_pts = np.hypot(points[:, 0], points[:, 1])
    keep = np.ones(len(points), dtype=bool)
    for cx, cy in ped_xy:
        r_p = float(np.hypot(cx, cy))
        half_angle = np.arctan2(cfg.ped_radius, r_p) + 0.005
        daz = np.abs((az - np.arctan2(cy, cx) + np.pi) % (2 * np.pi) - np.pi)
        z_at_ped = points[:, 2] * (r_p / np.maximum(rng_pts, 1e-6))
        hidden = (
            (daz < half_angle)
            & (rng_pts > r_p + cfg.ped_radius)
            & (z_at_ped >= cfg.ground_z)
            & (z_at_ped <= cfg.ground_z + cfg.ped_height)
        )
        keep &= ~hidden
    return points[keep]


def _render_frame(
    index: int,
    ped_xy: F64,
    rng: np.random.Generator,
    cfg: SceneConfig,
    camera: Camera,
    boxes: list[tuple[tuple[float, float], tuple[float, float, float]]],
) -> Frame:
    parts: list[F64] = []
    for cx, cy in ped_xy:
        r = float(np.hypot(cx, cy))
        n = min(int(rng.poisson(cfg.points_at_1m2 / r**2)), 300)
        a0 = np.arctan2(-cy, -cx)
        phi = a0 + rng.uniform(-np.pi / 2, np.pi / 2, n)
        z = rng.uniform(cfg.ground_z + 0.05, cfg.ground_z + cfg.ped_height, n)
        p = np.stack([cx + cfg.ped_radius * np.cos(phi), cy + cfg.ped_radius * np.sin(phi), z], 1)
        parts.append(p + rng.normal(0.0, cfg.point_noise, p.shape))

    ground = np.stack(
        [
            rng.uniform(3.0, 45.0, cfg.n_ground),
            rng.uniform(-25.0, 25.0, cfg.n_ground),
            cfg.ground_z + rng.normal(0.0, 0.02, cfg.n_ground),
        ],
        1,
    )
    wall = np.stack(
        [
            cfg.wall_x + rng.normal(0.0, 0.03, cfg.n_wall),
            rng.uniform(-25.0, 25.0, cfg.n_wall),
            rng.uniform(cfg.ground_z, cfg.ground_z + 5.0, cfg.n_wall),
        ],
        1,
    )
    parts += [ground, wall]
    for center, size in boxes:
        pts = _box_surface_points(rng, center, size, 600, cfg.ground_z)
        parts.append(pts + rng.normal(0.0, cfg.point_noise, pts.shape))

    points = _cull_occluded(np.vstack(parts), ped_xy, cfg)

    n = len(ped_xy)
    gt_boxes = np.full((n, 4), np.nan)
    visible = np.zeros(n, dtype=bool)
    for i, xy in enumerate(ped_xy):
        box = project_cylinder_box(camera, xy, cfg.ground_z, cfg.ped_height, cfg.ped_radius)
        if box is None:
            continue
        gt_boxes[i] = box
        x1, y1, x2, y2 = box
        ix = max(0.0, min(x2, camera.width) - max(x1, 0.0))
        iy = max(0.0, min(y2, camera.height) - max(y1, 0.0))
        in_view = ix * iy >= 0.6 * (x2 - x1) * (y2 - y1)
        r = float(np.hypot(*xy))
        visible[i] = in_view and cfg.min_range <= r <= cfg.max_range
    return Frame(
        index=index,
        t=index * cfg.dt,
        points=points,
        gt_ids=np.arange(n, dtype=np.int64),
        gt_xy=ped_xy.copy(),
        gt_boxes=gt_boxes,
        gt_visible=visible,
    )


def generate_scene(seed: int, cfg: SceneConfig | None = None) -> Scene:
    cfg = cfg or SceneConfig()
    rng = np.random.default_rng(seed)
    camera = default_camera()
    n = cfg.n_peds
    pos = np.column_stack([rng.uniform(*cfg.area_x, n), rng.uniform(*cfg.area_y, n)])
    heading = rng.uniform(0.0, 2 * np.pi, n)
    speed = rng.uniform(0.8, 1.7, n)

    boxes = []
    for _ in range(cfg.n_boxes):
        side = rng.choice([-1.0, 1.0])
        center = (float(rng.uniform(12.0, 30.0)), float(side * rng.uniform(7.5, 10.0)))
        boxes.append((center, (4.2, 1.8, 1.5)))

    scene = Scene(seed=seed, config=cfg, camera=camera)
    for k in range(cfg.n_frames):
        scene.frames.append(_render_frame(k, pos, rng, cfg, camera, boxes))
        heading = heading + rng.normal(0.0, 0.12, n)
        pos = pos + cfg.dt * speed[:, None] * np.stack([np.cos(heading), np.sin(heading)], 1)
        for axis, (lo, hi) in enumerate((cfg.area_x, cfg.area_y)):
            out = (pos[:, axis] < lo) | (pos[:, axis] > hi)
            pos[:, axis] = np.clip(pos[:, axis], lo, hi)
            heading = np.where(out, (np.pi - heading) if axis == 0 else -heading, heading)
    return scene
