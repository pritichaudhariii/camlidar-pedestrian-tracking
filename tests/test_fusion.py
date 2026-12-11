import numpy as np
import pytest

from camlidar.fusion import FusionConfig, fuse
from camlidar.geometry import default_camera, project_cylinder_box

GROUND = -1.8
CAM = default_camera()


def _ped_points(x: float, y: float, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [x + rng.normal(0, 0.08, n), y + rng.normal(0, 0.12, n), rng.uniform(-1.5, -0.3, n)]
    )


def _wall_points(x: float, y: float, n: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [np.full(n, x), y + rng.uniform(-0.8, 0.8, n), rng.uniform(-1.6, -0.2, n)]
    )


def _box(x: float, y: float) -> np.ndarray:
    box = project_cylinder_box(CAM, np.array([x, y]), GROUND, 1.7, 0.25)
    assert box is not None
    return np.array([box])


def test_projection_of_a_point_straight_ahead() -> None:
    uv, depth = CAM.project(np.array([[10.2, 0.0, -0.3]]))  # on the optical axis
    assert depth[0] == pytest.approx(10.0)
    assert uv[0] == pytest.approx([800.0, 450.0])


def test_points_behind_camera_have_nan_pixels() -> None:
    uv, depth = CAM.project(np.array([[-5.0, 0.0, 0.0]]))
    assert depth[0] < 0 and np.isnan(uv).all()


def test_left_in_lidar_frame_is_left_in_the_image() -> None:
    uv, _ = CAM.project(np.array([[10.0, 2.0, -0.3]]))  # +y is left
    assert uv[0, 0] < CAM.cx


def test_nearest_cluster_ignores_background_that_outnumbers_the_pedestrian() -> None:
    """The case the clustering exists for: many wall returns, few pedestrian returns."""
    pts = np.vstack([_ped_points(12.0, 0.0, 10), _wall_points(40.0, 0.0, 60)])
    box = _box(12.0, 0.0)
    near = fuse(pts, CAM, box, GROUND, FusionConfig(mode="nearest"))[0]
    med = fuse(pts, CAM, box, GROUND, FusionConfig(mode="median"))[0]
    assert near is not None and med is not None
    assert near.position[0] == pytest.approx(12.0, abs=0.3)
    assert med.position[0] > 30.0  # the median is dragged onto the wall


def test_ground_points_are_not_used() -> None:
    ground = np.column_stack([np.full(30, 12.0), np.linspace(-0.3, 0.3, 30), np.full(30, GROUND)])
    assert fuse(ground, CAM, _box(12.0, 0.0), GROUND)[0] is None


def test_too_few_points_gives_none() -> None:
    assert fuse(_ped_points(12.0, 0.0, 2), CAM, _box(12.0, 0.0), GROUND)[0] is None


def test_cluster_with_too_few_points_is_skipped_for_the_next_one() -> None:
    near_noise = _ped_points(8.0, 0.0, 2, seed=5)  # two stray returns in front, below min_points
    pts = np.vstack([near_noise, _ped_points(12.0, 0.0, 12)])
    out = fuse(pts, CAM, _box(12.0, 0.0), GROUND, FusionConfig(box_shrink=1.0))[0]
    assert out is not None and out.position[0] == pytest.approx(12.0, abs=0.3)


def test_a_closer_object_in_the_frustum_wins() -> None:
    """Known limit of nearest-cluster: it picks a nearer object overlapping the box."""
    pts = np.vstack([_ped_points(12.0, 0.0, 12), _ped_points(7.0, 0.0, 12, seed=3)])
    out = fuse(pts, CAM, _box(12.0, 0.0), GROUND, FusionConfig(box_shrink=1.0))[0]
    assert out is not None and out.position[0] < 9.0
