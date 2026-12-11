import numpy as np
import pytest

from camlidar.metrics import evaluate
from camlidar.sim import SceneConfig, _cull_occluded, generate_scene


def test_scene_is_deterministic_per_seed() -> None:
    a, b, c = generate_scene(3), generate_scene(3), generate_scene(4)
    assert len(a.frames) == 100
    np.testing.assert_array_equal(a.frames[50].points, b.frames[50].points)
    np.testing.assert_array_equal(a.frames[50].gt_xy, b.frames[50].gt_xy)
    assert not np.array_equal(a.frames[50].gt_xy, c.frames[50].gt_xy)


def test_visible_pedestrians_are_in_range_and_have_boxes() -> None:
    scene = generate_scene(1)
    cfg = scene.config
    for f in scene.frames:
        for i in np.flatnonzero(f.gt_visible):
            assert cfg.min_range <= np.hypot(*f.gt_xy[i]) <= cfg.max_range
            assert not np.isnan(f.gt_boxes[i]).any()


def test_pedestrian_stays_inside_the_walking_area() -> None:
    scene = generate_scene(2)
    cfg = scene.config
    for f in scene.frames:
        assert (f.gt_xy[:, 0] >= cfg.area_x[0] - 1e-9).all() and (
            f.gt_xy[:, 0] <= cfg.area_x[1] + 1e-9
        ).all()
        assert (f.gt_xy[:, 1] >= cfg.area_y[0] - 1e-9).all() and (
            f.gt_xy[:, 1] <= cfg.area_y[1] + 1e-9
        ).all()


def test_points_behind_a_pedestrian_are_hidden_but_not_beside_or_in_front() -> None:
    cfg = SceneConfig()
    ped = np.array([[10.0, 0.0]])
    pts = np.array(
        [
            [20.0, 0.0, -1.0],  # directly behind, at torso height: hidden
            [20.0, 5.0, -1.0],  # far to the side: visible
            [5.0, 0.0, -1.0],  # in front: visible
            [20.0, 0.0, 2.0],  # behind but far above the pedestrian's head: visible
        ]
    )
    kept = _cull_occluded(pts, ped, cfg)
    assert len(kept) == 3 and not any((kept == pts[0]).all(axis=1))


def _gt(*rows: tuple[int, float, float]) -> np.ndarray:
    return np.array(rows, dtype=float).reshape(-1, 3)


def _tr(*rows: tuple[int, float, float]) -> np.ndarray:
    return np.array([(i, x, y, 0.0, 0.0) for i, x, y in rows], dtype=float).reshape(-1, 5)


def test_perfect_tracking_scores_one() -> None:
    gt = [_gt((0, 10, 0), (1, 20, 5))] * 5
    tr = [_tr((7, 10, 0), (8, 20, 5))] * 5
    c = evaluate(gt, tr)
    assert c.mota == 1.0 and c.id_switches == 0 and c.motp == pytest.approx(0.0)


def test_id_change_counts_one_switch() -> None:
    gt = [_gt((0, 10, 0))] * 6
    tr = [_tr((1, 10, 0))] * 3 + [_tr((2, 10, 0))] * 3
    c = evaluate(gt, tr)
    assert c.id_switches == 1 and c.misses == 0 and c.false_positives == 0


def test_misses_and_false_positives_are_counted() -> None:
    gt = [_gt((0, 10, 0)), _gt((0, 10, 0)), _gt()]
    tr = [_tr((1, 10, 0)), _tr(), _tr((2, 30, 30))]
    c = evaluate(gt, tr)
    assert (c.misses, c.false_positives, c.gt) == (1, 1, 2)
    assert c.mota == pytest.approx(0.0)


def test_track_farther_than_threshold_is_not_a_match() -> None:
    c = evaluate([_gt((0, 10, 0))], [_tr((1, 12, 0))], threshold=1.0)
    assert c.misses == 1 and c.false_positives == 1
