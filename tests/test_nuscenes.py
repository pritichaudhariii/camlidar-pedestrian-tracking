"""The nuScenes reader and evaluation on a tiny made-up dataset with the same table layout."""

import json
from pathlib import Path

import numpy as np
import pytest

from camlidar.nuscenes import NuScenes, project_box, quat_to_matrix
from camlidar.nuscenes_eval import evaluate_scene

# camera looking along map +x: optical axis z -> x, image right x -> -y, image down y -> -z
CAMERA_QUAT = [0.5, -0.5, 0.5, -0.5]
IDENTITY = [1.0, 0.0, 0.0, 0.0]
K = [[1000.0, 0.0, 800.0], [0.0, 1000.0, 450.0], [0.0, 0.0, 1.0]]


def annotation(token: str, x: float, y: float, visibility: str = "4", points: int = 10) -> dict:
    return {
        "token": token,
        "sample_token": "s1",
        "instance_token": token,
        "visibility_token": visibility,
        "translation": [x, y, 0.9],
        "size": [0.6, 0.6, 1.8],
        "rotation": IDENTITY,
        "num_lidar_pts": points,
    }


@pytest.fixture
def root(tmp_path: Path) -> Path:
    annotations = [annotation("near", 10, 0), annotation("hidden", 10, 3, visibility="1")]
    tables = {
        "scene": [{"token": "sc", "name": "scene-x"}],
        "sample": [{"token": "s1", "scene_token": "sc"}],
        "sensor": [{"token": "cam", "channel": "CAM_FRONT"}],
        "calibrated_sensor": [
            {
                "token": "c",
                "sensor_token": "cam",
                "translation": [0.0, 0.0, 1.5],
                "rotation": CAMERA_QUAT,
                "camera_intrinsic": K,
            }
        ],
        "ego_pose": [{"token": "p", "translation": [0, 0, 0], "rotation": IDENTITY}],
        "sample_data": [
            {
                "sample_token": "s1",
                "ego_pose_token": "p",
                "calibrated_sensor_token": "c",
                "timestamp": 1000,
                "filename": "samples/a.jpg",
                "is_key_frame": True,
                "width": 1600,
                "height": 900,
            }
        ],
        "category": [{"token": "ped", "name": "human.pedestrian.adult"}],
        "instance": [{"token": a["token"], "category_token": "ped"} for a in annotations],
        "sample_annotation": annotations,
    }
    (tmp_path / "v1.0-mini").mkdir()
    for name, rows in tables.items():
        (tmp_path / "v1.0-mini" / f"{name}.json").write_text(json.dumps(rows))
    return tmp_path


def test_quaternion_camera_axes() -> None:
    rot = quat_to_matrix(CAMERA_QUAT)
    np.testing.assert_allclose(rot @ [0, 0, 1], [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(rot @ [1, 0, 0], [0, -1, 0], atol=1e-12)


def test_projected_box_is_centred_and_taller_than_wide(root: Path) -> None:
    nusc = NuScenes(root)
    (camera,) = nusc.data("scene-x", "CAM_FRONT")
    near = nusc.pedestrians("s1")[0]
    box = project_box(near.corners(), camera)
    assert box is not None
    x1, y1, x2, y2 = box
    assert (x1 + x2) / 2 == pytest.approx(800, abs=1)
    assert y2 - y1 > 2 * (x2 - x1)


def test_perfect_track_scores_one_and_dont_care_is_not_a_false_positive(root: Path) -> None:
    nusc = NuScenes(root)
    tracks = {1_000_000: [[1, 10.1, 0.0, None], [2, 10.0, 3.0, None]]}
    counts, unprocessed = evaluate_scene(nusc, "scene-x", tracks)
    assert (unprocessed, counts.gt, counts.matches, counts.false_positives) == (0, 1, 1, 0)


def test_missing_output_counts_as_miss_and_stray_track_as_false_positive(root: Path) -> None:
    nusc = NuScenes(root)
    counts, unprocessed = evaluate_scene(nusc, "scene-x", {})
    assert (unprocessed, counts.misses) == (1, 1)
    counts, _ = evaluate_scene(nusc, "scene-x", {1_000_000: [[7, 20.0, -5.0, None]]})
    assert (counts.false_positives, counts.misses) == (1, 1)
