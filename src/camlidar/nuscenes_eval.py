"""Ground-plane CLEAR-MOT for pedestrians in the front camera of a nuScenes scene.

Scored at keyframes, where nuScenes has annotations. A pedestrian counts if it is within
``max_range`` of the car, its centre projects into the front image, it has at least one lidar
point and it is at least 40 % visible. Other pedestrians are "don't care": a track on one of them
is neither a hit nor a false positive. This is not the official nuScenes tracking benchmark.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from camlidar.metrics import MotCounts, evaluate
from camlidar.nuscenes import NuScenes, Pedestrian, SensorData

F64 = npt.NDArray[np.float64]


def in_view(xyz: F64, camera: SensorData, max_range: float) -> bool:
    assert camera.intrinsic is not None
    if np.hypot(*(xyz[:2] - camera.ego_to_map[:2, 3])) > max_range:
        return False
    cam = camera.sensor_to_map[:3, :3].T @ (xyz - camera.sensor_to_map[:3, 3])
    if cam[2] <= 1.0:
        return False
    u = camera.intrinsic[0, 0] * cam[0] / cam[2] + camera.intrinsic[0, 2]
    return bool(0 <= u <= camera.width)


def split_ground_truth(
    peds: list[Pedestrian], camera: SensorData, max_range: float
) -> tuple[list[Pedestrian], list[Pedestrian]]:
    care: list[Pedestrian] = []
    ignore: list[Pedestrian] = []
    for p in peds:
        ok = p.lidar_points >= 1 and p.visibility >= 2 and in_view(p.center, camera, max_range)
        (care if ok else ignore).append(p)
    return care, ignore


def evaluate_scene(
    nusc: NuScenes,
    scene: str,
    tracks_by_t: dict[int, list[list[float]]],
    max_range: float = 40.0,
    threshold: float = 2.0,
) -> tuple[MotCounts, int]:
    """Returns the counts and the number of keyframes for which the pipeline produced no message."""
    ids: dict[str, int] = {}
    gt_frames: list[F64] = []
    track_frames: list[F64] = []
    unprocessed = 0
    for camera in nusc.data(scene, "CAM_FRONT"):
        if not camera.is_key_frame:
            continue
        t = camera.timestamp_us * 1000
        unprocessed += t not in tracks_by_t
        care, ignore = split_ground_truth(nusc.pedestrians(camera.sample_token), camera, max_range)
        gt = [[ids.setdefault(p.instance, len(ids)), p.center[0], p.center[1]] for p in care]
        kept = []
        for row in tracks_by_t.get(t, []):
            xy = np.asarray(row[1:3], dtype=np.float64)
            if not in_view(np.array([xy[0], xy[1], 0.9]), camera, max_range):
                continue
            near_care = any(np.hypot(*(xy - p.center[:2])) < threshold for p in care)
            near_ignored = any(np.hypot(*(xy - p.center[:2])) < threshold for p in ignore)
            if near_ignored and not near_care:
                continue
            kept.append([row[0], xy[0], xy[1], 0.0, 0.0])
        gt_frames.append(np.asarray(gt, dtype=np.float64).reshape(-1, 3))
        track_frames.append(np.asarray(kept, dtype=np.float64).reshape(-1, 5))
    return evaluate(gt_frames, track_frames, threshold), unprocessed
