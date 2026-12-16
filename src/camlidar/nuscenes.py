"""A small reader for nuScenes tables: only what fusion, training and evaluation need.

The dataset is not part of this repository (it has its own non-commercial licence). Point
``NuScenes`` at an unpacked ``v1.0-mini`` directory. Poses are 4x4 matrices; the global frame is
called "map" elsewhere in this repo and its ground plane is z = 0.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]
Row = dict[str, Any]

MINI_VAL = ("scene-0103", "scene-0916")
MINI_TRAIN = (
    "scene-0061",
    "scene-0553",
    "scene-0655",
    "scene-0757",
    "scene-0796",
    "scene-1077",
    "scene-1094",
    "scene-1100",
)
CAMERAS = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)


def quat_to_matrix(q: list[float]) -> F64:
    """Rotation matrix of a (w, x, y, z) quaternion."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def pose_matrix(translation: list[float], rotation: list[float]) -> F64:
    m = np.eye(4)
    m[:3, :3] = quat_to_matrix(rotation)
    m[:3, 3] = translation
    return m


@dataclass(frozen=True)
class SensorData:
    """One camera image or lidar sweep with the pose of the sensor in the map at capture time."""

    channel: str
    timestamp_us: int
    path: Path
    sample_token: str
    is_key_frame: bool
    sensor_to_map: F64
    ego_to_map: F64
    intrinsic: F64 | None
    width: int
    height: int


@dataclass(frozen=True)
class Pedestrian:
    instance: str
    center: F64  # map frame
    size: tuple[float, float, float]  # width, length, height
    rotation: F64  # 3x3, box -> map
    visibility: int  # 1 (0-40 %) to 4 (80-100 %)
    lidar_points: int

    def corners(self) -> F64:
        width, length, height = self.size
        half = np.array([length, width, height]) / 2
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        return np.asarray(signs * half @ self.rotation.T + self.center, dtype=np.float64)


def project_box(corners_map: F64, camera: SensorData) -> tuple[float, float, float, float] | None:
    """2D box of 3D corners in an image, clipped to it; None if behind or mostly outside."""
    if camera.intrinsic is None:
        raise ValueError(f"{camera.channel} is not a camera")
    rot, pos = camera.sensor_to_map[:3, :3], camera.sensor_to_map[:3, 3]
    cam = (corners_map - pos) @ rot
    if np.any(cam[:, 2] < 0.5):
        return None
    uv = cam @ camera.intrinsic.T
    uv = uv[:, :2] / uv[:, 2:3]
    x1, y1 = uv.min(axis=0)
    x2, y2 = uv.max(axis=0)
    cx1, cy1 = max(0.0, float(x1)), max(0.0, float(y1))
    cx2, cy2 = min(float(camera.width), float(x2)), min(float(camera.height), float(y2))
    if cx2 - cx1 < 3 or cy2 - cy1 < 8:
        return None
    if (cx2 - cx1) * (cy2 - cy1) < 0.4 * (x2 - x1) * (y2 - y1):
        return None
    return cx1, cy1, cx2, cy2


def load_points(path: Path) -> F32:
    """LIDAR_TOP sweep as (N, 4): x, y, z, intensity in the lidar frame."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 5)[:, :4]


class NuScenes:
    def __init__(self, root: Path, version: str = "v1.0-mini") -> None:
        self.root = Path(root)
        tables = self.root / version

        def load(name: str) -> list[Row]:
            rows: list[Row] = json.loads((tables / f"{name}.json").read_text())
            return rows

        def by_token(name: str) -> dict[str, Row]:
            return {r["token"]: r for r in load(name)}

        self.scenes = {s["name"]: s for s in load("scene")}
        self.samples = by_token("sample")
        calibrated = by_token("calibrated_sensor")
        sensors = by_token("sensor")
        poses = by_token("ego_pose")
        categories = by_token("category")
        instances = by_token("instance")

        self._data: dict[str, list[SensorData]] = {}
        for d in load("sample_data"):
            cal = calibrated[d["calibrated_sensor_token"]]
            channel = sensors[cal["sensor_token"]]["channel"]
            if not (channel.startswith("CAM") or channel == "LIDAR_TOP"):
                continue
            pose = poses[d["ego_pose_token"]]
            ego = pose_matrix(pose["translation"], pose["rotation"])
            intrinsic = cal.get("camera_intrinsic") or None
            scene = self.samples[d["sample_token"]]["scene_token"]
            self._data.setdefault(scene, []).append(
                SensorData(
                    channel=channel,
                    timestamp_us=d["timestamp"],
                    path=self.root / d["filename"],
                    sample_token=d["sample_token"],
                    is_key_frame=d["is_key_frame"],
                    sensor_to_map=ego @ pose_matrix(cal["translation"], cal["rotation"]),
                    ego_to_map=ego,
                    intrinsic=None if intrinsic is None else np.asarray(intrinsic, np.float64),
                    width=d["width"],
                    height=d["height"],
                )
            )
        for rows in self._data.values():
            rows.sort(key=lambda r: (r.timestamp_us, r.channel))

        self._peds: dict[str, list[Pedestrian]] = {}
        for a in load("sample_annotation"):
            category = categories[instances[a["instance_token"]]["category_token"]]["name"]
            if not category.startswith("human.pedestrian"):
                continue
            self._peds.setdefault(a["sample_token"], []).append(
                Pedestrian(
                    instance=a["instance_token"],
                    center=np.asarray(a["translation"], np.float64),
                    size=tuple(a["size"]),
                    rotation=quat_to_matrix(a["rotation"]),
                    visibility=int(a["visibility_token"]),
                    lidar_points=int(a["num_lidar_pts"]),
                )
            )

    def data(self, scene_name: str, channel: str | None = None) -> list[SensorData]:
        rows = self._data[self.scenes[scene_name]["token"]]
        return [r for r in rows if channel is None or r.channel == channel]

    def pedestrians(self, sample_token: str) -> list[Pedestrian]:
        return self._peds.get(sample_token, [])
