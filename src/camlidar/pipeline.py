"""detect -> fuse -> track, one frame at a time, with per-stage timing."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import numpy.typing as npt

from camlidar._tracker import BevTracker
from camlidar.detector import Detector
from camlidar.fusion import FusionConfig, fuse
from camlidar.sim import Scene

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class TrackerConfig:
    gate: float = 9.21  # chi-square 99% for 2 degrees of freedom
    max_age: int = 5
    min_hits: int = 3
    accel_std: float = 1.0
    meas_std: float = 0.25
    init_vel_std: float = 1.5


@dataclass
class FrameResult:
    index: int
    gt: F64  # rows [id, x, y] of pedestrians in view
    tracks: F64  # rows [id, x, y, vx, vy]
    n_detections: int
    n_fused: int
    fusion_errors: list[float]  # metres, for detections that matched a real pedestrian
    scores: list[float]
    latency: dict[str, float] = field(default_factory=dict)


def run_scene(
    scene: Scene,
    detector: Detector,
    fusion_cfg: FusionConfig | None = None,
    tracker_cfg: TrackerConfig | None = None,
) -> list[FrameResult]:
    fusion_cfg = fusion_cfg or FusionConfig()
    tc = tracker_cfg or TrackerConfig()
    tracker = BevTracker(
        scene.config.dt,
        tc.gate,
        tc.max_age,
        tc.min_hits,
        tc.accel_std,
        tc.meas_std,
        tc.init_vel_std,
    )
    results: list[FrameResult] = []
    for frame in scene.frames:
        t0 = perf_counter()
        dets = detector.detect(frame, scene.camera)
        t1 = perf_counter()
        boxes = np.array([d.box for d in dets], dtype=np.float64).reshape(-1, 4)
        fused = fuse(frame.points, scene.camera, boxes, scene.config.ground_z, fusion_cfg)
        t2 = perf_counter()
        meas = np.array([f.position[:2] for f in fused if f is not None], dtype=np.float64)
        tracks = tracker.update(meas.reshape(-1, 2))
        t3 = perf_counter()

        gt_xy = {int(i): xy for i, xy in zip(frame.gt_ids, frame.gt_xy, strict=True)}
        errors = [
            float(np.hypot(*(f.position[:2] - gt_xy[dets[f.index].gt_id])))
            for f in fused
            if f is not None and dets[f.index].gt_id >= 0
        ]
        vis = frame.gt_visible
        gt = np.column_stack([frame.gt_ids[vis], frame.gt_xy[vis]]).astype(np.float64)
        results.append(
            FrameResult(
                index=frame.index,
                gt=gt.reshape(-1, 3),
                tracks=tracks,
                n_detections=len(dets),
                n_fused=sum(f is not None for f in fused),
                fusion_errors=errors,
                scores=[d.score for d in dets],
                latency={"detect": t1 - t0, "fuse": t2 - t1, "track": t3 - t2},
            )
        )
    return results
