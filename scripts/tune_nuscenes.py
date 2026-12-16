"""Choose fusion and tracker settings on the nuScenes training scenes, offline.

Same steps as the ROS2 pipeline (detector, the most recent sweep at or before each image,
nearest-cluster fusion in the map frame, the C++ tracker) without the middleware, so that a grid
can be searched in minutes. Settings are picked on mini_train; mini_val is only reported.

    python scripts/tune_nuscenes.py --nuscenes DATA --model models/pedestrian_nuscenes.onnx
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from camlidar._tracker import BevTracker
from camlidar.fusion import FusionConfig, fuse
from camlidar.geometry import Camera
from camlidar.metrics import MotCounts
from camlidar.nuscenes import MINI_TRAIN, MINI_VAL, NuScenes, load_points
from camlidar.nuscenes_eval import evaluate_scene
from camlidar.onnx_detector import OnnxPersonDetector


def load_scene(nusc: NuScenes, name: str, detector: OnnxPersonDetector) -> list[tuple]:
    """Per image: (stamp ns, camera, points in the map frame, detections)."""
    sweeps = nusc.data(name, "LIDAR_TOP")
    out, i = [], -1
    for image in nusc.data(name, "CAM_FRONT"):
        while i + 1 < len(sweeps) and sweeps[i + 1].timestamp_us <= image.timestamp_us:
            i += 1
        points = np.empty((0, 3))
        if i >= 0 and image.timestamp_us - sweeps[i].timestamp_us <= 200_000:
            pose = sweeps[i].sensor_to_map
            raw = load_points(sweeps[i].path)[:, :3]
            raw = raw[np.hypot(raw[:, 0], raw[:, 1]) < 50.0]  # beyond the fusion range anyway
            points = raw @ pose[:3, :3].T + pose[:3, 3]
        k, pose = image.intrinsic, image.sensor_to_map
        camera = Camera(
            k[0, 0], k[1, 1], k[0, 2], k[1, 2], image.width, image.height,
            rotation=pose[:3, :3].T, position=pose[:3, 3],
        )  # fmt: skip
        dets, _ = detector.detect_image(cv2.imread(str(image.path)))
        out.append((image.timestamp_us * 1000, camera, points, dets))
    return out


def measure(frames: list[tuple], box_shrink: float, min_points: int) -> list[tuple]:
    """Fuse every box once per fusion setting: (stamp ns, scores, xy) per image."""
    cfg = FusionConfig(box_shrink=box_shrink, min_points=min_points)
    out = []
    for t, camera, points, dets in frames:
        boxes = np.array([d.box for d in dets]).reshape(-1, 4)
        fused = fuse(points, camera, boxes, 0.0, cfg)
        found = [(dets[f.index].score, f.position[:2]) for f in fused if f is not None]
        out.append(
            (t, np.array([s for s, _ in found]), np.array([x for _, x in found]).reshape(-1, 2))
        )
    return out


def run(nusc: NuScenes, scenes: dict[str, list[tuple]], p: dict, cache: dict) -> MotCounts:
    total = MotCounts()
    for name, frames in scenes.items():
        key = (name, p["box_shrink"], p["min_points"])
        if key not in cache:
            cache[key] = measure(frames, p["box_shrink"], p["min_points"])
        tracker = BevTracker(0.1, p["gate"], p["max_age"], p["min_hits"], 1.0, p["meas_std"], 1.5)
        tracks, last = {}, None
        for t, scores, xy in cache[key]:
            out = tracker.update(
                xy[scores >= p["conf"]], dt=0.0 if last is None else (t - last) * 1e-9
            )
            tracks[t], last = [list(r[:3]) for r in out], t
        total.add(evaluate_scene(nusc, name, tracks)[0])
    return total


def describe(c: MotCounts) -> str:
    precision = c.matches / max(c.matches + c.false_positives, 1)
    return (
        f"MOTA {c.mota:.3f} recall {c.matches / c.gt:.3f} precision {precision:.3f} "
        f"MOTP {c.motp:.3f} m idsw {c.id_switches} ({c.gt} pedestrian keyframes)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nuscenes", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, help="path:imgsz")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    nusc = NuScenes(args.nuscenes)
    grid = {
        "conf": [0.1, 0.2, 0.3],
        "box_shrink": [0.8, 1.0],
        "min_points": [1, 2, 3],
        "min_hits": [2, 3],
        "max_age": [5, 8],
        "meas_std": [0.25, 0.5],
        "gate": [9.21],
    }
    default = {"conf": 0.25, "box_shrink": 0.8, "min_points": 3, "min_hits": 3, "max_age": 5,
               "meas_std": 0.25, "gate": 9.21}  # fmt: skip
    results = []
    for spec in args.model:
        path, imgsz = spec.rsplit(":", 1)
        detector = OnnxPersonDetector(path, imgsz=int(imgsz), conf=0.1)
        cache: dict = {}
        train = {s: load_scene(nusc, s, detector) for s in MINI_TRAIN}
        val = {s: load_scene(nusc, s, detector) for s in MINI_VAL}
        print(
            f"{spec}: default settings, val   {describe(run(nusc, val, default, cache))}",
            flush=True,
        )
        best, best_p = None, None
        for values in itertools.product(*grid.values()):
            p = dict(zip(grid, values, strict=True))
            counts = run(nusc, train, p, cache)
            if best is None or counts.mota > best.mota:
                best, best_p = counts, p
        chosen_val = run(nusc, val, best_p, cache)
        sys.stdout.flush()
        print(f"{spec}: chosen on train {best_p}")
        print(f"{spec}: chosen settings, train {describe(best)}")
        print(f"{spec}: chosen settings, val   {describe(chosen_val)}")
        results.append({"model": spec, "settings": best_p, "train_mota": best.mota,
                        "val_mota": chosen_val.mota})  # fmt: skip
        if args.out:
            args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
