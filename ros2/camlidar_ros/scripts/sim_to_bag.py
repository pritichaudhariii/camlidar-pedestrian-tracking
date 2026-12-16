#!/usr/bin/env python3
"""The fixed simulated scenes as one ROS2 bag, with simulated 2D detections.

Used by the CI bag-replay regression test: it needs no dataset and no model file, and it drives
the C++ fusion and tracker components through the same topics as a real recording.
"""

from __future__ import annotations

import argparse

import numpy as np
from bagging import Bag, camera_info, cloud, pose, stamp
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from camlidar.detector import SimulatedDetector
from camlidar.sim import generate_scene

SEEDS = range(1, 9)
SCENE_SPACING_NS = 1000 * 1_000_000_000  # a gap this long makes the tracker start over


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--degrade", type=float, default=0.0)
    args = parser.parse_args()

    bag = Bag(
        args.out,
        ["/camera/pose", "/camera/info", "/lidar/pose", "/lidar/points", "/detections"],
    )
    for seed in SEEDS:
        scene = generate_scene(seed)
        detector = SimulatedDetector(seed, degrade=args.degrade)
        cam, ground = scene.camera, scene.config.ground_z
        # map frame: the sensor frame lifted so that the ground is z = 0
        lidar_to_map = np.eye(4)
        lidar_to_map[2, 3] = -ground
        camera_to_map = np.eye(4)
        camera_to_map[:3, :3] = cam.rotation.T
        camera_to_map[:3, 3] = cam.position + np.array([0.0, 0.0, -ground])
        k = np.array([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]])
        for frame in scene.frames:
            step = frame.index * int(scene.config.dt * 1e9)
            t = seed * SCENE_SPACING_NS + step  # header stamp
            # Recording time drives playback: scenes follow each other without the gap.
            at = (seed - 1) * scene.config.n_frames * int(scene.config.dt * 1e9) + step + 1
            points = np.column_stack([frame.points, np.zeros(len(frame.points))])
            bag.write("/lidar/pose", pose(lidar_to_map, t), at)
            bag.write("/camera/pose", pose(camera_to_map, t), at)
            bag.write("/camera/info", camera_info(k, cam.width, cam.height, t), at)
            bag.write("/lidar/points", cloud(points, t), at + 1000)
            msg = Detection2DArray()
            msg.header.stamp = stamp(t)
            for det in detector.detect(frame, cam):
                x1, y1, x2, y2 = det.box
                d = Detection2D()
                d.header = msg.header
                d.bbox.center.position.x = float((x1 + x2) / 2)
                d.bbox.center.position.y = float((y1 + y2) / 2)
                d.bbox.size_x = float(x2 - x1)
                d.bbox.size_y = float(y2 - y1)
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = "pedestrian"
                hyp.hypothesis.score = float(det.score)
                d.results.append(hyp)
                msg.detections.append(d)
            bag.write("/detections", msg, at + 2_000_000)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
