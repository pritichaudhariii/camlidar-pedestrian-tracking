#!/usr/bin/env python3
"""One nuScenes scene -> a ROS2 bag: front camera (12 Hz JPEG), top lidar (20 Hz), poses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from bagging import Bag, camera_info, cloud, pose, stamp
from sensor_msgs.msg import CompressedImage

from camlidar.nuscenes import NuScenes, load_points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nuscenes", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    nusc = NuScenes(args.nuscenes)
    bag = Bag(
        str(args.out),
        [
            "/camera/image/compressed",
            "/camera/pose",
            "/camera/info",
            "/lidar/pose",
            "/lidar/points",
        ],
    )
    counts = {"CAM_FRONT": 0, "LIDAR_TOP": 0}
    for data in nusc.data(args.scene):
        if data.channel not in counts:
            continue
        counts[data.channel] += 1
        t = data.timestamp_us * 1000
        # The pose is written 1 microsecond before its measurement so it is delivered first.
        if data.channel == "LIDAR_TOP":
            bag.write("/lidar/pose", pose(data.sensor_to_map, t), t)
            bag.write("/lidar/points", cloud(load_points(data.path), t), t + 1000)
        else:
            bag.write("/camera/pose", pose(data.sensor_to_map, t), t)
            intrinsic = np.asarray(data.intrinsic)
            bag.write("/camera/info", camera_info(intrinsic, data.width, data.height, t), t)
            image = CompressedImage(format="jpeg", data=data.path.read_bytes())
            image.header.stamp = stamp(t)
            image.header.frame_id = "camera"
            bag.write("/camera/image/compressed", image, t + 1000)
    print(f"{args.scene}: {counts['CAM_FRONT']} images, {counts['LIDAR_TOP']} sweeps")


if __name__ == "__main__":
    main()
