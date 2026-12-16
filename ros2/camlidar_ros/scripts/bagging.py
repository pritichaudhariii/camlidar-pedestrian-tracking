"""Shared by the two bag writers: ROS messages for poses, calibration and point clouds."""

from __future__ import annotations

import numpy as np
import rosbag2_py
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, PointCloud2, PointField

TOPICS = {
    "/camera/image/compressed": "sensor_msgs/msg/CompressedImage",
    "/camera/pose": "geometry_msgs/msg/PoseStamped",
    "/camera/info": "sensor_msgs/msg/CameraInfo",
    "/lidar/pose": "geometry_msgs/msg/PoseStamped",
    "/lidar/points": "sensor_msgs/msg/PointCloud2",
    "/detections": "vision_msgs/msg/Detection2DArray",
}


class Bag:
    def __init__(self, path: str, topics: list[str]) -> None:
        self.writer = rosbag2_py.SequentialWriter()
        self.writer.open(
            rosbag2_py.StorageOptions(uri=path, storage_id="sqlite3"),
            rosbag2_py.ConverterOptions("", ""),
        )
        for name in topics:
            self.writer.create_topic(
                rosbag2_py.TopicMetadata(name=name, type=TOPICS[name], serialization_format="cdr")
            )

    def write(self, topic: str, msg, t_ns: int) -> None:
        self.writer.write(topic, serialize_message(msg), t_ns)


def stamp(t_ns: int) -> Time:
    return Time(sec=int(t_ns // 1_000_000_000), nanosec=int(t_ns % 1_000_000_000))


def quaternion(r: np.ndarray) -> tuple[float, float, float, float]:
    """(w, x, y, z) of a rotation matrix."""
    w = np.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2
    x = np.copysign(x, r[2, 1] - r[1, 2])
    y = np.copysign(y, r[0, 2] - r[2, 0])
    z = np.copysign(z, r[1, 0] - r[0, 1])
    return float(w), float(x), float(y), float(z)


def pose(sensor_to_map: np.ndarray, t_ns: int) -> PoseStamped:
    msg = PoseStamped()
    msg.header.stamp = stamp(t_ns)
    msg.header.frame_id = "map"
    p = msg.pose.position
    p.x, p.y, p.z = (float(v) for v in sensor_to_map[:3, 3])
    q = msg.pose.orientation
    q.w, q.x, q.y, q.z = quaternion(sensor_to_map[:3, :3])
    return msg


def camera_info(k: np.ndarray, width: int, height: int, t_ns: int) -> CameraInfo:
    msg = CameraInfo(width=width, height=height)
    msg.header.stamp = stamp(t_ns)
    msg.header.frame_id = "camera"
    msg.k = [float(v) for v in k.reshape(-1)]
    return msg


def cloud(points: np.ndarray, t_ns: int) -> PointCloud2:
    """(N, 4) x, y, z, intensity."""
    msg = PointCloud2(height=1, width=len(points), point_step=16, row_step=16 * len(points))
    msg.header.stamp = stamp(t_ns)
    msg.header.frame_id = "lidar"
    msg.fields = [
        PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
        for i, n in enumerate(("x", "y", "z", "intensity"))
    ]
    msg.is_dense = True
    msg.data = np.ascontiguousarray(points, dtype=np.float32).tobytes()
    return msg
