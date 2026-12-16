#!/usr/bin/env python3
"""Append every fused-detection and track message to a JSON-lines file for evaluation."""

from __future__ import annotations

import json

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from vision_msgs.msg import Detection3DArray


class Recorder(Node):
    def __init__(self) -> None:
        super().__init__("record_tracks")
        path = self.declare_parameter("out", "tracks.jsonl").value
        self.file = open(path, "w", buffering=1)  # noqa: SIM115 - closed with the process
        qos = QoSProfile(depth=5000, reliability=ReliabilityPolicy.RELIABLE)
        for topic in ("detections_3d", "tracks"):
            self.create_subscription(
                Detection3DArray, topic, lambda m, topic=topic: self.write(topic, m), qos
            )

    def write(self, topic: str, msg: Detection3DArray) -> None:
        t = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        rows = []
        for d in msg.detections:
            p = d.bbox.center.position
            score = d.results[0].hypothesis.score if d.results else None
            rows.append([int(d.id) if d.id else -1, p.x, p.y, score])
        self.file.write(json.dumps({"topic": topic, "t": t, "rows": rows}) + "\n")


def main() -> None:
    rclpy.init()
    try:
        rclpy.spin(Recorder())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
