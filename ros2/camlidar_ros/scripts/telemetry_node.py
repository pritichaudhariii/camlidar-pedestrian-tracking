#!/usr/bin/env python3
"""Prometheus metrics for the running pipeline: latency, detector confidence and drift."""

from __future__ import annotations

import json
from collections import OrderedDict
from time import perf_counter

import rclpy
from prometheus_client import start_http_server
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from vision_msgs.msg import Detection2DArray, Detection3DArray

from camlidar.telemetry import Telemetry, read_thermal


def key(header) -> tuple[int, int]:
    return header.stamp.sec, header.stamp.nanosec


class TelemetryNode(Node):
    def __init__(self) -> None:
        super().__init__("telemetry")
        port = self.declare_parameter("port", 9108).value
        baseline = self.declare_parameter("baseline", "").value
        with open(baseline) as f:
            hist = json.load(f)["confidence_hist"]
        self.telemetry = Telemetry(hist)
        self.arrived: OrderedDict = OrderedDict()
        self.scores: OrderedDict = OrderedDict()
        self.alerting = False
        start_http_server(port, registry=self.telemetry.registry)
        qos = QoSProfile(depth=2000, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(CompressedImage, "camera/image/compressed", self.on_image, qos)
        self.create_subscription(Detection2DArray, "detections", self.on_detections, qos)
        self.create_subscription(Detection3DArray, "tracks", self.on_tracks, qos)

    def remember(self, store: OrderedDict, k, value) -> None:
        store[k] = value
        while len(store) > 500:
            store.popitem(last=False)

    def on_image(self, msg: CompressedImage) -> None:
        self.remember(self.arrived, key(msg.header), perf_counter())

    def on_detections(self, msg: Detection2DArray) -> None:
        self.remember(
            self.scores, key(msg.header), [d.results[0].hypothesis.score for d in msg.detections]
        )

    def on_tracks(self, msg: Detection3DArray) -> None:
        k = key(msg.header)
        start = self.arrived.pop(k, None)
        latency = {} if start is None else {"end_to_end": perf_counter() - start}
        alert = self.telemetry.observe(latency, self.scores.pop(k, []), read_thermal())
        if alert != self.alerting:
            self.alerting = alert
            self.get_logger().warn("confidence drift alert " + ("ON" if alert else "OFF"))


def main() -> None:
    rclpy.init()
    try:
        rclpy.spin(TelemetryNode())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
