"""2D person detections.

``SimulatedDetector`` turns the ground-truth image boxes of a simulated scene into detections
with realistic failure modes (range-dependent misses, localisation jitter, false positives and
a score distribution that degrades with ``degrade``, a stand-in for night or rain). It is NOT a
neural network. The real detector is ``camlidar.onnx_detector.OnnxPersonDetector``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from camlidar.geometry import Camera
from camlidar.sim import Frame


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    score: float
    gt_id: int = -1  # evaluation only; the pipeline never reads it


class Detector(Protocol):
    def detect(self, frame: Frame, camera: Camera) -> list[Detection]: ...


class SimulatedDetector:
    def __init__(
        self,
        seed: int,
        degrade: float = 0.0,
        miss_base: float = 0.05,
        miss_far: float = 0.25,
        fp_rate: float = 0.4,
        min_score: float = 0.3,
    ) -> None:
        self.rng = np.random.default_rng(seed + 10_000)
        self.degrade = degrade
        self.miss_base, self.miss_far = miss_base, miss_far
        self.fp_rate, self.min_score = fp_rate, min_score

    def detect(self, frame: Frame, camera: Camera) -> list[Detection]:
        rng, d = self.rng, self.degrade
        out: list[Detection] = []
        for i in np.flatnonzero(frame.gt_visible):
            r = float(np.hypot(*frame.gt_xy[i]))
            p_miss = min(0.95, (self.miss_base + self.miss_far * (r / 40.0) ** 2) * (1.0 + 3.0 * d))
            if rng.random() < p_miss:
                continue
            x1, y1, x2, y2 = frame.gt_boxes[i]
            w, h = x2 - x1, y2 - y1
            cx = (x1 + x2) / 2 + rng.normal(0.0, 0.04 * w)
            cy = (y1 + y2) / 2 + rng.normal(0.0, 0.03 * h)
            w *= max(0.5, rng.normal(1.0, 0.05))
            h *= max(0.5, rng.normal(1.0, 0.05))
            score = float(np.clip(rng.normal(0.85 - 0.3 * r / 40.0 - 0.25 * d, 0.07), 0.0, 1.0))
            if score < self.min_score:
                continue
            out.append(
                Detection(
                    (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), score, int(frame.gt_ids[i])
                )
            )
        for _ in range(int(rng.poisson(self.fp_rate * (1.0 + 2.0 * d)))):
            w = rng.uniform(40.0, 90.0)
            h = 2.2 * w
            cx = rng.uniform(0.1, 0.9) * camera.width
            cy = rng.uniform(0.45, 0.65) * camera.height
            score = float(np.clip(rng.normal(0.45 - 0.1 * d, 0.1), 0.0, 1.0))
            if score >= self.min_score:
                out.append(Detection((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), score))
        return out
