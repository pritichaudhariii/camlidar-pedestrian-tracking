"""Prometheus telemetry for a running pipeline, including a drift alert.

Drift here means: the distribution of detector confidence scores over a recent window has moved
away from the validation baseline. It is measured with the population stability index (PSI);
0.1 to 0.25 is the usual "moderate shift" band and above 0.25 "major shift". The alert fires at
``psi_threshold`` (default 0.2).

Temperature is read from Linux thermal zones when the device exposes them (Jetson boards do) and
is NaN otherwise; this code has not been run on a Jetson.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

N_BINS = 10
_EPS = 1e-4


def confidence_hist(scores: Iterable[float]) -> list[float]:
    """Proportion of scores in each of ten equal bins on [0, 1]."""
    arr = np.clip(np.asarray(list(scores), dtype=np.float64), 0.0, 1.0)
    if arr.size == 0:
        return [0.0] * N_BINS
    counts, _ = np.histogram(arr, bins=N_BINS, range=(0.0, 1.0))
    return [float(c) / arr.size for c in counts]


def psi(baseline: list[float], current: list[float]) -> float:
    b = np.maximum(np.asarray(baseline, dtype=np.float64), _EPS)
    c = np.maximum(np.asarray(current, dtype=np.float64), _EPS)
    return float(np.sum((c - b) * np.log(c / b)))


def read_thermal(root: Path = Path("/sys/class/thermal")) -> float | None:
    """Hottest thermal zone in degrees C, or None if the machine exposes none."""
    temps = []
    for path in sorted(root.glob("thermal_zone*/temp")):
        try:
            temps.append(int(path.read_text().strip()) / 1000.0)
        except (OSError, ValueError):
            continue
    return max(temps) if temps else None


class Telemetry:
    def __init__(
        self,
        baseline_hist: list[float],
        *,
        window: int = 300,
        min_samples: int = 60,
        psi_threshold: float = 0.2,
        registry: CollectorRegistry | None = None,
    ) -> None:
        self.baseline = baseline_hist
        self.psi_threshold = psi_threshold
        self.min_samples = min_samples
        self._recent: deque[float] = deque(maxlen=window)
        self.registry = registry or CollectorRegistry()
        self.latency = Histogram(
            "camlidar_stage_latency_seconds",
            "Per-frame latency by pipeline stage.",
            ["stage"],
            buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25),
            registry=self.registry,
        )
        self.confidence = Histogram(
            "camlidar_detection_confidence",
            "Detector confidence scores.",
            buckets=tuple(round(0.1 * i, 1) for i in range(1, 11)),
            registry=self.registry,
        )
        self.frames = Counter("camlidar_frames", "Frames processed.", registry=self.registry)
        self.psi_gauge = Gauge(
            "camlidar_confidence_psi",
            "PSI of recent detector confidences against the validation baseline.",
            registry=self.registry,
        )
        self.drift_gauge = Gauge(
            "camlidar_drift_alert",
            "1 while the confidence PSI is above threshold.",
            registry=self.registry,
        )
        self.thermal_gauge = Gauge(
            "camlidar_thermal_celsius",
            "Hottest thermal zone, NaN if unavailable.",
            registry=self.registry,
        )

    def observe(
        self,
        latency: Mapping[str, float],
        scores: Iterable[float],
        thermal_c: float | None = None,
    ) -> bool:
        """Record one frame. Returns True while the drift alert is active."""
        self.frames.inc()
        for stage, seconds in latency.items():
            self.latency.labels(stage=stage).observe(seconds)
        for s in scores:
            self.confidence.observe(s)
            self._recent.append(s)
        self.thermal_gauge.set(float("nan") if thermal_c is None else thermal_c)
        value = 0.0
        if len(self._recent) >= self.min_samples:
            value = psi(self.baseline, confidence_hist(self._recent))
        alert = value > self.psi_threshold
        self.psi_gauge.set(value)
        self.drift_gauge.set(1.0 if alert else 0.0)
        return alert
