"""Replay suites and the regression gate.

A suite is a fixed list of simulated scenes (fixed seeds). ``run_suite`` replays them through the
pipeline and reduces the results to a handful of numbers; ``gate`` compares those numbers with a
committed baseline and returns the reasons it should fail. CI runs the gate on every push, so a
change that makes fusion or tracking worse cannot merge quietly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from camlidar.detector import SimulatedDetector
from camlidar.fusion import FusionConfig
from camlidar.metrics import MotCounts, evaluate
from camlidar.pipeline import FrameResult, TrackerConfig, run_scene
from camlidar.sim import generate_scene
from camlidar.telemetry import confidence_hist

SEEDS = tuple(range(1, 9))
SUITES: dict[str, float] = {"nominal": 0.0, "degraded": 0.6}  # name -> detector degradation


@dataclass
class SuiteResult:
    counts: MotCounts
    fusion_errors: list[float]
    scores: list[float]
    n_detections: int
    n_fused: int
    frames: list[list[FrameResult]]

    def summary(self) -> dict[str, float]:
        err = np.asarray(self.fusion_errors) if self.fusion_errors else np.array([np.nan])
        return {
            "mota": round(self.counts.mota, 4),
            "motp_m": round(self.counts.motp, 4),
            "id_switches": float(self.counts.id_switches),
            "misses": float(self.counts.misses),
            "false_positives": float(self.counts.false_positives),
            "gt_objects": float(self.counts.gt),
            "fusion_error_median_m": round(float(np.median(err)), 4),
            "fusion_error_p90_m": round(float(np.percentile(err, 90)), 4),
            "fusion_rate": round(self.n_fused / max(self.n_detections, 1), 4),
        }


def run_suite(
    degrade: float,
    seeds: tuple[int, ...] = SEEDS,
    fusion_cfg: FusionConfig | None = None,
    tracker_cfg: TrackerConfig | None = None,
) -> SuiteResult:
    counts = MotCounts()
    errors: list[float] = []
    scores: list[float] = []
    n_det = n_fused = 0
    all_frames: list[list[FrameResult]] = []
    for seed in seeds:
        scene = generate_scene(seed)
        frames = run_scene(scene, SimulatedDetector(seed, degrade=degrade), fusion_cfg, tracker_cfg)
        counts.add(evaluate([f.gt for f in frames], [f.tracks for f in frames]))
        for f in frames:
            errors += f.fusion_errors
            scores += f.scores
            n_det += f.n_detections
            n_fused += f.n_fused
        all_frames.append(frames)
    return SuiteResult(counts, errors, scores, n_det, n_fused, all_frames)


def build_baseline() -> dict[str, Any]:
    out: dict[str, Any] = {"seeds": list(SEEDS), "suites": {}}
    for name, degrade in SUITES.items():
        res = run_suite(degrade)
        out["suites"][name] = {"degrade": degrade, **res.summary()}
        if name == "nominal":
            out["confidence_hist"] = [round(x, 6) for x in confidence_hist(res.scores)]
    return out


def gate(current: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Reasons the current numbers are worse than the baseline; empty means pass."""
    problems: list[str] = []
    for name, base in baseline["suites"].items():
        cur = current["suites"][name]
        if cur["mota"] < base["mota"] - 0.02:
            problems.append(f"{name}: MOTA {cur['mota']:.3f} < baseline {base['mota']:.3f} - 0.02")
        allowed = base["id_switches"] + max(3.0, 0.1 * base["id_switches"])
        if cur["id_switches"] > allowed:
            problems.append(f"{name}: id switches {cur['id_switches']:.0f} > allowed {allowed:.0f}")
        limit = base["fusion_error_median_m"] * 1.15 + 0.02
        if cur["fusion_error_median_m"] > limit:
            problems.append(
                f"{name}: median fusion error {cur['fusion_error_median_m']:.3f} m > {limit:.3f} m"
            )
    return problems


def load_baseline(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    return data
