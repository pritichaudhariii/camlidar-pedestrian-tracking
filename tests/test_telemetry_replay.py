from pathlib import Path

import numpy as np
import pytest
from prometheus_client import CollectorRegistry

from camlidar.detector import SimulatedDetector
from camlidar.pipeline import run_scene
from camlidar.replay import gate, load_baseline, run_suite
from camlidar.sim import generate_scene
from camlidar.telemetry import Telemetry, confidence_hist, psi, read_thermal

ROOT = Path(__file__).resolve().parent.parent


def test_confidence_hist_sums_to_one() -> None:
    h = confidence_hist(np.random.default_rng(0).uniform(0, 1, 500))
    assert len(h) == 10 and sum(h) == pytest.approx(1.0)
    assert confidence_hist([]) == [0.0] * 10


def test_psi_is_zero_for_identical_and_large_for_shifted() -> None:
    base = confidence_hist(np.random.default_rng(1).normal(0.8, 0.07, 2000))
    same = confidence_hist(np.random.default_rng(2).normal(0.8, 0.07, 2000))
    shifted = confidence_hist(np.random.default_rng(3).normal(0.55, 0.07, 2000))
    assert psi(base, base) == pytest.approx(0.0)
    assert psi(base, same) < 0.05
    assert psi(base, shifted) > 0.25


def test_alert_fires_on_degraded_scores_and_not_on_nominal() -> None:
    base = confidence_hist(np.random.default_rng(1).normal(0.8, 0.07, 3000))
    healthy = Telemetry(base)
    sick = Telemetry(base)
    rng = np.random.default_rng(5)
    alerts_h = [healthy.observe({"detect": 0.001}, rng.normal(0.8, 0.07, 5)) for _ in range(80)]
    alerts_s = [sick.observe({"detect": 0.001}, rng.normal(0.5, 0.07, 5)) for _ in range(80)]
    assert not any(alerts_h) and any(alerts_s)


def test_metrics_are_exposed_in_the_registry() -> None:
    reg = CollectorRegistry()
    tel = Telemetry([0.1] * 10, registry=reg, min_samples=5)
    tel.observe({"fuse": 0.004}, [0.2, 0.9, 0.95, 0.85, 0.9, 0.9], thermal_c=61.5)
    assert reg.get_sample_value("camlidar_frames_total") == 1.0
    assert reg.get_sample_value("camlidar_thermal_celsius") == 61.5
    assert reg.get_sample_value("camlidar_stage_latency_seconds_count", {"stage": "fuse"}) == 1.0
    assert reg.get_sample_value("camlidar_detection_confidence_count") == 6.0


def test_thermal_reads_hottest_zone_and_handles_absence(tmp_path: Path) -> None:
    assert read_thermal(tmp_path) is None
    for i, milli in enumerate((41000, 57500, 49000)):
        zone = tmp_path / f"thermal_zone{i}"
        zone.mkdir()
        (zone / "temp").write_text(f"{milli}\n")
    assert read_thermal(tmp_path) == 57.5


def _suite(mota: float, idsw: float, err: float) -> dict[str, dict[str, float]]:
    return {"x": {"mota": mota, "id_switches": idsw, "fusion_error_median_m": err}}


def test_gate_passes_equal_and_small_noise() -> None:
    base = {"suites": _suite(0.50, 40, 0.24)}
    assert gate({"suites": _suite(0.50, 40, 0.24)}, base) == []
    assert gate({"suites": _suite(0.49, 42, 0.25)}, base) == []


def test_gate_flags_each_kind_of_regression() -> None:
    base = {"suites": _suite(0.50, 40, 0.24)}
    assert any("MOTA" in p for p in gate({"suites": _suite(0.40, 40, 0.24)}, base))
    assert any("id switches" in p for p in gate({"suites": _suite(0.50, 60, 0.24)}, base))
    assert any("fusion error" in p for p in gate({"suites": _suite(0.50, 40, 0.40)}, base))


def test_committed_baseline_still_passes() -> None:
    """The check CI runs: replay the fixed suites and compare with baselines/baseline.json."""
    baseline = load_baseline(ROOT / "baselines" / "baseline.json")
    current = {
        "suites": {n: run_suite(s["degrade"]).summary() for n, s in baseline["suites"].items()}
    }
    assert gate(current, baseline) == []


def test_pipeline_is_deterministic_and_reasonable() -> None:
    def go() -> float:
        scene = generate_scene(2)
        frames = run_scene(scene, SimulatedDetector(2))
        assert len(frames) == scene.config.n_frames
        assert all(f.tracks.shape[1] == 5 for f in frames)
        return float(np.mean([len(f.tracks) for f in frames]))

    assert go() == go() > 1.0
