"""Command line: demo, replay (regression gate), drift-demo, export, detect, bench-onnx."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from camlidar.fusion import FusionConfig
from camlidar.replay import SUITES, build_baseline, gate, load_baseline, run_suite
from camlidar.telemetry import Telemetry


def _cmd_demo(args: argparse.Namespace) -> int:
    print(
        f"{'fusion mode':<12} {'MOTA':>6} {'IDsw':>5} {'FN':>5} {'FP':>5} {'fusion err med / p90 (m)':>26}"
    )
    for mode in ("nearest", "median"):
        res = run_suite(args.degrade, fusion_cfg=FusionConfig(mode=mode))
        s = res.summary()
        print(
            f"{mode:<12} {s['mota']:>6.3f} {s['id_switches']:>5.0f} {s['misses']:>5.0f} "
            f"{s['false_positives']:>5.0f} {s['fusion_error_median_m']:>12.3f} / {s['fusion_error_p90_m']:.3f}"
        )
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    current = build_baseline()
    for name, s in current["suites"].items():
        print(name, json.dumps(s))
    if args.write:
        Path(args.write).write_text(json.dumps(current, indent=2) + "\n")
        print(f"wrote {args.write}")
        return 0
    if args.gate:
        problems = gate(current, load_baseline(Path(args.gate)))
        for p in problems:
            print("FAIL", p)
        print("gate:", "FAILED" if problems else "passed")
        return 1 if problems else 0
    return 0


def _cmd_drift(args: argparse.Namespace) -> int:
    baseline = load_baseline(Path(args.baseline))["confidence_hist"]
    for name, degrade in SUITES.items():
        res = run_suite(degrade, seeds=(1, 2, 3))
        tel = Telemetry(baseline)
        first_alert: int | None = None
        peak = 0.0
        n = 0
        for frames in res.frames:
            for f in frames:
                alert = tel.observe(f.latency, f.scores)
                peak = max(peak, tel.psi_gauge._value.get())  # noqa: SLF001
                n += 1
                if alert and first_alert is None:
                    first_alert = n
        print(f"{name:<9} peak PSI {peak:.3f}  alert at frame: {first_alert}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from camlidar.export import export_onnx

    print(export_onnx(args.weights, Path(args.out)))
    return 0


def _load_image(path: str) -> np.ndarray:
    import cv2

    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"cannot read image: {path}")
    return img


def _cmd_detect(args: argparse.Namespace) -> int:
    from camlidar.onnx_detector import OnnxPersonDetector

    dets, times = OnnxPersonDetector(args.model).detect_image(_load_image(args.image))
    for d in dets:
        print(f"person {d.score:.2f} box={tuple(round(v) for v in d.box)}")
    print(f"{len(dets)} person(s); {times.total * 1e3:.1f} ms total")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from camlidar.onnx_detector import OnnxPersonDetector, benchmark

    det = OnnxPersonDetector(args.model, threads=args.threads)
    stats = benchmark(det, _load_image(args.image), args.runs)
    print(json.dumps({k: round(v, 2) for k, v in stats.items()}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="camlidar", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("demo", help="compare nearest-cluster and median-depth fusion")
    p.add_argument("--degrade", type=float, default=0.0)
    p.set_defaults(fn=_cmd_demo)

    p = sub.add_parser("replay", help="replay the fixed suites; --gate compares with a baseline")
    p.add_argument("--gate", help="baseline JSON; exit 1 if the numbers regressed")
    p.add_argument("--write", help="write a new baseline JSON here")
    p.set_defaults(fn=_cmd_replay)

    p = sub.add_parser("drift-demo", help="confidence-drift alert on nominal vs degraded scenes")
    p.add_argument("--baseline", default="baselines/baseline.json")
    p.set_defaults(fn=_cmd_drift)

    p = sub.add_parser("export", help="export a YOLOv8 checkpoint to ONNX")
    p.add_argument("--weights", default="yolov8n.pt")
    p.add_argument("--out", default="models")
    p.set_defaults(fn=_cmd_export)

    p = sub.add_parser("detect", help="run the ONNX person detector on an image")
    p.add_argument("--model", default="models/yolov8n.onnx")
    p.add_argument("--image", required=True)
    p.set_defaults(fn=_cmd_detect)

    p = sub.add_parser("bench-onnx", help="latency of the ONNX detector on one image")
    p.add_argument("--model", default="models/yolov8n.onnx")
    p.add_argument("--image", required=True)
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--threads", type=int, default=None)
    p.set_defaults(fn=_cmd_bench)

    args = parser.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
