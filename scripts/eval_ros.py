"""Score what the ROS2 pipeline recorded (record_tracks.py output).

python scripts/eval_ros.py sim tracks.jsonl --gate baselines/ros_replay.json
python scripts/eval_ros.py nuscenes --nuscenes DATA scene-0103=a.jsonl scene-0916=b.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from camlidar.metrics import MotCounts, evaluate


def load(path: str, topic: str = "tracks") -> dict[int, list[list[float]]]:
    out = {}
    with open(path) as f:
        for line in f:
            record = json.loads(line)
            if record["topic"] == topic:
                out[record["t"]] = record["rows"]
    return out


def summary(counts: MotCounts) -> dict[str, float]:
    matched = counts.matches + counts.false_positives
    return {
        "mota": round(counts.mota, 4),
        "motp_m": round(counts.motp, 4),
        "precision": round(counts.matches / matched, 4) if matched else 0.0,
        "recall": round(counts.matches / counts.gt, 4) if counts.gt else 0.0,
        "id_switches": counts.id_switches,
        "misses": counts.misses,
        "false_positives": counts.false_positives,
        "gt_objects": counts.gt,
    }


def score_sim(path: str) -> dict[str, float]:
    from camlidar.sim import generate_scene

    tracks = load(path)
    total, missing = MotCounts(), 0
    for seed in range(1, 9):
        scene = generate_scene(seed)
        gt, found = [], []
        for frame in scene.frames:
            t = seed * 1000 * 1_000_000_000 + frame.index * int(scene.config.dt * 1e9)
            missing += t not in tracks
            visible = frame.gt_visible
            gt.append(np.column_stack([frame.gt_ids[visible], frame.gt_xy[visible]]))
            rows = [[r[0], r[1], r[2], 0.0, 0.0] for r in tracks.get(t, [])]
            found.append(np.asarray(rows, dtype=np.float64).reshape(-1, 5))
        total.add(evaluate(gt, found, 1.0))
    return {**summary(total), "frames_missing": missing}


def score_nuscenes(root: Path, runs: list[str], version: str) -> dict[str, object]:
    from camlidar.nuscenes import NuScenes
    from camlidar.nuscenes_eval import evaluate_scene

    nusc = NuScenes(root, version)
    total, missing, scenes = MotCounts(), 0, {}
    for run in runs:
        scene, path = run.split("=", 1)
        counts, unprocessed = evaluate_scene(nusc, scene, load(path))
        scenes[scene] = summary(counts)
        total.add(counts)
        missing += unprocessed
    return {**summary(total), "keyframes_missing": missing, "scenes": scenes}


def gate(current: dict, baseline: dict) -> list[str]:
    problems = []
    if current["frames_missing"]:
        problems.append(f"{current['frames_missing']} frames produced no track message")
    if current["mota"] < baseline["mota"] - 0.02:
        problems.append(f"MOTA {current['mota']} < baseline {baseline['mota']} - 0.02")
    if current["id_switches"] > baseline["id_switches"] * 1.1 + 3:
        problems.append(f"id switches {current['id_switches']} vs {baseline['id_switches']}")
    if current["motp_m"] > baseline["motp_m"] * 1.15 + 0.02:
        problems.append(f"MOTP {current['motp_m']} m vs {baseline['motp_m']} m")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sim = sub.add_parser("sim")
    sim.add_argument("tracks")
    sim.add_argument("--gate")
    sim.add_argument("--write")
    nus = sub.add_parser("nuscenes")
    nus.add_argument("runs", nargs="+", help="scene=tracks.jsonl")
    nus.add_argument("--nuscenes", type=Path, required=True)
    nus.add_argument("--version", default="v1.0-mini")
    args = parser.parse_args()

    if args.command == "nuscenes":
        print(json.dumps(score_nuscenes(args.nuscenes, args.runs, args.version), indent=2))
        return
    result = score_sim(args.tracks)
    print(json.dumps(result, indent=2))
    if args.write:
        Path(args.write).write_text(json.dumps(result, indent=2) + "\n")
    if args.gate:
        problems = gate(result, json.loads(Path(args.gate).read_text()))
        for p in problems:
            print(f"REGRESSION: {p}", file=sys.stderr)
        print("gate: " + ("FAILED" if problems else "passed"))
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
