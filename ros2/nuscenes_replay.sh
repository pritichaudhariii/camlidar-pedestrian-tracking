#!/usr/bin/env bash
# Host side: write a bag per nuScenes scene, replay it through the full pipeline, score it.
#   ros2/nuscenes_replay.sh NUSCENES_DIR WORK_DIR MODEL.onnx [scene ...]
# NUSCENES_DIR holds the unpacked v1.0-mini; without scene names the two mini_val scenes run.
set -euo pipefail
DATA=$1 WORK=$2 MODEL=$3
shift 3
SCENES=${*:-"scene-0103 scene-0916"}
PY=${PY:-.venv/bin/python}
# Fusion and tracker settings chosen on the mini_train scenes by scripts/tune_nuscenes.py.
TUNED="conf:=0.2 min_points:=1 max_age:=8 meas_std:=0.5"
ARGS=${ARGS:-"$TUNED telemetry:=true baseline:=/ws/baselines/nuscenes_confidence.json"}
mkdir -p "$WORK/bags" "$WORK/tracks"
RUNS=()
for s in $SCENES; do
  docker run --rm -v "$DATA:/data:ro" -v "$WORK:/work" -v "$MODEL:/models/pedestrian.onnx:ro" \
    camlidar-ros bash -c "source /ws/install/setup.bash &&
      { [ -d /work/bags/$s ] || ros2 run camlidar_ros nuscenes_to_bag.py --nuscenes /data --scene $s --out /work/bags/$s; } &&
      /ws/run_replay.sh /work/bags/$s /work/tracks/$s.jsonl 0.5 $ARGS > /work/tracks/$s.log 2>&1"
  RUNS+=("$s=$WORK/tracks/$s.jsonl")
done
"$PY" -I scripts/eval_ros.py nuscenes --nuscenes "$DATA" "${RUNS[@]}"
