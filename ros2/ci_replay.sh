#!/usr/bin/env bash
# Bag-replay regression test: write the bag, replay it through the C++ components, gate.
source /opt/ros/humble/setup.bash
source /ws/install/setup.bash
set -e -o pipefail
rm -rf /tmp/simbag
ros2 run camlidar_ros sim_to_bag.py --out /tmp/simbag
/ws/run_replay.sh /tmp/simbag /tmp/sim_tracks.jsonl 2.0 with_detector:=false
python3 /ws/scripts/eval_ros.py sim /tmp/sim_tracks.jsonl "$@"
