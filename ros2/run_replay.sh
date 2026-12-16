#!/usr/bin/env bash
# Inside the container: start the pipeline, play a bag into it, stop it.
#   run_replay.sh BAG TRACKS_OUT [RATE] [launch arguments...]
source /opt/ros/humble/setup.bash
source /ws/install/setup.bash
set -e -o pipefail
BAG=$1 OUT=$2 RATE=${3:-1.0}
shift 2
[ $# -gt 0 ] && shift
rm -f "$OUT"

set -m
ros2 launch camlidar_ros pipeline.launch.py tracks_out:="$OUT" "$@" &
LAUNCH=$!
trap 'kill -INT -- -$LAUNCH 2>/dev/null || true' EXIT
sleep 6
ros2 bag play "$BAG" --rate "$RATE" --delay 3
# A detector slower than the playback rate still has images queued: wait until output stops.
last=-1 quiet=0
while [ $quiet -lt 4 ]; do
  sleep 2
  now=$(wc -l < "$OUT")
  if [ "$now" = "$last" ]; then quiet=$((quiet + 1)); else quiet=0; fi
  last=$now
done
kill -INT -- -$LAUNCH
wait $LAUNCH || true
trap - EXIT
test -s "$OUT"
