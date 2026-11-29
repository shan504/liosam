#!/usr/bin/env bash
# Read live direction/self-return evidence only; no motion or calibration writes.
set -euo pipefail
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then sudo -v; docker_cmd=(sudo -n docker); fi
exec "${docker_cmd[@]}" exec -i go2-lio-nav /bin/bash -c '
    set -e
    source /opt/ros/humble/setup.bash
    source /ros2_ws/install/setup.bash
    exec /usr/bin/python3 -u /repo/navigation/check_sensor.py "$@"
' bash "$@"
