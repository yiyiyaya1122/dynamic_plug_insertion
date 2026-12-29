#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source /opt/ros/humble/setup.bash
ws="${ANYPLUG_CONTROL_CENTER:-$HOME/projects/AnyPlug-Control-Center}"
if [[ -f "$ws/install/local_setup.bash" ]]; then source "$ws/install/local_setup.bash"; fi
exec /usr/bin/python3 -m tasks.plug_pose "$@"
