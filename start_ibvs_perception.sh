#!/usr/bin/env bash
# Start the pure 2D IBVS feature perception node (publishes /anyplug/perception/ibvs_feature).
# Usage:
#   Teach reference at 12 mm pre-insertion pose: ./start_ibvs_perception.sh --teach
#   Run live IBVS feature tracker:               ./start_ibvs_perception.sh
set -e
cd "$(dirname "$0")"
source /opt/ros/humble/setup.bash
has_ibvs_msg() {
    /usr/bin/python3 -c 'from anyplug_interfaces.msg import IbvsFeatureObservation as M; from rclpy.type_support import check_for_type_support; check_for_type_support(M)' 2>/dev/null
}
if [[ -n "${ANYPLUG_INTERFACES_SETUP:-}" ]]; then
    source "$ANYPLUG_INTERFACES_SETUP"
elif ! has_ibvs_msg; then
    prefix="${ANYPLUG_CONTROL_CENTER:-$HOME/projects/AnyPlug-Control-Center}/install"
    setup="$prefix/anyplug_interfaces/share/anyplug_interfaces/local_setup.bash"
    if [[ -r "$setup" ]]; then
        source "$setup"
    fi
fi
if ! has_ibvs_msg; then
    echo "Missing IbvsFeatureObservation. Build anyplug_interfaces in AnyPlug-Control-Center first." >&2
    exit 1
fi
if [[ -r "$HOME/.ros/plugconfig/anyplug.ros.env" ]]; then
    source "$HOME/.ros/plugconfig/anyplug.ros.env"
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
exec /usr/bin/python3 -u -m ibvs_perception "$@"
