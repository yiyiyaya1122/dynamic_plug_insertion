#!/usr/bin/env bash
# Start the pure RGB-D socket perception node (publishes /anyplug/perception/socket_target).
# Does NOT move the robot or require hand-eye / TCP files.
set -e
cd "$(dirname "$0")"
source /opt/ros/humble/setup.bash
# Only the ROS message package is required. Prefer an existing overlay.
has_socket_msg() {
    /usr/bin/python3 -c 'from anyplug_interfaces.msg import SocketTargetObservation as M; from rclpy.type_support import check_for_type_support; check_for_type_support(M)' 2>/dev/null
}
if [[ -n "${ANYPLUG_INTERFACES_SETUP:-}" ]]; then
    source "$ANYPLUG_INTERFACES_SETUP"
elif ! has_socket_msg; then
    prefix="${ANYPLUG_CONTROL_CENTER:-$HOME/projects/AnyPlug-Control-Center}/install"
    setup="$prefix/anyplug_interfaces/share/anyplug_interfaces/local_setup.bash"
    if [[ -r "$setup" ]]; then
        source "$setup"
    fi
fi
if ! has_socket_msg; then
    echo "Missing SocketTargetObservation. Set ANYPLUG_INTERFACES_SETUP to the ROS interface setup.bash." >&2
    exit 1
fi
# Site-local ROS settings are shared with the independent perception launcher.
if [[ -r "$HOME/.ros/plugconfig/anyplug.ros.env" ]]; then
    source "$HOME/.ros/plugconfig/anyplug.ros.env"
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
exec /usr/bin/python3 -u -m dpi_perception "$@"
