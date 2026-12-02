#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$root/../task_handle/src/compute_state:${PYTHONPATH:-}"
requested_domain="${ROS_DOMAIN_ID:-}"
requested_localhost="${ROS_LOCALHOST_ONLY:-}"
source /opt/ros/humble/setup.bash
if [[ -n "$requested_domain" ]]; then export ROS_DOMAIN_ID="$requested_domain"; fi
if [[ -n "$requested_localhost" ]]; then export ROS_LOCALHOST_ONLY="$requested_localhost"; fi
runtime="${SOCKET_TRACKING_PYTHON:-$HOME/miniconda3/envs/keypoint_detection/bin/python}"
env_root="$(cd "$(dirname "$runtime")/.." && pwd)"
for library in "$env_root"/lib/python3.10/site-packages/nvidia/*/lib "$env_root"/lib/python3.10/site-packages/tensorrt_libs; do
    if [[ -d "$library" ]]; then export LD_LIBRARY_PATH="$library:${LD_LIBRARY_PATH:-}"; fi
done
if [[ "${1:-}" == "--simulate" ]]; then
    shift
    exec "$runtime" "$root/simulate.py" "$@"
fi
exec "$runtime" "$root/track_socket.py" "$@"
