#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
control="${ANYPLUG_CONTROL_CENTER:-$PWD/../AnyPlug-Control-Center}"
unset PYTHONHOME PYTHONPATH LD_LIBRARY_PATH
dpi_static=false
if [[ "${1:-}" == "--static" ]]; then
    shift
    dpi_static=true
    for option in "$@"; do
        case "$option" in
            --replay|--replay=*|--help|-h)
                exec /usr/bin/python3 -B -m tasks.ground_pin_insertion.static_pose "$@" ;;
        esac
    done
fi
for setup in /opt/ros/humble/setup.bash "$control/install/local_setup.bash" "$control/install/dobot/local_setup.bash"; do
    [[ -r "$setup" ]] || { echo "缺少 ROS 工作区 $setup" >&2; exit 1; }
    source "$setup"
done
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}"
if [[ "$dpi_static" == true ]]; then
    exec /usr/bin/python3 -B -m tasks.ground_pin_insertion.static_pose "$@"
fi
if [[ "${1:-}" == "--calibrate" ]]; then
    shift
    exec /usr/bin/python3 -m tasks.ground_pin_insertion.calibration \
        --arm-model dobot_pulsa7 --calibration-mode eye-in-hand \
        --color-topic /cam_0/color/image_rect_raw --camera-info-topic /cam_0/color/camera_info --image-rectified \
        --port 8051 "$@"
fi
if [[ "${1:-}" == "--check" ]]; then
    /usr/bin/python3 - <<'PY'
import json
from pathlib import Path
import cv2
from anyplug_interfaces.srv import GetPose, ServoP, Stop
from algorithms.control.ground_pin_insertion import InsertionConfig
from algorithms.vision.ground_hole import GroundHoleObserver
cfg = json.loads(Path("scenarios/ground_pin_insertion/cam1.json").read_text())
InsertionConfig(**cfg["control"]).validate()
print("地线针流程依赖与配置检查通过")
print("加载手眼和 TCP 针尖偏移后即可观测地线孔。")
PY
    exit 0
fi
echo "地线针流程 http://127.0.0.1:8766"
echo "启动为观测模式，只有点击运行按钮才进入流程。"
exec /usr/bin/python3 -m tasks.ground_pin_insertion "$@"
