#!/usr/bin/env bash
# PULSA 7 + D405 dashboard. ServoP is started only by the operator in the UI.
set -eo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
control="${ANYPLUG_CONTROL_CENTER:-$PWD/../AnyPlug-Control-Center}"
handeye="${D405_HANDEYE:-$PWD/results/static_socket_inputs/pulsa7-cam0-18-samples.json}"
port="${D405_UI_PORT:-8765}"
side=right
browser=yes
check=no

fail() { printf '启动失败：%s\n' "$*" >&2; exit 1; }
while (( $# )); do
    case "$1" in
        --no-browser) browser=no ;;
        --check) check=yes ;;
        --left) side=left ;;
        --help|-h) echo '用法  ./start_tracking_ui.sh [--left] [--no-browser] [--check]'; exit 0 ;;
        *) fail "未知参数 $1，请使用 --help 查看选项" ;;
    esac
    shift
done
[[ "$port" =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 )) || fail "无效端口 $port"
url="http://127.0.0.1:$port"
[[ -r "$handeye" ]] || fail "找不到手眼标定 $handeye"
[[ -r tasks/socket_tracking/dashboard.html ]] || fail "请将脚本放在 dynamic_plug_insertion 仓库根目录"

# Keep the original desktop environment for xdg-open. Source ROS only for Python.
load_tracking_ros() {
    local setup
    unset PYTHONHOME PYTHONPATH LD_LIBRARY_PATH
    for setup in /opt/ros/humble/setup.bash "$control/install/local_setup.bash" "$control/install/dobot/local_setup.bash"; do
        [[ -r "$setup" ]] || fail "找不到 $setup，请检查控制中心工作区是否已构建"
        source "$setup"
    done
    export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}"
}
if [[ "$check" == yes ]]; then
    load_tracking_ros
    /usr/bin/python3 - "$handeye" <<'PY'
from pathlib import Path
import sys
from anyplug_interfaces.srv import GetPose, ServoP, Stop
from tasks.socket_tracking.__main__ import read_handeye
_, frame, method = read_handeye(Path(sys.argv[1]), None, None, dobot=True)
print(f"ROS 依赖和手眼标定检查通过  {method}  {frame}（未连接硬件）")
PY
    exit 0
fi

open_tracking_page() {
    [[ "$browser" == yes ]] || return 0
    if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
        xdg-open "$url" >/dev/null 2>&1 && return 0
    fi
    echo "请在本机浏览器打开 $url"
}
tracking_ready() {
    curl -fsS --noproxy '*' --max-time 1 "$url/api/real/status" 2>/dev/null |
        grep -Eq '"available":[[:space:]]*true'
}
# A second click reopens this dashboard without restarting the tracker or its lock.
runtime="${XDG_RUNTIME_DIR:-$HOME/.cache}"
mkdir -p "$runtime"
exec 9>"$runtime/anyplug-d405-$port.lock"
if ! flock -n 9; then
    echo "跟随 UI 已启动或正在启动，保留原来的目标与配置。$url"
    if tracking_ready; then open_tracking_page; fi
    exit 0
fi
if curl --noproxy '*' --max-time 1 -s -o /dev/null "$url/api/real/status"; then
    if tracking_ready; then
        echo "正在复用已启动的真机 UI，保留原来的目标与配置。$url"
        open_tracking_page 9>&-
        exit 0
    fi
    fail "$port 已有其他网页服务，请先检查是否打开了离线界面"
fi
echo "D405 + PULSA 7  $url  初始目标 $side"
echo "启动界面不会发出运动指令。退出前请先在网页平滑停止，再在本终端按 Ctrl+C。"
if [[ "$browser" == yes ]]; then
    tracker_pid=$$
    (
        for ((i=0; i<100; i++)); do
            kill -0 "$tracker_pid" 2>/dev/null || exit 0
            if tracking_ready; then open_tracking_page; exit 0; fi
            sleep .2
        done
        echo "界面尚未就绪，请检查终端输出或稍后访问 $url"
    ) 9>&- &
fi
load_tracking_ros
exec /usr/bin/python3 -m tasks.socket_tracking \
    --tcp-type dobot-feed --handeye "$handeye" --side "$side" \
    --ui-host 127.0.0.1 --ui-port "$port" --debug-image
