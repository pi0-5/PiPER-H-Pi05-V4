#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_WS="$ROOT_DIR/../ros2_ws"
LOG_FILE="$ROS_WS/moveit_runtime.log"

if [[ ! -x "$ROS_WS/start_piper_moveit.sh" ]]; then
    echo "找不到 ros2_ws/start_piper_moveit.sh"
    exit 1
fi
if [[ ! -f "$ROS_WS/install/setup.bash" ]]; then
    echo "找不到 ros2_ws/install/setup.bash，请先构建 ROS 2 工作空间。"
    exit 1
fi

cleanup() {
    if [[ -n "${MOVEIT_PID:-}" ]] && kill -0 "$MOVEIT_PID" 2>/dev/null; then
        kill "$MOVEIT_PID" 2>/dev/null || true
        wait "$MOVEIT_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo "启动 PiPER H ROS 2 控制器和 MoveIt，日志：$LOG_FILE"
"$ROS_WS/start_piper_moveit.sh" >"$LOG_FILE" 2>&1 &
MOVEIT_PID=$!
sleep "${MOVEIT_STARTUP_WAIT_S:-8}"
if ! kill -0 "$MOVEIT_PID" 2>/dev/null; then
    echo "MoveIt 启动失败，查看：$LOG_FILE"
    exit 1
fi

cd "$ROOT_DIR"
set +e
"${PIPER_PYTHON:-python3}" -u runtime/control_studio_v5.py "$@"
status=$?
set -e
exit "$status"
