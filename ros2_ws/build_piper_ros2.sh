#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -z "${ROS_DISTRO:-}" ]]; then
    echo "未检测到 ROS_DISTRO。请先执行：source /opt/ros/humble/setup.bash"
    exit 1
fi

source "/opt/ros/${ROS_DISTRO}/setup.bash"
if ! command -v colcon >/dev/null 2>&1; then
    echo "未找到 colcon，请先安装 python3-colcon-common-extensions。"
    exit 1
fi

colcon build --symlink-install
echo
echo "构建完成。后续每个终端都要执行："
echo "  source $ROOT_DIR/install/setup.bash"
