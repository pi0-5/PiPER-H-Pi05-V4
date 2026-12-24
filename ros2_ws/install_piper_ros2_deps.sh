#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "该脚本适用于 Ubuntu/Linux ROS 2 环境。"
    exit 1
fi
if [[ -z "${ROS_DISTRO:-}" ]]; then
    echo "未检测到 ROS_DISTRO。请先执行：source /opt/ros/humble/setup.bash"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/scripts/agx_arm_install_deps.sh"

python3 -m pip install --user "git+https://github.com/agilexrobotics/pyAgxArm.git" \
    || python3 -m pip install "git+https://github.com/agilexrobotics/pyAgxArm.git"

echo "依赖安装完成。请运行 ./build_piper_ros2.sh 编译工作空间。"
