#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAN_PORT="${CAN_PORT:-can0}"
ARM_TYPE="${ARM_TYPE:-piper_h}"
EFFECTOR_TYPE="${EFFECTOR_TYPE:-agx_gripper}"
AUTO_CONTROL_GATE="${AUTO_CONTROL_GATE:-true}"

if [[ -z "${ROS_DISTRO:-}" ]]; then
    echo "未检测到 ROS_DISTRO。请先执行：source /opt/ros/humble/setup.bash"
    exit 1
fi
source "/opt/ros/${ROS_DISTRO}/setup.bash"
if [[ ! -f "$ROOT_DIR/install/setup.bash" ]]; then
    echo "找不到 ros2_ws/install/setup.bash，请先运行 ./build_piper_ros2.sh"
    exit 1
fi
source "$ROOT_DIR/install/setup.bash"

exec ros2 launch agx_arm_ctrl start_single_agx_arm_moveit.launch.py \
    can_port:="$CAN_PORT" \
    arm_type:="$ARM_TYPE" \
    effector_type:="$EFFECTOR_TYPE" \
    auto_control_gate:="$AUTO_CONTROL_GATE" \
    follow:=true \
    feedback_topic:=feedback/joint_states \
    "$@"
