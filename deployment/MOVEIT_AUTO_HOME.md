# MoveIt 2 自动规划回零

V5 现在可以在结束采集后调用 `deployment/runtime/moveit_auto_home.py`。规划器通过 ROS 2 的 `/move_group` action 请求一条从当前关节状态到

```text
joint1..joint6 = 0 rad
```

的无碰撞轨迹。仓库本身没有 PiPER H 的 URDF、SRDF、MoveIt 配置或 ros2_control 驱动，这些内容必须由现场 ROS 2 工作空间提供。

## 必须先具备的 ROS 2 组件

1. PiPER H 的 URDF 或 xacro，关节名必须和配置一致。
2. MoveIt 2 配置包，规划组默认名为 `piper_arm`。
3. 已启动并持续发布 `/joint_states` 的 PiPER ROS 2 驱动。
4. MoveIt `move_group` 节点。
5. 需要真机执行时，还要配置可执行的 `ros2_control` 轨迹控制器。规划器不会直接调用 `piper_sdk.JointCtrl()`。
6. 工作台、夹具、相机和其他固定物体要加入 MoveIt PlanningScene，否则规划器无法检测这些碰撞。

## 先只规划

在 `deployment/configs/studio_v5.json` 中设置：

```json
"auto_home_after_recording": true,
"home_planner": "moveit",
"moveit": {
  "enabled": true,
  "motion_authorized": false,
  "group_name": "piper_arm",
  "joint_state_topic": "/joint_states",
  "move_group_action": "/move_group",
  "joint_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
  "planning_time_s": 5.0,
  "planning_attempts": 5,
  "velocity_scaling": 0.2,
  "acceleration_scaling": 0.2,
  "goal_tolerance_rad": 0.0087266463,
  "state_timeout_s": 2.0,
  "server_timeout_s": 5.0,
  "execute": false
}
```

先启动 ROS 2 驱动和 MoveIt，再启动 V5：

```bash
cd ~/pi0.5/piper-v4-publish/deployment
PIPER_PYTHON="$PWD/../.venv-v5/bin/python" ./studio_v5.sh
```

完成一次采集并点击“结束采集”后，V5 会请求规划，但 `execute=false` 时不会移动机械臂。终端应显示 `MoveIt 回零规划成功`。

## 允许执行

只有在以下条件都完成现场验证后才修改：

```json
"motion_authorized": true,
"execute": true
```

同时确认 MoveIt 使用的是 PiPER 的实际执行控制器，`/joint_states` 的关节角和 V5 读取的 PiPER 反馈在同一零点、方向和单位下。执行时 V5 会在等待规划结果期间响应“取消回零”，并向 MoveIt action 发送取消请求。

## 关节名和规划组检查

在启动 V5 前检查：

```bash
ros2 topic echo /joint_states --once
ros2 action list | grep move_group
ros2 param get /move_group robot_description_semantic
```

如果实际关节名不是 `joint1` 到 `joint6`，只修改 `joint_names`，顺序必须是 J1 到 J6。若 MoveIt 规划组不是 `piper_arm`，修改 `group_name`。

