# PiPER H ROS 2 控制器与 MoveIt 2

`ros2_ws/src` 中已经随仓库提供 AgileX 官方 ROS 2 包：

- `agx_arm_ctrl`：PiPER H 真机 CAN 控制器
- `agx_arm_description`：PiPER H、夹爪及其他型号的 URDF/Xacro
- `agx_arm_moveit`：MoveIt 2 规划、碰撞模型和 ros2_control 配置
- `agx_arm_msgs`：控制器消息定义

代码来自 AgileX `agx_arm_ros` 的 `ros2` 分支，并把 `agx_arm_urdf` 子模块内容一并放入仓库，因此下载本仓库后不需要再初始化 Git 子模块。

## 环境要求

推荐 Ubuntu 22.04 + ROS 2 Humble。ROS 2、MoveIt 2、ros2_control、CAN 工具和 Python SDK 仍需安装；本目录提供安装脚本，但脚本会使用 `sudo apt`。

```bash
cd ros2_ws
source /opt/ros/humble/setup.bash
bash ./install_piper_ros2_deps.sh
./build_piper_ros2.sh
```

如果使用 Jazzy，把 `humble` 换成 `jazzy`。不要在未 source ROS 2 的终端执行构建脚本。

## 真机启动

先配置 CAN，并确认机械臂连接的是 `can0`。官方脚本在 `ros2_ws/scripts/`：

```bash
cd ros2_ws
bash ./scripts/can_activate.sh
./start_piper_moveit.sh
```

默认参数是：

```text
arm_type=piper_h
effector_type=agx_gripper
auto_control_gate=true
feedback_topic=/feedback/joint_states
MoveIt 规划组=arm
```

也可以通过环境变量改 CAN 口或末端执行器：

```bash
CAN_PORT=can1 EFFECTOR_TYPE=none ./start_piper_moveit.sh
```

启动成功后应能看到 `/move_group`、`/feedback/joint_states` 和 `arm_controller/follow_joint_trajectory`。先在 RViz 中确认模型姿态与真实机械臂一致，再进行任何执行动作。

## 与 V5 数据采集上位机配合

另开一个终端启动 V5：

```bash
cd deployment
PIPER_PYTHON="$PWD/../.venv-v5/bin/python" ./studio_v5.sh
```

`deployment/configs/studio_v5.json` 已使用官方配置的 `group_name=arm` 和 `/feedback/joint_states`。默认会在采集结束后自动请求回零规划，但仍是只规划模式：

```json
"auto_home_after_recording": true,
"motion_authorized": false,
"execute": false
```

完成碰撞、零位、反馈一致性和急停验证后，把 `auto_home_after_recording` 设为 `true`，再把 `motion_authorized` 和 `execute` 都设为 `true`，结束采集时 V5 才会请求 MoveIt 规划并执行回零。执行前必须确认机械臂周围没有人员和障碍物。

也可以用仓库提供的组合启动脚本：

```bash
cd deployment
PIPER_PYTHON="$PWD/../.venv-v5/bin/python" ./studio_v5_with_moveit.sh
```

该脚本负责启动 ROS 2 控制器和 V5 界面，但不会替你改变 `studio_v5.json` 的安全开关。

## 不能同时运行的程序

官方 ROS 2 控制器和项目原有 `piper_sdk` 控制程序不能同时占用同一 CAN 控制链路。进行 V5 真机采集时只保留一个控制器进程；如果使用 ROS 2 MoveIt 回零，就不要再启动另一个直接调用 `piper_sdk` 发送运动指令的程序。
