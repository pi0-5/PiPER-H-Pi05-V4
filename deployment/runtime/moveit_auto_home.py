"""MoveIt 2 automatic home planner for PiPER H.

This module talks to a running ROS 2 MoveIt ``/move_group`` action server.
It does not contain a robot model or a hardware driver.  Those must be
provided by the ROS 2 / ros2_control workspace that is launched separately.

The default mode is plan-only.  Setting ``execute`` to true asks MoveIt to
execute the accepted trajectory through its configured controller.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class MoveItHomeConfig:
    enabled: bool = False
    motion_authorized: bool = False
    group_name: str = "arm"
    joint_state_topic: str = "/feedback/joint_states"
    move_group_action: str = "/move_group"
    joint_names: tuple[str, ...] = (
        "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"
    )
    planning_time_s: float = 5.0
    planning_attempts: int = 5
    velocity_scaling: float = 0.20
    acceleration_scaling: float = 0.20
    goal_tolerance_rad: float = math.radians(0.5)
    state_timeout_s: float = 2.0
    server_timeout_s: float = 5.0
    execute: bool = False

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "MoveItHomeConfig":
        names = tuple(str(item) for item in value.get("joint_names", cls.joint_names))
        if len(names) != 6 or len(set(names)) != 6:
            raise ValueError("moveit.joint_names 必须包含六个不同的关节名")
        result = cls(
            enabled=bool(value.get("enabled", False)),
            motion_authorized=bool(value.get("motion_authorized", False)),
            group_name=str(value.get("group_name", cls.group_name)),
            joint_state_topic=str(value.get("joint_state_topic", cls.joint_state_topic)),
            move_group_action=str(value.get("move_group_action", cls.move_group_action)),
            joint_names=names,
            planning_time_s=float(value.get("planning_time_s", cls.planning_time_s)),
            planning_attempts=int(value.get("planning_attempts", cls.planning_attempts)),
            velocity_scaling=float(value.get("velocity_scaling", cls.velocity_scaling)),
            acceleration_scaling=float(value.get("acceleration_scaling", cls.acceleration_scaling)),
            goal_tolerance_rad=float(value.get("goal_tolerance_rad", cls.goal_tolerance_rad)),
            state_timeout_s=float(value.get("state_timeout_s", cls.state_timeout_s)),
            server_timeout_s=float(value.get("server_timeout_s", cls.server_timeout_s)),
            execute=bool(value.get("execute", False)),
        )
        if not result.group_name:
            raise ValueError("moveit.group_name 不能为空")
        if result.planning_time_s <= 0 or result.planning_attempts < 1:
            raise ValueError("MoveIt 规划时间和规划次数必须为正")
        if not 0 < result.velocity_scaling <= 1 or not 0 < result.acceleration_scaling <= 1:
            raise ValueError("MoveIt 速度和加速度缩放必须在 0 到 1 之间")
        if result.goal_tolerance_rad <= 0 or result.state_timeout_s <= 0:
            raise ValueError("MoveIt 容差和状态超时必须为正")
        return result


class MoveItAutoHome:
    """Plan and optionally execute a collision-checked path to six-axis zero."""

    def __init__(self, settings: Mapping[str, object], log: Callable[[str], None] = print):
        self.settings = MoveItHomeConfig.from_mapping(settings)
        self.log = log

    def plan_and_execute(
        self,
        current_deg: Sequence[float] | None = None,
        cancel: threading.Event | None = None,
    ) -> dict[str, object]:
        cfg = self.settings
        if not cfg.enabled:
            raise RuntimeError("MoveIt 自动回零未启用")
        if cfg.execute and not cfg.motion_authorized:
            raise RuntimeError("MoveIt 执行模式需要 moveit.motion_authorized=true")
        if current_deg is not None:
            q = np.asarray(current_deg, dtype=float)
            if q.shape != (6,) or not np.isfinite(q).all():
                raise ValueError("current_deg 必须是六个有限角度")

        try:
            import rclpy
            from rclpy.action import ActionClient
            from rclpy.node import Node
            from sensor_msgs.msg import JointState
            from moveit_msgs.action import MoveGroup
            from moveit_msgs.msg import Constraints, JointConstraint, MotionPlanRequest, PlanningOptions
        except ImportError as exc:
            raise RuntimeError(
                "MoveIt 依赖未安装。请在 ROS 2 环境中安装 rclpy、moveit_msgs、sensor_msgs"
            ) from exc

        already_initialized = rclpy.ok()
        if not already_initialized:
            rclpy.init(args=None)
        node = Node("piper_v5_moveit_auto_home")
        latest = {"msg": None, "received": 0.0}

        def on_joint_state(msg):
            latest["msg"] = msg
            latest["received"] = time.monotonic()

        node.create_subscription(JointState, cfg.joint_state_topic, on_joint_state, 10)
        client = ActionClient(node, MoveGroup, cfg.move_group_action)
        try:
            self.log(f"等待 MoveIt action {cfg.move_group_action}")
            if not client.wait_for_server(timeout_sec=cfg.server_timeout_s):
                raise TimeoutError(f"MoveIt action 不可用: {cfg.move_group_action}")

            deadline = time.monotonic() + cfg.state_timeout_s
            while latest["msg"] is None or time.monotonic() - latest["received"] > 0.5:
                self._spin_once(rclpy, node, cancel)
                if cancel is not None and cancel.is_set():
                    raise RuntimeError("操作员取消 MoveIt 回零")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"未收到新鲜的 ROS 关节状态: {cfg.joint_state_topic}")

            state = self._map_joint_state(latest["msg"], cfg.joint_names)
            if current_deg is not None:
                ros_deg = np.degrees(state)
                mismatch = np.max(np.abs(ros_deg - np.asarray(current_deg, dtype=float)))
                if mismatch > 2.0:
                    raise RuntimeError(f"ROS 关节状态与 PiPER 反馈相差 {mismatch:.2f}°，拒绝规划")

            request = MotionPlanRequest()
            request.group_name = cfg.group_name
            request.num_planning_attempts = cfg.planning_attempts
            request.allowed_planning_time = cfg.planning_time_s
            request.max_velocity_scaling_factor = cfg.velocity_scaling
            request.max_acceleration_scaling_factor = cfg.acceleration_scaling
            request.start_state.is_diff = True

            constraints = Constraints()
            for name in cfg.joint_names:
                constraints.joint_constraints.append(
                    JointConstraint(
                        joint_name=name,
                        position=0.0,
                        tolerance_above=cfg.goal_tolerance_rad,
                        tolerance_below=cfg.goal_tolerance_rad,
                        weight=1.0,
                    )
                )
            request.goal_constraints = [constraints]

            options = PlanningOptions()
            options.plan_only = not cfg.execute
            options.look_around = False
            options.replan = True
            options.replan_attempts = 3

            goal = MoveGroup.Goal()
            goal.request = request
            goal.planning_options = options
            self.log(
                "请求 MoveIt 回零规划 "
                + ("并执行" if cfg.execute else "（只规划，不执行）")
            )
            send_future = client.send_goal_async(goal)
            self._wait_future(rclpy, node, send_future, cancel)
            goal_handle = send_future.result()
            if goal_handle is None or not goal_handle.accepted:
                raise RuntimeError("MoveIt 拒绝回零规划请求")

            result_future = goal_handle.get_result_async()
            try:
                self._wait_future(rclpy, node, result_future, cancel)
            except RuntimeError:
                # Do not destroy the ROS node while MoveIt is still executing.
                # Ask the action server to cancel first, then propagate the
                # operator cancellation to the V5 job state.
                cancel_future = goal_handle.cancel_goal_async()
                self._wait_future(rclpy, node, cancel_future, None)
                raise
            wrapped = result_future.result()
            result = wrapped.result
            error_code = int(result.error_code.val)
            if error_code != 1:  # moveit_msgs/MoveItErrorCodes.SUCCESS
                raise RuntimeError(f"MoveIt 回零失败，error_code={error_code}")
            self.log("MoveIt 回零规划成功" + ("并已执行" if cfg.execute else ""))
            return {
                "success": True,
                "executed": cfg.execute,
                "planning_time": float(getattr(result, "planning_time", 0.0)),
                "error_code": error_code,
            }
        finally:
            node.destroy_node()
            if not already_initialized and rclpy.ok():
                rclpy.shutdown()

    @staticmethod
    def _map_joint_state(msg, joint_names: Sequence[str]) -> np.ndarray:
        lookup = {name: float(pos) for name, pos in zip(msg.name, msg.position)}
        missing = [name for name in joint_names if name not in lookup]
        if missing:
            raise RuntimeError(f"/joint_states 缺少关节: {missing}")
        values = np.asarray([lookup[name] for name in joint_names], dtype=float)
        if not np.isfinite(values).all():
            raise RuntimeError("/joint_states 含有非有限关节角")
        return values

    @staticmethod
    def _spin_once(rclpy, node, cancel):
        rclpy.spin_once(node, timeout_sec=0.05)
        if cancel is not None and cancel.is_set():
            raise RuntimeError("操作员取消 MoveIt 回零")

    @classmethod
    def _wait_future(cls, rclpy, node, future, cancel):
        while not future.done():
            cls._spin_once(rclpy, node, cancel)

