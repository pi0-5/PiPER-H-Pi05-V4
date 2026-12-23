"""PiPER-H feedback and the supervised joint-space return used by V5."""
import math
import struct
import threading
import time

import numpy as np

from feedback_monitor_v4 import GROUPS, PassiveMonitor

ARM_STATUS = 0x2A1
GRIPPER = 0x2A8
HIGH_SPEED = tuple(range(0x251, 0x257))
LOW_SPEED = tuple(range(0x261, 0x267))
FEEDBACK_AGE = 0.10
HOME_TOL_DEG = 0.5
HOME_HOLD_S = 0.5
HOME_STILL_RAD_S = 0.03
HOME_PERIOD = 0.05
AXIS_FAULTS = (
    "voltage_too_low", "motor_overheating", "driver_overcurrent", "driver_overheating",
    "collision_status", "driver_error_status", "stall_status",
)


def limits_deg(hardware):
    physical = np.asarray(hardware["hardware_joint_limits_deg"], dtype=float)
    sdk = np.degrees(hardware["sdk_joint_limits_rad"])
    return np.column_stack((np.maximum(physical[:, 0], sdk[:, 0]),
                            np.minimum(physical[:, 1], sdk[:, 1])))


def vector(value):
    q = np.asarray(value, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("需要六个有限关节角")
    return q


def code(value):
    return int(getattr(value, "value", value))


def require_limits(q, limits):
    outside = np.flatnonzero((q < limits[:, 0]) | (q > limits[:, 1]))
    if outside.size:
        raise ValueError("关节越界 " + ", ".join(f"J{i+1}={q[i]:.3f}°" for i in outside))


class Robot:
    def __init__(self, channel):
        from piper_sdk import C_PiperInterface_V2

        self.monitor = PassiveMonitor(channel, extra_ids=(ARM_STATUS, GRIPPER, *HIGH_SPEED, *LOW_SPEED))
        self.sdk = None
        try:
            self.sdk = C_PiperInterface_V2(can_name=channel, start_sdk_joint_limit=True,
                                          start_sdk_gripper_limit=False)
            self.sdk.ConnectPort(piper_init=False)
        except Exception:
            self.close()
            raise

    def close(self):
        self.monitor.close()
        if self.sdk is not None:
            self.sdk.DisconnectPort()

    def read(self):
        raw = self.monitor.snapshot()
        now = time.monotonic()
        payloads = raw.get("payloads", {})
        stamps = {f"{cid:03X}": stamp for cid, (stamp, _) in payloads.items()}
        issues = []
        q = raw["q_deg"].tolist() if "q_deg" in raw else None
        if not raw["valid"]:
            issues.append("JOINT_FEEDBACK " + raw["reason"])

        def fresh(cid, age=FEEDBACK_AGE):
            return cid in payloads and 0 <= now - payloads[cid][0] <= age

        # Capture preserves the raw signed width and does not apply SDK clipping.
        grip = payloads.get(GRIPPER)
        width, mode = None, None
        if grip:
            position, _, _, mode = struct.unpack(">ihBB", grip[1])
            if mode == 0:
                width = position / 1e6
        if not fresh(GRIPPER):
            issues.append("GRIPPER_FEEDBACK_LOST_OR_STALE")
        elif mode != 0:
            issues.append(f"GRIPPER_MODE 0x{mode:02X}")

        joint_msg = self.sdk.GetArmJointMsgs()
        sdk_q = [getattr(joint_msg.joint_state, f"joint_{i}") / 1000 for i in range(1, 7)]
        sdk_joint_ok = 0 <= time.time() - joint_msg.time_stamp <= FEEDBACK_AGE
        status = self.sdk.GetArmStatus()
        state = status.arm_status
        status_ok = (fresh(ARM_STATUS) and 0 <= time.time() - status.time_stamp <= FEEDBACK_AGE)
        fault = None
        if status_ok and (code(state.arm_status) != 0 or state.err_code != 0):
            fault = f"ARM_STATUS state={state.arm_status} err={state.err_code}"
            issues.append(fault)

        speeds, j2_current = None, None
        if all(fresh(cid) for cid in HIGH_SPEED):
            motors = [struct.unpack(">hhi", payloads[cid][1]) for cid in HIGH_SPEED]
            speeds = [speed / 1000 for speed, _, _ in motors]
            j2_current = abs(motors[1][1]) / 1000
        drivers_fresh = all(fresh(cid, .20) for cid in LOW_SPEED)
        enabled = False
        if drivers_fresh:
            low = self.sdk.GetArmLowSpdInfoMsgs()
            motors = [getattr(low, f"motor_{i}").foc_status for i in range(1, 7)]
            enabled = all(m.driver_enable_status for m in motors)
            faults = [f"J{i} {field}" for i, motor in enumerate(motors, 1)
                      for field in AXIS_FAULTS if getattr(motor, field)]
            if faults:
                fault = ", ".join(faults)
                issues.append(fault)
        return dict(q_deg=q, joint_ok=raw["valid"], sdk_q_deg=sdk_q, sdk_joint_ok=sdk_joint_ok,
                    width_m=width, mode=mode,
                    stamps=stamps, status_ok=status_ok, fault=fault, enabled=enabled,
                    drivers_fresh=drivers_fresh, speed_rad_s=speeds, j2_current_a=j2_current,
                    ctrl_mode=code(state.ctrl_mode) if status_ok else None,
                    motion_status=code(state.motion_status) if status_ok else None, issues=issues)

    def command(self, q_deg, speed_pct):
        self.sdk.MotionCtrl_2(0x01, 0x01, speed_pct, 0)
        self.sdk.JointCtrl(*(round(q * 1000) for q in q_deg))

    def stop(self):
        self.sdk.MotionCtrl_1(0x01, 0, 0)


def verify_zero(reading):
    if not reading["joint_ok"] or not reading["sdk_joint_ok"] or not reading["status_ok"] or reading["fault"]:
        return False
    speed = reading["speed_rad_s"]
    return (speed is not None and max(map(abs, speed)) <= HOME_STILL_RAD_S
            and max(map(abs, reading["q_deg"])) <= HOME_TOL_DEG
            and max(abs(x - y) for x, y in zip(reading["q_deg"], reading["sdk_q_deg"])) <= 0.1)


def motion_plan(hardware, settings):
    safety = hardware["safety"]
    needed = ("motion_authorized", "hardware_estop_verified", "communication_loss_stop_verified",
              "workspace_verified")
    if (not all(safety.get(key) is True for key in needed)
            or settings.get("path_verified") is not True or settings.get("feedback_verified") is not True):
        raise ValueError("自动回零未启用。可手动到零位，再点回零键校验")
    sdk_limits = limits_deg(hardware)
    path = [vector(point) for point in settings["waypoints_deg"]]
    if len(path) < 2 or np.any(path[-1] != 0):
        raise ValueError("回零路径至少包含起始参考点和六轴零点")
    for point in path:
        require_limits(point, sdk_limits)
    current = settings["j2_max_current_a"]
    if current is None or not math.isfinite(current) or current <= 0:
        raise ValueError("缺少经现场验证的 J2 电流阈值")
    speed = np.radians(vector(settings["velocity_deg_s"]))
    accel = np.radians(vector(settings["acceleration_deg_s2"]))
    if np.any(speed <= 0) or np.any(accel <= 0):
        raise ValueError("回零速度、加速度必须为正")
    if (np.any(speed > hardware["max_joint_speed_rad_s"])
            or np.any(accel > hardware["max_joint_acc_rad_s2"])):
        raise ValueError("回零参数超出部署速度/加速度上限")
    pct = settings["speed_percent"]
    if type(pct) is not int or not 1 <= pct <= 10:
        raise ValueError("回零 SDK 速度百分比必须为 1–10 的整数")
    return path, np.degrees(speed), np.degrees(accel), current, pct


def home_motion(robot, hardware, settings, cancel: threading.Event, log):
    """Return using site-validated waypoints, with no automatic fault recovery."""
    path, speed, accel, max_current, pct = motion_plan(hardware, settings)
    bound = limits_deg(hardware)

    def checked_read():
        if cancel.is_set():
            raise RuntimeError("操作员取消回零")
        state = robot.read()
        if state["fault"]:
            raise RuntimeError(state["fault"])
        if not (state["joint_ok"] and state["sdk_joint_ok"] and state["status_ok"] and state["drivers_fresh"]
                and state["enabled"] and state["speed_rad_s"] is not None):
            raise RuntimeError("关节、状态、驱动或高速反馈无效，或驱动未使能")
        if state["ctrl_mode"] not in (0, 1):
            raise RuntimeError(f"当前控制模式不允许回零: {state['ctrl_mode']}")
        if state["j2_current_a"] >= max_current:
            raise RuntimeError(f"J2 电流 {state['j2_current_a']:.3f} A 达到现场阈值 {max_current:.3f} A")
        q = vector(state["q_deg"])
        require_limits(q, bound)
        if np.max(np.abs(q - vector(state["sdk_q_deg"]))) > 0.1:
            raise RuntimeError("原始 CAN 和 SDK 关节坐标不一致")
        return state, q

    state, actual = checked_read()
    if max(map(abs, state["speed_rad_s"])) > HOME_STILL_RAD_S or state["motion_status"] != 0:
        raise ValueError("机械臂未静止，无法开始回零")
    if np.max(np.abs(actual - path[0])) > 0.25:
        raise ValueError("当前姿态不在已验证路径的起始范围内（逐轴 ±0.25°）")
    points = [actual, *path]
    started = False
    peak_current = state["j2_current_a"]
    previous = actual
    try:
        for index, (a, b) in enumerate(zip(points, points[1:]), 1):
            delta = np.abs(b - a)
            duration = max(.25, np.max(1.875 * delta / speed),
                           np.sqrt(np.max(5.774 * delta / accel)))
            steps = math.ceil(duration / HOME_PERIOD)
            log(f"回零路径 {index}/{len(points)-1}, {steps * HOME_PERIOD:.2f}s")
            previous_tick = None
            for step in range(1, steps + 1):
                tick = time.monotonic()
                if previous_tick is not None and tick - previous_tick > FEEDBACK_AGE:
                    raise RuntimeError("回零控制发送间隔异常")
                previous_tick = tick
                state, current = checked_read()
                peak_current = max(peak_current, state["j2_current_a"])
                if np.max(np.abs(current - previous)) > 1:
                    raise RuntimeError("回零跟踪误差超过 1°")
                t = step / steps
                desired = a + (b - a) * (10*t**3 - 15*t**4 + 6*t**5)
                require_limits(np.round(desired, 3), bound)
                if cancel.is_set():
                    raise RuntimeError("操作员取消回零")
                started = True
                robot.command(desired, pct)
                previous = desired
                delay = HOME_PERIOD - (time.monotonic() - tick)
                if delay <= 0:
                    raise RuntimeError("回零控制周期超时")
                cancel.wait(delay)
            # Verify each waypoint with feedback before commanding the next path segment.
            deadline = time.monotonic() + 2
            while True:
                state, current = checked_read()
                peak_current = max(peak_current, state["j2_current_a"])
                if (np.max(np.abs(current - b)) <= .25 and state["motion_status"] == 0
                        and max(map(abs, state["speed_rad_s"])) <= HOME_STILL_RAD_S):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("回零路点未在时限内到达")
                cancel.wait(HOME_PERIOD)
        log(f"回零运动完成，J2 峰值 {peak_current:.3f} A，等待零位稳定校验")
    except Exception:
        if started:
            try:
                robot.stop()
            except Exception as exc:
                log(f"软件停止指令失败，请使用现场物理停止装置：{exc}")
        raise
