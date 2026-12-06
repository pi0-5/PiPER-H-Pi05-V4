"""PiPER H Recorder V4: manual teaching feedback recording and candidate QA.
Accepted samples and rejection events are retained; no automatic deletion.
Derived candidate labels use 50 ms interpolation without extrapolation.
Hardware and SDK coordinate consistency remain unverified.
"""

from __future__ import annotations

import argparse
import bisect
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import cv2
from quality import qualify, align50, sample_reason


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "pi05_demo_config.json"
DEFAULT_OUTPUT = ROOT / "piper-pi05-field-test-main" / "recorded_demos"
FRAME_FIELDS = [
    "frame_index", "image_file", "camera_received_monotonic_ns", "robot_sample_monotonic_ns",
    "image_state_skew_ms", "task_instruction", "subtask", "joint_positions_rad",
    "flange_pose_m_rad", "gripper_width_m", "action_mode", "action_next_joint_positions_rad",
    "action_next_flange_pose_m_rad", "action_next_gripper_width_m", "action_horizon_ms", "source_key",
]


# piper_h 关节限位（弧度），来自 pyAgxArm 的 api/constants.py。
# 注意 joint2 下限与 joint3 上限都是 0.0，这正是"缺帧零填充"会直接撞上限位的原因。
PIPER_H_JOINT_LIMITS_RAD = (
    (-2.617994, 2.617994),   # joint1: -150° ~ 150°
    (0.0, 3.141593),         # joint2: 0° ~ 180°
    (-2.967060, 0.0),        # joint3: -170° ~ 0°
    (-2.356195, 2.356195),   # joint4: -135° ~ 135°
    (-1.562070, 1.562070),   # joint5: -89.5° ~ 89.5°
    (-2.967060, 2.967060),   # joint6: -170° ~ 170°
)
# 容差约 0.57°，容纳编码器噪声与手拖顶到限位时的微小越界，避免误杀边界帧。
JOINT_LIMIT_TOLERANCE_RAD = 0.01


def read_values(feedback, expected: int, label: str) -> list[float]:
    values = getattr(feedback, "msg", None)
    if values is None or len(values) != expected:
        raise RuntimeError(f"No valid {label} feedback from the PIPER-H SDK")
    result = [float(value) for value in values]
    if not all(math.isfinite(value) for value in result):
        raise RuntimeError(f"{label} feedback contains non-finite values")
    return result


def out_of_limit_joints(joints: list[float]) -> list[str]:
    """返回超出 piper_h 限位的关节描述；全部在限位内则返回空列表。"""
    offenders = []
    for index, (low, high) in enumerate(PIPER_H_JOINT_LIMITS_RAD):
        value = joints[index]
        if value < low - JOINT_LIMIT_TOLERANCE_RAD or value > high + JOINT_LIMIT_TOLERANCE_RAD:
            offenders.append(
                f"joint{index + 1}={math.degrees(value):.1f}° "
                f"(限位 {math.degrees(low):.1f}~{math.degrees(high):.1f}°)"
            )
    return offenders


class FeedbackFreshnessGate:
    """拦截"半旧半零"的反馈帧。

    SDK 在某一组 CAN 帧缺失时会把该组保留为 0.0 并照常返回，因此必须自己
    比对每组反馈的 timestamp 是否推进：只有六轴三组与法兰位姿三组都出现
    新时间戳，这一帧才算可信。
    """

    JOINT_GROUPS = ("joint_12", "joint_34", "joint_56")
    POSE_GROUPS = ("end_pose_xy", "end_pose_zrx", "end_pose_ryrz")

    def __init__(self, robot):
        self.parser = getattr(robot, "_parser", None)
        if self.parser is None:
            raise RuntimeError(
                "pyAgxArm 内部结构变化：找不到 _parser，无法校验反馈新鲜度"
            )
        self.last: dict[str, float] = {}

    def _stamps(self, names) -> list[float] | None:
        stamps = []
        for name in names:
            group = getattr(self.parser, name, None)
            if group is None:
                return None
            stamp = getattr(group, "timestamp", None)
            if stamp is None:
                return None
            stamp = float(stamp)
            if not math.isfinite(stamp) or stamp <= 0:
                return None
            stamps.append(stamp)
        return stamps

    def check(self) -> tuple[str, str]:
        """返回 (category, detail)。category 为空字符串表示本帧可信。"""
        joint_stamps = self._stamps(self.JOINT_GROUPS)
        if joint_stamps is None:
            return ("feedback_incomplete",
                    "六轴反馈不完整（有 CAN 帧缺失，SDK 会用 0.0 顶替）")
        pose_stamps = self._stamps(self.POSE_GROUPS)
        if pose_stamps is None:
            return ("feedback_incomplete",
                    "法兰位姿反馈不完整（有 CAN 帧缺失，SDK 会用 0.0 顶替）")
        if not self.last:
            self.last.update(dict(zip(self.JOINT_GROUPS + self.POSE_GROUPS, joint_stamps + pose_stamps)))
            return "feedback_baseline", "Waiting for all groups to advance"
        for name, stamp in zip(self.JOINT_GROUPS, joint_stamps):
            previous = self.last.get(name)
            if previous is not None and stamp <= previous:
                return "feedback_stale", f"六轴 {name} 未更新（读到的是缓存旧值）"
        for name, stamp in zip(self.POSE_GROUPS, pose_stamps):
            previous = self.last.get(name)
            if previous is not None and stamp <= previous:
                return "feedback_stale", f"法兰位姿 {name} 未更新（读到的是缓存旧值）"
        self.last.update(dict(zip(self.JOINT_GROUPS, joint_stamps)))
        self.last.update(dict(zip(self.POSE_GROUPS, pose_stamps)))
        return "", ""


def wait_for_fresh_feedback(gate: FeedbackFreshnessGate, timeout: float = 5.0,
                            interval: float = 0.02) -> None:
    """阻塞直到拿到一帧完整且最新的反馈，用于建立启动基准（避免读到半零值）。"""
    deadline = time.monotonic() + timeout
    last_detail = "超时"
    while time.monotonic() < deadline:
        category, detail = gate.check()
        if not category:
            return
        last_detail = detail
        time.sleep(interval)
    raise RuntimeError(f"启动后 {timeout:.0f} 秒内未获得完整且最新的反馈：{last_detail}")


# —— 采集后样本检查的判定阈值 ——
MAX_GAP_PERIODS = 3.0            # 单个缺口超过 3 个采样周期即视为"大段缺值"，整集丢弃
MIN_QUALIFIED_FRAMES = 10        # 合格一集的最少样本数
MAX_SPIKE_FRACTION = 0.1         # 剔除尖峰占比上限，超过即判不合格
SPIKE_DEVIATION_RAD = math.radians(60.0)   # 孤立尖峰阈值：偏离前后线性插值超过该值
ACTION_HORIZON_PERIODS = 1.0     # 对齐后动作跨度固定为 1 个采样周期


def build_frame_fields(rows: list[dict]) -> list[dict]:
    """把内部样本行转成 frames.csv 的字段行，并生成 action 列。

    默认 action[t] = t+1 时刻的实测状态（next_observed_state）。若某行已被
    align_actions_to_fixed_horizon 写入固定跨度动作（_action_* 键），则优先采用，
    使动作的时间跨度恒定。以 _ 开头的内部键不会写进 csv。
    """
    fields = []
    for index, row in enumerate(rows):
        next_row = rows[index + 1] if index + 1 < len(rows) else None
        if "_action_joint_positions_rad" in row:
            action_joints = row["_action_joint_positions_rad"]
            action_flange = row["_action_flange_pose_m_rad"]
            action_gripper = row["_action_gripper_width_m"]
            action_horizon = row["_action_horizon_ms"]
        elif next_row is None:
            action_joints = action_flange = action_gripper = action_horizon = None
        else:
            action_joints = next_row["joint_positions_rad"]
            action_flange = next_row["flange_pose_m_rad"]
            action_gripper = next_row["gripper_width_m"]
            action_horizon = round(
                (next_row["camera_received_monotonic_ns"] - row["camera_received_monotonic_ns"]) / 1e6, 3
            )
        fields.append({
            **{key: value for key, value in row.items() if not key.startswith("_")},
            "action_mode": "next_observed_state",
            "action_next_joint_positions_rad": "" if action_joints is None else json.dumps(action_joints),
            "action_next_flange_pose_m_rad": "" if action_flange is None else json.dumps(action_flange),
            "action_next_gripper_width_m": "" if action_gripper is None else action_gripper,
            "action_horizon_ms": "" if action_horizon is None else action_horizon,
            "joint_positions_rad": json.dumps(row["joint_positions_rad"]),
            "flange_pose_m_rad": json.dumps(row["flange_pose_m_rad"]),
        })
    return fields


def write_frames_csv(path: Path, fields: list[dict]):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FRAME_FIELDS)
        writer.writeheader()
        writer.writerows(fields)


def load_frames(path: Path) -> list[dict]:
    """读回 frames.csv，把 JSON 字符串列还原成 list[float]。"""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        raw = list(csv.DictReader(stream))
    rows = []
    for item in raw:
        row = dict(item)
        row["frame_index"] = int(row["frame_index"])
        row["camera_received_monotonic_ns"] = int(row["camera_received_monotonic_ns"])
        row["robot_sample_monotonic_ns"] = int(row["robot_sample_monotonic_ns"])
        row["image_state_skew_ms"] = float(row["image_state_skew_ms"])
        row["gripper_width_m"] = float(row["gripper_width_m"])
        row["joint_positions_rad"] = [float(v) for v in json.loads(row["joint_positions_rad"])]
        row["flange_pose_m_rad"] = [float(v) for v in json.loads(row["flange_pose_m_rad"])]
        rows.append(row)
    return rows


def _estimate_base_period(times: list[float]) -> float:
    """估计基准采样周期。丢帧只会让间隔变长，所以取最小那一簇间隔的均值。"""
    diffs = [b - a for a, b in zip(times, times[1:]) if b > a]
    if not diffs:
        raise ValueError("时间戳没有严格递增，无法估计采样周期")
    smallest = min(diffs)
    cluster = [d for d in diffs if d <= smallest * 1.5]
    return sum(cluster) / len(cluster)


def remove_isolated_spikes(rows: list[dict]) -> tuple[list[dict], int]:
    """剔除孤立尖峰行：某关节同时远离前后两帧，而前后两帧彼此接近。"""
    if len(rows) < 3:
        return rows, 0
    keep = [True] * len(rows)
    removed = 0
    for i in range(1, len(rows) - 1):
        previous = rows[i - 1]["joint_positions_rad"]
        current = rows[i]["joint_positions_rad"]
        following = rows[i + 1]["joint_positions_rad"]
        for axis in range(len(current)):
            expected = 0.5 * (previous[axis] + following[axis])
            if (abs(current[axis] - expected) > SPIKE_DEVIATION_RAD
                    and abs(following[axis] - previous[axis]) < SPIKE_DEVIATION_RAD):
                keep[i] = False
                removed += 1
                break
    if not removed:
        return rows, 0
    return [row for row, ok in zip(rows, keep) if ok], removed


def _lerp(start: tuple, end: tuple, ratio: float) -> list[float]:
    return [round(a + (b - a) * ratio, 6) for a, b in zip(start, end)]


def align_actions_to_fixed_horizon(rows: list[dict]) -> tuple[list[dict], dict]:
    """把动作的时间跨度对齐成恒定值，返回(带动作覆盖值的行, 统计)。

    做法：真实采样点一行不增不减，只把每行的动作改写成"当前时刻 + 固定跨度"处的
    关节角，由相邻真实样本线性插值得到。这样即使录制中间丢了帧、间隔忽长忽短，
    动作跨度也恒定为 1 个基准周期，B 类问题（动作时间尺度不一致）被消除；
    同时不产生任何没有真实图像对应的新样本。
    """
    times = [row["camera_received_monotonic_ns"] / 1e9 for row in rows]
    base = _estimate_base_period(times)
    horizon = base * ACTION_HORIZON_PERIODS
    end_time = times[-1]

    stats = {
        "base_period_ms": round(base * 1000, 3),
        "horizon_ms": round(horizon * 1000, 3),
        "max_gap_ms": 0.0,
        "max_gap_periods": 0.0,
        "gaps_over_limit": 0,
        "actions_across_large_gap": 0,
    }
    for a, b in zip(times, times[1:]):
        step = b - a
        stats["max_gap_periods"] = max(stats["max_gap_periods"], step / base)
        stats["max_gap_ms"] = max(stats["max_gap_ms"], step * 1000)
        if step / base > MAX_GAP_PERIODS:
            stats["gaps_over_limit"] += 1
    stats["max_gap_ms"] = round(stats["max_gap_ms"], 3)
    stats["max_gap_periods"] = round(stats["max_gap_periods"], 2)

    joint_samples = [row["joint_positions_rad"] for row in rows]
    flange_samples = [row["flange_pose_m_rad"] for row in rows]
    gripper_samples = [row["gripper_width_m"] for row in rows]

    for i, row in enumerate(rows):
        target = times[i] + horizon
        if target >= end_time:
            continue    # 末尾没有足够的后续数据，保持原约定（该行动作为空）
        j = bisect.bisect_right(times, target) - 1
        if j < 0 or j + 1 >= len(rows):
            continue
        span = times[j + 1] - times[j]
        if span / base > MAX_GAP_PERIODS:
            stats["actions_across_large_gap"] += 1
        ratio = (target - times[j]) / span if span > 0 else 0.0
        row["_action_joint_positions_rad"] = _lerp(joint_samples[j], joint_samples[j + 1], ratio)
        row["_action_flange_pose_m_rad"] = _lerp(flange_samples[j], flange_samples[j + 1], ratio)
        row["_action_gripper_width_m"] = round(
            gripper_samples[j] + (gripper_samples[j + 1] - gripper_samples[j]) * ratio, 6
        )
        row["_action_horizon_ms"] = round((target - times[i]) * 1000, 3)
    return rows, stats


def check_and_finalize_episode(episode_dir: Path) -> dict:
    meta_path = episode_dir / "episode.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rows = load_frames(episode_dir / "frames.csv")
    report = qualify(rows, meta["outcome"], meta["instruction"], meta.get("rejected_frames", 0))
    if report["qualified"]:
        write_frames_csv(episode_dir / "frames_aligned.csv", build_frame_fields(align50(rows)))
        report["action_horizon_ms"] = 50
        report["training_ready_file"] = None
        report["candidate_file"] = "frames_aligned.csv"
    meta["validation"] = report
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def review_episode(episode_dir: Path, output_dir: Path) -> bool:
    report = check_and_finalize_episode(episode_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("Raw episode preserved:", episode_dir)
    return report["qualified"]


def active_error_fields(error_status) -> list[str]:
    if error_status is None:
        return []
    return [name for name, value in vars(error_status).items() if isinstance(value, bool) and value]


def read_gripper_width(effector) -> float:
    feedback = effector.get_gripper_status()
    message = getattr(feedback, "msg", None)
    if message is None:
        raise RuntimeError("No valid gripper feedback from the PIPER-H SDK")
    mode = getattr(message, "mode", None)
    if mode != "width":
        raise RuntimeError(f"Gripper feedback is not in width mode: {mode!r}")
    width = float(message.value)
    if not math.isfinite(width):
        raise RuntimeError("Gripper width feedback is not finite")
    return width


def load_robot_sdk():
    try:
        from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config
    except ModuleNotFoundError as exc:
        python = sys.executable
        raise RuntimeError(
            "当前Python缺少厂家SDK pyAgxArm。请使用同一个解释器，按照厂家仓库的说明安装：\n"
            "  https://github.com/agilexrobotics/pyAgxArm\n"
            f"当前解释器：{python}"
        ) from exc
    return AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config


def resolve_firmware(configured, firmware_enum):
    if configured is None or str(configured).strip().lower() == "default":
        return firmware_enum.DEFAULT
    if not isinstance(configured, str):
        return configured
    member_name = configured.strip().upper()
    if hasattr(firmware_enum, member_name):
        return getattr(firmware_enum, member_name)
    raise ValueError(
        f"不认识robot.firmware={configured!r}；请使用default，"
        "或填写当前pyAgxArm中PiperFW已有的成员名"
    )


def camera_backend(name: str) -> int:
    backends = {
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
        "any": cv2.CAP_ANY,
    }
    try:
        return backends[name.strip().lower()]
    except KeyError as exc:
        raise ValueError(f"camera.backend必须是{sorted(backends)}之一") from exc


def open_rgb_camera(config: dict, index_override: int | None = None):
    camera = config["camera"]
    index = int(camera["index"] if index_override is None else index_override)
    backend = camera_backend(str(camera.get("backend", "dshow")))
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"无法打开相机编号 {index}。先运行 --list-cameras，"
            "再用 --camera-index 指定DaBai RGB相机。"
        )
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(camera["width"]))
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(camera["height"]))
    capture.set(cv2.CAP_PROP_FPS, int(camera["fps"]))
    image = None
    ok = False
    for _ in range(int(camera.get("warmup_frames", 5))):
        ok, image = capture.read()
    requested_size = [int(camera["width"]), int(camera["height"])]
    actual_size = None if image is None else [image.shape[1], image.shape[0]]
    if not ok or image is None:
        capture.release()
        raise RuntimeError(f"相机编号 {index} 已打开，但读取RGB画面失败")
    if actual_size != requested_size and camera.get("strict_size", True):
        capture.release()
        raise RuntimeError(f"请求DaBai RGB尺寸 {requested_size}，实际得到 {actual_size}")
    print(f"Camera {index}: {actual_size[0]}x{actual_size[1]} via {camera.get('backend', 'dshow')}")
    return capture


def list_cameras(config: dict, max_index: int):
    backend = camera_backend(str(config["camera"].get("backend", "dshow")))
    found = []
    for index in range(max_index + 1):
        capture = cv2.VideoCapture(index, backend)
        try:
            if not capture.isOpened():
                continue
            ok, image = capture.read()
            if ok and image is not None:
                found.append((index, image.shape[1], image.shape[0]))
        finally:
            capture.release()
    if not found:
        print("没有发现可读取的相机。请关闭OrbbecViewer等占用相机的软件后重试。")
        return
    print("可读取的相机：")
    for index, width, height in found:
        print(f"  index={index}: {width}x{height}")


def validate_config(config: dict):
    for section in ("camera", "robot", "gripper", "recording"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"配置缺少对象：{section}")
    camera = config["camera"]
    for key in ("index", "width", "height", "fps"):
        if key not in camera:
            raise ValueError(f"camera缺少字段：{key}")
    if int(camera["width"]) <= 0 or int(camera["height"]) <= 0 or int(camera["fps"]) <= 0:
        raise ValueError("相机width/height/fps必须为正数")
    subtasks = config["recording"].get("subtasks")
    if not isinstance(subtasks, list) or len(subtasks) != 3 or not all(map(str, subtasks)):
        raise ValueError("recording.subtasks必须包含3个非空标签，分别对应按键4、5、6")
    quality = int(config["recording"].get("jpeg_quality", 90))
    if not 40 <= quality <= 100:
        raise ValueError("recording.jpeg_quality必须在40到100之间")
    if not config["gripper"].get("feedback_enabled", False):
        raise ValueError("gripper.feedback_enabled必须为true，才能连续记录人工示教夹爪开合度")
    if config["gripper"].get("control_mode") != "manual_teaching":
        raise ValueError("gripper.control_mode必须为manual_teaching")


def resolve_output(config_path: Path, config: dict, override: Path | None) -> Path:
    if override is not None:
        return override.expanduser().resolve()
    configured = os.path.expandvars(str(config["recording"].get("output_dir", DEFAULT_OUTPUT)))
    path = Path(configured).expanduser()
    return path.resolve() if path.is_absolute() else (config_path.parent / path).resolve()


class EpisodeWriter:
    def __init__(self, episode_dir: Path, instruction: str, config: dict):
        self.episode_dir = episode_dir
        self.image_dir = episode_dir / "rgb"
        self.image_dir.mkdir(parents=True, exist_ok=False)
        self.instruction = instruction
        self.config = config
        self.rows: list[dict] = []
        self.rejects: dict[str, int] = {}
        self.started_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        self.start_monotonic_ns = time.monotonic_ns()
        self.events_path = episode_dir / "events.jsonl"
        self.event_file = self.events_path.open("w", encoding="utf-8")
        self.last_flush = time.monotonic()

    def event(self, kind: str, payload: dict):
        row = {"monotonic_ns": time.monotonic_ns(), "kind": kind, **payload}
        self.event_file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.event_file.flush()

    def frame(self, image, camera_ns: int, robot_ns: int, joints: list[float], flange_pose: list[float],
              gripper_width: float, subtask: str, source_key: str):
        index = len(self.rows)
        filename = f"{index:06d}.jpg"
        encoded_ok, encoded = cv2.imencode(
            ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(self.config["recording"]["jpeg_quality"])]
        )
        if not encoded_ok:
            raise RuntimeError("Could not encode RGB frame")
        (self.image_dir / filename).write_bytes(encoded.tobytes())
        self.rows.append({
            "frame_index": index,
            "image_file": f"rgb/{filename}",
            "camera_received_monotonic_ns": camera_ns,
            "robot_sample_monotonic_ns": robot_ns,
            "image_state_skew_ms": round((robot_ns - camera_ns) / 1e6, 3),
            "task_instruction": self.instruction,
            "subtask": subtask,
            "joint_positions_rad": joints,
            "flange_pose_m_rad": flange_pose,
            "gripper_width_m": gripper_width,
            "source_key": source_key,
        })
        if time.monotonic() - self.last_flush >= 1.0:
            self.event_file.flush()
            self.last_flush = time.monotonic()

    def close(self, outcome: str, config: dict):
        self.event_file.flush()
        self.event_file.close()
        write_frames_csv(self.episode_dir / "frames.csv", build_frame_fields(self.rows))
        metadata = {
            "format": "pi05_manual_teaching_v4_candidate",
            "source_recorder": "7b6c8375e2472d6d590b82d87ea3ef75daf2fa16",
            "sdk_coordinate_verified": False,
            "feedback_absolute_age_verified": False,
            "raw_file_note": "Accepted SDK samples only; rejected sample details in events.jsonl",
            "gripper_freshness_verified": False,
            "recording_config": config,
            "started_at_utc": self.started_at,
            "ended_at_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "duration_s": round((time.monotonic_ns() - self.start_monotonic_ns) / 1e9, 3),
            "instruction": self.instruction,
            "outcome": outcome,
            "frame_count": len(self.rows),
            "image_width": int(config["camera"]["width"]),
            "image_height": int(config["camera"]["height"]),
            "image_color_order": "OpenCV BGR array encoded as standard JPEG",
            "state_fields": ["joint_positions_rad", "flange_pose_m_rad", "gripper_width_m"],
            "action_fields": [
                "action_next_joint_positions_rad", "action_next_flange_pose_m_rad",
                "action_next_gripper_width_m",
            ],
            "action_note": "Each sample combines six joint angles and the manually taught gripper width under one subtask label. Actions are the next observed state, not commanded servo data.",
            "camera_requested_fps": int(config["camera"]["fps"]),
            "rejected_frames": sum(self.rejects.values()),
            "rejected_frame_reasons": dict(self.rejects),
            "sample_validation": (
                "仅当六轴三组(joint_12/34/56)与法兰位姿三组(end_pose_*)反馈均为最新"
                "（timestamp 推进、无 CAN 帧缺失）且六轴在 piper_h 限位内时，该帧才写入"
            ),
        }
        (self.episode_dir / "episode.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )


def next_episode_index(output_dir: Path) -> int:
    existing = []
    if output_dir.exists():
        for folder in output_dir.glob("episode_*"):
            try:
                existing.append(int(folder.name.split("_")[-1]))
            except ValueError:
                continue
    return max(existing, default=0) + 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--camera-index", type=int, help="临时覆盖配置中的Windows相机编号")
    parser.add_argument("--list-cameras", action="store_true", help="扫描可读取的相机后退出，不连接机械臂")
    parser.add_argument("--max-camera-index", type=int, default=8)
    parser.add_argument("--check-only", action="store_true", help="检查配置、相机和SDK后退出，不连接机械臂")
    args = parser.parse_args()
    config_path = args.config.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"找不到配置文件：{config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    if args.list_cameras:
        list_cameras(config, args.max_camera_index)
        return 0
    output_dir = resolve_output(config_path, config, args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = open_rgb_camera(config, args.camera_index)
    try:
        AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config = load_robot_sdk()
        if args.check_only:
            print("Configuration: OK")
            print("Camera: OK")
            print("pyAgxArm import: OK")
            print("Output directory:", output_dir)
            print("No robot connection was attempted.")
            capture.release()
            return 0
    except Exception:
        capture.release()
        raise
    robot = None
    effector = None
    episode = None
    subtask = "observe"
    last_key_name = ""
    robot_cfg = config["robot"]
    gripper_cfg = config["gripper"]
    labels = config["recording"]["subtasks"]
    window = "PIPER-H physical teaching | S start, E success, F fail, Q quit"

    try:
        robot_config = create_agx_arm_config(
            robot=ArmModel.PIPER_H,
            firmeware_version=resolve_firmware(robot_cfg.get("firmware"), PiperFW),
            interface=robot_cfg.get("can_interface", "agx_cando"),
            channel=str(robot_cfg.get("can_channel", "0")),
        )
        print("Connecting to PIPER-H for feedback only. Close ArmRobotUA and OrbbecViewer first.")
        robot = AgxArmFactory.create_arm(robot_config)
        robot.connect()
        gate = FeedbackFreshnessGate(robot)
        wait_for_fresh_feedback(gate)
        current_pose = read_values(robot.get_flange_pose(), 6, "flange pose")
        current_joints = read_values(robot.get_joint_angles(), 6, "joint angle")
        print("Initial flange pose [m, rad]:", current_pose)
        print("Initial joint angles [rad]:", current_joints)
        initial_offenders = out_of_limit_joints(current_joints)
        if initial_offenders:
            print("WARNING: 启动姿态已有关节超出 piper_h 限位：", "; ".join(initial_offenders))
        print("No arm or gripper motion command is issued by this program.")

        effector = robot.init_effector(gripper_cfg.get("effector_type", "agx_gripper"))
        deadline = time.monotonic() + 3.0
        while True:
            try:
                initial_gripper_width = read_gripper_width(effector)
                break
            except RuntimeError as error:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Could not obtain gripper width feedback within 3 seconds") from error
                time.sleep(0.05)
        print("Initial manually taught gripper width [m]:", initial_gripper_width)

        print("Use the PIPER-H physical teaching button to enable hand-guiding as described by the robot manual.")
        print("Move both the arm and gripper with the physical manual teaching controls.")
        print("Keys 4-6 assign one shared label to arm motion and gripper opening/closing.")
        cv2.namedWindow(window)

        consecutive_rejects = 0
        while True:
            ok, image = capture.read()
            camera_ns = time.monotonic_ns()
            if not ok or image is None:
                raise RuntimeError("RGB camera read failed")

            joints = None
            flange_pose = None
            gripper_width = None
            reject_category = ""
            reject_detail = ""
            try:
                joints = read_values(robot.get_joint_angles(), 6, "joint angle")
                flange_pose = read_values(robot.get_flange_pose(), 6, "flange pose")
                gripper_width = read_gripper_width(effector)
            except RuntimeError as error:
                reject_category, reject_detail = "feedback_unavailable", str(error)
            else:
                reject_category, reject_detail = gate.check()
                if not reject_category:
                    offenders = out_of_limit_joints(joints)
                    if offenders:
                        reject_category = "joint_out_of_limit"
                        reject_detail = "; ".join(offenders)
            robot_ns = time.monotonic_ns()
            if not reject_category:
                reject_category = sample_reason(joints, gripper_width)
                reject_detail = reject_category
                if not reject_category and (robot_ns-camera_ns)>50_000_000:
                    reject_category = reject_detail = "image_state_skew"
                if image.shape[:2] != (int(config["camera"]["height"]), int(config["camera"]["width"])):
                    reject_category = reject_detail = "image_size_mismatch"
            status = robot.get_arm_status()
            status_msg = getattr(status, "msg", None)
            motion_status = getattr(status_msg, "motion_status", None)
            err_status = getattr(status_msg, "err_status", None)
            active_errors = active_error_fields(err_status)
            if active_errors:
                raise RuntimeError(f"PIPER-H reported active error flags: {', '.join(active_errors)}")

            shown = image.copy()
            mode_text = "RECORDING" if episode is not None else "READY | use physical teaching button"
            cv2.putText(shown, f"{mode_text} | subtask: {subtask} | motion: {motion_status}", (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            gripper_text = "n/a" if gripper_width is None else f"{gripper_width * 1000:.1f} mm"
            cv2.putText(shown, f"manual gripper width: {gripper_text}", (12, 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            sample_text = "sample: OK" if not reject_category else f"sample: SKIP ({reject_category})"
            sample_color = (0, 255, 0) if not reject_category else (0, 0, 255)
            cv2.putText(shown, sample_text, (12, 76),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, sample_color, 1)
            cv2.putText(shown, "S start | E success | F fail | Q quit | 4-6 shared arm/gripper label", (12, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            cv2.imshow(window, shown)

            if episode is not None:
                if reject_category:
                    episode.rejects[reject_category] = episode.rejects.get(reject_category, 0) + 1
                    episode.event("rejected_sample", {"reason": reject_category, "detail": reject_detail, "joints": joints, "gripper_m": gripper_width, "subtask": subtask})
                    consecutive_rejects += 1
                    if consecutive_rejects % 30 == 0:
                        print(f"Skip {consecutive_rejects} frames: {reject_detail}")
                    if consecutive_rejects >= 90:
                        raise RuntimeError(
                            f"连续 {consecutive_rejects} 帧无法通过校验，录制中止。最后原因：{reject_detail}"
                        )
                else:
                    consecutive_rejects = 0
                    episode.event("feedback_progress", {"frame_index": len(episode.rows), "sdk_group_stamps": dict(gate.last), "gripper_freshness_verified": False})
                    episode.frame(image, camera_ns, robot_ns, joints, flange_pose,
                                  gripper_width, subtask, last_key_name)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                if episode is not None:
                    episode.event("episode_end", {"outcome": "aborted"})
                    episode.close("aborted", config)
                    episode = None
                break

            if key == ord("s"):
                if episode is not None:
                    print("End the current episode with E (success) or F (failure) first")
                    continue
                if reject_category:
                    print(f"当前反馈未通过校验（{reject_category}：{reject_detail}），无法开始录制")
                    continue
                instruction = input("Enter the language task instruction for this episode: ").strip()
                if instruction not in ("red", "blue"):
                    print("Instruction must be red or blue")
                    continue
                index = next_episode_index(output_dir)
                episode_dir = output_dir / f"episode_{index:06d}"
                episode = EpisodeWriter(episode_dir, instruction, config)
                subtask = "observe"
                last_key_name = "episode_start"
                episode.event("episode_start", {
                    "instruction": instruction,
                    "initial_flange_pose_m_rad": flange_pose,
                    "initial_joint_positions_rad": joints,
                    "initial_gripper_width_m": gripper_width,
                })
                print("Recording", episode_dir.name, "instruction:", instruction)
                continue

            if key in (ord("e"), ord("f")):
                if episode is None:
                    print("No active episode")
                    continue
                outcome = "success" if key == ord("e") else "failure"
                episode.event("episode_end", {"outcome": outcome})
                episode.close(outcome, config)
                print(f"Saved {episode.episode_dir.name}: {outcome}, {len(episode.rows)} synchronized samples, "
                      f"rejected {sum(episode.rejects.values())} frames")
                if episode.rejects:
                    print("  rejected reasons:", dict(episode.rejects))
                review_episode(episode.episode_dir, output_dir)
                episode = None
                subtask = "observe"
                last_key_name = "episode_end_" + outcome
                continue

            if ord("4") <= key <= ord("6"):
                phase_index = key - ord("4")
                subtask = labels[phase_index]
                last_key_name = f"subtask_{phase_index + 1}"
                if episode is not None:
                    episode.event("subtask", {"label": subtask})
                print("Subtask:", subtask)
                continue

        return 0
    finally:
        if episode is not None and not episode.event_file.closed:
            episode.close("aborted", config)
        if capture is not None:
            capture.release()
        cv2.destroyAllWindows()
        if robot is not None:
            try:
                robot.disconnect()
            except Exception as error:
                print("SDK disconnect warning:", error, file=sys.stderr)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit("Recording interrupted")
    except Exception as error:
        raise SystemExit(f"Demo recorder stopped: {error}")
