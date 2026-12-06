"""PiPER H + Pi0.5 V2 real hardware dry run."""

import argparse
import json
import time
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

from pi05_real_v2 import (
    connect,
    make_state,
    pack_observation,
    predict,
    audit,
)

SDK_LIMITS_DEG = np.array([
    [-150, 150],
    [0, 180],
    [-170, 0],
    [-100, 100],
    [-70, 70],
    [-120, 120],
], dtype=np.float64)


class RobotReader:

    def __init__(self, can_name):
        from piper_sdk import C_PiperInterface_V2

        self.robot = C_PiperInterface_V2(
            can_name=can_name,
            start_sdk_joint_limit=True,
            start_sdk_gripper_limit=True,
        )

        self.robot.ConnectPort(piper_init=False)

        self.last_timestamps = None

    def read(self, timeout=5.0):

        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:

            joints = self.robot.GetArmJointMsgs()
            grip = self.robot.GetArmGripperMsgs()
            status = self.robot.GetArmStatus()

            stamps = (
                float(joints.time_stamp),
                float(grip.time_stamp),
                float(status.time_stamp),
            )

            valid = (
                all(np.isfinite(stamps))
                and min(stamps) > 0
                and joints.Hz > 0
                and grip.Hz > 0
                and status.Hz > 0
            )

            fresh = (
                self.last_timestamps is None
                or all(
                    a > b for a, b in zip(
                        stamps, self.last_timestamps
                    )
                )
            )

            if valid and fresh:

                raw = np.array([
                    getattr(
                        joints.joint_state,
                        f"joint_{i}"
                    )
                    for i in range(1, 7)
                ])

                q = np.radians(raw / 1000.0)

                g = (
                    float(
                        grip.gripper_state.grippers_angle
                    ) * 1e-6
                )

                state = make_state(q, g)

                self.last_timestamps = stamps

                return state, {
                    "joint_feedback_hz": float(joints.Hz),
                    "gripper_feedback_hz": float(grip.Hz),
                    "raw_gripper_m": g,
                    "arm_status": str(status.arm_status),
                    "feedback_timestamps": list(stamps),
                }

            time.sleep(0.02)

        raise TimeoutError("未收到更新的完整机械臂反馈")

    def close(self):
        self.robot.DisconnectPort()


def open_camera(index):

    cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"无法打开摄像头 {index}"
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return cap


def read_camera(cap):

    ok, frame = cap.read()

    if not ok or frame is None:
        raise RuntimeError("摄像头读取失败")

    if frame.shape[:2] != (480, 640):
        raise RuntimeError(
            f"摄像头实际分辨率不符合训练要求: "
            f"{frame.shape}"
        )

    return cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )


def inspect_actions(actions, state):

    report = audit(actions, state)

    angles = np.degrees(actions[:, :6])

    violations = (
        (angles < SDK_LIMITS_DEG[:, 0])
        | (angles > SDK_LIMITS_DEG[:, 1])
    )

    report["sdk_joint_limit_violations"] = int(
        violations.sum()
    )

    report["first_joint_sdk_preview"] = np.rint(
        angles[0] * 1000
    ).astype(int).tolist()

    report["first_gripper_sdk_raw_preview"] = int(
        round(actions[0, 6] * 1e6)
    )

    report["real_motion_authorized"] = False

    return report


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--task",
        choices=["red", "blue"],
        default="red"
    )

    p.add_argument(
        "--camera-mode",
        choices=["wrist_only", "dual"],
        default="wrist_only"
    )

    p.add_argument("--wrist-camera", type=int, default=0)
    p.add_argument("--top-camera", type=int, default=1)
    p.add_argument("--can-name", default="can0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--frames", type=int, default=20)
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--mock", action="store_true")

    args = p.parse_args()

    if not 1 <= args.frames <= 500:
        p.error("frames must be 1~500")

    if not 0.1 <= args.fps <= 10:
        p.error("fps must be 0.1~10")

    if (
        args.camera_mode == "dual"
        and args.wrist_camera == args.top_camera
    ):
        p.error("两路摄像头不能使用同一设备")

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output = (
        Path.home()
        / "piper_real_v2_tests"
        / stamp
    )

    output.mkdir(parents=True, exist_ok=True)

    print("PiPER H V2 DRY RUN")
    print("任务:", args.task)
    print("摄像头模式:", args.camera_mode)
    print("保存目录:", output)
    print("禁止发送真实运动指令")

    client = connect(args.host, args.port)

    robot = None
    wrist_cap = None
    top_cap = None

    try:

        if not args.mock:

            robot = RobotReader(args.can_name)

            wrist_cap = open_camera(
                args.wrist_camera
            )

            if args.camera_mode == "dual":
                top_cap = open_camera(
                    args.top_camera
                )

        for i in range(args.frames):

            begin = time.monotonic()

            if args.mock:

                state = make_state(
                    np.zeros(6),
                    0.0
                )

                wrist = np.zeros(
                    (480, 640, 3),
                    dtype=np.uint8
                )

                top = (
                    wrist.copy()
                    if args.camera_mode == "dual"
                    else None
                )

                feedback = {"source": "mock"}

            else:

                wrist = read_camera(wrist_cap)

                top = (
                    read_camera(top_cap)
                    if top_cap is not None
                    else None
                )

                state, feedback = robot.read()

            observation = pack_observation(
                wrist,
                state,
                args.task,
                camera_mode=args.camera_mode,
                top_rgb=top
            )

            actions, latency = predict(
                client,
                observation
            )

            report = inspect_actions(
                actions,
                state
            )

            folder = output / f"frame_{i:04d}"
            folder.mkdir()

            cv2.imwrite(
                str(folder / "wrist.png"),
                cv2.cvtColor(
                    wrist,
                    cv2.COLOR_RGB2BGR
                )
            )

            if top is not None:
                cv2.imwrite(
                    str(folder / "top.png"),
                    cv2.cvtColor(
                        top,
                        cv2.COLOR_RGB2BGR
                    )
                )

            np.savez_compressed(
                folder / "prediction.npz",
                state=state,
                actions=actions,
                wrist_image=observation[
                    "observation/wrist_image"
                ],
            )

            record = {
                "task": args.task,
                "camera_mode": args.camera_mode,
                "mock": args.mock,
                "state": state.tolist(),
                "first_action": actions[0].tolist(),
                "latency_ms": latency,
                "feedback": feedback,
                "audit": report,
                "sends_robot_motion_commands": False,
            }

            (folder / "report.json").write_text(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    indent=2
                ),
                encoding="utf-8"
            )

            print(
                f"[{i+1}/{args.frames}] "
                f"latency={latency:.1f}ms "
                f"joint_delta="
                f"{report['max_first_delta_deg']:.3f}deg "
                f"limit_violations="
                f"{report['sdk_joint_limit_violations']} "
                f"negative_gripper="
                f"{report['negative_gripper_count']}",
                flush=True
            )

            time.sleep(max(
                0,
                1 / args.fps
                - (time.monotonic() - begin)
            ))

    finally:

        if wrist_cap is not None:
            wrist_cap.release()

        if top_cap is not None:
            top_cap.release()

        if robot is not None:
            robot.close()

    print("DRY RUN完成")
    print("未发送运动指令")
    print("结果:", output)


if __name__ == "__main__":
    main()
