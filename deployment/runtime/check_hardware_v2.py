"""PiPER H hardware parameter inspection. No motion commands."""

import argparse
import json
import time
from pathlib import Path
from datetime import datetime

from piper_sdk import C_PiperInterface_V2


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--can-name", default="can0")
    args = parser.parse_args()

    print("========== PiPER H 硬件参数检测 ==========")
    print("CAN接口:", args.can_name)
    print("仅查询参数，不发送运动指令")

    robot = C_PiperInterface_V2(
        can_name=args.can_name
    )

    robot.ConnectPort(piper_init=False)

    try:

        print("\n========== 查询硬件参数 ==========")

        robot.SearchAllMotorMaxAngleSpd()

        robot.SearchAllMotorMaxAccLimit()

        robot.SearchPiperFirmwareVersion()

        time.sleep(2)

        firmware = robot.GetPiperFirmwareVersion()

        angles = robot.GetAllMotorAngleLimitMaxSpd()

        acc = robot.GetAllMotorMaxAccLimit()

        status = robot.GetArmStatus()

        joints = robot.GetArmJointMsgs()

        gripper = robot.GetArmGripperMsgs()

        sdk_limits = {}

        for i in range(1, 7):

            try:
                sdk_limits[f"joint_{i}"] = str(
                    robot.GetSDKJointLimitParam(f"j{i}")
                )

            except Exception as e:

                sdk_limits[f"joint_{i}"] = str(e)

        report = {
            "time": datetime.now().isoformat(),
            "can_name": args.can_name,
            "sdk_version": str(
                robot.GetCurrentSDKVersion()
            ),
            "protocol_version": str(
                robot.GetCurrentProtocolVersion()
            ),
            "firmware_version": str(firmware),
            "hardware_angle_speed_limits": str(angles),
            "hardware_acceleration_limits": str(acc),
            "sdk_joint_limits": sdk_limits,
            "arm_status": str(status),
            "joint_feedback": str(joints),
            "gripper_feedback": str(gripper),
            "motor_enable_status":
                robot.GetArmEnableStatus(),
            "real_motion_authorized": False,
        }

        for key, value in report.items():

            print(f"\n========== {key} ==========")
            print(value)

        out = Path.home() / "piper_hardware_reports"

        out.mkdir(parents=True, exist_ok=True)

        path = out / (
            datetime.now().strftime("%Y%m%d_%H%M%S")
            + ".json"
        )

        path.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        print("\n检测报告保存至:", path)
        print("未发送机械臂运动指令")

    finally:

        robot.DisconnectPort()


if __name__ == "__main__":
    main()
