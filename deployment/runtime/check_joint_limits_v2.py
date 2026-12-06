import time
import json
from pathlib import Path
from piper_sdk import C_PiperInterface_V2

robot = C_PiperInterface_V2(can_name="can0")

robot.ConnectPort(piper_init=False)

results = []

try:
    for i in range(1, 7):

        print(f"\n========== Joint {i} ==========")

        before = float(
            robot.GetCurrentMotorAngleLimitMaxVel().time_stamp
        )

        robot.SearchMotorMaxAngleSpdAccLimit(
            motor_num=i,
            search_content=1
        )

        deadline = time.monotonic() + 3
        found = False

        while time.monotonic() < deadline:

            reply = robot.GetCurrentMotorAngleLimitMaxVel()
            stamp = float(reply.time_stamp)
            data = reply.current_motor_angle_limit_max_vel

            if stamp > before and int(data.motor_num) == i:

                record = {
                    "joint": i,
                    "min_deg": data.min_angle_limit / 10.0,
                    "max_deg": data.max_angle_limit / 10.0,
                    "max_speed_rad_s": data.max_joint_spd / 1000.0,
                }

                print(json.dumps(record, indent=2))

                results.append(record)
                found = True
                break

            time.sleep(0.01)

        if not found:
            print("未收到有效限位反馈")

        time.sleep(0.1)

    print("\n========== 查询汇总 ==========")

    print(json.dumps(results, indent=2))

    if len(results) == 6:
        print("六轴限位查询完成，仍需人工核对")
    else:
        print("反馈不完整，禁止据此执行运动")

    out = Path.home() / "piper_hardware_reports"
    out.mkdir(parents=True, exist_ok=True)

    path = out / "joint_limits_v2.json"

    path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print("保存位置:", path)

finally:
    robot.DisconnectPort()

print("未发送任何运动指令")
