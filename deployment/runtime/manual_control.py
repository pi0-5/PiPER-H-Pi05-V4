import numpy as np
import time
from piper_sdk import C_PiperInterface_V2

# 硬件与SDK限位的保守交集
LIMITS = np.array([
    [-149.99, 149.99],
    [0, 179.9],
    [-169.99, 0],
    [-99.98, 99.98],
    [-69.9, 69.9],
    [-119.99, 119.99],
])

robot = C_PiperInterface_V2(
    can_name="can0",
    start_sdk_joint_limit=True,
    start_sdk_gripper_limit=True,
)

robot.ConnectPort(piper_init=False)


def read_joints():
    deadline = time.monotonic() + 3
    before = robot.GetArmJointMsgs().time_stamp

    while time.monotonic() < deadline:
        msg = robot.GetArmJointMsgs()

        if msg.Hz > 0 and msg.time_stamp > before:
            q = np.array([
                getattr(msg.joint_state, f"joint_{i}")
                for i in range(1, 7)
            ], dtype=float) / 1000

            if np.isfinite(q).all():
                return q

        time.sleep(0.02)

    raise RuntimeError("没有收到有效的新关节反馈")


try:
    while True:
        current = read_joints()

        print("\n========== PiPER H 手动控制预览 ==========")

        for i, q in enumerate(current):
            print(f"J{i+1}: {q:.3f}°")

        print("\n1~6：选择关节")
        print("Q：退出")

        cmd = input("请选择：").strip().lower()

        if cmd == "q":
            break

        if cmd not in ("1", "2", "3", "4", "5", "6"):
            print("输入无效")
            continue

        idx = int(cmd) - 1

        try:
            delta = float(input("输入相对调整角度（°）："))
        except ValueError:
            print("请输入数字")
            continue

        if not np.isfinite(delta) or abs(delta) > 1.0:
            print("拒绝：单次预览调整不得超过1°")
            continue

        target = current.copy()
        target[idx] += delta

        if np.any(target < LIMITS[:, 0]) or \
           np.any(target > LIMITS[:, 1]):
            print("拒绝：目标姿态超出关节限位")
            continue

        sdk_target = np.rint(target * 1000).astype(int)

        print("\n当前角度：", current)
        print("目标角度：", target)
        print("SDK整数目标：", sdk_target)
        print("限位检查通过")
        print("DRY RUN：没有发送运动指令")

finally:
    robot.DisconnectPort()

print("程序已退出")
