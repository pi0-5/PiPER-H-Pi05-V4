from pathlib import Path
from PIL import Image
import numpy as np
import json

from pi05_real_v2 import (
    connect,
    pack_observation,
    predict,
    audit,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "test_data/deploy_test"
OUT = ROOT / "results/deploy_test"

OUT.mkdir(parents=True, exist_ok=True)

limits = np.array([
    [-150, 150],
    [0, 180],
    [-170, 0],
    [-100, 100],
    [-70, 70],
    [-120, 120],
])

client = connect()
print("远程服务器连接成功")

records = []

for task in ["red", "blue"]:
    for k in range(4):

        image = np.asarray(
            Image.open(
                DATA / f"{task}_{k}.png"
            ).convert("RGB")
        )

        state = np.load(
            DATA / f"{task}_{k}_state.npy"
        )

        obs = pack_observation(image, state, task)

        actions, latency = predict(client, obs)
        report = audit(actions, state)

        angles = np.degrees(actions[:, :6])

        violations = int((
            (angles < limits[:, 0])
            | (angles > limits[:, 1])
        ).sum())

        print(f"\n========== {task}_{k} ==========")
        print("原始图像:", image.shape)
        print("延迟(ms):", round(latency, 2))
        print("当前关节(deg):",
              np.round(np.degrees(state[:6]), 3))
        print("预测关节(deg):",
              np.round(angles[0], 3))
        print("当前夹爪(mm):",
              round(float(state[6] * 1000), 3))
        print("预测夹爪(mm):",
              round(float(actions[0, 6] * 1000), 3))
        print("最大单步变化(deg):",
              report["max_first_delta_deg"])
        print("关节超限数:", violations)
        print("负数夹爪预测数:",
              report["negative_gripper_count"])

        np.savez_compressed(
            OUT / f"{task}_{k}.npz",
            state=state,
            actions=actions
        )

        records.append({
            "task": task,
            "sample": k,
            "latency_ms": latency,
            "joint_limit_violations": violations,
            **report,
        })

(OUT / "summary.json").write_text(
    json.dumps(records, indent=2),
    encoding="utf-8"
)

print("\n========== 总体结果 ==========")
print("成功推理次数:", len(records))
print("平均延迟(ms):", np.mean([
    r["latency_ms"] for r in records
]))
print("最大延迟(ms):", max(
    r["latency_ms"] for r in records
))
print("关节超限总数:", sum(
    r["joint_limit_violations"] for r in records
))
print("负数夹爪预测总数:", sum(
    r["negative_gripper_count"] for r in records
))
print("结果保存至:", OUT)
print("真实验证数据测试完成")
print("未发送任何机械臂运动指令")
