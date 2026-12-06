import time
import numpy as np
from pathlib import Path

from openpi.training import config
from openpi.policies import policy_config
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

CHECKPOINT = Path(
    "checkpoints/pi05_piper_real_v2/"
    "piper_real_v2_bs8_10000/9999"
).resolve()

print("========== 加载模型 ==========")

assert (CHECKPOINT / "commit_success.txt").exists()

cfg = config.get_config("pi05_piper_real_v2")

policy = policy_config.create_trained_policy(
    cfg,
    CHECKPOINT,
)

print("模型加载成功")

print("\n========== 加载独立验证集 ==========")

dataset = LeRobotDataset(
    "zhiku/piper_real_red_blue_val_v2"
)

print("验证集帧数:", len(dataset))

for index in [100, 200, 300]:

    sample = dataset[index]

    state = np.asarray(
        sample["state"],
        dtype=np.float32
    )

    image = np.asarray(sample["wrist_image"])

    prompt = sample["task"]

    observation = {
        "observation/state": state,
        "observation/wrist_image": image,
        "prompt": prompt,
    }

    print("\n========== 推理样本", index, "==========")
    print("任务:", prompt)
    print("State:", state)
    print("图像尺寸:", image.shape)

    start = time.perf_counter()

    result = policy.infer(observation)

    actions = np.asarray(result["actions"])

    elapsed = time.perf_counter() - start

    print("输出动作尺寸:", actions.shape)
    print("推理耗时(s):", round(elapsed, 4))

    assert actions.shape == (20, 7)
    assert np.isfinite(actions).all()

    target = np.asarray(sample["actions"])

    print("预测第一个动作:", actions[0])
    print("真实第一个动作:", target)

    joint_error = np.abs(
        actions[0, :6] - target[:6]
    )

    gripper_error = abs(
        actions[0, 6] - target[6]
    )

    print("六轴关节绝对误差(rad):", joint_error)
    print("六轴关节平均误差(deg):",
          np.degrees(joint_error).mean())

    print("夹爪宽度误差(mm):",
          gripper_error * 1000)

    print("预测夹爪最小宽度(m):",
          actions[:, 6].min())

    print("预测夹爪最大宽度(m):",
          actions[:, 6].max())

print("\n========== 离线推理测试完成 ==========")
