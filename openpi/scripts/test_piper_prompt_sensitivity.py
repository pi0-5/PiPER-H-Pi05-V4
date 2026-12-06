import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from openpi.training import config
from openpi.policies import policy_config
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


CHECKPOINT = Path(
    "checkpoints/pi05_piper_real_v2/"
    "piper_real_v2_bs8_10000/9999"
).resolve()

OUTPUT = Path(
    "results/piper_real_v2/prompt_sensitivity"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

cfg = config.get_config("pi05_piper_real_v2")

HORIZON = cfg.model.action_horizon
ACTION_DIM = cfg.model.action_dim

print("模型动作预测步数:", HORIZON)
print("模型内部动作维度:", ACTION_DIM)

print("========== 加载模型 ==========")

policy = policy_config.create_trained_policy(
    cfg,
    CHECKPOINT
)

print("========== 加载验证集 ==========")

dataset = LeRobotDataset(
    "zhiku/piper_real_red_blue_val_v2"
)

starts = np.asarray(
    dataset.episode_data_index["from"]
)

ends = np.asarray(
    dataset.episode_data_index["to"]
)

all_actions = np.asarray(
    dataset.hf_dataset["actions"],
    dtype=np.float32
)

rng = np.random.default_rng(42)

records = []


def predict(sample, prompt, noise):

    observation = {
        "observation/state": np.asarray(
            sample["state"],
            dtype=np.float32
        ),
        "observation/wrist_image": np.asarray(
            sample["wrist_image"]
        ),
        "prompt": prompt,
    }

    result = policy.infer(
        observation,
        noise=noise.copy()
    )

    actions = np.asarray(result["actions"])

    assert actions.shape == (HORIZON, 7)
    assert np.isfinite(actions).all()

    return actions


for ep, (start, end) in enumerate(
    zip(starts, ends)
):

    start = int(start)
    end = int(end)

    length = end - start

    correct_errors = []
    wrong_errors = []

    joint_differences = []
    gripper_differences = []

    task = str(dataset[start]["task"])

    assert task in ("red", "blue"), task

    wrong_task = (
        "blue" if task == "red" else "red"
    )

    print(
        f"\n========== 轨迹 {ep+1}/{len(starts)} =========="
    )

    print("真实任务:", task)

    # 在轨迹前期选择5个不同位置
    for fraction in [
        0.02, 0.05, 0.10, 0.15, 0.20
    ]:

        index = min(
            start + int(length * fraction),
            end - HORIZON
        )

        sample = dataset[index]

        truth = all_actions[
            index:index + HORIZON
        ]

        # 每个观测重复3次随机噪声实验
        for trial in range(3):

            noise = rng.standard_normal(
                (HORIZON, ACTION_DIM)
            ).astype(np.float32)

            pred_red = predict(
                sample, "red", noise
            )

            pred_blue = predict(
                sample, "blue", noise
            )

            if task == "red":
                correct = pred_red
                wrong = pred_blue
            else:
                correct = pred_blue
                wrong = pred_red

            correct_error = float(
                np.degrees(
                    np.abs(
                        correct[:, :6] - truth[:, :6]
                    )
                ).mean()
            )

            wrong_error = float(
                np.degrees(
                    np.abs(
                        wrong[:, :6] - truth[:, :6]
                    )
                ).mean()
            )

            joint_diff = float(
                np.degrees(
                    np.abs(
                        pred_red[:, :6] -
                        pred_blue[:, :6]
                    )
                ).mean()
            )

            gripper_diff = float(
                np.abs(
                    pred_red[:, 6] -
                    pred_blue[:, 6]
                ).mean() * 1000
            )

            records.append({
                "episode": ep + 1,
                "frame": index - start,
                "task": task,
                "wrong_task": wrong_task,
                "trial": trial,
                "correct_prompt_mae_deg": correct_error,
                "wrong_prompt_mae_deg": wrong_error,
                "joint_prompt_difference_deg": joint_diff,
                "gripper_prompt_difference_mm": gripper_diff,
            })

            correct_errors.append(correct_error)
            wrong_errors.append(wrong_error)

            joint_differences.append(joint_diff)
            gripper_differences.append(gripper_diff)

    print(
        "正确指令MAE(deg):",
        np.mean(correct_errors)
    )

    print(
        "错误指令MAE(deg):",
        np.mean(wrong_errors)
    )

    print(
        "红蓝预测关节差异(deg):",
        np.mean(joint_differences)
    )

    print(
        "红蓝预测夹爪差异(mm):",
        np.mean(gripper_differences)
    )


def summarize(rows):

    correct = np.asarray([
        r["correct_prompt_mae_deg"]
        for r in rows
    ])

    wrong = np.asarray([
        r["wrong_prompt_mae_deg"]
        for r in rows
    ])

    return {
        "paired_trials": len(rows),

        "correct_prompt_mae_deg":
            float(correct.mean()),

        "wrong_prompt_mae_deg":
            float(wrong.mean()),

        "wrong_minus_correct_deg":
            float((wrong-correct).mean()),

        "correct_prompt_win_ratio":
            float((correct < wrong).mean()),

        "joint_prompt_difference_deg":
            float(np.mean([
                r["joint_prompt_difference_deg"]
                for r in rows
            ])),

        "gripper_prompt_difference_mm":
            float(np.mean([
                r["gripper_prompt_difference_mm"]
                for r in rows
            ])),
    }


summary = {
    "overall": summarize(records),

    "red": summarize([
        r for r in records
        if r["task"] == "red"
    ]),

    "blue": summarize([
        r for r in records
        if r["task"] == "blue"
    ]),
}


with open(
    OUTPUT / "prompt_metrics.csv", "w"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=records[0].keys()
    )

    writer.writeheader()
    writer.writerows(records)


with open(
    OUTPUT / "prompt_summary.json", "w"
) as f:

    json.dump(summary, f, indent=4)


labels = ["Overall", "Red", "Blue"]

correct_values = [
    summary[k]["correct_prompt_mae_deg"]
    for k in ["overall", "red", "blue"]
]

wrong_values = [
    summary[k]["wrong_prompt_mae_deg"]
    for k in ["overall", "red", "blue"]
]

x = np.arange(3)

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    x - 0.18,
    correct_values,
    width=0.36,
    label="Correct Prompt"
)

ax.bar(
    x + 0.18,
    wrong_values,
    width=0.36,
    label="Wrong Prompt"
)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Joint MAE (deg)")
ax.set_title("Language Prompt Sensitivity")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "prompt_comparison.png",
    dpi=300
)

fig.savefig(
    OUTPUT / "prompt_comparison.pdf"
)

plt.close(fig)

print("\n========== 最终结果 ==========")

print(json.dumps(
    summary,
    indent=4
))

print("结果目录:", OUTPUT.resolve())
