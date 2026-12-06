import csv
import json
import time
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

OUTPUT = Path("results/piper_real_v2/evaluation")
OUTPUT.mkdir(parents=True, exist_ok=True)

HORIZON = 20
STRIDE = 5

print("========== 加载模型 ==========")

cfg = config.get_config("pi05_piper_real_v2")

policy = policy_config.create_trained_policy(
    cfg,
    CHECKPOINT,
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

print("验证集帧数:", len(dataset))
print("验证集轨迹数:", len(starts))


def infer(sample):

    observation = {
        "observation/state": np.asarray(
            sample["state"],
            dtype=np.float32
        ),
        "observation/wrist_image": np.asarray(
            sample["wrist_image"]
        ),
        "prompt": sample["task"],
    }

    begin = time.perf_counter()

    result = policy.infer(observation)

    actions = np.asarray(result["actions"])

    elapsed = time.perf_counter() - begin

    assert actions.shape == (HORIZON, 7)
    assert np.isfinite(actions).all()

    return actions, elapsed


print("========== 模型预热 ==========")

infer(dataset[0])

records = []
predictions = []
targets = []
baselines = []

for ep, (start, end) in enumerate(
    zip(starts, ends)
):

    start = int(start)
    end = int(end)

    episode_records = []

    plot_pred = []
    plot_true = []
    plot_frames = []

    task = dataset[start]["task"]

    print(
        f"\n轨迹 {ep + 1}/{len(starts)}",
        f"任务={task}",
        f"帧数={end-start}"
    )

    for index in range(
        start,
        end - HORIZON + 1,
        STRIDE
    ):

        sample = dataset[index]

        pred, latency = infer(sample)

        truth = all_actions[
            index:index + HORIZON
        ]

        state = np.asarray(
            sample["state"],
            dtype=np.float32
        )

        baseline = np.repeat(
            state[None, :],
            HORIZON,
            axis=0
        )

        error = pred - truth

        row = {
            "episode": ep,
            "frame": index - start,
            "task": str(task),

            "joint_mae_1_deg": float(
                np.degrees(
                    np.abs(error[0, :6])
                ).mean()
            ),

            "joint_rmse_20_deg": float(
                np.degrees(
                    np.sqrt(
                        np.mean(error[:, :6] ** 2)
                    )
                )
            ),

            "gripper_mae_1_mm": float(
                abs(error[0, 6]) * 1000
            ),

            "gripper_rmse_20_mm": float(
                np.sqrt(
                    np.mean(error[:, 6] ** 2)
                ) * 1000
            ),

            "latency_ms": latency * 1000,

            "negative_gripper_count": int(
                (pred[:, 6] < 0).sum()
            ),
        }

        records.append(row)
        episode_records.append(row)

        predictions.append(pred)
        targets.append(truth)
        baselines.append(baseline)

        plot_pred.append(pred[0])
        plot_true.append(truth[0])
        plot_frames.append(index - start)

    if not episode_records:
        continue

    plot_pred = np.asarray(plot_pred)
    plot_true = np.asarray(plot_true)
    plot_frames = np.asarray(plot_frames)

    seconds = plot_frames / 20.0

    fig, axes = plt.subplots(
        4, 2,
        figsize=(14, 12)
    )

    axes = axes.flatten()

    for j in range(6):

        axes[j].plot(
            seconds,
            np.degrees(plot_true[:, j]),
            label="Ground Truth"
        )

        axes[j].plot(
            seconds,
            np.degrees(plot_pred[:, j]),
            linestyle="--",
            label="Prediction"
        )

        axes[j].set_title(f"Joint {j+1}")
        axes[j].set_ylabel("Degree")
        axes[j].set_xlabel("Time (s)")
        axes[j].grid(alpha=0.2)
        axes[j].legend()

    axes[6].plot(
        seconds,
        plot_true[:, 6] * 1000,
        label="Ground Truth"
    )

    axes[6].plot(
        seconds,
        plot_pred[:, 6] * 1000,
        linestyle="--",
        label="Prediction"
    )

    axes[6].set_title("Gripper Width")
    axes[6].set_ylabel("mm")
    axes[6].set_xlabel("Time (s)")
    axes[6].grid(alpha=0.2)
    axes[6].legend()

    axes[7].axis("off")

    fig.suptitle(
        f"Episode {ep + 1} - {task}"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"episode_{ep+1:02d}.png",
        dpi=200
    )

    fig.savefig(
        OUTPUT / f"episode_{ep+1:02d}.pdf"
    )

    plt.close(fig)

    print(
        "单步关节MAE(deg):",
        np.mean([
            r["joint_mae_1_deg"]
            for r in episode_records
        ])
    )

    print(
        "单步夹爪MAE(mm):",
        np.mean([
            r["gripper_mae_1_mm"]
            for r in episode_records
        ])
    )


assert records, "No evaluation samples"

predictions = np.asarray(predictions)
targets = np.asarray(targets)
baselines = np.asarray(baselines)

errors = predictions - targets
baseline_errors = baselines - targets

tasks = np.asarray([
    r["task"] for r in records
])

latencies = np.asarray([
    r["latency_ms"] for r in records
])


def summarize(mask):

    err = errors[mask]
    base = baseline_errors[mask]
    latency = latencies[mask]

    return {
        "samples": int(mask.sum()),

        "joint_mae_1_deg": float(
            np.degrees(
                np.abs(err[:, 0, :6])
            ).mean()
        ),

        "joint_rmse_1_deg": float(
            np.degrees(
                np.sqrt(
                    np.mean(err[:, 0, :6] ** 2)
                )
            )
        ),

        "joint_mae_20_deg": float(
            np.degrees(
                np.abs(err[:, :, :6])
            ).mean()
        ),

        "joint_rmse_20_deg": float(
            np.degrees(
                np.sqrt(
                    np.mean(err[:, :, :6] ** 2)
                )
            )
        ),

        "per_joint_mae_1_deg": np.degrees(
            np.abs(err[:, 0, :6]).mean(axis=0)
        ).tolist(),

        "gripper_mae_1_mm": float(
            np.abs(err[:, 0, 6]).mean() * 1000
        ),

        "gripper_rmse_20_mm": float(
            np.sqrt(
                np.mean(err[:, :, 6] ** 2)
            ) * 1000
        ),

        "baseline_joint_mae_1_deg": float(
            np.degrees(
                np.abs(base[:, 0, :6])
            ).mean()
        ),

        "baseline_joint_mae_20_deg": float(
            np.degrees(
                np.abs(base[:, :, :6])
            ).mean()
        ),

        "baseline_gripper_mae_1_mm": float(
            np.abs(base[:, 0, 6]).mean() * 1000
        ),

        "latency_mean_ms": float(
            latency.mean()
        ),

        "latency_p50_ms": float(
            np.percentile(latency, 50)
        ),

        "latency_p95_ms": float(
            np.percentile(latency, 95)
        ),

        "negative_gripper_ratio": float(
            (predictions[mask, :, 6] < 0).mean()
        ),
    }


summary = {
    "overall": summarize(
        np.ones(len(records), dtype=bool)
    )
}

for task in np.unique(tasks):
    summary[str(task)] = summarize(tasks == task)


with open(
    OUTPUT / "evaluation_metrics.csv",
    "w"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=records[0].keys()
    )

    writer.writeheader()
    writer.writerows(records)


with open(
    OUTPUT / "evaluation_summary.json",
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


np.savez_compressed(
    OUTPUT / "predicted_actions.npz",
    predictions=predictions,
    targets=targets,
    baselines=baselines,
    tasks=tasks
)


print("\n========== 最终评估结果 ==========")

print(json.dumps(
    summary,
    indent=4
))

print("\n结果保存目录:", OUTPUT.resolve())

