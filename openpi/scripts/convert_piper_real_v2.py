import csv
import json
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

SOURCE = Path.home() / "piper_pi05_work/datasets/pi05_demos/pi05_demos"

TRAIN_REPO = "zhiku/piper_real_red_blue_v2"
VAL_REPO = "zhiku/piper_real_red_blue_val_v2"

SPLIT_FILE = SOURCE.parent / "real_dataset_split_v2.json"

FPS = 20
IMAGE_SIZE = 256
SEED = 42

FEATURES = {
    "wrist_image": {
        "dtype": "image",
        "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
        "names": ["height", "width", "channel"],
    },
    "state": {
        "dtype": "float32",
        "shape": (7,),
        "names": [
            "joint_1", "joint_2", "joint_3",
            "joint_4", "joint_5", "joint_6",
            "gripper",
        ],
    },
    "actions": {
        "dtype": "float32",
        "shape": (7,),
        "names": [
            "joint_1", "joint_2", "joint_3",
            "joint_4", "joint_5", "joint_6",
            "gripper",
        ],
    },
}


def collect_episodes():
    groups = defaultdict(list)

    for ep in sorted(SOURCE.glob("episode_*")):
        with open(ep / "episode.json") as f:
            meta = json.load(f)

        if meta.get("outcome") != "success":
            continue

        groups[meta["instruction"]].append(ep)

    rng = random.Random(SEED)

    train = []
    val = []

    for task, episodes in sorted(groups.items()):
        rng.shuffle(episodes)

        val.extend(episodes[:4])
        train.extend(episodes[4:])

        print(
            task,
            "训练:", len(episodes) - 4,
            "验证:", 4,
        )

    return sorted(train), sorted(val)


def read_state(row):
    joints = json.loads(row["joint_positions_rad"])
    gripper = max(0.0, float(row["gripper_width_m"]))

    return np.asarray(
        joints + [gripper],
        dtype=np.float32,
    )


def read_image(path):
    with Image.open(path) as image:
        image = image.convert("RGB")

        image.thumbnail(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR,
        )

        canvas = Image.new(
            "RGB",
            (IMAGE_SIZE, IMAGE_SIZE),
            (0, 0, 0),
        )

        x = (IMAGE_SIZE - image.width) // 2
        y = (IMAGE_SIZE - image.height) // 2

        canvas.paste(image, (x, y))

        return np.asarray(canvas)


def convert_episode(dataset, ep):
    with open(ep / "episode.json") as f:
        meta = json.load(f)

    with open(ep / "frames.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    states = np.stack([
        read_state(row)
        for row in rows
    ])

    times = np.asarray([
        int(row["robot_sample_monotonic_ns"])
        for row in rows
    ], dtype=np.int64)

    times = (times - times[0]) / 1e9

    if np.any(np.diff(times) <= 0):
        raise ValueError(f"时间戳异常: {ep.name}")

    if np.max(np.diff(times)) > 0.1:
        raise ValueError(f"采样间隔过大: {ep.name}")

    ticks = np.arange(
        0,
        times[-1] + 1e-9,
        1.0 / FPS,
    )

    if len(ticks) < 2:
        raise ValueError(f"轨迹过短: {ep.name}")

    new_states = np.stack([
        np.interp(ticks, times, states[:, i])
        for i in range(7)
    ], axis=1).astype(np.float32)

    right = np.searchsorted(times, ticks)

    right = np.clip(right, 1, len(times) - 1)
    left = right - 1

    nearest = np.where(
        np.abs(times[left] - ticks)
        <= np.abs(times[right] - ticks),
        left,
        right,
    )

    # 用最近的真实图像，不生成虚拟图像。
    # 使用重采样后的下一时刻状态作为动作目标。
    # 最后一个时间点没有下一步动作，因此不作为独立样本。

    task = str(meta["instruction"])

    for i in range(len(ticks) - 1):
        row = rows[int(nearest[i])]

        image = read_image(
            ep / row["image_file"]
        )

        dataset.add_frame({
            "wrist_image": image,
            "state": new_states[i],
            "actions": new_states[i + 1],
            "task": task,
        })

    dataset.save_episode()

    print(
        ep.name,
        task,
        "原始帧:", len(rows),
        "转换帧:", len(ticks) - 1,
        flush=True,
    )

    return len(ticks) - 1


def convert_dataset(repo_id, episodes):
    print("\n创建数据集:", repo_id)

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=FPS,
        robot_type="piper_h",
        features=FEATURES,
        use_videos=False,
        image_writer_threads=4,
    )

    total = 0

    for ep in episodes:
        total += convert_episode(dataset, ep)

    print(
        "转换完成:",
        repo_id,
        "轨迹:", len(episodes),
        "帧数:", total,
    )


def main():
    train, val = collect_episodes()

    assert len(train) == 54
    assert len(val) == 8

    assert not set(train).intersection(val)

    split = {
        "seed": SEED,
        "fps": FPS,
        "train": [p.name for p in train],
        "validation": [p.name for p in val],
    }

    with open(SPLIT_FILE, "w") as f:
        json.dump(split, f, indent=2)

    print("\n训练轨迹:", len(train))
    print("验证轨迹:", len(val))
    print("划分记录:", SPLIT_FILE)

    convert_dataset(TRAIN_REPO, train)
    convert_dataset(VAL_REPO, val)

    print("\n========== 全部转换完成 ==========")


if __name__ == "__main__":
    main()
