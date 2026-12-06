"""Pi0.5 -> PiPER H SDK offline command adapter.

DRY RUN ONLY.
No CAN connection, motor enable or motion commands.
"""

import argparse
import json
from pathlib import Path

import numpy as np


RAD_TO_SDK = 180000.0 / np.pi


def convert_action(
    action,
    current_state,
    *,
    gripper_max_m=None,
    gripper_open_at=None,
):
    action = np.asarray(action, dtype=np.float64)
    state = np.asarray(current_state, dtype=np.float64)

    if action.shape != (7,) or state.shape != (7,):
        raise ValueError("动作和状态都必须是7维")

    if not np.isfinite(action).all():
        raise ValueError("动作包含NaN或Inf")

    if not np.isfinite(state).all():
        raise ValueError("状态包含NaN或Inf")

    joint_delta = action[:6] - state[:6]

    result = {
        "joint_sdk": np.rint(
            action[:6] * RAD_TO_SDK
        ).astype(np.int64).tolist(),

        "joint_target_rad": action[:6].tolist(),

        "max_joint_delta_rad": float(
            np.max(np.abs(joint_delta))
        ),

        "gripper_normalized_raw": float(action[6]),

        "gripper_sdk": None,

        "send_to_robot": False,
    }

    warnings = []

    if np.max(np.abs(joint_delta)) > 0.05:
        warnings.append(
            "目标关节与当前状态相差超过0.05rad；"
            "需要人工检查，不允许直接执行"
        )

    g = float(action[6])

    if not 0 <= g <= 1:
        warnings.append(
            "夹爪预测超出[0,1]；保留原始输出"
        )

    if gripper_max_m is None or gripper_open_at is None:
        warnings.append(
            "真实夹爪量程或归一化方向尚未确认；"
            "不生成夹爪SDK指令"
        )
    else:
        if not 0 < gripper_max_m <= 0.15:
            raise ValueError("夹爪量程参数异常")

        if gripper_open_at not in (0, 1):
            raise ValueError("gripper_open_at必须为0或1")

        if not 0 <= g <= 1:
            warnings.append(
                "夹爪越界，未生成夹爪SDK指令"
            )
        else:
            opening_fraction = (
                g if gripper_open_at == 1 else 1 - g
            )

            opening_m = opening_fraction * gripper_max_m

            result["gripper_sdk"] = int(
                round(opening_m * 1_000_000)
            )

            result["gripper_target_m"] = float(opening_m)

    result["warnings"] = warnings

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--actions", required=True)
    parser.add_argument("--observation", required=True)
    parser.add_argument("--output", required=True)

    parser.add_argument("--gripper-max-m", type=float)

    parser.add_argument(
        "--gripper-open-at",
        type=int,
        choices=(0, 1),
    )

    args = parser.parse_args()

    with np.load(args.actions, allow_pickle=False) as f:
        actions = np.asarray(f["actions"])

    with np.load(args.observation, allow_pickle=False) as f:
        state = np.asarray(f["state"])

    if actions.shape != (10, 7):
        raise ValueError(
            f"预期10×7动作，实际为{actions.shape}"
        )

    result = convert_action(
        actions[0],
        state,
        gripper_max_m=args.gripper_max_m,
        gripper_open_at=args.gripper_open_at,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))

    print("\n✅ Pi0.5动作已转换为SDK格式")
    print("⛔ DRY RUN：未连接机械臂，未发送任何指令")


if __name__ == "__main__":
    main()
