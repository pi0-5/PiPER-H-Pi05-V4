import json
import argparse
from pathlib import Path

import numpy as np

from action_safety import audit_actions

ROOT = Path(__file__).resolve().parent.parent

CONFIG = ROOT / "configs/piper_h_hardware.json"


def retime_trajectory(state, actions, fps=20):

    state = np.asarray(state, dtype=float)
    actions = np.asarray(actions, dtype=float)

    before = audit_actions(state, actions, fps)

    cfg = json.loads(CONFIG.read_text())

    max_vel = np.asarray(
        cfg["max_joint_speed_rad_s"],
        dtype=float
    )

    max_acc = np.asarray(
        cfg["max_joint_acc_rad_s2"],
        dtype=float
    )

    if not np.isfinite(max_vel).all() or \
       not np.isfinite(max_acc).all() or \
       np.any(max_vel <= 0) or \
       np.any(max_acc <= 0):
        raise ValueError("Invalid hardware constraints")

    q = np.vstack([
        state[:6],
        actions[:, :6]
    ])

    velocity = np.diff(q, axis=0) * fps

    acceleration = np.diff(
        velocity, axis=0
    ) * fps

    velocity_scale = float(
        np.max(np.abs(velocity) / max_vel)
    )

    acceleration_scale = float(
        np.sqrt(
            np.max(
                np.abs(acceleration) / max_acc
            )
        )
    )

    # 加入10%的数值时间裕量
    scale = max(
        1.0,
        velocity_scale,
        acceleration_scale
    ) * 1.10

    new_fps = fps / scale

    new_dt = 1.0 / new_fps

    timestamps = (
        np.arange(len(actions) + 1)
        * new_dt
    )

    after = audit_actions(
        state,
        actions,
        fps=new_fps
    )

    report = {
        "original_fps": fps,
        "retimed_fps": new_fps,
        "original_duration_s": len(actions) / fps,
        "retimed_duration_s": float(timestamps[-1]),
        "time_scale": scale,
        "new_action_interval_s": new_dt,
        "velocity_scale_required": velocity_scale,
        "acceleration_scale_required": acceleration_scale,
        "position_changed": False,
        "before": before,
        "after": after,
        "real_motion_authorized": False
    }

    return timestamps, report


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prediction",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    if args.prediction is None:

        files = sorted(
            (ROOT / "results/studio_v3")
            .glob("*/prediction.npz")
        )

    else:

        files = [args.prediction]

    if not files:
        raise RuntimeError("No prediction records")

    for path in files:

        with np.load(
            path, allow_pickle=False
        ) as data:

            state = data["state"].copy()
            actions = data["actions"].copy()

        timestamps, report = retime_trajectory(
            state,
            actions
        )

        print("\n========== TRAJECTORY RETIMING ==========")

        print("Prediction:", path)

        print(
            f"Time scale: "
            f"{report['time_scale']:.3f}"
        )

        print(
            f"Duration: "
            f"{report['original_duration_s']:.3f}s"
            f" -> "
            f"{report['retimed_duration_s']:.3f}s"
        )

        print(
            f"FPS: "
            f"{report['original_fps']:.3f}"
            f" -> "
            f"{report['retimed_fps']:.3f}"
        )

        for key in [
            "position_violations",
            "velocity_violations",
            "acceleration_violations",
            "negative_gripper_count"
        ]:

            print(
                f"{key}: "
                f"{report['before'][key]}"
                f" -> "
                f"{report['after'][key]}"
            )

        np.savez_compressed(
            path.parent / "retimed_trajectory.npz",
            state=state,
            actions=actions,
            timestamps=timestamps
        )

        output = path.parent / "retime_report.json"

        output.write_text(
            json.dumps(report, indent=2)
        )

        print("Saved:", output)

        print("Original positions preserved")

        print("REAL MOTION NOT AUTHORIZED")


if __name__ == "__main__":
    main()
