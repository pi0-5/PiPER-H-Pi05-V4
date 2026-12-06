import json
import argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

CONFIG = ROOT / "configs/piper_h_hardware.json"


def audit_actions(state, actions, fps=20):

    state = np.asarray(state, dtype=float)
    actions = np.asarray(actions, dtype=float)

    if state.shape != (7,):
        raise ValueError("Invalid state shape")

    if actions.shape != (20, 7):
        raise ValueError("Invalid action shape")

    if not np.isfinite(state).all():
        raise ValueError("Invalid state values")

    if not np.isfinite(actions).all():
        raise ValueError("Invalid action values")

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid FPS")

    cfg = json.loads(CONFIG.read_text())

    hw = np.radians(
        np.asarray(cfg["hardware_joint_limits_deg"])
    )

    sdk = np.asarray(cfg["sdk_joint_limits_rad"])

    lower = np.maximum(hw[:, 0], sdk[:, 0])
    upper = np.minimum(hw[:, 1], sdk[:, 1])

    max_vel = np.asarray(
        cfg["max_joint_speed_rad_s"]
    )

    max_acc = np.asarray(
        cfg["max_joint_acc_rad_s2"]
    )

    q = actions[:, :6]

    current_bad = (
        (state[:6] < lower) |
        (state[:6] > upper)
    )

    position_bad = (
        (q < lower) |
        (q > upper)
    )

    trajectory = np.vstack([
        state[:6],
        q
    ])

    velocity = np.diff(
        trajectory, axis=0
    ) * fps

    acceleration = np.diff(
        velocity, axis=0
    ) * fps

    velocity_bad = (
        np.abs(velocity) > max_vel
    )

    acceleration_bad = (
        np.abs(acceleration) > max_acc
    )

    gripper_bad = actions[:, 6] < 0

    reasons = []

    if current_bad.any():
        reasons.append("CURRENT_STATE_OUT_OF_LIMITS")

    if position_bad.any():
        reasons.append("JOINT_POSITION_LIMIT")

    if velocity_bad.any():
        reasons.append("JOINT_VELOCITY_LIMIT")

    if acceleration_bad.any():
        reasons.append("JOINT_ACCELERATION_LIMIT")

    if gripper_bad.any():
        reasons.append("NEGATIVE_GRIPPER_WIDTH")

    report = {
        "fps_assumed": fps,

        "current_state_violations":
            int(current_bad.sum()),

        "position_violations":
            int(position_bad.sum()),

        "velocity_violations":
            int(velocity_bad.sum()),

        "acceleration_violations":
            int(acceleration_bad.sum()),

        "negative_gripper_count":
            int(gripper_bad.sum()),

        "position_by_joint":
            position_bad.sum(axis=0).tolist(),

        "velocity_by_joint":
            velocity_bad.sum(axis=0).tolist(),

        "acceleration_by_joint":
            acceleration_bad.sum(axis=0).tolist(),

        "max_velocity_rad_s":
            np.abs(velocity).max(axis=0).tolist(),

        "max_acceleration_rad_s2":
            np.abs(acceleration).max(axis=0).tolist(),

        "numeric_checks_passed":
            not bool(reasons),

        "rejection_reasons":
            reasons,

        "feedback_freshness_checked": False,

        "initial_velocity_checked": False,

        "collision_checked": False,

        "gripper_upper_limit_verified": False,

        "real_motion_authorized": False
    }

    return report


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

        if not files:
            raise RuntimeError("No prediction files")

        files_to_check = files

    else:

        files_to_check = [args.prediction]

    for path in files_to_check:

        print("\n========== ACTION SAFETY ==========")
        print("Prediction:", path)

        with np.load(
            path, allow_pickle=False
        ) as data:

            report = audit_actions(
                data["state"],
                data["actions"]
            )

        print(json.dumps(
            report,
            indent=2
        ))

        output = path.parent / "action_safety.json"

        output.write_text(
            json.dumps(report, indent=2)
        )

        print("Saved:", output)

        if report["numeric_checks_passed"]:
            print("NUMERIC CHECKS PASSED")
        else:
            print("ACTION REJECTED")

        print("REAL MOTION NOT AUTHORIZED")


if __name__ == "__main__":
    main()
