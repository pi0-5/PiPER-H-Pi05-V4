import numpy as np


def postprocess_sim_actions(actions):

    raw = np.asarray(actions, dtype=float)

    if raw.shape != (20, 7):
        raise ValueError("INVALID_ACTION_SHAPE")

    if not np.isfinite(raw).all():
        raise ValueError("INVALID_ACTION_VALUES")

    corrected = raw.copy()

    width = raw[:, 6]

    report = {
        "raw_gripper_min_mm": float(width.min() * 1000),
        "raw_gripper_max_mm": float(width.max() * 1000),
        "negative_count": int(np.sum(width < 0)),
        "corrected_count": 0,
        "max_correction_mm": 0.0,
        "accepted": False,
        "reason": None,
        "arm_joint_positions_changed": False,
        "simulation_only": True,
        "real_motion_authorized": False
    }

    if np.any(width < -0.001):

        report["reason"] = "LARGE_NEGATIVE_GRIPPER_WIDTH"

        return corrected, report

    if np.any(width > 0.07):

        report["reason"] = "GRIPPER_UPPER_LIMIT"

        return corrected, report

    corrected[:, 6] = np.maximum(width, 0)

    report["corrected_count"] = int(
        np.sum(corrected[:, 6] != width)
    )

    report["max_correction_mm"] = float(
        np.max(np.abs(corrected[:, 6] - width)) * 1000
    )

    report["accepted"] = True

    return corrected, report
