import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

CONFIG = json.loads(
    (ROOT / "configs/data_quality_v4.json").read_text()
)

LIMITS = np.asarray(
    CONFIG["joint_limits_rad"], dtype=float
)

TOLERANCE = CONFIG["recording_joint_tolerance_rad"]


def inspect_joint_state(joints):

    q = np.asarray(joints, dtype=float)

    if q.shape != (6,):
        raise ValueError("INVALID_JOINT_SHAPE")

    if not np.isfinite(q).all():
        raise ValueError("NONFINITE_JOINT_STATE")

    lower = LIMITS[:, 0]
    upper = LIMITS[:, 1]

    strict_invalid = (q < lower) | (q > upper)

    recording_invalid = (
        (q < lower - TOLERANCE)
        | (q > upper + TOLERANCE)
    )

    return {
        "joint_angles_deg": np.degrees(q).tolist(),
        "strict_invalid_joints":
            (np.flatnonzero(strict_invalid) + 1).tolist(),
        "recording_invalid_joints":
            (np.flatnonzero(recording_invalid) + 1).tolist(),
        "within_recording_limits":
            not bool(recording_invalid.any()),
        "within_hardware_position_limits":
            not bool(strict_invalid.any()),
        "real_motion_authorized": False
    }


def inspect_gripper(width):

    width = float(width)

    if not np.isfinite(width):
        raise ValueError("NONFINITE_GRIPPER_WIDTH")

    return {
        "raw_width_m": width,
        "raw_width_mm": width * 1000,
        "negative_width": width < 0,
        "upper_limit_verified": False
    }


def inspect_observation(image, state):

    image = np.asarray(image)
    state = np.asarray(state, dtype=float)

    if state.shape != (7,):
        raise ValueError("INVALID_STATE_SHAPE")

    if not np.isfinite(state).all():
        raise ValueError("NONFINITE_STATE")

    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or min(image.shape[:2]) <= 0
    ):
        raise ValueError("INVALID_RGB_IMAGE")

    return {
        "image_shape": list(image.shape),
        "state": state.tolist(),
        "joint_report": inspect_joint_state(state[:6]),
        "gripper_report": inspect_gripper(state[6]),
        "numeric_format_valid": True,
        "feedback_freshness_verified": False,
        "real_motion_authorized": False
    }


class FeedbackFreshnessGate:

    def __init__(self, required_groups):

        self.required_groups = tuple(required_groups)

        if not self.required_groups:
            raise ValueError("EMPTY_FEEDBACK_GROUPS")

        self.last = {}

    def reset(self):
        self.last.clear()

    def check(self, stamps):

        current = {}

        for name in self.required_groups:

            if name not in stamps:
                return False, f"FEEDBACK_MISSING:{name}"

            stamp = float(stamps[name])

            if not np.isfinite(stamp) or stamp <= 0:
                return False, f"INVALID_TIMESTAMP:{name}"

            current[name] = stamp

        if not self.last:

            self.last = current

            return False, "BASELINE_ESTABLISHED"

        for name in self.required_groups:

            if current[name] <= self.last[name]:

                return False, f"FEEDBACK_STALE:{name}"

        self.last = current

        return True, "FEEDBACK_UPDATED"


if __name__ == "__main__":

    print("========== DATA QUALITY V4 ==========")

    for q in [
        np.zeros(6),
        np.radians([0, -0.2, 0.2, 0, 0, 0]),
        np.radians([0, -3, 2, 0, 0, 0])
    ]:

        print(json.dumps(
            inspect_joint_state(q),
            indent=2
        ))

    gate = FeedbackFreshnessGate([
        "joint_12",
        "joint_34",
        "joint_56"
    ])

    assert not gate.check({
        "joint_12": 1,
        "joint_34": 1,
        "joint_56": 1
    })[0]

    assert gate.check({
        "joint_12": 2,
        "joint_34": 2,
        "joint_56": 2
    })[0]

    assert not gate.check({
        "joint_12": 3,
        "joint_34": 2,
        "joint_56": 3
    })[0]

    print("Feedback freshness unit tests passed")
    print("REAL MOTION DISABLED")
