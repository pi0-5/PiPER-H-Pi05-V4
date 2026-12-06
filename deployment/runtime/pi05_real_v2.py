"""PiPER H Real V2 inference client. No motor commands."""

import socket
import time
import numpy as np
from PIL import Image

HORIZON = 20
ACTION_DIM = 7
IMAGE_SIZE = 256
DEFAULT_PROMPT = "red"


def preprocess_image(rgb):
    rgb = np.asarray(rgb)

    if rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 image")

    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected HWC RGB image")

    image = Image.fromarray(rgb).convert("RGB")

    image.thumbnail(
        (256, 256),
        Image.Resampling.BILINEAR,
    )

    canvas = Image.new("RGB", (256, 256), (0, 0, 0))

    x = (256 - image.width) // 2
    y = (256 - image.height) // 2

    canvas.paste(image, (x, y))

    return np.asarray(canvas).copy()


def make_state(joints_rad, gripper_m):
    joints = np.asarray(joints_rad, dtype=np.float32)

    if joints.shape != (6,):
        raise ValueError("Expected six joints")

    if not np.isfinite(joints).all():
        raise ValueError("Invalid joint feedback")

    if gripper_m is None:
        raise ValueError("Missing gripper feedback")

    gripper = float(gripper_m)

    if not np.isfinite(gripper):
        raise ValueError("Invalid gripper feedback")

    gripper = max(0.0, gripper)

    return np.r_[joints, gripper].astype(np.float32)


def pack_observation(
    wrist_rgb,
    state,
    prompt="red",
    *,
    camera_mode="wrist_only",
    top_rgb=None
):
    if prompt not in ("red", "blue"):
        raise ValueError("Expected red or blue")

    state = np.asarray(state, dtype=np.float32)

    if state.shape != (7,):
        raise ValueError("Expected 7D state")

    if not np.isfinite(state).all():
        raise ValueError("Invalid state")

    if state[6] < 0:
        raise ValueError("Invalid gripper width")

    obs = {
        "observation/wrist_image":
            preprocess_image(wrist_rgb),
        "observation/state": state,
        "prompt": prompt,
    }

    if camera_mode == "dual":
        if top_rgb is None:
            raise ValueError("Missing external camera")

        obs["observation/image"] = preprocess_image(top_rgb)
        obs["observation/image_mask"] = True

    elif camera_mode != "wrist_only":
        raise ValueError("Invalid camera mode")

    return obs


def connect(host="127.0.0.1", port=8000):
    with socket.create_connection((host, port), timeout=5):
        pass

    from openpi_client.websocket_client_policy import (
        WebsocketClientPolicy
    )

    return WebsocketClientPolicy(host=host, port=port)


def predict(client, observation):
    start = time.perf_counter()

    result = client.infer(observation)

    actions = np.asarray(
        result["actions"],
        dtype=np.float64
    )

    if actions.shape != (20, 7):
        raise ValueError(f"Unexpected shape: {actions.shape}")

    if not np.isfinite(actions).all():
        raise ValueError("Invalid actions")

    latency_ms = (time.perf_counter() - start) * 1000

    return actions, latency_ms


def audit(actions, state):
    actions = np.asarray(actions)
    state = np.asarray(state)

    if actions.shape != (20, 7) or state.shape != (7,):
        raise ValueError("Invalid action or state shape")

    first_delta = actions[0, :6] - state[:6]
    adjacent_delta = np.diff(actions[:, :6], axis=0)

    return {
        "shape": list(actions.shape),
        "first_joint_delta_deg":
            np.degrees(first_delta).tolist(),
        "max_first_delta_deg":
            float(np.degrees(np.abs(first_delta).max())),
        "max_adjacent_delta_deg":
            float(np.degrees(np.abs(adjacent_delta).max())),
        "gripper_min_mm":
            float(actions[:, 6].min() * 1000),
        "gripper_max_mm":
            float(actions[:, 6].max() * 1000),
        "negative_gripper_count":
            int((actions[:, 6] < 0).sum()),
        "real_motion_authorized": False,
    }
