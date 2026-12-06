import argparse
import json
from pathlib import Path
from datetime import datetime

import mujoco
import numpy as np

from PIL import Image

from pi05_real_v2 import (
    connect,
    make_state,
    pack_observation,
    predict
)

from action_safety import audit_actions

ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()

parser.add_argument(
    "--task",
    choices=["red", "blue"],
    default="red"
)

args = parser.parse_args()

scene = (
    ROOT / "simulation/agilex_piper"
    / f"scene_pi05_v2_{args.task}.xml"
)

model = mujoco.MjModel.from_xml_path(str(scene))

data = mujoco.MjData(model)

def get_id(obj, name):

    idx = mujoco.mj_name2id(model, obj, name)

    if idx < 0:
        raise RuntimeError(f"Missing: {name}")

    return idx

joint_ids = [
    get_id(
        mujoco.mjtObj.mjOBJ_JOINT,
        f"joint{i}"
    )
    for i in range(1, 7)
]

qids = model.jnt_qposadr[joint_ids]

angles = [-4, 1, -2, 3, 23, -2]

data.qpos[qids] = np.radians(angles)

j7 = get_id(
    mujoco.mjtObj.mjOBJ_JOINT,
    "joint7"
)

j8 = get_id(
    mujoco.mjtObj.mjOBJ_JOINT,
    "joint8"
)

q7 = model.jnt_qposadr[j7]
q8 = model.jnt_qposadr[j8]

mujoco.mj_forward(model, data)

renderer = mujoco.Renderer(
    model,
    height=480,
    width=640
)

try:

    renderer.update_scene(
        data,
        camera="wrist_camera"
    )

    wrist_rgb = renderer.render().copy()

finally:

    renderer.close()

q_rad = data.qpos[qids].copy()

# 使用已验证的虚拟双侧关节行程作为宽度近似
gripper_m = float(
    abs(data.qpos[q7])
    + abs(data.qpos[q8])
)

state = make_state(q_rad, gripper_m)

prompts = {
    "red": "把红色方块放到盒子里",
    "blue": "把蓝色方块放到盒子里"
}

prompt = args.task

observation = pack_observation(
    wrist_rgb=wrist_rgb,
    state=state,
    prompt=prompt,
    camera_mode="wrist_only"
)

print("\n========== SIM OBSERVATION ==========")

print("Task:", args.task)
print("Prompt:", prompt)
print("Image:", wrist_rgb.shape)
print("State:", state)
print("Joint angles:", np.degrees(q_rad))

print("\nConnecting to Pi0.5 server...")

client = connect(
    host="127.0.0.1",
    port=8000
)

actions, latency = predict(
    client,
    observation
)

actions = np.asarray(actions, dtype=float)

print("\n========== MODEL PREDICTION ==========")

print("Shape:", actions.shape)
print("Latency:", latency, "ms")

print("\nPredicted joint angles (deg):")

print(np.round(
    np.degrees(actions[:, :6]),
    3
))

print("\nPredicted gripper (mm):")

print(np.round(
    actions[:, 6] * 1000,
    3
))

audit = audit_actions(
    state,
    actions,
    fps=20
)

print("\n========== ACTION AUDIT ==========")

for key in [
    "current_state_violations",
    "position_violations",
    "velocity_violations",
    "acceleration_violations",
    "negative_gripper_count",
    "numeric_checks_passed"
]:

    print(key, ":", audit[key])

folder = (
    ROOT / "results/sim_pi05_inference"
    / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
)

folder.mkdir(parents=True)

Image.fromarray(wrist_rgb).save(
    folder / "wrist.png"
)

np.savez_compressed(
    folder / "prediction.npz",
    state=state,
    actions=actions
)

report = {
    "task": args.task,
    "prompt": prompt,
    "latency_ms": float(latency),
    "action_shape": list(actions.shape),
    "audit": audit,
    "gripper_width_is_travel_proxy": True,
    "simulation_only": True,
    "real_motion_authorized": False
}

(folder / "report.json").write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    )
)

print("\nSaved:", folder)

print("SIMULATION INFERENCE ONLY")
