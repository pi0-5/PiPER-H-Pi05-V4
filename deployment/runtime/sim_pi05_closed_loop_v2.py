import argparse
import json
from datetime import datetime
from pathlib import Path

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
from action_postprocess import postprocess_sim_actions
from trajectory_retime import retime_trajectory

ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()

parser.add_argument(
    "--task",
    choices=["red", "blue"],
    default="red"
)

parser.add_argument(
    "--cycles",
    type=int,
    default=30
)

parser.add_argument(
    "--execute-steps",
    type=int,
    default=3
)

args = parser.parse_args()

if args.cycles <= 0:
    raise ValueError("Invalid cycles")

if not 1 <= args.execute_steps <= 20:
    raise ValueError("Invalid execute steps")

SCENE = (
    ROOT / "simulation/agilex_piper"
    / f"scene_pi05_v2_{args.task}.xml"
)

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)


def get_id(obj, name):

    idx = mujoco.mj_name2id(model, obj, name)

    if idx < 0:
        raise RuntimeError(f"Missing object: {name}")

    return idx


joint_ids = [
    get_id(
        mujoco.mjtObj.mjOBJ_JOINT,
        f"joint{i}"
    )
    for i in range(1, 7)
]

qids = model.jnt_qposadr[joint_ids]
vids = model.jnt_dofadr[joint_ids]

aids = []

for jid in joint_ids:

    matches = [
        a for a in range(model.nu)
        if (
            model.actuator_trntype[a]
            == mujoco.mjtTrn.mjTRN_JOINT
            and model.actuator_trnid[a, 0] == jid
        )
    ]

    if len(matches) != 1:
        raise RuntimeError("Actuator mapping failed")

    aid = matches[0]

    gain = model.actuator_gainprm[aid, 0]
    bias = model.actuator_biasprm[aid]

    if (
        model.actuator_gaintype[aid]
        != mujoco.mjtGain.mjGAIN_FIXED
        or model.actuator_biastype[aid]
        != mujoco.mjtBias.mjBIAS_AFFINE
        or gain <= 0
        or not np.isclose(bias[1], -gain)
        or not np.isclose(bias[0], 0)
        or bias[2] > 0
        or not np.isclose(
            model.actuator_gear[aid, 0], 1
        )
    ):
        raise RuntimeError(
            "Position actuator not verified"
        )

    aids.append(aid)

# 已经通过仿真实验验证的候选增益
model.actuator_gainprm[aids[4], 0] = 80
model.actuator_biasprm[aids[4], 1] = -80

j7 = get_id(mujoco.mjtObj.mjOBJ_JOINT, "joint7")
j8 = get_id(mujoco.mjtObj.mjOBJ_JOINT, "joint8")

q7 = model.jnt_qposadr[j7]
q8 = model.jnt_qposadr[j8]

gripper_id = get_id(
    mujoco.mjtObj.mjOBJ_ACTUATOR,
    "gripper"
)

cube_id = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    f"{args.task}_cube"
)

box_id = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "target_box"
)

ee_id = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "link6"
)

initial_angles = np.radians(
    [-4, 1, -2, 3, 23, -2]
)

data.qpos[qids] = initial_angles
data.ctrl[aids] = initial_angles
data.ctrl[gripper_id] = 0

mujoco.mj_forward(model, data)

initial_cube = data.xpos[cube_id].copy()

folder = (
    ROOT / "results/sim_closed_loop_v2"
    / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
)

folder.mkdir(parents=True)

events = folder / "events.jsonl"

dt = float(model.opt.timestep)


def read_state():

    q = data.qpos[qids].copy()

    width = float(
        abs(data.qpos[q7])
        + abs(data.qpos[q8])
    )

    return make_state(q, width)


def check_sim_targets(actions):

    actions = np.asarray(actions)

    for action in actions:

        for i, jid in enumerate(joint_ids):

            lo, hi = model.jnt_range[jid]

            if (
                model.jnt_limited[jid]
                and not lo <= action[i] <= hi
            ):
                raise RuntimeError(
                    f"SIM_JOINT_LIMIT_J{i+1}"
                )

            aid = aids[i]

            lo, hi = model.actuator_ctrlrange[aid]

            if (
                model.actuator_ctrllimited[aid]
                and not lo <= action[i] <= hi
            ):
                raise RuntimeError(
                    f"SIM_ACTUATOR_LIMIT_J{i+1}"
                )

        if not 0 <= action[6] <= 0.07:
            raise RuntimeError(
                "SIM_GRIPPER_TRAVEL_LIMIT"
            )


def execute_segment(action, duration):

    check_sim_targets([action])

    start = read_state().copy()

    if not np.isfinite(duration) or duration <= 0:
        raise RuntimeError("Invalid duration")

    steps = max(1, int(np.ceil(duration / dt)))

    # 在仿真目标点之间进行插值
    for step in range(steps):

        ratio = (step + 1) / steps

        command = (
            start + ratio * (action - start)
        )

        check_sim_targets([command])

        data.ctrl[aids] = command[:6]

        # 仅使用虚拟夹爪行程代理
        data.ctrl[gripper_id] = command[6] / 2

        expected_time = data.time + dt

        mujoco.mj_step(model, data)

        if (
            not np.isfinite(data.qpos).all()
            or not np.isfinite(data.qvel).all()
        ):
            raise RuntimeError(
                "SIMULATION_INSTABILITY"
            )

        if not np.isclose(
            data.time,
            expected_time,
            rtol=0,
            atol=1e-7
        ):
            raise RuntimeError(
                "SIMULATION_TIME_RESET"
            )

    feedback = read_state()

    return {
        "target": action.tolist(),
        "feedback": feedback.tolist(),
        "joint_error_deg": np.degrees(
            feedback[:6] - action[:6]
        ).tolist(),
        "duration_s": steps * dt
    }


renderer = None
status = "RUNNING"
completed = 0
executed = 0
error = None
max_cube_lift = 0.0

try:

    renderer = mujoco.Renderer(
        model,
        height=480,
        width=640
    )

    client = connect(
        host="127.0.0.1",
        port=8000
    )

    for cycle in range(args.cycles):

        print(
            f"\n========== CYCLE "
            f"{cycle+1}/{args.cycles} =========="
        )

        renderer.update_scene(
            data,
            camera="wrist_camera"
        )

        wrist_rgb = renderer.render().copy()

        state = read_state()

        Image.fromarray(wrist_rgb).save(
            folder / f"frame_{cycle:03d}.png"
        )

        observation = pack_observation(
            wrist_rgb=wrist_rgb,
            state=state,
            prompt=args.task,
            camera_mode="wrist_only"
        )

        actions, latency = predict(
            client, observation
        )

        actions = np.asarray(
            actions, dtype=float
        )

        np.savez_compressed(
            folder / f"prediction_{cycle:03d}.npz",
            state=state,
            actions=actions
        )

        raw_actions = actions.copy()

        actions, post_report = postprocess_sim_actions(
            raw_actions
        )

        print(
            "Raw gripper minimum:",
            post_report["raw_gripper_min_mm"],
            "mm"
        )

        print(
            "Corrected gripper values:",
            post_report["corrected_count"]
        )

        with events.open("a") as f:

            f.write(json.dumps({
                "cycle": cycle,
                "event": "postprocess",
                "report": post_report
            }) + "\n")

        if not post_report["accepted"]:
            raise RuntimeError(post_report["reason"])

        np.savez_compressed(
            folder / f"processed_{cycle:03d}.npz",
            state=state,
            raw_actions=raw_actions,
            actions=actions
        )

        # 保留完整预测的检查结果
        full_audit = audit_actions(
            state, actions, fps=20
        )

        print(
            "Full horizon position violations:",
            full_audit["position_violations"]
        )

        # 只规划本轮真正准备执行的动作
        planned_actions = actions.copy()
        prefix_length = args.execute_steps

        planned_actions[prefix_length:] = (
            planned_actions[prefix_length - 1]
        )

        with events.open("a") as f:

            f.write(json.dumps({
                "cycle": cycle,
                "event": "prefix_planning",
                "full_audit": full_audit,
                "prefix_length": prefix_length,
                "simulation_only": True
            }) + "\n")

        np.savez_compressed(
            folder / f"planned_{cycle:03d}.npz",
            state=state,
            original_actions=actions,
            planned_actions=planned_actions
        )

        actions = planned_actions

        audit = audit_actions(
            state, actions, fps=20
        )

        print(
            "Latency:",
            round(float(latency), 2),
            "ms"
        )

        print(
            "Position violations:",
            audit["position_violations"]
        )

        print(
            "Velocity violations:",
            audit["velocity_violations"]
        )

        print(
            "Acceleration violations:",
            audit["acceleration_violations"]
        )

        with events.open("a") as f:

            f.write(json.dumps({
                "cycle": cycle,
                "event": "audit",
                "audit": audit
            }) + "\n")

        if audit["current_state_violations"]:
            raise RuntimeError(
                "CURRENT_STATE_OUT_OF_LIMITS"
            )

        if audit["position_violations"]:
            raise RuntimeError(
                "JOINT_POSITION_LIMIT"
            )

        if audit["negative_gripper_count"]:
            raise RuntimeError(
                "NEGATIVE_GRIPPER_WIDTH"
            )

        check_sim_targets(actions)

        timestamps, retime_report = (
            retime_trajectory(state, actions)
        )

        if not retime_report["after"][
            "numeric_checks_passed"
        ]:
            raise RuntimeError(
                "RETIME_CHECK_FAILED"
            )

        execution = []

        for i in range(args.execute_steps):

            duration = float(
                timestamps[i+1] - timestamps[i]
            )

            result = execute_segment(
                actions[i],
                duration
            )

            execution.append(result)
            executed += 1

            lift = float(
                data.xpos[cube_id, 2]
                - initial_cube[2]
            )

            max_cube_lift = max(
                max_cube_lift, lift
            )

        cube_position = data.xpos[cube_id].copy()
        ee_position = data.xpos[ee_id].copy()
        box_position = data.xpos[box_id].copy()

        ee_distance = float(
            np.linalg.norm(
                ee_position - cube_position
            )
        )

        box_distance = float(
            np.linalg.norm(
                cube_position - box_position
            )
        )

        record = {
            "cycle": cycle,
            "event": "execution",
            "state": state.tolist(),
            "latency_ms": float(latency),
            "retime": retime_report,
            "execution": execution,
            "cube_position": cube_position.tolist(),
            "ee_position": ee_position.tolist(),
            "ee_to_cube_m": ee_distance,
            "cube_to_box_m": box_distance,
            "max_cube_lift_m": max_cube_lift,
            "simulation_time_s": float(data.time)
        }

        with events.open("a") as f:

            f.write(json.dumps(record) + "\n")

        print(
            "EE to cube:",
            round(ee_distance * 100, 2),
            "cm"
        )

        print(
            "Cube to box:",
            round(box_distance * 100, 2),
            "cm"
        )

        print(
            "Maximum cube lift:",
            round(max_cube_lift * 100, 3),
            "cm"
        )

        print(
            "Current joints:",
            np.round(
                np.degrees(data.qpos[qids]),
                2
            )
        )

        completed += 1

    status = "FINISHED"

except Exception as e:

    status = "ABORT"
    error = str(e)

    print("\nABORT:", error)

finally:

    if renderer is not None:
        renderer.close()

    summary = {
        "task": args.task,
        "status": status,
        "completed_cycles": completed,
        "executed_actions": executed,
        "error": error,
        "max_cube_lift_m": max_cube_lift,
        "simulation_time_s": float(data.time),
        "initial_cube_position": initial_cube.tolist(),
        "final_cube_position": data.xpos[cube_id].tolist(),
        "grasp_success_verified": False,
        "placement_success_verified": False,
        "simulation_only": True,
        "real_motion_authorized": False
    }

    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n========== FINAL SUMMARY ==========")

    print(json.dumps(summary, indent=2))

    print("\nSaved:", folder)
    print("SIMULATION ONLY")
