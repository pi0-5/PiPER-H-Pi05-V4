import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SCENE = (
    Path.home()
    / "robot_arm/mujoco_menagerie/agilex_piper/scene.xml"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scene",
        type=Path,
        default=DEFAULT_SCENE
    )

    parser.add_argument(
        "--prediction",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--slow",
        type=float,
        default=5.0
    )

    args = parser.parse_args()

    if not np.isfinite(args.slow) or args.slow <= 0:
        raise ValueError("Invalid playback speed")

    if args.prediction is None:

        files = sorted(
            (ROOT / "results/studio_v3")
            .glob("*/prediction.npz")
        )

        if not files:
            raise RuntimeError("No prediction files")

        prediction = files[-1]

    else:

        prediction = args.prediction

    with np.load(prediction, allow_pickle=False) as saved:

        state = saved["state"].copy()
        actions = saved["actions"].copy()

    if state.shape != (7,):
        raise ValueError("Invalid state shape")

    if actions.shape != (20, 7):
        raise ValueError("Invalid action shape")

    if not np.isfinite(state).all():
        raise ValueError("Invalid state")

    if not np.isfinite(actions).all():
        raise ValueError("Invalid actions")

    print("\n========== SIMULATION PREVIEW ==========")
    print("Scene:", args.scene)
    print("Prediction:", prediction)
    print("State:", state.shape)
    print("Actions:", actions.shape)

    model = mujoco.MjModel.from_xml_path(
        str(args.scene)
    )

    data = mujoco.MjData(model)

    joint_ids = []
    qpos_ids = []

    print("\n========== MODEL JOINTS ==========")

    for i in range(model.njnt):

        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            i
        )

        print(
            i,
            name,
            "range:",
            model.jnt_range[i]
        )

    for i in range(1, 7):

        name = f"joint{i}"

        jid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name
        )

        if jid < 0:
            raise RuntimeError(
                f"Joint not found: {name}"
            )

        if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
            raise RuntimeError(
                f"Unexpected joint type: {name}"
            )

        joint_ids.append(jid)
        qpos_ids.append(
            int(model.jnt_qposadr[jid])
        )

    qpos_ids = np.asarray(qpos_ids)

    ee_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        "link6"
    )

    if ee_id < 0:
        raise RuntimeError("link6 not found")

    config = json.loads(
        (ROOT / "configs/piper_h_hardware.json")
        .read_text()
    )

    hw_limits = np.radians(
        np.asarray(
            config["hardware_joint_limits_deg"]
        )
    )

    sdk_limits = np.asarray(
        config["sdk_joint_limits_rad"]
    )

    lower = np.maximum(
        hw_limits[:, 0],
        sdk_limits[:, 0]
    )

    upper = np.minimum(
        hw_limits[:, 1],
        sdk_limits[:, 1]
    )

    violations = (
        (actions[:, :6] < lower)
        |
        (actions[:, :6] > upper)
    )

    full_q = np.vstack([
        state[:6],
        actions[:, :6]
    ])

    fps = 20
    dt = 1.0 / fps

    velocity = np.diff(
        full_q, axis=0
    ) / dt

    acceleration = np.diff(
        velocity, axis=0
    ) / dt

    speed_limit = np.asarray(
        config["max_joint_speed_rad_s"]
    )

    acc_limit = np.asarray(
        config["max_joint_acc_rad_s2"]
    )

    print("\n========== ACTION AUDIT ==========")

    for i in range(6):

        print(
            f"J{i+1}:",
            f"limit violations={violations[:,i].sum()}/20,",
            f"max velocity={np.abs(velocity[:,i]).max():.3f},",
            f"max acceleration={np.abs(acceleration[:,i]).max():.3f}"
        )

    print(
        "Speed violations:",
        int((np.abs(velocity) > speed_limit).sum())
    )

    print(
        "Acceleration violations:",
        int((np.abs(acceleration) > acc_limit).sum())
    )

    print(
        "Negative gripper:",
        int((actions[:,6] < 0).sum())
    )

    ee_positions = []
    contact_counts = []

    for q in full_q:

        data.qpos[qpos_ids] = q
        data.qvel[:] = 0

        mujoco.mj_forward(model, data)

        ee_positions.append(
            data.xpos[ee_id].copy()
        )

        contact_counts.append(
            int(data.ncon)
        )

    ee_positions = np.asarray(
        ee_positions
    )

    movement = np.linalg.norm(
        ee_positions[-1] - ee_positions[0]
    )

    path_length = np.linalg.norm(
        np.diff(ee_positions, axis=0),
        axis=1
    ).sum()

    print("\n========== END EFFECTOR ==========")

    print("Start position:", ee_positions[0])
    print("End position:", ee_positions[-1])

    print(
        f"Net displacement: {movement*100:.3f} cm"
    )

    print(
        f"Path length: {path_length*100:.3f} cm"
    )

    print(
        "Detected contacts per pose:",
        contact_counts
    )

    report = {
        "prediction": str(prediction),
        "scene": str(args.scene),
        "playback_mode": "raw_kinematic_preview",
        "joint_mapping_verified": False,
        "gripper_geometry_replayed": False,
        "joint_limit_violations": int(violations.sum()),
        "violations_by_joint": violations.sum(axis=0).tolist(),
        "max_velocity_rad_s": np.abs(velocity).max(axis=0).tolist(),
        "max_acceleration_rad_s2": np.abs(acceleration).max(axis=0).tolist(),
        "net_displacement_cm": float(movement*100),
        "path_length_cm": float(path_length*100),
        "contact_counts": contact_counts,
        "real_motion_authorized": False
    }

    folder = prediction.parent

    np.save(
        folder / "sim_ee_positions.npy",
        ee_positions
    )

    (folder / "sim_report.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\nReport saved:", folder / "sim_report.json")

    print("\nOpening MuJoCo viewer...")
    print("Close viewer to exit.")
    print("Simulation only. No real robot commands.")

    data.qpos[qpos_ids] = state[:6]
    data.qvel[:] = 0

    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(
        model, data
    ) as viewer:

        viewer.cam.distance = 1.2
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -25

        viewer.cam.lookat[:] = [
            0.0, 0.0, 0.25
        ]

        frame = 0
        next_frame = time.monotonic()

        while viewer.is_running():

            if time.monotonic() >= next_frame:

                with viewer.lock():

                    data.qpos[qpos_ids] = full_q[frame]
                    data.qvel[:] = 0

                    mujoco.mj_forward(model, data)

                viewer.sync()

                frame += 1

                if frame >= len(full_q):

                    frame = 0
                    next_frame = time.monotonic() + 1.5

                else:

                    next_frame = (
                        time.monotonic()
                        + dt * args.slow
                    )

            time.sleep(0.01)


if __name__ == "__main__":
    main()
