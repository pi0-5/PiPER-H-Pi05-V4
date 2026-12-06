import argparse
import json
import time
from pathlib import Path
from datetime import datetime

import mujoco
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parent.parent

SCENE = (
    Path.home()
    / "robot_arm/mujoco_menagerie/agilex_piper/scene.xml"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--headless",
        action="store_true"
    )

    parser.add_argument(
        "--j5-kp",
        type=float,
        default=None
    )

    args = parser.parse_args()

    if args.j5_kp is not None:
        if not np.isfinite(args.j5_kp) or args.j5_kp <= 0:
            raise ValueError("Invalid J5 Kp")

    model = mujoco.MjModel.from_xml_path(
        str(SCENE)
    )

    data = mujoco.MjData(model)

    joint_ids = []
    qpos_ids = []
    qvel_ids = []
    actuator_ids = []

    print("\n========== MODEL MAPPING ==========")

    for i in range(1, 7):

        name = f"joint{i}"

        jid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name
        )

        if jid < 0:
            raise RuntimeError(
                f"Missing joint: {name}"
            )

        matches = []

        for aid in range(model.nu):

            if (
                model.actuator_trntype[aid]
                == mujoco.mjtTrn.mjTRN_JOINT
                and model.actuator_trnid[aid, 0] == jid
            ):
                matches.append(aid)

        if len(matches) != 1:
            raise RuntimeError(
                f"Unexpected actuator mapping: {name}"
            )

        aid = matches[0]

        # 仅接受标准位置伺服形式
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
                f"{name}: position actuator not verified"
            )

        joint_ids.append(jid)

        qpos_ids.append(
            int(model.jnt_qposadr[jid])
        )

        qvel_ids.append(
            int(model.jnt_dofadr[jid])
        )

        actuator_ids.append(aid)

        print(
            name,
            "actuator:", aid,
            "kp:", gain,
            "ctrlrange:",
            model.actuator_ctrlrange[aid]
        )

    qpos_ids = np.asarray(qpos_ids)
    qvel_ids = np.asarray(qvel_ids)
    actuator_ids = np.asarray(actuator_ids)

    if args.j5_kp is not None:

        aid = actuator_ids[4]

        original = float(
            model.actuator_gainprm[aid, 0]
        )

        model.actuator_gainprm[aid, 0] = args.j5_kp
        model.actuator_biasprm[aid, 1] = -args.j5_kp

        print(
            f"J5 simulation Kp: "
            f"{original} -> {args.j5_kp}"
        )

    # 初始化到模型默认姿态
    mujoco.mj_resetData(model, data)

    initial = data.qpos[qpos_ids].copy()

    data.ctrl[actuator_ids] = initial

    mujoco.mj_forward(model, data)

    print("\nInitial joints (deg):")
    print(np.degrees(initial))

    # 构造合法的虚拟测试轨迹
    # 只测试J5小幅往返
    duration = 6.0

    amplitude = np.radians(5)

    dt = float(model.opt.timestep)

    steps = int(duration / dt)

    targets = []
    actuals = []
    velocities = []
    timestamps = []
    contacts = []

    def target_at(t):

        q = initial.copy()

        q[4] += amplitude * (
            1 - np.cos(
                2 * np.pi * t / duration
            )
        ) / 2

        return q

    def step_once():

        target = target_at(data.time + dt)

        for i, jid in enumerate(joint_ids):

            lo, hi = model.jnt_range[jid]

            if (
                model.jnt_limited[jid]
                and not lo <= target[i] <= hi
            ):
                raise RuntimeError(
                    f"Joint limit: J{i+1}"
                )

            aid = actuator_ids[i]

            lo, hi = model.actuator_ctrlrange[aid]

            if (
                model.actuator_ctrllimited[aid]
                and not lo <= target[i] <= hi
            ):
                raise RuntimeError(
                    f"Actuator limit: J{i+1}"
                )

        data.ctrl[actuator_ids] = target

        mujoco.mj_step(model, data)

        actual = data.qpos[qpos_ids].copy()
        velocity = data.qvel[qvel_ids].copy()

        if not np.isfinite(actual).all():
            raise RuntimeError(
                "Invalid simulation feedback"
            )

        if not np.isfinite(velocity).all():
            raise RuntimeError(
                "Invalid simulation velocity"
            )

        targets.append(target.copy())

        actuals.append(actual)

        velocities.append(velocity)

        timestamps.append(float(data.time))

        contacts.append(int(data.ncon))

    if args.headless:

        for _ in range(steps):
            step_once()

    else:

        with mujoco.viewer.launch_passive(
            model, data
        ) as viewer:

            viewer.cam.distance = 1.2
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -25

            viewer.cam.lookat[:] = [
                0, 0, 0.25
            ]

            for i in range(steps):

                if not viewer.is_running():
                    break

                start = time.perf_counter()

                with viewer.lock():
                    step_once()

                if i % 10 == 0:
                    viewer.sync()

                remaining = dt - (
                    time.perf_counter() - start
                )

                if remaining > 0:
                    time.sleep(remaining)

    if not targets:
        raise RuntimeError("No simulation samples")

    targets = np.asarray(targets)
    actuals = np.asarray(actuals)
    velocities = np.asarray(velocities)

    error_deg = np.degrees(
        actuals - targets
    )

    mae = np.mean(
        np.abs(error_deg),
        axis=0
    )

    rmse = np.sqrt(
        np.mean(error_deg ** 2, axis=0)
    )

    max_error = np.max(
        np.abs(error_deg),
        axis=0
    )

    print("\n========== TRACKING RESULTS ==========")

    for i in range(6):

        print(
            f"J{i+1}: "
            f"MAE={mae[i]:.4f} deg, "
            f"RMSE={rmse[i]:.4f} deg, "
            f"MAX={max_error[i]:.4f} deg"
        )

    folder = (
        ROOT
        / "results"
        / "mujoco_dynamics"
        / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        folder / "tracking.npz",
        timestamps=timestamps,
        targets=targets,
        actuals=actuals,
        velocities=velocities,
        contacts=contacts
    )

    report = {
        "backend": "MUJOCO",
        "test": "J5_small_motion",
        "joint_kp": [
            float(model.actuator_gainprm[a, 0])
            for a in actuator_ids
        ],
        "simulation_timestep_s": dt,
        "sample_count": len(targets),
        "completed": len(targets) == steps,
        "mae_deg": mae.tolist(),
        "rmse_deg": rmse.tolist(),
        "max_error_deg": max_error.tolist(),
        "max_velocity_rad_s": (
            np.abs(velocities).max(axis=0).tolist()
        ),
        "max_contacts": int(max(contacts)),
        "real_motion_authorized": False
    }

    (folder / "report.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\nSaved:", folder)

    print("SIMULATION ONLY")


if __name__ == "__main__":
    main()
