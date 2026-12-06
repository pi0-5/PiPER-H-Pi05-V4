import json
from pathlib import Path
from datetime import datetime

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

SCENE = (
    Path.home()
    / "robot_arm/mujoco_menagerie/agilex_piper/scene.xml"
)

KP_LIST = [10, 20, 30, 40, 60, 80]

DURATION = 6.0
AMPLITUDE = np.radians(5)


def evaluate(kp):

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)

    joint_ids = [
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            f"joint{i}"
        )
        for i in range(1, 7)
    ]

    if min(joint_ids) < 0:
        raise RuntimeError("Joint mapping failed")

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

        aids.append(matches[0])

    aid = aids[4]

    original_kp = float(
        model.actuator_gainprm[aid, 0]
    )

    if (
        model.actuator_gaintype[aid]
        != mujoco.mjtGain.mjGAIN_FIXED
        or model.actuator_biastype[aid]
        != mujoco.mjtBias.mjBIAS_AFFINE
        or not np.isclose(
            model.actuator_biasprm[aid, 1],
            -original_kp
        )
        or not np.isclose(
            model.actuator_gear[aid, 0], 1
        )
    ):
        raise RuntimeError(
            "Position actuator not verified"
        )

    # 临时修改虚拟J5的位置增益
    model.actuator_gainprm[aid, 0] = kp
    model.actuator_biasprm[aid, 1] = -kp

    mujoco.mj_resetData(model, data)

    initial = data.qpos[qids].copy()

    data.ctrl[aids] = initial

    mujoco.mj_forward(model, data)

    dt = model.opt.timestep

    errors = []
    velocities = []
    contacts = []
    targets = []
    actuals = []

    steps = int(DURATION / dt)

    for step in range(steps):

        t = (step + 1) * dt

        target = initial.copy()

        target[4] += AMPLITUDE * (
            1 - np.cos(
                2 * np.pi * t / DURATION
            )
        ) / 2

        data.ctrl[aids] = target

        mujoco.mj_step(model, data)

        actual = data.qpos[qids].copy()
        velocity = data.qvel[vids].copy()

        if (
            not np.isfinite(actual).all()
            or not np.isfinite(velocity).all()
        ):
            raise RuntimeError(
                "Simulation became unstable"
            )

        if not np.isclose(
            data.time,
            (step + 1) * dt,
            atol=1e-7
        ):
            raise RuntimeError(
                "Unexpected simulation time reset"
            )

        errors.append(
            np.degrees(actual - target)
        )

        targets.append(
            np.degrees(target[4])
        )

        actuals.append(
            np.degrees(actual[4])
        )

        velocities.append(
            velocity.copy()
        )

        contacts.append(
            int(data.ncon)
        )

    errors = np.asarray(errors)
    velocities = np.asarray(velocities)
    targets = np.asarray(targets)
    actuals = np.asarray(actuals)

    report = {
        "kp": kp,
        "original_kp": original_kp,
        "j5_mae_deg": float(
            np.mean(np.abs(errors[:, 4]))
        ),
        "j5_rmse_deg": float(
            np.sqrt(np.mean(errors[:, 4] ** 2))
        ),
        "j5_max_error_deg": float(
            np.max(np.abs(errors[:, 4]))
        ),
        "j5_max_velocity_rad_s": float(
            np.max(np.abs(velocities[:, 4]))
        ),
        "j5_max_actual_deg": float(
            np.max(actuals)
        ),
        "j5_final_error_deg": float(
            errors[-1, 4]
        ),
        "max_contacts": int(max(contacts)),
        "real_motion_authorized": False
    }

    return report, targets, actuals


def main():

    folder = (
        ROOT / "results/controller_tuning"
        / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    folder.mkdir(parents=True)

    results = []

    print("\n========== J5 CONTROLLER TUNING ==========")

    for kp in KP_LIST:

        try:

            report, targets, actuals = evaluate(kp)

            results.append(report)

            np.savez_compressed(
                folder / f"kp_{kp}.npz",
                targets_deg=targets,
                actuals_deg=actuals
            )

            print(
                f"Kp={kp:3d} | "
                f"MAE={report['j5_mae_deg']:.4f} deg | "
                f"RMSE={report['j5_rmse_deg']:.4f} deg | "
                f"MAX={report['j5_max_error_deg']:.4f} deg | "
                f"Velocity={report['j5_max_velocity_rad_s']:.4f} rad/s"
            )

        except Exception as e:

            print(f"Kp={kp}: FAILED: {e}")

    if not results:
        raise RuntimeError("All tests failed")

    best = min(
        results,
        key=lambda x: x["j5_rmse_deg"]
    )

    summary = {
        "results": results,
        "lowest_rmse_candidate": best,
        "simulation_only": True,
        "real_motion_authorized": False
    }

    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n========== LOWEST RMSE CANDIDATE ==========")

    print(json.dumps(best, indent=2))

    print("\nSaved:", folder)
    print("SIMULATION ONLY")


if __name__ == "__main__":
    main()
