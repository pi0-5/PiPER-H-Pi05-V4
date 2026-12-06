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

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

print("\n========== ACTUATOR MAPPING ==========")

for i in range(model.nu):

    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        i
    )

    print(
        f"Actuator {i}:",
        name,
        "transmission:", model.actuator_trntype[i],
        "target:", model.actuator_trnid[i].tolist(),
        "ctrlrange:", model.actuator_ctrlrange[i],
        "gain:", model.actuator_gainprm[i, 0]
    )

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
        or not np.isclose(model.actuator_gear[aid, 0], 1)
    ):
        raise RuntimeError("Position actuator not verified")

    aids.append(aid)

# 使用之前验证过的仿真候选增益
model.actuator_gainprm[aids[4], 0] = 80
model.actuator_biasprm[aids[4], 1] = -80

mujoco.mj_resetData(model, data)

initial = data.qpos[qids].copy()

data.ctrl[aids] = initial

mujoco.mj_forward(model, data)

# 六关节虚拟测试幅度，单位为度
amplitude_deg = np.array([
    5,
    10,
    -10,
    5,
    15,
    5
])

amplitude = np.radians(amplitude_deg)

duration = 10.0

dt = float(model.opt.timestep)

steps = int(duration / dt)

targets = []
actuals = []
velocities = []
timestamps = []
contact_counts = []
contact_pairs = {}

print("\n========== MULTI-JOINT TEST ==========")
print("Initial:", np.degrees(initial))
print("Amplitude:", amplitude_deg)
print("Duration:", duration)

for step in range(steps):

    t = (step + 1) * dt

    phase = (
        1 - np.cos(
            2 * np.pi * t / duration
        )
    ) / 2

    target = initial + amplitude * phase

    for i, jid in enumerate(joint_ids):

        lo, hi = model.jnt_range[jid]

        if (
            model.jnt_limited[jid]
            and not lo <= target[i] <= hi
        ):
            raise RuntimeError(
                f"Joint limit: J{i+1}"
            )

        aid = aids[i]
        lo, hi = model.actuator_ctrlrange[aid]

        if (
            model.actuator_ctrllimited[aid]
            and not lo <= target[i] <= hi
        ):
            raise RuntimeError(
                f"Actuator limit: J{i+1}"
            )

    data.ctrl[aids] = target

    mujoco.mj_step(model, data)

    actual = data.qpos[qids].copy()
    velocity = data.qvel[vids].copy()

    if (
        not np.isfinite(actual).all()
        or not np.isfinite(velocity).all()
    ):
        raise RuntimeError("Simulation instability")

    if not np.isclose(
        data.time,
        (step + 1) * dt,
        atol=1e-7
    ):
        raise RuntimeError("Unexpected simulation reset")

    targets.append(target.copy())
    actuals.append(actual)
    velocities.append(velocity)
    timestamps.append(float(data.time))
    contact_counts.append(int(data.ncon))

    # 记录具体接触对象
    for c in data.contact[:data.ncon]:

        names = []

        for gid in (c.geom1, c.geom2):

            bid = model.geom_bodyid[gid]

            name = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_BODY,
                bid
            )

            names.append(name or f"body_{bid}")

        pair = " <-> ".join(sorted(names))

        contact_pairs[pair] = (
            contact_pairs.get(pair, 0) + 1
        )

targets = np.asarray(targets)
actuals = np.asarray(actuals)
velocities = np.asarray(velocities)

errors = np.degrees(actuals - targets)

mae = np.mean(np.abs(errors), axis=0)

rmse = np.sqrt(
    np.mean(errors ** 2, axis=0)
)

max_error = np.max(
    np.abs(errors), axis=0
)

max_vel = np.max(
    np.abs(velocities), axis=0
)

print("\n========== TRACKING RESULTS ==========")

for i in range(6):

    print(
        f"J{i+1}: "
        f"MAE={mae[i]:.4f} deg | "
        f"RMSE={rmse[i]:.4f} deg | "
        f"MAX={max_error[i]:.4f} deg | "
        f"VEL={max_vel[i]:.4f} rad/s"
    )

print("\n========== CONTACT OBJECTS ==========")

for pair, count in sorted(
    contact_pairs.items(),
    key=lambda item: item[1],
    reverse=True
):

    print(pair, ":", count)

print("\n========== GRIPPER MAPPING ==========")

gripper_info = []

for name in ["joint7", "joint8"]:

    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )

    if jid < 0:

        print(name, "not found")
        continue

    direct_actuators = [
        a for a in range(model.nu)
        if (
            model.actuator_trntype[a]
            == mujoco.mjtTrn.mjTRN_JOINT
            and model.actuator_trnid[a, 0] == jid
        )
    ]

    info = {
        "name": name,
        "type": int(model.jnt_type[jid]),
        "axis": model.jnt_axis[jid].tolist(),
        "range": model.jnt_range[jid].tolist(),
        "direct_actuators": direct_actuators
    }

    gripper_info.append(info)

    print(json.dumps(info, indent=2))

folder = (
    ROOT / "results/multi_joint"
    / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

folder.mkdir(parents=True)

np.savez_compressed(
    folder / "tracking.npz",
    timestamps=timestamps,
    targets=targets,
    actuals=actuals,
    velocities=velocities,
    contacts=contact_counts
)

report = {
    "test": "six_joint_coordination",
    "duration_s": duration,
    "amplitude_deg": amplitude_deg.tolist(),
    "mae_deg": mae.tolist(),
    "rmse_deg": rmse.tolist(),
    "max_error_deg": max_error.tolist(),
    "max_velocity_rad_s": max_vel.tolist(),
    "contact_pairs": contact_pairs,
    "gripper_info": gripper_info,
    "gripper_motion_tested": False,
    "simulation_only": True,
    "real_motion_authorized": False
}

(folder / "report.json").write_text(
    json.dumps(report, indent=2)
)

print("\nSaved:", folder)
print("SIMULATION ONLY")
