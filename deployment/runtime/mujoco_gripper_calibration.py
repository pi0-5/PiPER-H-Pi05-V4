import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

SCENE = (
    Path.home()
    / "robot_arm/mujoco_menagerie/agilex_piper/scene.xml"
)

model = mujoco.MjModel.from_xml_path(str(SCENE))

data = mujoco.MjData(model)


def get_id(obj, name):

    idx = mujoco.mj_name2id(model, obj, name)

    if idx < 0:
        raise RuntimeError(f"Missing object: {name}")

    return idx


j7 = get_id(mujoco.mjtObj.mjOBJ_JOINT, "joint7")
j8 = get_id(mujoco.mjtObj.mjOBJ_JOINT, "joint8")

q7 = int(model.jnt_qposadr[j7])
q8 = int(model.jnt_qposadr[j8])

b7 = get_id(mujoco.mjtObj.mjOBJ_BODY, "link7")
b8 = get_id(mujoco.mjtObj.mjOBJ_BODY, "link8")

aid = get_id(
    mujoco.mjtObj.mjOBJ_ACTUATOR,
    "gripper"
)

if (
    model.actuator_trntype[aid]
    != mujoco.mjtTrn.mjTRN_JOINT
    or model.actuator_trnid[aid, 0] != j7
):
    raise RuntimeError("Unexpected gripper actuator mapping")

print("\n========== EQUALITY CONSTRAINTS ==========")

for i in range(model.neq):

    print(
        "Constraint:", i,
        "type:", model.eq_type[i],
        "obj1:", model.eq_obj1id[i],
        "obj2:", model.eq_obj2id[i],
        "data:", model.eq_data[i].tolist()
    )

print("\n========== GRIPPER CALIBRATION ==========")

results = []

controls = np.linspace(0, 0.035, 8)

dt = float(model.opt.timestep)

for ctrl in controls:

    mujoco.mj_resetData(model, data)

    data.ctrl[aid] = ctrl

    # 每组控制量独立仿真3秒
    for _ in range(int(3.0 / dt)):

        mujoco.mj_step(model, data)

    if not np.isfinite(data.qpos).all():
        raise RuntimeError("Invalid simulation state")

    if not np.isfinite(data.qvel).all():
        raise RuntimeError("Invalid simulation velocity")

    p7 = float(data.qpos[q7])
    p8 = float(data.qpos[q8])

    travel = abs(p7) + abs(p8)

    coupling_error = abs(p7 + p8)

    body_distance = float(
        np.linalg.norm(
            data.xpos[b7] - data.xpos[b8]
        )
    )

    record = {
        "control_m": float(ctrl),
        "joint7_m": p7,
        "joint8_m": p8,
        "total_joint_travel_m": travel,
        "coupling_error_m": coupling_error,
        "body_origin_distance_m": body_distance,
        "contact_count": int(data.ncon)
    }

    results.append(record)

    print(
        f"CTRL={ctrl*1000:6.2f} mm | "
        f"J7={p7*1000:7.3f} mm | "
        f"J8={p8*1000:7.3f} mm | "
        f"Travel={travel*1000:7.3f} mm | "
        f"Coupling error={coupling_error*1000:.3f} mm | "
        f"Body distance={body_distance*1000:.3f} mm"
    )

x = np.asarray([
    r["control_m"] for r in results
])

y = np.asarray([
    r["total_joint_travel_m"]
    for r in results
])

slope, intercept = np.polyfit(x, y, 1)

estimated = slope * x + intercept

rmse = float(
    np.sqrt(np.mean((estimated - y)**2))
)

print("\n========== FITTING RESULTS ==========")

print(f"Slope: {slope:.6f}")
print(f"Intercept: {intercept*1000:.6f} mm")
print(f"RMSE: {rmse*1000:.6f} mm")

folder = ROOT / "results/gripper_calibration"
folder.mkdir(parents=True, exist_ok=True)

report = {
    "results": results,
    "joint_travel_fit_slope": float(slope),
    "joint_travel_fit_intercept_m": float(intercept),
    "fit_rmse_m": rmse,
    "physical_jaw_gap_verified": False,
    "real_gripper_mapping_verified": False,
    "simulation_only": True,
    "real_motion_authorized": False
}

(folder / "report.json").write_text(
    json.dumps(report, indent=2)
)

print("\nSaved:", folder / "report.json")
print("SIMULATION ONLY")
