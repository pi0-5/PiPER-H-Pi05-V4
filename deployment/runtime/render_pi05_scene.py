from pathlib import Path

import mujoco
import numpy as np

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

SCENE = ROOT / "simulation/agilex_piper/scene_pi05.xml"

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# 设置仿真观察姿态
angles_deg = [
    -4,
    1,
    -2,
    3,
    23,
    -2
]

for i, angle in enumerate(angles_deg, 1):

    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        f"joint{i}"
    )

    if jid < 0:
        raise RuntimeError("Joint not found")

    data.qpos[
        model.jnt_qposadr[jid]
    ] = np.radians(angle)

mujoco.mj_forward(model, data)

folder = ROOT / "results/sim_vision"

folder.mkdir(
    parents=True,
    exist_ok=True
)

renderer = mujoco.Renderer(
    model,
    height=480,
    width=640
)

try:

    for camera in [
        "wrist_camera",
        "top_camera"
    ]:

        renderer.update_scene(
            data,
            camera=camera
        )

        rgb = renderer.render()

        output = folder / f"{camera}.png"

        Image.fromarray(rgb).save(output)

        print(
            camera,
            rgb.shape,
            "Saved:", output
        )

finally:

    renderer.close()

print("SIMULATION ONLY")
