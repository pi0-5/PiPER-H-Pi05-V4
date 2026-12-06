from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

DEST = ROOT / "simulation/agilex_piper"

OUTPUT = ROOT / "results/sim_vision_v2"

OUTPUT.mkdir(parents=True, exist_ok=True)

angles = [-4, 1, -2, 3, 23, -2]

for task in ["red", "blue"]:

    scene = DEST / f"scene_pi05_v2_{task}.xml"

    model = mujoco.MjModel.from_xml_path(str(scene))

    data = mujoco.MjData(model)

    for i, angle in enumerate(angles, 1):

        jid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            f"joint{i}"
        )

        data.qpos[model.jnt_qposadr[jid]] = (
            np.radians(angle)
        )

    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(
        model,
        height=480,
        width=640
    )

    try:

        for camera in ["wrist_camera", "top_camera"]:

            renderer.update_scene(data, camera=camera)

            rgb = renderer.render().copy()

            path = OUTPUT / f"{task}_{camera}.png"

            Image.fromarray(rgb).save(path)

            print("Saved:", path)

    finally:

        renderer.close()

print("SIMULATION ONLY")
