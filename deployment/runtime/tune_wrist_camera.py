import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent

SCENE = ROOT / "simulation/agilex_piper/scene_pi05.xml"

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)


def get_id(obj, name):

    idx = mujoco.mj_name2id(model, obj, name)

    if idx < 0:
        raise RuntimeError(f"Missing: {name}")

    return idx


# 与之前的虚拟观察姿态保持一致
angles = [-4, 1, -2, 3, 23, -2]

for i, angle in enumerate(angles, 1):

    jid = get_id(
        mujoco.mjtObj.mjOBJ_JOINT,
        f"joint{i}"
    )

    data.qpos[model.jnt_qposadr[jid]] = (
        np.radians(angle)
    )

mujoco.mj_forward(model, data)

link6 = get_id(mujoco.mjtObj.mjOBJ_BODY, "link6")
link7 = get_id(mujoco.mjtObj.mjOBJ_BODY, "link7")
link8 = get_id(mujoco.mjtObj.mjOBJ_BODY, "link8")

red = get_id(mujoco.mjtObj.mjOBJ_BODY, "red_cube")
box = get_id(mujoco.mjtObj.mjOBJ_BODY, "target_box")

cam = get_id(
    mujoco.mjtObj.mjOBJ_CAMERA,
    "wrist_camera"
)

assert model.cam_bodyid[cam] == link6

origin = data.xpos[link6].copy()

rotation = data.xmat[link6].reshape(3, 3).copy()

finger_center = (
    data.xpos[link7] + data.xpos[link8]
) / 2

target = (
    data.xpos[red] + data.xpos[box]
) / 2

target = target.copy()
target[2] = 0.025

# 根据夹爪到目标的方向确定水平观察方向
direction = target - finger_center
direction[2] = 0

norm = np.linalg.norm(direction)

if norm < 1e-8:
    raise RuntimeError("Invalid viewing direction")

direction /= norm


def camera_rotation(position, target):

    forward = target - position
    forward /= np.linalg.norm(forward)

    up = np.array([0., 0., 1.])

    right = np.cross(forward, up)
    right /= np.linalg.norm(right)

    up = np.cross(right, forward)

    # MuJoCo摄像头沿局部-Z方向观察
    return np.column_stack([
        right,
        up,
        -forward
    ])


folder = ROOT / "results/wrist_tuning"
folder.mkdir(parents=True, exist_ok=True)

renderer = mujoco.Renderer(
    model,
    height=480,
    width=640
)

# 搜索不同的后移距离和安装高度
back_distances = [0.06, 0.10, 0.14]
heights = [0.06, 0.10, 0.14]

records = []
images = []

try:

    for back in back_distances:

        for height in heights:

            index = len(records) + 1

            position = (
                finger_center
                - direction * back
                + np.array([0., 0., height])
            )

            world_rotation = camera_rotation(
                position, target
            )

            local_position = (
                rotation.T @ (position - origin)
            )

            local_rotation = (
                rotation.T @ world_rotation
            )

            quat = np.zeros(4)

            mujoco.mju_mat2Quat(
                quat,
                local_rotation.flatten()
            )

            model.cam_pos[cam] = local_position
            model.cam_quat[cam] = quat

            model.cam_fovy[cam] = 50

            mujoco.mj_forward(model, data)

            renderer.update_scene(
                data,
                camera="wrist_camera"
            )

            rgb = renderer.render().copy()

            image = Image.fromarray(rgb)

            image.save(
                folder / f"candidate_{index:02d}.png"
            )

            images.append(image)

            record = {
                "id": index,
                "back_m": back,
                "height_m": height,
                "pos": local_position.tolist(),
                "quat": quat.tolist(),
                "fovy": 50
            }

            records.append(record)

            print(
                f"Candidate {index}: "
                f"back={back:.2f}m, "
                f"height={height:.2f}m"
            )

finally:

    renderer.close()

# 生成九宫格对比图
w, h = 400, 300

sheet = Image.new(
    "RGB",
    (w * 3, (h + 30) * 3),
    "#202020"
)

draw = ImageDraw.Draw(sheet)

for i, image in enumerate(images):

    x = (i % 3) * w
    y = (i // 3) * (h + 30)

    sheet.paste(
        image.resize((w, h)),
        (x, y)
    )

    record = records[i]

    draw.text(
        (x + 10, y + h + 7),
        f"No.{i+1} | "
        f"Back {record['back_m']*100:.0f}cm | "
        f"Height {record['height_m']*100:.0f}cm",
        fill="white"
    )

sheet.save(folder / "comparison.png")

(folder / "candidates.json").write_text(
    json.dumps(records, indent=2)
)

print("\nCamera candidates generated.")
print("Saved:", folder / "comparison.png")
print("Original XML unchanged.")
print("SIMULATION ONLY")
