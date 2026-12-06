import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "simulation/agilex_piper"

# =====================================
# 1. 加载No.2摄像头安装参数
# =====================================

records = json.loads(
    (ROOT / "results/wrist_tuning/candidates.json").read_text()
)

candidate = next(
    r for r in records if r["id"] == 2
)

robot_tree = ET.parse(DEST / "piper_pi05.xml")
robot = robot_tree.getroot()

camera = robot.find(".//camera[@name='wrist_camera']")

if camera is None:
    raise RuntimeError("Wrist camera not found")

quat = np.asarray(candidate["quat"], dtype=float)

# 摄像头向上微调5度，使夹爪尖端在画面中下移
angle = np.radians(5)

delta = np.array([
    np.cos(angle / 2),
    np.sin(angle / 2),
    0,
    0
])

new_quat = np.zeros(4)

mujoco.mju_mulQuat(new_quat, quat, delta)

for key in [
    "xyaxes", "axisangle", "euler", "zaxis", "quat"
]:
    camera.attrib.pop(key, None)

camera.set(
    "pos",
    " ".join(map(str, candidate["pos"]))
)

camera.set(
    "quat",
    " ".join(map(str, new_quat))
)

camera.set("fovy", "50")

# =====================================
# 2. 修改夹爪颜色
# =====================================

for name in ["link7", "link8"]:

    body = robot.find(f".//body[@name='{name}']")

    if body is None:
        raise RuntimeError(f"Missing {name}")

    for geom in body.findall(".//geom"):

        geom.attrib.pop("material", None)

        geom.set(
            "rgba",
            "0.035 0.035 0.04 1"
        )

robot_tree.write(
    DEST / "piper_pi05_v2.xml",
    encoding="unicode"
)

# =====================================
# 3. 生成浅色木纹纹理
# =====================================

rng = np.random.default_rng(42)

size = 1024

x, y = np.meshgrid(
    np.linspace(0, 1, size),
    np.linspace(0, 1, size)
)

grain = (
    4 * np.sin(2 * np.pi * (85*x + 0.3*np.sin(8*y)))
    + 2 * np.sin(2 * np.pi * 210*x)
    + rng.normal(0, 1.2, (size, size))
)

base_color = np.array([196, 184, 159])

texture = np.clip(
    base_color[None, None, :] + grain[:, :, None],
    0, 255
).astype(np.uint8)

Image.fromarray(texture).save(
    DEST / "pi05_wood_texture.png"
)

# =====================================
# 4. 创建红蓝两种任务场景
# =====================================

for task in ["red", "blue"]:

    tree = ET.parse(DEST / "scene_pi05.xml")

    root = tree.getroot()

    root.find("include").set(
        "file", "piper_pi05_v2.xml"
    )

    world = root.find("worldbody")

    asset = root.find("asset")

    if asset is None:
        asset = ET.SubElement(root, "asset")

    ET.SubElement(
        asset,
        "texture",
        {
            "name": "pi05_wood",
            "type": "2d",
            "file": str(DEST / "pi05_wood_texture.png")
        }
    )

    ET.SubElement(
        asset,
        "material",
        {
            "name": "pi05_table",
            "texture": "pi05_wood",
            "texrepeat": "3 3",
            "texuniform": "true",
            "reflectance": "0",
            "specular": "0.1",
            "shininess": "0.1"
        }
    )

    floor = world.find("geom[@name='floor']")

    if floor is None:
        raise RuntimeError("Floor not found")

    floor.set("material", "pi05_table")
    floor.set("rgba", "1 1 1 1")

    # 单任务仅保留对应颜色的方块
    for body in list(world.findall("body")):

        name = body.get("name")

        if name in ["red_cube", "blue_cube"]:
            if name != f"{task}_cube":
                world.remove(body)

    cube = world.find(
        f"body[@name='{task}_cube']"
    )

    cube.set("pos", "0.26 -0.035 0.016")

    box = world.find("body[@name='target_box']")

    box.set("pos", "0.39 0 0")

    # =================================
    # 5. 添加黑色定位胶带
    # 仅改变视觉，不参与物理碰撞
    # =================================

    tapes = [
        ("left",   "0.19 0.065",  "0.022 0.007"),
        ("right",  "0.19 -0.065", "0.022 0.007"),
        ("center1","0.19 0",      "0.027 0.008"),
        ("center2","0.19 -0.015", "0.008 0.022"),
        ("box1",   "0.315 0",     "0.007 0.075"),
        ("box2",   "0.39 0.06",   "0.075 0.007"),
        ("box3",   "0.39 -0.06",  "0.075 0.007")
    ]

    for name, pos, size_xy in tapes:

        ET.SubElement(
            world,
            "geom",
            {
                "name": "tape_" + name,
                "type": "box",
                "pos": pos + " 0.0007",
                "size": size_xy + " 0.0005",
                "rgba": "0.025 0.025 0.03 1",
                "contype": "0",
                "conaffinity": "0"
            }
        )

    path = DEST / f"scene_pi05_v2_{task}.xml"

    tree.write(path, encoding="unicode")

    # 检查XML是否可以正常加载
    model = mujoco.MjModel.from_xml_path(str(path))

    print(
        f"Created: {path.name} | "
        f"Cameras: {model.ncam} | "
        f"Bodies: {model.nbody}"
    )

print("\nSelected camera: No.2")
print("Camera pitch adjustment: 5 deg")
print("Wood texture added")
print("Black gripper added")
print("Black tape added")
print("Red/blue task scenes created")
print("Original XML unchanged")
print("SIMULATION ONLY")
