import xml.etree.ElementTree as ET
import shutil
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

SOURCE = (
    Path.home()
    / "robot_arm/mujoco_menagerie/agilex_piper"
)

DEST = ROOT / "simulation/agilex_piper"

DEST.mkdir(parents=True, exist_ok=True)

# 保留网格模型及其他资源
shutil.copytree(
    SOURCE,
    DEST,
    dirs_exist_ok=True
)

robot_file = DEST / "piper.xml"

tree = ET.parse(robot_file)
robot_root = tree.getroot()

link6 = robot_root.find(".//body[@name='link6']")

if link6 is None:
    raise RuntimeError("link6 not found")

# 初始摄像头安装参数，仅用于仿真视角调试
ET.SubElement(
    link6,
    "camera",
    {
        "name": "wrist_camera",
        "mode": "fixed",
        "pos": "0.04 0 0.04",
        "xyaxes": "0 1 0 -0.7071 0 0.7071",
        "fovy": "50"
    }
)

tree.write(
    DEST / "piper_pi05.xml",
    encoding="unicode"
)

# 基于已有视觉场景创建新场景
scene_tree = ET.parse(
    DEST / "scene_vision.xml"
)

scene_root = scene_tree.getroot()

include = scene_root.find("include")

if include is None:
    raise RuntimeError("Robot include not found")

include.set("file", "piper_pi05.xml")

world = scene_root.find("worldbody")

if world is None:
    raise RuntimeError("worldbody not found")

# 删除原有单方块
for body in list(world.findall("body")):

    if body.get("name") == "target_cube":
        world.remove(body)

# 创建红蓝方块
def add_cube(name, pos, color):

    body = ET.SubElement(
        world,
        "body",
        {
            "name": name,
            "pos": pos
        }
    )

    ET.SubElement(body, "freejoint")

    ET.SubElement(
        body,
        "geom",
        {
            "name": name + "_geom",
            "type": "box",
            "size": "0.015 0.015 0.015",
            "rgba": color,
            "mass": "0.03",
            "friction": "1 0.01 0.001"
        }
    )

add_cube(
    "red_cube",
    "0.25 -0.06 0.016",
    "0.9 0.03 0.03 1"
)

add_cube(
    "blue_cube",
    "0.25 0.06 0.016",
    "0.03 0.15 0.9 1"
)

# 创建透明目标容器
box = ET.SubElement(
    world,
    "body",
    {
        "name": "target_box",
        "pos": "0.35 0 0"
    }
)

walls = [
    ("bottom", "0 0 0.003", "0.065 0.055 0.003"),
    ("left", "-0.062 0 0.035", "0.003 0.055 0.035"),
    ("right", "0.062 0 0.035", "0.003 0.055 0.035"),
    ("front", "0 -0.052 0.035", "0.065 0.003 0.035"),
    ("back", "0 0.052 0.035", "0.065 0.003 0.035")
]

for name, pos, size in walls:

    ET.SubElement(
        box,
        "geom",
        {
            "name": "box_" + name,
            "type": "box",
            "pos": pos,
            "size": size,
            "rgba": "0.8 0.9 1 0.3"
        }
    )

scene_path = DEST / "scene_pi05.xml"

scene_tree.write(
    scene_path,
    encoding="unicode"
)

model = mujoco.MjModel.from_xml_path(
    str(scene_path)
)

print("\n========== NEW PI05 SCENE ==========")

print("Scene:", scene_path)
print("Cameras:", model.ncam)
print("Bodies:", model.nbody)
print("Actuators:", model.nu)

for i in range(model.ncam):

    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_CAMERA,
        i
    )

    print("Camera:", name)

print("Scene created successfully")
print("Original simulation files unchanged")
print("SIMULATION ONLY")
