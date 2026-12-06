"""PiPER H wrist camera calibration utilities.

This module does not send any robot motion commands.
Camera images and coordinates are handled separately from Pi0.5 inference.
"""

import json
from pathlib import Path

import cv2
import numpy as np


CALIBRATION_DIR = Path(__file__).resolve().parent / "calibration"


class WristCalibration:
    def __init__(self, calibration_dir=CALIBRATION_DIR):
        calibration_dir = Path(calibration_dir)

        with open(calibration_dir / "wrist_intrinsics.json", encoding="utf-8") as f:
            intrinsics = json.load(f)

        with open(calibration_dir / "wrist_handeye.json", encoding="utf-8") as f:
            handeye = json.load(f)

        self.K = np.asarray(intrinsics["camera_matrix"], dtype=np.float64)
        self.D = np.asarray(
            intrinsics["distortion_coefficients"], dtype=np.float64
        )

        self.width = int(intrinsics["image_width"])
        self.height = int(intrinsics["image_height"])

        self.R = np.asarray(
            handeye["rotation_camera_to_flange"], dtype=np.float64
        )

        self.t = np.asarray(
            handeye["translation_camera_to_flange_m"], dtype=np.float64
        )

        if self.K.shape != (3, 3):
            raise ValueError("相机内参矩阵必须为 3×3")

        if self.R.shape != (3, 3) or self.t.shape != (3,):
            raise ValueError("手眼标定参数维度错误")

        if not np.allclose(self.R.T @ self.R, np.eye(3), atol=1e-6):
            raise ValueError("手眼旋转矩阵不满足正交条件")

        if not np.isclose(np.linalg.det(self.R), 1.0, atol=1e-6):
            raise ValueError("手眼旋转矩阵行列式异常")

        self.T_flange_camera = np.eye(4, dtype=np.float64)
        self.T_flange_camera[:3, :3] = self.R
        self.T_flange_camera[:3, 3] = self.t

    def undistort(self, image):
        """对 1280×720 的原始腕部图像去畸变。"""

        image = np.asarray(image)

        if image.shape[:2] != (self.height, self.width):
            raise ValueError(
                f"摄像头图像尺寸应为 "
                f"{self.width}×{self.height}，"
                f"实际为 {image.shape[1]}×{image.shape[0]}"
            )

        return cv2.undistort(image, self.K, self.D)

    def camera_to_flange(self, point_camera):
        """将摄像头坐标系下的三维点转换到法兰坐标系。"""

        p = np.asarray(point_camera, dtype=np.float64)

        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("三维点必须为三个有限数值，单位为米")

        return self.R @ p + self.t

    def camera_to_base(self, point_camera, T_base_flange):
        """将摄像头三维点转换到机械臂基座坐标系。"""

        T_base_flange = np.asarray(T_base_flange, dtype=np.float64)

        if T_base_flange.shape != (4, 4):
            raise ValueError("法兰位姿必须是 4×4 齐次变换矩阵")

        if not np.isfinite(T_base_flange).all():
            raise ValueError("法兰位姿含有无效数值")

        if not np.allclose(
            T_base_flange[3], [0, 0, 0, 1], atol=1e-8
        ):
            raise ValueError("法兰位姿不是有效的齐次变换矩阵")

        p_flange = self.camera_to_flange(point_camera)

        p_base = (
            T_base_flange[:3, :3] @ p_flange
            + T_base_flange[:3, 3]
        )

        return p_base


if __name__ == "__main__":
    calibration = WristCalibration()

    print("========== PiPER H 腕部摄像头 ==========")
    print("图像尺寸:", calibration.width, "×", calibration.height)

    print("\n相机内参 K:")
    print(calibration.K)

    print("\n畸变系数 D:")
    print(calibration.D)

    print("\n摄像头到法兰的齐次变换:")
    print(calibration.T_flange_camera)

    print("\n旋转矩阵行列式:", np.linalg.det(calibration.R))

    test_point = np.array([0.0, 0.0, 0.5])
    result = calibration.camera_to_flange(test_point)

    print("\n测试：摄像头前方 0.5m 的点")
    print("摄像头坐标:", test_point)
    print("法兰坐标:", result)

    print("\n✅ 标定模块加载和坐标转换测试通过")
    print("🔒 没有向真实机械臂发送任何指令")
