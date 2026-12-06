"""PiPER π0.5 data contract. This module NEVER commands a robot."""
from __future__ import annotations
import json
import socket
from datetime import datetime
from pathlib import Path
import numpy as np

PROMPT = '把红色方块放到蓝色区域'
# SIMULATION ONLY: obtained from the user's currently working MuJoCo PiPER model.
# Not certified as Piper H real hardware limits.
SIM_ARM_LIMITS = np.array([
    [-2.618, 2.618], [0.0, 3.14], [-2.697, 0.0],
    [-1.832, 1.832], [-1.22, 1.22], [-3.14, 3.14],
], dtype=np.float64)


def get_client(host: str, port: int):
    """Fail quickly if unreachable; official OpenPI client otherwise retries forever."""
    if host in ('0.0.0.0', '::'):
        raise ValueError('服务端地址不能使用0.0.0.0，请改为服务器实际IP或127.0.0.1')
    try:
        with socket.create_connection((host, int(port)), timeout=3):
            pass
    except OSError as exc:
        raise ConnectionError(f'无法连接π0.5推理服务器 {host}:{port}；检查服务器是否启动、网络/SSH隧道。{exc}') from exc
    from openpi_client.websocket_client_policy import WebsocketClientPolicy
    return WebsocketClientPolicy(host=host, port=int(port))


def assert_rgb(image, name):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f'{name} 必须是 [H,W,3] RGB, 实际 {image.shape}')
    if image.dtype != np.uint8:
        raise ValueError(f'{name} 必须是 uint8 RGB，实际 {image.dtype}')
    return image


def check_state(state):
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (7,) or not np.isfinite(state).all():
        raise ValueError(f'模型状态必须是7个有限浮点数（关节rad×6+归一化夹爪），实际 {state}')
    if not -0.1 <= state[-1] <= 1.1:
        raise ValueError(f'夹爪归一化状态异常: {state[-1]:.4f}')
    return state


def pack_observation(top_rgb, wrist_rgb, state, prompt=PROMPT, *, camera_mode="dual"):
    from openpi_client import image_tools
    if camera_mode not in ('wrist_only', 'dual'):
        raise ValueError(f'未知摄像头模式: {camera_mode}')
    wrist = assert_rgb(wrist_rgb, '腕部相机')
    top = assert_rgb(top_rgb, '外部相机') if camera_mode == 'dual' else np.zeros_like(wrist)
    if camera_mode == 'dual' and top_rgb is None:
        raise ValueError('双摄模式缺少外部相机图像')
    s = check_state(state)
    return {
        'observation/image': image_tools.convert_to_uint8(image_tools.resize_with_pad(top, 224, 224)),
        'observation/wrist_image': image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, 224, 224)),
        'observation/image_mask': np.bool_(camera_mode == 'dual'),
        'observation/state': s,
        'prompt': str(prompt),
    }


def infer(client, top, wrist, state, prompt=PROMPT, *, camera_mode="dual"):
    result = client.infer(pack_observation(top, wrist, state, prompt, camera_mode=camera_mode))
    if 'actions' not in result:
        raise RuntimeError(f'服务器未返回 actions，返回键: {list(result)}')
    actions = np.asarray(result['actions'], dtype=np.float64)
    if actions.shape != (10, 7) or not np.isfinite(actions).all():
        raise RuntimeError(f'预期(10,7)的有限动作，收到{actions.shape}: {actions}')
    return actions


def audit_actions(actions, state, *, sim_limits=False):
    """Diagnostic warnings only; never represents a real-hardware safety approval."""
    a = np.asarray(actions, dtype=np.float64)
    s = check_state(state).astype(np.float64)
    if a.shape != (10, 7) or not np.isfinite(a).all():
        raise ValueError('预测必须为有限(10,7)数组')
    first_delta = a[0, :6] - s[:6]
    across = np.diff(a[:, :6], axis=0)
    warnings = []
    if np.max(np.abs(first_delta)) > 0.20:
        warnings.append('第一步相对当前关节位置变化超过0.20rad；禁止直接发送到真机')
    if across.size and np.max(np.abs(across)) > 0.20:
        warnings.append('动作块相邻步关节变化超过0.20rad')
    if np.any((a[:, 6] < -0.02) | (a[:, 6] > 1.02)):
        warnings.append('夹爪输出明显超出[0,1]，必须先核对训练数据约定')
    if np.any((a[:, 6] < 0) | (a[:, 6] > 1)):
        warnings.append('部分夹爪输出略超[0,1]；仅记录，绝不直接用来驱动夹爪')
    if sim_limits and np.any((a[:, :6] < SIM_ARM_LIMITS[:, 0]) | (a[:, :6] > SIM_ARM_LIMITS[:, 1])):
        warnings.append('预测关节超出【当前仿真模型】限位；这些限位不能替代真机限位')
    return {
        'max_first_joint_change_rad': float(np.max(np.abs(first_delta))),
        'max_adjacent_joint_change_rad': float(np.max(np.abs(across))) if across.size else 0.,
        'gripper_prediction_range': [float(a[:, 6].min()), float(a[:, 6].max())],
        'warnings': warnings,
        'real_motion_authorized': False,
    }


def save_capture(output_dir: Path, *, top_rgb, wrist_rgb, raw_joints_rad,
                 raw_gripper_m, state=None, actions=None, report=None, meta=None, camera_mode="dual"):
    """Outputs a portable npz readable on 5090; no physical commands."""
    import cv2
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if camera_mode not in ('dual', 'wrist_only'):
        raise ValueError(f'未知摄像头模式: {camera_mode}')
    wrist = assert_rgb(wrist_rgb, 'wrist')
    top = assert_rgb(top_rgb, 'top') if camera_mode == 'dual' else np.zeros_like(wrist)
    if camera_mode == 'dual' and top_rgb is None:
        raise ValueError('双摄模式缺少外部图像')
    q = np.asarray(raw_joints_rad, dtype=np.float64)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError('无效的6关节反馈')
    gm = float(raw_gripper_m) if raw_gripper_m is not None else np.nan
    # Always write 7-dimensional state; NAN indicates NOT CALIBRATED, not a valid model input.
    s = np.asarray(state, dtype=np.float32) if state is not None else np.r_[q, np.nan].astype(np.float32)
    if state is not None:
        check_state(s)
    np.savez_compressed(output_dir / 'observation.npz',
                        image=top, wrist_image=wrist, state=s,
                        camera_mode=np.array(camera_mode), image_mask=np.bool_(camera_mode == 'dual'),
                        raw_joints_rad=q, raw_gripper_m=gm,
                        actions=np.asarray(actions, dtype=np.float32) if actions is not None else np.empty((0, 7), dtype=np.float32))
    if camera_mode == 'dual' and not cv2.imwrite(str(output_dir / 'top.png'), cv2.cvtColor(top, cv2.COLOR_RGB2BGR)):
        raise OSError('top.png保存失败')
    if not cv2.imwrite(str(output_dir / 'wrist.png'), cv2.cvtColor(wrist, cv2.COLOR_RGB2BGR)):
        raise OSError('wrist.png保存失败')
    payload = {'time': datetime.now().isoformat(timespec='seconds'),
               'raw_joints_rad': q.tolist(), 'raw_gripper_m': None if not np.isfinite(gm) else gm,
               'state_for_policy': None if state is None else s.tolist(),
               'report': report, 'metadata': {**(meta or {}), 'camera_mode': camera_mode,
                                                'external_camera_valid': camera_mode == 'dual'},
               'sends_robot_motion_commands': False}
    (output_dir / 'report.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    return output_dir


def normalize_gripper(raw_m, calibration_path):
    """Explicitly verified physical calibration, never inferred from MuJoCo's 0.035m."""
    if raw_m is None or not np.isfinite(raw_m):
        raise ValueError('没有有效夹爪反馈，不能向模型传入伪造的夹爪状态')
    if not calibration_path:
        raise ValueError('缺少--calibration。真机推理必须先填写并核对夹爪实际开/闭量程')
    cfg = json.loads(Path(calibration_path).read_text(encoding='utf-8'))
    low, high = cfg.get('closed_m'), cfg.get('open_m')
    is_one = cfg.get('normalized_open_is_one')
    if low is None or high is None or not (0 <= float(low) < float(high) <= 0.12):
        raise ValueError('calibration.json需填写有效的closed_m与open_m（米）')
    if is_one is not True and is_one is not False:
        raise ValueError('calibration.json必须确认normalized_open_is_one为true或false')
    ratio = (float(raw_m) - float(low)) / (float(high) - float(low))
    if not -0.05 <= ratio <= 1.05:
        raise ValueError(f'夹爪反馈 {raw_m:.5f}m 超出校准范围 [{low}, {high}]m')
    ratio = float(np.clip(ratio, 0, 1))
    return ratio if is_one else 1.0-ratio
