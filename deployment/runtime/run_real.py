"""Read-only REAL PiPER H observation recorder / optional Pi0.5 inference.

SAFETY CONTRACT: This file has NO robot-arm motion, enable, homing, reset,
mode-switch, velocity, or position-command code. It subscribes/reads feedback
and acquires cameras only. Any motion requires a separate site-approved adapter.

Usage: see README_CN.md. Supports 'ros2', 'sdk', and 'file' sources.
"""
from __future__ import annotations
import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from pi05_core import (PROMPT, normalize_gripper, infer, get_client,
                       save_capture, audit_actions)


@dataclass
class SensorFrame:
    joints_rad: np.ndarray
    gripper_open_m: float | None
    sample_time: float
    extra: dict


class Ros2Reader:
    """Use the existing ROS2 joint state topic. Does not launch driver or publish."""
    def __init__(self, topic, top_topic=None, wrist_topic=None):
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import JointState, Image, CompressedImage
        self.rclpy = rclpy
        self._already_inited = rclpy.ok()
        if not self._already_inited:
            rclpy.init(args=None)
        self.node = Node('pi05_observer_read_only')
        self.joint_msg = None
        self.joint_recv_at = 0.0
        self.imgs = {}
        self.img_recv_at = {}
        self._subscriptions = []
        def on_joints(msg):
            self.joint_msg = msg
            self.joint_recv_at = time.monotonic()
        self._subscriptions.append(self.node.create_subscription(JointState, topic, on_joints, 10))
        self._camera_topics = {'top':top_topic,'wrist':wrist_topic}
        for key, name in self._camera_topics.items():
            if name:
                if name.endswith('/compressed'):
                    def cb(msg, k=key):
                        self.imgs[k] = self._decode_compressed(msg)
                        self.img_recv_at[k] = time.monotonic()
                    self._subscriptions.append(self.node.create_subscription(CompressedImage,name,cb,10))
                else:
                    def cb(msg, k=key):
                        self.imgs[k] = self._decode_image(msg)
                        self.img_recv_at[k] = time.monotonic()
                    self._subscriptions.append(self.node.create_subscription(Image,name,cb,10))

    @staticmethod
    def _decode_compressed(msg):
        import cv2
        bgr = cv2.imdecode(np.frombuffer(msg.data,dtype=np.uint8),cv2.IMREAD_COLOR)
        if bgr is None: raise ValueError('ROS 压缩图像无法解码')
        return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)

    @staticmethod
    def _decode_image(msg):
        import cv2
        enc = msg.encoding.lower()
        channels = {'rgb8':3,'bgr8':3,'rgba8':4,'bgra8':4,'mono8':1}.get(enc)
        if channels is None:
            raise ValueError(f'暂不支持ROS图像编码 {msg.encoding}; 可改用压缩图像话题')
        b = np.frombuffer(msg.data, dtype=np.uint8)
        row_len = int(msg.step)
        if row_len < msg.width * channels or len(b) < msg.height*row_len:
            raise ValueError(f'ROS图像数据不完整: {msg.width}x{msg.height}, step={msg.step}')
        arr = b[:msg.height*row_len].reshape(msg.height,row_len)[:,:msg.width*channels]
        arr = arr.reshape(msg.height,msg.width,channels).copy()
        if enc == 'rgb8': return arr
        if enc == 'bgr8': return cv2.cvtColor(arr,cv2.COLOR_BGR2RGB)
        if enc == 'rgba8': return cv2.cvtColor(arr,cv2.COLOR_RGBA2RGB)
        if enc == 'bgra8': return cv2.cvtColor(arr,cv2.COLOR_BGRA2RGB)
        return cv2.cvtColor(arr,cv2.COLOR_GRAY2RGB)

    def poll(self, timeout=0.05):
        self.rclpy.spin_once(self.node, timeout_sec=float(timeout))

    @staticmethod
    def _parse_joint_message(msg):
        names=list(msg.name); poss=np.asarray(msg.position,dtype=np.float64)
        lookup={n:float(v) for n,v in zip(names,poss)}
        arm=[]
        for i in range(1,7):
            choices=(f'joint{i}',f'joint_{i}')
            matched=next((lookup[k] for k in choices if k in lookup),None)
            if matched is None:
                raise ValueError(f'ROS关节名无法映射joint{i}; 收到: {names}; 请核对驱动关节顺序')
            arm.append(matched)
        g=next((lookup[k] for k in ('gripper','gripper_joint') if k in lookup),None)
        return np.asarray(arm,dtype=np.float64),g,names

    def read(self, timeout=6.0):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            self.poll(0.05)
            if self.joint_msg is None or time.monotonic()-self.joint_recv_at>1.0: continue
            joints,gm,names=self._parse_joint_message(self.joint_msg)
            return SensorFrame(joints,gm,self.joint_recv_at,
                               {'source':'ros2','joint_names':names,'raw_gripper_m':gm})
        raise TimeoutError('6秒内没有新的ROS2关节反馈。确认topic及驱动是否已启动；不要为了读状态盲目启动会自动使能的驱动。')

    def ros_frames(self, timeout=5.0, camera_mode='dual'):
        needed = ('wrist',) if camera_mode == 'wrist_only' else ('top', 'wrist')
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.poll(0.05)
            if all(k in self.imgs and time.monotonic()-self.img_recv_at[k] < 1.0 for k in needed):
                if camera_mode == 'wrist_only':
                    return None, self.imgs['wrist'].copy(), 0.0
                skew = abs(self.img_recv_at['top']-self.img_recv_at['wrist'])
                if skew > 0.5:
                    raise RuntimeError(f'两路ROS相机接收不同步 {skew:.2f}s >0.5s，请排查')
                return self.imgs['top'].copy(), self.imgs['wrist'].copy(), skew
        raise TimeoutError(f'未收到{needed}的新鲜ROS图像。检查相机topic、编码与节点。')

    def close(self):
        self.node.destroy_node()
        if not self._already_inited and self.rclpy.ok(): self.rclpy.shutdown()


class PiperSdkReader:
    """Official piper_sdk passive read; raw joints 0.001 degree, gripper 0.001mm."""
    def __init__(self, can_name='can0', sdk_class='v2'):
        import piper_sdk
        cls_name={'v2':'C_PiperInterface_V2','v3':'C_PiperInterface_V3'}[sdk_class]
        cls=getattr(piper_sdk,cls_name,None)
        if cls is None: raise RuntimeError(f'当前piper_sdk缺少{cls_name}。先核对固件版本，不要随意切换协议')
        self.piper=cls(can_name=can_name)
        self.piper.ConnectPort(piper_init=False)  # Start feedback reception; DO NOT enable or issue any joint/gripper commands.
        self.can_name=can_name
        self.sdk_class=cls_name

    def read(self, timeout=6.0):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            j=self.piper.GetArmJointMsgs()
            hz=float(getattr(j,'Hz',0))
            timestamp=float(getattr(j,'time_stamp',0))
            if hz <=0 or timestamp <=0:
                time.sleep(.05)
                continue  # Ignore SDK's initial all-zero placeholder feedback.
            raw=np.array([getattr(j.joint_state,f'joint_{i}') for i in range(1,7)],dtype=np.float64)
            q=raw/1000.0*math.pi/180.0
            if not np.isfinite(q).all() or np.any(np.abs(q)>math.pi*2):
                raise ValueError(f'SDK反馈角度转换异常 raw={raw.tolist()}, rad={q.tolist()}')
            g=self.piper.GetArmGripperMsgs()
            g_hz=float(getattr(g,'Hz',0))
            g_time=float(getattr(g,'time_stamp',0))
            # grippers_angle [0.001 mm] -> metres [1e-6 m].
            grip_m=float(g.gripper_state.grippers_angle)*1e-6 if g_hz>0 and g_time>0 else None
            return SensorFrame(q,grip_m,time.monotonic(),
                               {'source':'sdk','sdk_class':self.sdk_class,'can_name':self.can_name,
                                'joint_feedback_Hz':hz,'gripper_feedback_Hz':g_hz,
                                'joint_feedback_timestamp':timestamp,'gripper_feedback_timestamp':g_time})
        raise TimeoutError('6秒内SDK没有有效关节反馈。检查CAN、固件协议、机械臂状态和主从模式；不要自行使能或切换模式。')

    def close(self):
        # This process did not control motors. SDK reader background threads terminate with process.
        pass


class UsbCameraPair:
    def __init__(self, top_id='0', wrist_id='1', camera_mode='dual'):
        import cv2
        if camera_mode not in ('dual', 'wrist_only'):
            raise ValueError(f'未知摄像头模式: {camera_mode}')
        if camera_mode == 'dual' and top_id == wrist_id:
            raise ValueError('顶部和腕部摄像头必须是不同设备')
        self.camera_mode = camera_mode
        self.caps = []
        devices = [('wrist', wrist_id)] if camera_mode == 'wrist_only' else [('top', top_id), ('wrist', wrist_id)]
        for kind, dev in devices:
            src = int(dev) if str(dev).isdigit() else str(dev)
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                for c in self.caps: c.release()
                raise OSError(f'无法打开{kind}相机 {dev}。检查/dev/video*及设备占用')
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # WRIST_CAMERA_RESOLUTION_V1
            if kind == 'wrist':
                from wrist_calibration import WristCalibration
                calibration = WristCalibration()

                cap.set(
                    cv2.CAP_PROP_FRAME_WIDTH,
                    calibration.width
                )
                cap.set(
                    cv2.CAP_PROP_FRAME_HEIGHT,
                    calibration.height
                )

                print(
                    f"腕部摄像头已请求分辨率："
                    f"{calibration.width}x{calibration.height}"
                )

            self.caps.append(cap)

    def read(self):
        import cv2
        frames, ts = [], []
        for idx, cap in enumerate(self.caps):
            ok, bgr = cap.read()
            ts.append(time.monotonic())
            if not ok or bgr is None:
                raise RuntimeError(f'第{idx+1}路USB相机读取失败')
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if self.camera_mode == 'wrist_only':
            return None, frames[0], 0.0
        skew = abs(ts[0]-ts[1])
        if skew > 0.5:
            raise RuntimeError(f'两路USB相机采集间隔{skew:.2f}s，请检查设备性能')
        return frames[0], frames[1], skew

    def close(self):
        for c in self.caps: c.release()


def load_npz(path, calibration=None):
    with np.load(path,allow_pickle=False) as f:
        top=f['image'].copy();wrist=f['wrist_image'].copy()
        state=f['state'].copy()
        q=f['raw_joints_rad'].copy() if 'raw_joints_rad' in f else state[:6].copy()
        grip=float(f['raw_gripper_m']) if 'raw_gripper_m' in f else None
    if grip is not None and not np.isfinite(grip):grip=None
    if state.shape!=(7,):raise ValueError(f'npz里的state不是7维: {state.shape}')
    if not np.isfinite(state[6]) and calibration:
        state[-1]=normalize_gripper(grip,calibration)
    return top,wrist,np.asarray(q,dtype=np.float64),grip,state


def main():
    p=argparse.ArgumentParser(description='PiPER H 真机只读采集和π0.5预测：绝不执行真实机械臂运动')
    p.add_argument('--source',required=True,choices=('ros2','sdk','file'))
    p.add_argument('--mode',required=True,choices=('capture','infer'),help='capture=只采集; infer=仅推理，仍不发运动指令')
    p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8000)
    p.add_argument('--frames',type=int,default=3);p.add_argument('--fps',type=float,default=2.0)
    p.add_argument('--output',default='pi05_real_records')
    p.add_argument('--prompt',default=PROMPT)
    p.add_argument('--calibration',help='真实夹爪的人工确认标定JSON；真机infer必需')
    p.add_argument('--camera-mode', choices=('wrist_only', 'dual'), default='dual')
    p.add_argument('--camera-input',choices=('usb','ros2'),default='usb')
    p.add_argument('--top-camera',default='0');p.add_argument('--wrist-camera',default='1')
    p.add_argument('--ros-joints',default='/feedback/joint_states')
    p.add_argument('--ros-top-topic');p.add_argument('--ros-wrist-topic')
    p.add_argument('--can-name',default='can0');p.add_argument('--sdk-class',choices=('v2','v3'),default='v2')
    p.add_argument('--npz',help='source=file时读取的npz路径')
    p.add_argument('--state-only',action='store_true',help='只采6关节和夹爪反馈，不需要任何摄像头；只能配--mode capture')
    args=p.parse_args()
    if args.state_only and args.mode!='capture':p.error('--state-only只能配--mode capture')
    if not (1<=args.frames<=500):p.error('frames必须为1~500')
    if not (.1<=args.fps<=10):p.error('fps必须为0.1~10Hz')
    if args.source=='file' and not args.npz:p.error('source=file要求--npz')
    if args.source=='sdk' and args.camera_input=='ros2':p.error('SDK反馈+ROS相机组合尚未实现，改用--camera-input usb')
    if args.camera_input=='ros2' and args.source!='file' and not args.state_only and (not args.ros_wrist_topic or (args.camera_mode=='dual' and not args.ros_top_topic)):
        p.error('ROS相机要求同时指定--ros-top-topic和--ros-wrist-topic')
    if args.mode=='infer' and args.source!='file' and not args.calibration:
        p.error('真机infer必须先用--calibration提供人工确认的真实夹爪标定，否则禁止将未知夹爪状态输入模型')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    print('🔒 READ-ONLY: 此程序不会使能、回零、发布控制指令或驱动真机。')
    print('🔒 服务器地址:',args.host,args.port,'| 任务:',args.prompt)
    if args.source=='file':
        reader=None;camera=None
    elif args.source=='ros2':
        reader=Ros2Reader(args.ros_joints,
                          args.ros_top_topic if args.camera_input=='ros2' and not args.state_only and args.camera_mode=='dual' else None,
                          args.ros_wrist_topic if args.camera_input=='ros2' and not args.state_only else None)
        camera=UsbCameraPair(args.top_camera,args.wrist_camera,args.camera_mode) if args.camera_input=='usb' and not args.state_only else None
    else:
        reader=PiperSdkReader(args.can_name,args.sdk_class)
        camera=UsbCameraPair(args.top_camera,args.wrist_camera,args.camera_mode) if not args.state_only else None
    client=get_client(args.host,args.port) if args.mode=='infer' else None
    try:
        for i in range(args.frames):
            begin=time.monotonic()
            if args.source=='file':
                top,wrist,q,gm,state=load_npz(args.npz,args.calibration)
                if args.mode=='capture': state=None  # capture can store unknown gripper as NaN safely
                frame=SensorFrame(q,gm,begin,{'source':'file','file':str(args.npz)})
                skew=0.0
            else:
                frame=reader.read()
                if args.state_only:
                    folder=out/f'frame_{i:04d}'
                    folder.mkdir(parents=True,exist_ok=True)
                    payload={'source':frame.extra,'joint_radians':frame.joints_rad.tolist(),
                             'gripper_open_m':frame.gripper_open_m,
                             'sends_robot_motion_commands':False}
                    (folder/'state_only.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
                    print(f'[{i+1}/{args.frames}] 6关节(rad): {np.round(frame.joints_rad,4)}, 夹爪原始(m): {frame.gripper_open_m}',flush=True)
                    if i+1<args.frames:time.sleep(max(0,1.0/args.fps-(time.monotonic()-begin)))
                    continue
                if camera is None: top,wrist,skew=reader.ros_frames(camera_mode=args.camera_mode)
                else: top,wrist,skew=camera.read()
                q=frame.joints_rad
                gm=frame.gripper_open_m
                state=np.r_[q,normalize_gripper(gm,args.calibration)].astype(np.float32) if args.mode=='infer' else None
            if args.mode=='infer' and state is not None and not np.isfinite(state).all():
                raise ValueError('当前文件状态含NaN，必须先进行真实夹爪标定才能用于推理')
            if np.asarray(q).shape!=(6,) or not np.isfinite(q).all():
                raise ValueError('实际关节反馈必须为6个有效弧度数值')
            if (args.camera_mode == 'dual' and np.asarray(top).ndim!=3) or np.asarray(wrist).ndim!=3:
                raise ValueError('相机图像维度不正确')
            if args.mode=='infer' and abs(frame.sample_time-begin)>1.5 and args.source!='file':
                raise RuntimeError('实际关节反馈不够新鲜，拒绝推理')
            if args.mode=='infer' and skew>.5:
                raise RuntimeError('相机画面时间偏差过大，拒绝推理')
            actions=None;report=None
            if client:
                actions=infer(client,top,wrist,state,args.prompt,camera_mode=args.camera_mode)
                report=audit_actions(actions,state)
            folder=out/f'frame_{i:04d}'
            save_capture(folder,top_rgb=top,wrist_rgb=wrist,camera_mode=args.camera_mode,
                         raw_joints_rad=q,raw_gripper_m=gm,state=state,
                         actions=actions,report=report,
                         meta={**frame.extra,'mode':args.mode,'prompt':args.prompt,
                               'camera_pair_skew_s':skew})

            # WRIST_CALIBRATION_OUTPUT_V1
            try:
                import cv2
                from wrist_calibration import WristCalibration
                calib = WristCalibration()
                if wrist.shape[:2] == (calib.height, calib.width):
                    corrected = calib.undistort(wrist)
                    corrected_bgr = cv2.cvtColor(
                        corrected, cv2.COLOR_RGB2BGR
                    )
                    corrected_path = folder / "wrist_undistorted.png"
                    if not cv2.imwrite(str(corrected_path), corrected_bgr):
                        raise OSError("去畸变图像保存失败")
                    print("  ✅ 腕部图像去畸变已保存:", corrected_path)
                else:
                    print(
                        "  ⚠️ 腕部图像尺寸与标定分辨率不一致，"
                        "保留原始图像，不执行去畸变"
                    )
            except Exception as exc:
                print("  ⚠️ 标定后处理失败，原始数据已保留:", exc)

            print(f'[{i+1}/{args.frames}] 已保存:{folder} 关节rad:{np.round(q,4)}, 夹爪原始米:{gm}',flush=True)
            if actions is not None:
                print('  π0.5第一步动作(仅预测):',np.round(actions[0],5))
                for w in report['warnings']:print('  ⚠️',w)
            delta=1/args.fps-(time.monotonic()-begin)
            if delta>0 and i+1<args.frames:time.sleep(delta)
        print('✅ 完成；图像、原始反馈、预测动作及报告均保存在',out)
        print('⛔ 本程序从未发送真实机械臂运动指令。')
    finally:
        if camera is not None:camera.close()
        if reader is not None:reader.close()


if __name__=='__main__':main()
