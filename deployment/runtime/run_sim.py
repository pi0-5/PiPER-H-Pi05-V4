"""PiPER MuJoCo 2-camera -> π0.5 static inference; optional SIM-ONLY cautious rollout.

No physical robot control code is imported or called here.
"""
from __future__ import annotations
import argparse
import os
import subprocess
from pathlib import Path
import numpy as np
from pi05_core import (PROMPT, audit_actions, save_capture, SIM_ARM_LIMITS)


def main():
    p = argparse.ArgumentParser(description='MuJoCo 双相机 PiPER → π0.5（仿真专用）')
    p.add_argument('--scene', default=str(Path.home()/'robot_arm/mujoco_menagerie/agilex_piper/scene_dual_cam_v2.xml'))
    p.add_argument('--host', default='127.0.0.1'); p.add_argument('--port', type=int, default=8000)
    p.add_argument('--gripper-open-m', type=float, default=0.027, help='仅用于MuJoCo模型，不是真机量程')
    p.add_argument('--sim-gripper-max-m', type=float, default=0.035, help='仅用于MuJoCo模型')
    p.add_argument('--rollout-steps', type=int, default=0, help='默认0:静态推理。>0:仅在MuJoCo中运动')
    p.add_argument('--output', default=str(Path.home()/'robot_arm/results/pi05_ready'))
    p.add_argument('--camera-mode', choices=('wrist_only', 'dual'), default='dual')
    p.add_argument('--no-infer', action='store_true'); p.add_argument('--prompt', default=PROMPT)
    p.add_argument('--client-python', default=str(Path.home()/'piper_pi05_work/piper-pi05-lora-main/.venv/bin/python'),
                   help='OpenPI客户端Python; 与MuJoCo的~/venvs/piper环境隔离')
    args=p.parse_args()
    if not (0 <= args.gripper_open_m <= args.sim_gripper_max_m <= .1):
        p.error('夹爪参数无效')
    if args.rollout_steps < 0 or args.rollout_steps > 500:
        p.error('rollout-steps 必须在0~500')
    if args.no_infer and args.rollout_steps:
        p.error('没有推理不能rollout')
    os.environ.setdefault('MUJOCO_GL','egl')
    import mujoco
    model=mujoco.MjModel.from_xml_path(args.scene)
    data=mujoco.MjData(model)
    home=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_KEY,'home')
    if home>=0: mujoco.mj_resetDataKeyframe(model,data,home)
    gripper_act=model.actuator('gripper').id
    data.ctrl[gripper_act]=args.gripper_open_m
    j7=model.joint('joint7').id; j8=model.joint('joint8').id
    data.qpos[model.jnt_qposadr[j7]]=args.gripper_open_m
    data.qpos[model.jnt_qposadr[j8]]=-args.gripper_open_m
    mujoco.mj_forward(model,data)
    renderer=mujoco.Renderer(model,width=256,height=256)
    arm_idx=[model.actuator(f'joint{i}').id for i in range(1,7)]
    arm_qidx=[model.jnt_qposadr[model.joint(f'joint{i}').id] for i in range(1,7)]
    out=Path(args.output); out.mkdir(parents=True, exist_ok=True)
    # MuJoCo runs in ~/venvs/piper and OpenPI client runs in separate .venv.
    # Never pip install into the two previously working environments.
    infer_script=Path(__file__).with_name("infer_saved_camera.py")
    print('⚠️ 仅仿真：0.035m夹爪映射未经证实与队友数据完全一致。',flush=True)
    try:
        for step in range(max(1,args.rollout_steps)):
            mujoco.mj_forward(model,data)
            top = None
            if args.camera_mode == 'dual':
                renderer.update_scene(data,camera='top_camera'); top=renderer.render().copy()
            renderer.update_scene(data,camera='wrist_camera'); wrist=renderer.render().copy()
            q=np.asarray(data.qpos[arm_qidx],dtype=np.float32).copy()
            gripper_m=float(data.qpos[model.jnt_qposadr[j7]])
            state=np.r_[q, np.clip(gripper_m / args.sim_gripper_max_m,0,1)].astype(np.float32)
            actions=None; report=None
            folder=out/f'frame_{step:04d}'
            save_capture(folder,top_rgb=top,wrist_rgb=wrist,raw_joints_rad=q,camera_mode=args.camera_mode,
                         raw_gripper_m=gripper_m,state=state,
                         meta={'simulation_only':True,'scene':args.scene,'step':step,'prompt':args.prompt})
            if not args.no_infer:
                action_npz=folder/'actions_predicted.npz'
                cmd=[args.client_python, str(infer_script), '--npz',str(folder/'observation.npz'),
                     '--host',args.host,'--port',str(args.port),'--prompt',args.prompt,'--output',str(action_npz),
                      '--camera-mode',args.camera_mode]
                subprocess.run(cmd,check=True,timeout=180)
                with np.load(action_npz,allow_pickle=False) as pred:actions=pred['actions'].astype(np.float64)
                report=audit_actions(actions,state,sim_limits=True)
                print(f'帧 {step:03d} state={np.round(state,4)}; a0={np.round(actions[0],4)}')
                for w in report['warnings']: print('  ⚠️',w)
            if args.rollout_steps==0: break
            # SIMULATOR ONLY: never used for real hardware. Conservative single-step targets.
            assert actions is not None
            target=actions[0,:6]
            if np.max(np.abs(target-q))>.35:
                print('⛔ 模型预测相对反馈变化 >0.35 rad，停止仿真rollout'); break
            if np.any(target<SIM_ARM_LIMITS[:,0]) or np.any(target>SIM_ARM_LIMITS[:,1]):
                print('⛔ 预测超出当前MuJoCo模型限位，停止仿真rollout'); break
            if not -.02<=actions[0,6]<=1.02:
                print('⛔ 夹爪预测明显越界，停止仿真rollout'); break
            # Rate limit per 0.1s even in simulator.
            step_ctrl=np.clip(target-q,-0.025,0.025)
            data.ctrl[arm_idx]=q+step_ctrl
            new_grip=np.clip(float(actions[0,6]),0,1)*args.sim_gripper_max_m
            data.ctrl[gripper_act]=np.clip(new_grip, gripper_m-.003, gripper_m+.003)
            steps=max(1,int(round(.1/model.opt.timestep)))
            for _ in range(steps): mujoco.mj_step(model,data)
        print('✅ 仿真任务完成，记录在：',out)
    finally:
        renderer.close()

if __name__=='__main__': main()
