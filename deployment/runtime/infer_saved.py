"""Run inference on a previously saved MuJoCo/real observation.npz, in OpenPI .venv.

Does NOT import MuJoCo; does NOT send physical robot commands.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from pi05_core import get_client, infer, audit_actions, PROMPT, normalize_gripper


def main():
    p=argparse.ArgumentParser(description='离线npz→Pi0.5动作预测（绝不执行动作）')
    p.add_argument('--npz',required=True)
    p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8000)
    p.add_argument('--calibration',help='真实数据不含归一化夹爪时必须填写')
    p.add_argument('--prompt',default=PROMPT)
    p.add_argument('--output',help='可选动作NPZ结果路径')
    a=p.parse_args()
    with np.load(a.npz,allow_pickle=False) as f:
        top=f['image'];wrist=f['wrist_image'];state=f['state'].astype(np.float32).copy()
        raw_grip=float(f['raw_gripper_m']) if 'raw_gripper_m' in f else None
    if not np.isfinite(state).all():
        if not a.calibration:raise ValueError('文件中没有有效的7维state。真机数据请先实测并填写夹爪calibration.json')
        state[-1]=normalize_gripper(raw_grip,a.calibration)
    client=get_client(a.host,a.port)
    actions=infer(client,top,wrist,state,a.prompt)
    report=audit_actions(actions,state)
    print('✅ 推理成功：(10,7)；第一步（未执行）:',actions[0].round(5))
    print('状态:',state.round(5))
    for w in report['warnings']:print('⚠️',w)
    if a.output:
        dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest, actions=actions, state=state)
        dest.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('结果保存:',dest)
    print('🔒 本程序没有真实机械臂运动接口。')

if __name__=='__main__':main()
