"""Dual/wrist-only static inference of saved MuJoCo observations. NO physical control."""
import argparse
from pathlib import Path
import numpy as np
from pi05_core import get_client, infer, PROMPT


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--npz', required=True)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--prompt', default=PROMPT)
    p.add_argument('--output', required=True)
    p.add_argument('--camera-mode', choices=('wrist_only', 'dual'), required=True)
    args = p.parse_args()
    with np.load(args.npz, allow_pickle=False) as f:
        wrist = f['wrist_image'].copy()
        top = f['image'].copy() if args.camera_mode == 'dual' else None
        state = f['state'].copy()
        if 'camera_mode' in f and str(f['camera_mode'].item()) != args.camera_mode:
            raise ValueError('Saved camera_mode differs from requested inference mode')
    client = get_client(args.host, args.port)
    actions = infer(client, top, wrist, state, args.prompt, camera_mode=args.camera_mode)
    np.savez_compressed(Path(args.output), actions=actions.astype(np.float32))
    print('✅ 预测结果已保存:', args.output, '| camera_mode:', args.camera_mode)


if __name__ == '__main__':
    main()
