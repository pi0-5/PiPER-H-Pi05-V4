"""Offline held-out evaluation; no robot commands. Run from OpenPI project."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np

H=20
FPS=20
LIMITS=np.array([[-2.6179,2.6179],[0,3.14],[-2.967,0],[-1.745,1.745],[-1.22,1.22],[-2.09439,2.09439]])

def windows(start,end,stride):
    return range(int(start),int(end)-H+1,stride)

def metrics(pred,truth,state):
    p,t,s=map(np.asarray,(pred,truth,state))
    if p.shape!=(H,7) or t.shape!=p.shape or s.shape!=(7,) or not all(np.isfinite(x).all() for x in (p,t,s)):
        raise ValueError('Invalid action/state shape or nonfinite values')
    e=np.degrees(p[:,:6]-t[:,:6]); g=(p[:,6]-t[:,6])*1000
    b=np.degrees(s[:6]-t[:,:6]); bg=(s[6]-t[:,6])*1000
    q=p[:,:6]; v=np.diff(np.vstack([s[:6],q]),axis=0)*FPS; a=np.diff(v,axis=0)*FPS
    bad=(q<LIMITS[:,0])|(q>LIMITS[:,1])
    out=dict(joint_mae_1_deg=np.abs(e[0]).mean(),joint_mse_1_deg2=(e[0]**2).mean(),joint_mae_20_deg=np.abs(e).mean(),joint_mse_20_deg2=(e**2).mean(),gripper_mae_1_mm=abs(g[0]),gripper_mse_1_mm2=g[0]**2,gripper_mae_20_mm=np.abs(g).mean(),gripper_mse_20_mm2=(g**2).mean(),baseline_joint_mae_1_deg=np.abs(b[0]).mean(),baseline_joint_mae_20_deg=np.abs(b).mean(),baseline_gripper_mae_1_mm=abs(bg[0]),baseline_gripper_mae_20_mm=np.abs(bg).mean(),position_violation_ratio=bad.mean(),velocity_violation_ratio=(np.abs(v)>.3).mean(),acceleration_violation_ratio=(np.abs(a)>.5).mean(),negative_gripper_ratio=(p[:,6]<0).mean())
    for j in range(6):
        out[f'J{j+1}_mae_20_deg']=np.abs(e[:,j]).mean(); out[f'J{j+1}_mse_20_deg2']=(e[:,j]**2).mean(); out[f'J{j+1}_position_violation_ratio']=bad[:,j].mean()
    return {k:float(x) for k,x in out.items()}

def summarize(rows):
    if not rows:return {'windows':0}
    keys=[k for k in rows[0] if k not in ('episode','frame','task','phase')]
    out={'windows':len(rows)}
    for k in keys:
        x=np.array([r[k] for r in rows]); out[k]=float(x.mean())
        if '_mse_' in k:out[k.replace('_mse_','_rmse_').replace('deg2','deg').replace('mm2','mm')]=float(np.sqrt(x.mean()))
    out['latency_p95_ms']=float(np.percentile([r['latency_ms'] for r in rows],95))
    return out

def phases_for(ep):
    # Replicate V4 converter's causal image index, shared time origin, 50ms ticks.
    with (ep/'frames.csv').open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    cam=np.array([int(r['camera_received_monotonic_ns']) for r in rows],dtype=np.int64); rob=np.array([int(r['robot_sample_monotonic_ns']) for r in rows],dtype=np.int64)
    origin=min(cam[0],rob[0]); cam-=origin; rob-=origin
    ticks=np.arange(max(cam[0],rob[0]),min(cam[-1],rob[-1])+1,50_000_000,dtype=np.int64)
    idx=np.searchsorted(cam,ticks[:-1],side='right')-1
    if np.any(idx<0):raise ValueError('Invalid phase alignment')
    return [rows[i]['subtask'] for i in idx]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--report',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--stride',type=int,default=5); p.add_argument('--prompt-every',type=int,default=5); p.add_argument('--run',action='store_true'); a=p.parse_args()
    if a.stride<1 or a.prompt_every<1:p.error('positive stride required')
    if not a.run: print('Preflight only; no model loaded. Supply --run after GPU authorization.');return
    if not a.checkpoint.is_dir():p.error('Missing checkpoint')
    if a.output.exists():p.error('Output already exists; choose new directory')
    report=json.loads(a.report.read_text()); names=report['validation']; train=report['train']; source=Path(report['source'])
    if not names or len(set(names))!=len(names) or set(names)&set(train):raise ValueError('Invalid split')
    from openpi.training import config
    from openpi.policies import policy_config
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    cfg=config.get_config('pi05_piper_real_v4'); ds=LeRobotDataset('zhiku/piper_real_red_blue_val_v4')
    starts=np.asarray(ds.episode_data_index['from']); ends=np.asarray(ds.episode_data_index['to']); targets=np.asarray(ds.hf_dataset['actions'],dtype=np.float32)
    if len(starts)!=len(names) or len(ends)!=len(names) or ds.meta.fps!=FPS:raise ValueError('Validation dataset/report mismatch')
    phase_lists=[]
    # Verify numeric source alignment with converted validation data, not just episode lengths.
    from convert_piper_real_v4 import read_episode
    for n,start,end in zip(names,starts,ends):
        task,states,images=read_episode(source/n); phases=phases_for(source/n)
        start,end=int(start),int(end)
        if len(phases)!=end-start or len(images)!=end-start or ds[start]['task']!=task or not np.allclose(targets[start:end],states[1:],atol=1e-7,rtol=0):raise ValueError('Validation provenance mismatch: '+n)
        phase_lists.append(phases)
    if not any(len(windows(s,e,a.stride)) for s,e in zip(starts,ends)):raise ValueError('No complete windows')
    policy=policy_config.create_trained_policy(cfg,a.checkpoint.resolve()); rng=np.random.default_rng(42)
    def infer(sample,task,noise):
        obs={'observation/state':np.asarray(sample['state'],dtype=np.float32),'observation/wrist_image':np.asarray(sample['wrist_image']),'prompt':task}
        begin=time.perf_counter(); pred=np.asarray(policy.infer(obs,noise=noise.copy())['actions']); return pred,(time.perf_counter()-begin)*1000
    infer(ds[int(starts[0])],ds[int(starts[0])]['task'],rng.standard_normal((H,cfg.model.action_dim)).astype(np.float32))
    rows=[]; pairs=[]; predictions=[]; truths=[]
    for ep,(start,end) in enumerate(zip(starts,ends)):
        for i in windows(start,end,a.stride):
            sample=ds[i]; task=sample['task']; truth=targets[i:i+H]; state=np.asarray(sample['state']); noise=rng.standard_normal((H,cfg.model.action_dim)).astype(np.float32)
            pred,ms=infer(sample,task,noise); row=dict(episode=names[ep],frame=i-int(start),task=task,phase=phase_lists[ep][i-int(start)],latency_ms=ms,**metrics(pred,truth,state))
            if len(rows)%a.prompt_every==0:
                wrong,_=infer(sample,{'red':'blue','blue':'red'}[task],noise); m=metrics(wrong,truth,state)
                pairs.append(dict(episode=row['episode'],frame=row['frame'],task=task,phase=row['phase'],correct_mae_deg=row['joint_mae_20_deg'],wrong_mae_deg=m['joint_mae_20_deg'],joint_difference_deg=float(np.degrees(np.abs(pred[:,:6]-wrong[:,:6])).mean()),gripper_difference_mm=float(np.abs(pred[:,6]-wrong[:,6]).mean()*1000)))
            rows.append(row);predictions.append(pred);truths.append(truth)
        print(names[ep],len(rows),'windows',flush=True)
    a.output.mkdir(parents=True,exist_ok=False)
    for filename,data in [('evaluation_metrics.csv',rows),('prompt_metrics.csv',pairs)]:
        with (a.output/filename).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    summary={'overall':summarize(rows),'by_task':{k:summarize([r for r in rows if r['task']==k]) for k in ('red','blue')},'by_phase':{k:summarize([r for r in rows if r['phase']==k]) for k in sorted(set(r['phase'] for r in rows))},'prompt_pairs':len(pairs),'correct_prompt_win_ratio':float(np.mean([r['correct_mae_deg']<r['wrong_mae_deg'] for r in pairs])),'prompt_correct_mae_deg':float(np.mean([r['correct_mae_deg'] for r in pairs])),'prompt_wrong_mae_deg':float(np.mean([r['wrong_mae_deg'] for r in pairs])),'checkpoint':str(a.checkpoint.resolve()),'validation_episodes':names,'real_grasp_success_measured':False,'limits_are_diagnostic':True,'initial_velocity_unknown':True}
    (a.output/'evaluation_summary.json').write_text(json.dumps(summary,indent=2));np.savez_compressed(a.output/'predicted_actions.npz',predictions=predictions,targets=truths)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots();ax.bar(['Model','Static'],[summary['overall']['joint_mae_20_deg'],summary['overall']['baseline_joint_mae_20_deg']]);ax.set_ylabel('20-step joint MAE (deg)');fig.tight_layout();fig.savefig(a.output/'baseline_comparison.png');plt.close(fig)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
