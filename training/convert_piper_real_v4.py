"""V4 real-only dataset preflight and conversion. No robot or GPU access."""
import argparse
import csv
import json
import random
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
from quality import qualify

FPS = 20
STEP = 50_000_000
SIZE = 256
NAMES = ['joint_1','joint_2','joint_3','joint_4','joint_5','joint_6','gripper']
FEATURES = {'wrist_image': {'dtype':'image','shape':(SIZE,SIZE,3),'names':['height','width','channel']}, **{k:{'dtype':'float32','shape':(7,), 'names':NAMES} for k in ('state','actions')}}

def read_episode(ep):
    meta = json.loads((ep/'episode.json').read_text())
    if meta.get('format') != 'pi05_manual_teaching_v4_candidate':
        raise ValueError('NOT_V4_REAL_RECORDER_FORMAT')
    if meta.get('validation',{}).get('qualified') is not True:
        raise ValueError('RECORDER_NOT_QUALIFIED')
    if not (ep/'frames_aligned.csv').is_file() or not (ep/'events.jsonl').is_file():
        raise ValueError('MISSING_RECORDER_OUTPUT')
    with (ep/'frames.csv').open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if len(rows)!=meta['frame_count']:
        raise ValueError('FRAME_COUNT_MISMATCH')
    for r in rows:
        for k in ('joint_positions_rad','flange_pose_m_rad'):
            r[k] = list(map(float,json.loads(r[k])))
            if len(r[k])!=6 or not np.isfinite(r[k]).all(): raise ValueError('BAD_VECTOR')
        for k in ('camera_received_monotonic_ns','robot_sample_monotonic_ns'):
            r[k]=int(r[k])
            if r[k]<=0: raise ValueError('BAD_TIMESTAMP')
        r['gripper_width_m']=float(r['gripper_width_m'])
        r['image_state_skew_ms']=(r['robot_sample_monotonic_ns']-r['camera_received_monotonic_ns'])/1e6
        if r['task_instruction']!=meta['instruction']: raise ValueError('TASK_MISMATCH')
    report=qualify(rows,meta['outcome'],meta['instruction'],meta['rejected_frames'])
    if not report['qualified']: raise ValueError(str(report['reasons']))
    cam=np.array([r['camera_received_monotonic_ns'] for r in rows],dtype=np.int64)
    rob=np.array([r['robot_sample_monotonic_ns'] for r in rows],dtype=np.int64)
    for ts in (cam,rob):
        if np.any(np.diff(ts)<=0) or np.max(np.diff(ts))>100_000_000: raise ValueError('TIME_GAP_OR_ORDER')
    # Shared origin avoids large floating-point monotonic timestamp errors.
    origin=min(cam[0],rob[0]); cam=cam-origin; rob=rob-origin
    ticks=np.arange(max(cam[0],rob[0]),min(cam[-1],rob[-1])+1,STEP,dtype=np.int64)
    if len(ticks)<2: raise ValueError('TOO_SHORT')
    state=np.array([r['joint_positions_rad']+[max(0.,r['gripper_width_m'])] for r in rows])
    states=np.stack([np.interp(ticks,rob,state[:,j]) for j in range(7)],axis=1).astype(np.float32)
    # Causal image selection: no image acquired after the input tick.
    idx=np.searchsorted(cam,ticks[:-1],side='right')-1
    if np.any(idx<0) or np.max(ticks[:-1]-cam[idx])>STEP: raise ValueError('IMAGE_TOO_OLD')
    paths=[]
    for r in rows:
        p=(ep/r['image_file']).resolve()
        if not p.is_relative_to(ep.resolve()): raise ValueError('IMAGE_PATH_ESCAPE')
        with Image.open(p) as im:
            if im.size!=(640,480): raise ValueError('IMAGE_SIZE_MISMATCH')
            im.load()
        paths.append(p)
    # Ensure all four phases survive observation resampling, not just raw QA.
    phases={rows[i]['subtask'] for i in idx}
    if phases!=set(report['phase_counts']): raise ValueError('RESAMPLED_PHASE_MISSING')
    return meta['instruction'],states,[paths[i] for i in idx]

def image_array(p):
    with Image.open(p) as im:
        im=im.convert('RGB'); im.thumbnail((SIZE,SIZE),Image.Resampling.BILINEAR)
        canvas=Image.new('RGB',(SIZE,SIZE)); canvas.paste(im,((SIZE-im.width)//2,(SIZE-im.height)//2))
        return np.array(canvas)

def split(groups, seed=42):
    rng=random.Random(seed); train=[]; val=[]
    for task in ('red','blue'):
        eps=sorted(groups[task]); rng.shuffle(eps)
        if len(eps)<2: raise ValueError('NEED_AT_LEAST_TWO_PER_TASK')
        n=min(len(eps)-1,max(1,round(len(eps)*.2)))
        val.extend(eps[:n]); train.extend(eps[n:])
    return sorted(train),sorted(val)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True); p.add_argument('--report',type=Path,required=True)
    p.add_argument('--convert',action='store_true'); p.add_argument('--train-repo',default='zhiku/piper_real_red_blue_v4'); p.add_argument('--val-repo',default='zhiku/piper_real_red_blue_val_v4')
    p.add_argument('--site-validation',type=Path,help='External site verification JSON; required for conversion')
    a=p.parse_args(); groups=defaultdict(list); entries=[]
    if not a.source.is_dir(): p.error('Source directory does not exist')
    for ep in sorted(a.source.glob('episode_*')):
        try:
            task,states,images=read_episode(ep); groups[task].append(ep); entries.append(dict(episode=ep.name,task=task,accepted=True,frames=len(images)))
            print(ep.name,task,'PASS',len(images),flush=True)
        except Exception as e:
            entries.append(dict(episode=ep.name,accepted=False,reason=str(e))); print(ep.name,'REJECT',str(e),flush=True)
    train=[]; val=[]; error=None
    try: train,val=split(groups)
    except ValueError as e: error=str(e)
    report=dict(source=str(a.source.resolve()),fps=FPS,seed=42,episodes=entries,train=[e.name for e in train],validation=[e.name for e in val],split_error=error,hardware_verified_by_converter=False,raw_data_modified=False)
    a.report.parent.mkdir(parents=True,exist_ok=True); a.report.write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print('Accepted red/blue:',len(groups['red']),len(groups['blue']),'Train/val:',len(train),len(val),'Report:',a.report)
    if not a.convert: return
    if error: p.error(error)
    if not a.site_validation: p.error('Site validation required before conversion')
    site=json.loads(a.site_validation.read_text())
    if not all(site.get(k) is True for k in ('sdk_coordinate_verified','gripper_width_verified','feedback_age_verified','camera_state_alignment_verified')) or not site.get('verified_by') or not site.get('source') or Path(site['source']).resolve()!=a.source.resolve(): p.error('Site validation incomplete or wrong source')
    if a.train_repo==a.val_repo or any(not r.endswith('_v4') for r in (a.train_repo,a.val_repo)): p.error('Use distinct new V4 repo IDs')
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    for repo,episodes in ((a.train_repo,train),(a.val_repo,val)):
        ds=LeRobotDataset.create(repo_id=repo,fps=FPS,robot_type='piper_h',features=FEATURES,use_videos=False,image_writer_threads=4)
        for ep in episodes:
            task,states,images=read_episode(ep)
            for i,path in enumerate(images): ds.add_frame(dict(wrist_image=image_array(path),state=states[i],actions=states[i+1],task=task))
            ds.save_episode(); print(repo,ep.name,len(images),flush=True)
    print('Conversion finished. Check horizon padding/masking in the training loader before training.')

if __name__=='__main__': main()
