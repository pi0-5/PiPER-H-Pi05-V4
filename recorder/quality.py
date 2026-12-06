import bisect
import math
import statistics

PHASES = ('observe', 'approach_and_grasp', 'move_to_box_and_release', 'retreat')
# Hardware and previously configured deployment SDK intersection; dataset screening only.
LIMITS = ((-2.6179,2.6179),(0,3.14),(-2.967,0),(-1.745,1.745),(-1.22,1.22),(-2.09439,2.09439))
HORIZON_NS = 50_000_000


def sample_reason(q, grip):
    if len(q)!=6 or not all(math.isfinite(v) for v in [*q,grip]):
        return 'invalid_numeric'
    bad = [str(i+1) for i,(v,(lo,hi)) in enumerate(zip(q,LIMITS)) if not lo<=v<=hi]
    if bad: return 'deployment_limit_J'+ '_'.join(bad)
    # Provisional data policy, not a verified physical gripper limit.
    if not -0.001 <= grip <= 0.07: return 'gripper_outside_candidate_range'
    return ''


def qualify(rows, outcome, task, rejected=0):
    reasons=[]
    if outcome!='success': reasons.append('NOT_SUCCESS')
    if task not in ('red','blue'): reasons.append('INVALID_TASK')
    if len(rows)<10: reasons.append('TOO_FEW_FRAMES')
    phases=[r['subtask'] for r in rows]
    runs=[p for i,p in enumerate(phases) if i==0 or p!=phases[i-1]]
    if tuple(runs)!=PHASES or any(phases.count(p)<3 for p in PHASES): reasons.append('MISSING_OR_UNORDERED_PHASES')
    times=[int(r['camera_received_monotonic_ns']) for r in rows]
    gaps=[b-a for a,b in zip(times,times[1:])]
    base=statistics.median(gaps) if gaps else 0
    if not gaps or min(gaps)<=0: reasons.append('NONMONOTONIC_OR_EMPTY_TIME')
    if base<=0 or (gaps and max(gaps)>min(150_000_000,3*base)): reasons.append('LARGE_GAP')
    if any(sample_reason(r['joint_positions_rad'],r['gripper_width_m']) for r in rows): reasons.append('INVALID_STATE')
    if any(not 0<=float(r['image_state_skew_ms'])<=50 for r in rows): reasons.append('IMAGE_STATE_SKEW')
    if rejected/max(1,len(rows)+rejected)>0.1: reasons.append('EXCESS_REJECTED_FRAMES')
    # Reject isolated large excursions, rather than silently bridging them.
    for a,b,c in zip(rows,rows[1:],rows[2:]):
        if any(abs(y-(x+z)/2)>math.pi/3 and abs(z-x)<math.pi/3 for x,y,z in zip(a['joint_positions_rad'],b['joint_positions_rad'],c['joint_positions_rad'])):
            reasons.append('ISOLATED_SPIKE'); break
    return dict(qualified=not reasons,reasons=reasons,frames_recorded=len(rows),rejected_frames=rejected,phase_counts={p:phases.count(p) for p in PHASES},base_period_ms=base/1e6,negative_gripper_frames=sum(r['gripper_width_m']<0 for r in rows),training_ready_certified=False,hardware_verified=False)


def align50(rows):
    # Keep raw image times; derived labels only. No extrapolation; tail labels blank.
    times=[r['camera_received_monotonic_ns'] for r in rows]
    result=[]
    for i,r in enumerate(rows):
        out=dict(r); out['gripper_width_m']=max(0.,r['gripper_width_m'])
        target=times[i]+HORIZON_NS
        if target>times[-1]:
            out.update(_action_joint_positions_rad=None,_action_flange_pose_m_rad=None,_action_gripper_width_m=None,_action_horizon_ms=None)
        else:
            j=bisect.bisect_left(times,target)
            k=j if times[j]==target else j-1
            a,b=rows[k],rows[j]; f=0 if k==j else (target-times[k])/(times[j]-times[k])
            mix=lambda x,y: x+(y-x)*f
            out.update(_action_joint_positions_rad=[mix(x,y) for x,y in zip(a['joint_positions_rad'],b['joint_positions_rad'])],_action_flange_pose_m_rad=[mix(x,y) for x,y in zip(a['flange_pose_m_rad'],b['flange_pose_m_rad'])],_action_gripper_width_m=mix(max(0,a['gripper_width_m']),max(0,b['gripper_width_m'])),_action_horizon_ms=50.)
        result.append(out)
    return result
