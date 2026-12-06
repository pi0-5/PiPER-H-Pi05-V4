import unittest,tempfile,json,csv
from pathlib import Path
from PIL import Image
from convert_piper_real_v4 import read_episode,split,STEP
from quality import PHASES
class Tests(unittest.TestCase):
    def test_real_schema(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); Image.new('RGB',(640,480)).save(p/'a.jpg'); rows=[]
            for i in range(24):
                t=1_000_000_000+i*STEP
                rows.append(dict(joint_positions_rad=json.dumps([0,.1,-.1,0,0,0]),flange_pose_m_rad=json.dumps([0]*6),gripper_width_m=.02,camera_received_monotonic_ns=t,robot_sample_monotonic_ns=t+5_000_000,task_instruction='red',subtask=PHASES[i//6],image_file='a.jpg'))
            with (p/'frames.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
            (p/'frames_aligned.csv').touch();(p/'events.jsonl').touch()
            meta=dict(format='pi05_manual_teaching_v4_candidate',validation={'qualified':True},frame_count=24,outcome='success',instruction='red',rejected_frames=0)
            (p/'episode.json').write_text(json.dumps(meta)); task,s,im=read_episode(p); self.assertEqual(task,'red');self.assertEqual(len(s),len(im)+1);self.assertEqual(s.shape[1],7)
            meta['format']='old';(p/'episode.json').write_text(json.dumps(meta)); self.assertRaises(ValueError,read_episode,p)
    def test_split(self):
        a,b=split({'red':[Path('r1'),Path('r2')],'blue':[Path('b1'),Path('b2')]});self.assertEqual(len(a),2);self.assertFalse(set(a)&set(b))
    def test_insufficient(self):
        self.assertRaises(ValueError,split,{'red':[Path('r1')],'blue':[]})
if __name__=='__main__': unittest.main()
