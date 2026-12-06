import unittest
import tempfile
from pathlib import Path
from quality import qualify, align50, PHASES

class TestQuality(unittest.TestCase):
    def rows(self):
        return [dict(subtask=p,camera_received_monotonic_ns=1_000_000_000+i*40_000_000,joint_positions_rad=[i*.001,.1,-.1,0,0,0],flange_pose_m_rad=[0]*6,gripper_width_m=-.0005,image_state_skew_ms=5) for i,p in enumerate([p for p in PHASES for _ in range(5)])]
    def test_valid(self):
        self.assertTrue(qualify(self.rows(),'success','red')['qualified'])
    def test_missing(self):
        self.assertFalse(qualify(self.rows()[5:],'success','red')['qualified'])
    def test_limit(self):
        r=self.rows(); r[0]['joint_positions_rad'][2]=.02
        self.assertIn('INVALID_STATE',qualify(r,'success','red')['reasons'])
    def test_gap(self):
        r=self.rows(); r[-1]['camera_received_monotonic_ns']+=1_000_000_000
        self.assertIn('LARGE_GAP',qualify(r,'success','red')['reasons'])
    def test_alignment(self):
        r=self.rows(); a=align50(r)
        self.assertAlmostEqual(a[0]['_action_joint_positions_rad'][0],.00125)
        self.assertEqual(a[0]['_action_horizon_ms'],50)
        self.assertIsNone(a[-2]['_action_joint_positions_rad'])
        self.assertIsNone(a[-1]['_action_joint_positions_rad'])
        self.assertEqual(a[0]['gripper_width_m'],0)
        self.assertEqual(r[0]['gripper_width_m'],-.0005)
    def test_failure(self):
        self.assertFalse(qualify(self.rows(),'failure','blue')['qualified'])
    def test_csv_roundtrip(self):
        from record_v4 import build_frame_fields,write_frames_csv,load_frames
        rows=self.rows()
        for i,r in enumerate(rows): r.update(frame_index=i,image_file=f'rgb/{i}.jpg',robot_sample_monotonic_ns=r['camera_received_monotonic_ns']+5_000_000,task_instruction='red',source_key='')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'frames.csv'; write_frames_csv(p,build_frame_fields(rows)); reread=load_frames(p)
            self.assertTrue(qualify(reread,'success','red')['qualified'])
            write_frames_csv(p,build_frame_fields(align50(reread)))
            self.assertEqual(load_frames(p)[-1]['action_horizon_ms'],'')
if __name__=='__main__': unittest.main(verbosity=2)
