import unittest
import numpy as np
from evaluate_piper_real_v4 import windows,metrics,summarize
class Tests(unittest.TestCase):
 def test_windows(self):
  self.assertEqual(list(windows(10,30,1)),[10]);self.assertEqual(list(windows(0,19,1)),[])
 def test_perfect(self):
  x=np.zeros((20,7));self.assertEqual(metrics(x,x,x[0])['joint_mae_20_deg'],0)
 def test_limits(self):
  x=np.zeros((20,7));x[:,2]=.1;x[:,6]=-.001;m=metrics(x,np.zeros_like(x),np.zeros(7));self.assertAlmostEqual(m['position_violation_ratio'],1/6);self.assertEqual(m['negative_gripper_ratio'],1)
 def test_invalid(self):
  with self.assertRaises(ValueError):metrics(np.zeros((19,7)),np.zeros((20,7)),np.zeros(7))
 def test_rmse(self):
  x=np.zeros((20,7));r=metrics(x,x,x[0]);r['latency_ms']=1;self.assertEqual(summarize([r])['joint_rmse_20_deg'],0)
if __name__=='__main__':unittest.main()
