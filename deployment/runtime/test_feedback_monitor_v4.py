import unittest
import struct
import numpy as np
from feedback_monitor_v4 import FeedbackCache, diagnostic_gate

def frame(cid,a=0,b=0):
    return struct.pack('=IB3x8s',cid,8,struct.pack('>ii',a,b))

class Tests(unittest.TestCase):
    def setUp(self):
        self.c=FeedbackCache()
        self.limits=np.array([[-150,150],[0,180],[-170,0],[-100,100],[-70,70],[-120,120]])
    def fill(self):
        for i in range(3): self.c.accept(frame(0x2a5+i),1+i*.001)
    def test_missing(self):
        self.assertFalse(self.c.snapshot(1.01)['valid'])
    def test_valid(self):
        self.fill(); self.assertTrue(diagnostic_gate(self.c.snapshot(1.01),np.zeros(6),self.limits)[0])
    def test_stale(self):
        self.fill(); self.assertFalse(self.c.snapshot(1.2)['valid'])
    def test_skew(self):
        self.fill(); self.c.accept(frame(0x2a5),1.08); self.assertFalse(self.c.snapshot(1.08)['valid'])
    def test_signed(self):
        self.fill(); self.c.accept(frame(0x2a5,0,-2500),1.003)
        s=self.c.snapshot(1.01); self.assertEqual(s['q_deg'][1],-2.5)
        self.assertFalse(diagnostic_gate(s,np.zeros(6),self.limits)[0])
    def test_mismatch(self):
        self.fill(); self.assertFalse(diagnostic_gate(self.c.snapshot(1.01),np.ones(6),self.limits)[0])
    def test_invalid_frame(self):
        self.assertFalse(self.c.accept(frame(0x2a8),1)); self.assertFalse(self.c.accept(b'x',1))
if __name__=='__main__': unittest.main()
