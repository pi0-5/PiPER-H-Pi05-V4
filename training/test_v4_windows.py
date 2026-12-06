import unittest
import logging
import numpy as np
from install_v4_windows import BLOCK, patch

exec(BLOCK)

class Fake:
    def __init__(self, lengths):
        ends = np.cumsum(lengths)
        self.episode_data_index = {'from': np.r_[0, ends[:-1]], 'to': ends}
        self.n = int(ends[-1])
        self.bad = False
        self.missing = False
    def __len__(self): return self.n
    def __getitem__(self, i):
        result = {'actions': np.zeros((20,7)), 'index': i}
        if not self.missing:
            result['actions_is_pad'] = np.full(20, self.bad)
        return result

class Tests(unittest.TestCase):
    def test_boundaries(self):
        d = PiperV4CompleteWindows(Fake([100, 19, 20, 21]), 20, ['actions'])
        self.assertEqual(len(d), 84)
        self.assertEqual(d[80]['index'], 80)
        self.assertEqual(d[81]['index'], 119)
        self.assertEqual(d[83]['index'], 140)
    def test_short(self):
        with self.assertRaises(ValueError): PiperV4CompleteWindows(Fake([19]),20,['actions'])
    def test_pad(self):
        f = Fake([20]); f.bad = True
        with self.assertRaises(RuntimeError): PiperV4CompleteWindows(f,20,['actions'])[0]
    def test_missing_mask(self):
        f = Fake([20]); f.missing = True
        with self.assertRaises(RuntimeError): PiperV4CompleteWindows(f,20,['actions'])[0]
    def test_bad_bounds(self):
        f = Fake([20]); f.episode_data_index['from'][0] = 1
        with self.assertRaises(ValueError): PiperV4CompleteWindows(f,20,['actions'])
    def test_patch_guard(self):
        with self.assertRaises(RuntimeError): patch('pass')

if __name__ == '__main__': unittest.main()
