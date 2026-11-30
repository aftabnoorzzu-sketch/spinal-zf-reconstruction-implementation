import unittest
import numpy as np
from spinalzf.metrics import binary_metrics,macro_summary,rounded_bounds,dice_ceiling,harmonic
class MetricTests(unittest.TestCase):
    def test_exact(self):
        gt=np.array([1,1,0,0]);pred=np.array([1,0,1,0])
        a=binary_metrics(gt,pred)
        self.assertEqual((a["tp"],a["fp"],a["fn"],a["tn"]),(1,1,1,1))
        self.assertAlmostEqual(a["dice"],.5);self.assertAlmostEqual(a["iou"],1/3)
        self.assertAlmostEqual(a["precision"],.5);self.assertAlmostEqual(a["recall"],.5)
    def test_empty(self):
        z=np.zeros((3,3));o=np.ones((3,3))
        for b in ["dice","iou","recall","precision"]:
            self.assertEqual(binary_metrics(z,z)[b],1)
            self.assertEqual(binary_metrics(z,o)[b],0)
            self.assertEqual(binary_metrics(o,z)[b],0)
    def test_random_macro(self):
        rng=np.random.default_rng(1)
        rows=[binary_metrics(rng.random((20,20))<rng.random(),rng.random((20,20))<rng.random()) for i in range(100)]
        s=macro_summary(rows)
        self.assertLessEqual(s["iou"],s["dice"])
        self.assertLessEqual(s["dice"],dice_ceiling(s["iou"]))
    def test_rounding(self):
        self.assertFalse(rounded_bounds(.96,.92,.95,.97))
        self.assertEqual(len(rounded_bounds(.95,.89,.88,.97)),3)
        self.assertIn("dice_below_iou",rounded_bounds(.81,.84,.85,.97))
if __name__=="__main__":unittest.main()
