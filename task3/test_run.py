import unittest
import numpy as np
from run import target_indices, features


class Windows(unittest.TestCase):
    def test_break_and_invalid_target(self):
        t = np.arange(40) * np.timedelta64(10, "m")
        t[15:] += np.timedelta64(90, "m")
        x = np.ones((40, 21))
        x[28, -1] = np.nan
        self.assertEqual(target_indices(t, x).tolist(), [12, 13, 14, 27])

    def test_future_cannot_affect_design(self):
        x = np.random.default_rng(42).normal(size=(35, 21))
        ids = np.array([24, 25])
        a = features(x, ids, 20)["all"]
        x[24:] += 100
        b = features(x, ids, 20)["all"]
        np.testing.assert_array_equal(a[0], b[0])
        self.assertFalse(np.array_equal(a[1], b[1]))
