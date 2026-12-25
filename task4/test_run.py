import unittest
import numpy as np
from run import classify, cutoff, score


class Novelty(unittest.TestCase):
    def test_query_independence(self):
        rng = np.random.default_rng(2026)
        train = rng.normal(size=(600, 6))
        q = rng.normal(size=(10, 6))
        a = classify(train, q)
        b = classify(train, np.vstack([q, q * 1e5]))
        self.assertEqual(a[3], b[3])
        for key, values in a[2].items():
            np.testing.assert_allclose(values, b[2][key][:-10])

    def test_nearest_distances(self):
        ref = np.arange(5.)[:, None]
        s = score(ref, np.array([[1.], [6.]]), k=2)
        np.testing.assert_allclose(s["robust_knn"], [.25, 1.25])

    def test_finite_sample_rank(self):
        self.assertEqual(cutoff(np.arange(1, 369), .05), 351)
        self.assertEqual(cutoff(np.arange(5), .01), np.inf)
