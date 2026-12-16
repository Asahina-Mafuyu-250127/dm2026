import csv
import json
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from run import HERE, align, kmeans


class ClusterTests(unittest.TestCase):
    def test_permutation(self):
        target = np.repeat(np.arange(6), 2)
        np.testing.assert_array_equal(align(target, (target + 2) % 6), target)

    def test_six_groups(self):
        target = np.repeat(np.arange(6), 4)
        x = np.eye(6)[target]
        with threadpool_limits(limits=1):
            np.testing.assert_array_equal(align(target, kmeans(x, 2026)), target)

    def test_outputs(self):
        folder = HERE / "results"
        if not (folder / "clusters.csv").exists():
            self.skipTest("Run python run.py first for integration checks")
        stats = json.loads((folder / "clustering.json").read_text())
        with (folder / "clusters.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 600)
        self.assertEqual(len({r["image"] for r in rows}), 600)
        for model in ("color", "pixels", "ward", "resnet"):
            self.assertEqual({int(r[model]) for r in rows}, set(range(6)))
            matrix = np.array(stats[model]["confusion"])
            self.assertEqual(matrix.shape, (6, 6))
            self.assertEqual(matrix.sum(), len(rows))
            self.assertAlmostEqual(matrix.trace()/len(rows), stats[model]["acc"])


if __name__ == "__main__":
    unittest.main()
