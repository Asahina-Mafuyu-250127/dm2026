import csv
import json
import unittest

import numpy as np

from run import HERE, align, patch_distances, split_normal, summarize, threshold


class MethodTests(unittest.TestCase):
    def test_permutation(self):
        target = np.repeat(np.arange(6), 2)
        np.testing.assert_array_equal(align(target, (target + 2) % 6), target)

    def test_split(self):
        bank, dev = split_normal()
        self.assertEqual((len(bank), len(dev)), (160, 40))
        np.testing.assert_array_equal(np.sort(np.r_[bank, dev]), np.arange(200))

    def test_distances(self):
        bank = np.array([[[1., 0.], [0., 1.]]], dtype=np.float32)
        query = np.array([[[0., 1.], [-1., 0.]]], dtype=np.float32)
        np.testing.assert_allclose(patch_distances(bank, query), [[0, np.sqrt(2)]], atol=1e-6)

    def test_threshold(self):
        y = np.array([0, 1, 0, 1])
        self.assertAlmostEqual(threshold(y, np.array([.1, .8, .2, .6])), .4)
        self.assertEqual(threshold(y, np.ones(4)), 1.0)

    def test_outputs(self):
        folder = HERE / "results"
        if not (folder / "detection.csv").exists():
            self.skipTest("Run python run.py first for integration checks")
        stats = json.loads((folder / "anomaly.json").read_text())
        with (folder / "detection.csv").open() as f:
            rows = list(csv.DictReader(f))
        with (folder / "calibration.csv").open() as f:
            dev = list(csv.DictReader(f))
        with (folder / "clusters.csv").open() as f:
            clusters = list(csv.DictReader(f))
        self.assertEqual(len({r["image"] for r in clusters}), 600)
        self.assertEqual(len({r["resnet"] for r in clusters}), 6)
        self.assertEqual(len(rows), 306)
        self.assertEqual(len(dev), 540)
        for group, count in [("hazelnut", 55), ("zipper", 47)]:
            for model in ("global", "max", "top5"):
                def select(data):
                    records = [r for r in data if r["image"].startswith(group + "/") and r["model"] == model]
                    return (np.array([int(r["label"]) for r in records]),
                            np.array([float(r["score"]) for r in records]))
                y, x = select(rows)
                self.assertEqual((len(y), y.sum()), (count, 15))
                cut = threshold(*select(dev))
                self.assertAlmostEqual(cut, stats[group][model]["threshold"])
                for key, value in summarize(y, x, cut).items():
                    self.assertAlmostEqual(value, stats[group][model]["test"][key])


if __name__ == "__main__":
    unittest.main()
