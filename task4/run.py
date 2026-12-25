"""Normal-only novelty detection with a separate calibration split."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path(__file__).resolve().parent
ALPHAS = (.01, .03, .05, .10)
PRIMARY = .05
K = 10
SEED = 2026


def load(path, labeled=False):
    expected = [f"feature_{i}" for i in range(1, 7)] + (["label"] if labeled else [])
    with path.open(encoding="utf-8-sig", newline="") as f:
        if next(csv.reader(f)) != expected:
            raise ValueError("Unexpected Thyroid columns")
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2, encoding="utf-8-sig")
    if not np.isfinite(data).all() or data.shape[1] != len(expected):
        raise ValueError("Invalid Thyroid records")
    return data


def score(train, query, k=K):
    # IQR scaling preserves extremes even when the marginal is strongly skewed.
    lo, median, hi = np.percentile(train, [25, 50, 75], axis=0)
    scale = np.where(hi > lo, hi - lo, 1.)
    ref, x = (train - median) / scale, (query - median) / scale
    parts = []
    for block in np.array_split(x, range(128, len(x), 128)):
        sq = np.sum((block[:, None, :] - ref[None, :, :])**2, axis=2)
        parts.append(np.sqrt(np.partition(sq, k - 1, axis=1)[:, :k]).mean(1))
    return {"robust_knn": np.concatenate(parts),
            "standard_l2": np.linalg.norm((query - train.mean(0)) / train.std(0), axis=1)}


def cutoff(cal, alpha):
    # Reject only strictly above the order statistic, including in case of ties.
    rank = int(np.ceil((len(cal) + 1) * (1 - alpha)))
    return float(np.sort(cal)[rank - 1]) if rank <= len(cal) else np.inf


def classify(train, query):
    order = np.random.default_rng(SEED).permutation(len(train))
    n = int(np.ceil(.2 * len(train)))
    cal, ref = order[:n], order[n:]
    scores = score(train[ref], np.vstack((train[cal], query)))
    rules = {}
    for key, values in scores.items():
        rules[key] = {a: cutoff(values[:n], a) for a in ALPHAS}
    return cal, ref, scores, rules


def evaluate(y, s, rules):
    summary = {"auc": float(roc_auc_score(y, s)),
               "ap": float(average_precision_score(y, s)), "operating_points": {}}
    for alpha, threshold in rules.items():
        pred = s > threshold
        tn, fp, fn, tp = np.bincount(2*y + pred, minlength=4).tolist()
        summary["operating_points"][alpha] = dict(
            threshold=threshold, tn=tn, fp=fp, fn=fn, tp=tp,
            precision=tp / max(1, tp + fp), recall=tp / (tp + fn),
            specificity=tn / (tn + fp), accuracy=(tp + tn) / len(y),
            f1=2 * tp / (2 * tp + fp + fn))
    return summary


def run(path, out):
    normal = load(path / "train-set.csv")
    test = load(path / "test-set.csv", labeled=True)
    cal, ref, scores, rules = classify(normal, test[:, :-1])
    n = len(cal)
    y = test[:, -1]
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected binary labels for evaluation")
    y = y.astype(int)
    centered = (normal - normal.mean(0)) / normal.std(0)
    report = dict(reference=len(ref), calibration=n, test=len(y), positives=int(y.sum()),
                  k=K, seed=SEED, primary_alpha=PRIMARY,
                  train_skew=(centered**3).mean(0).tolist(),
                  train_std=normal.std(0).tolist(),
                  train_repeated=len(normal) - len(np.unique(normal, axis=0)))
    for key, values in scores.items():
        report[key] = evaluate(y, values[n:], rules[key])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "label", *scores, "prediction", "baseline_prediction"])
        writer.writerows(zip(range(1, len(y)+1), y, *(v[n:] for v in scores.values()),
                             *((v[n:] > rules[key][PRIMARY]).astype(int)
                               for key, v in scores.items())))
    with (out / "calibration.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["train_row", *scores])
        writer.writerows(zip(cal + 1, *(v[:n] for v in scores.values())))
    (out / "thyroid.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=BASE / "data/thyroid")
    cli.add_argument("--out", type=Path, default=BASE / "results")
    args = cli.parse_args()
    run(args.data, args.out)
