"""Reproduce the two image experiments on CPU."""
import argparse
import csv
import json
import os
from pathlib import Path

# Keep CPU parallelism consistent when launched from a fresh Python process.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "6")

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn import metrics
from sklearn.cluster import KMeans, AgglomerativeClustering
from threadpoolctl import threadpool_limits

from features import CATEGORIES, HERE, extract

SEED = 2026


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path.name, json.dumps(obj, ensure_ascii=False), flush=True)


def align(y, clusters, k=6):
    counts = metrics.confusion_matrix(y, clusters, labels=np.arange(k))
    row, col = linear_sum_assignment(-counts)
    mapping = np.empty(k, dtype=int)
    mapping[col] = row
    return mapping[clusters]


def kmeans(x, seed):
    return KMeans(n_clusters=6, init="k-means++", n_init=20, max_iter=300,
                  random_state=seed).fit_predict(x)


def cluster(root, out, refresh):
    paths, deep, pixels = extract(root, "cluster", refresh)
    with threadpool_limits(limits=1):
        runs = [kmeans(deep, s) for s in range(SEED, SEED + 5)]
        color = pixels.reshape(len(paths), 3, -1).mean(axis=2)
        color /= np.linalg.norm(color, axis=1, keepdims=True).clip(min=1e-12)
        methods = {"color": (color, kmeans(color, SEED)),
                   "pixels": (pixels, kmeans(pixels, SEED)),
                   "ward": (deep, AgglomerativeClustering(n_clusters=6, linkage="ward").fit_predict(deep)),
                   "resnet": (deep, runs[0])}
        # Fit and save raw clusters before opening the evaluation file.
        write_csv(out / "clusters.csv", ["image", *methods],
                  zip([p.name for p in paths], *(v[1] for v in methods.values())))
        labels = json.loads((root / "Cluster/cluster_labels.json").read_text(encoding="utf-8-sig"))
        classes, y = np.unique([labels[p.name] for p in paths], return_inverse=True)
        if len(classes) != 6 or not np.all(np.bincount(y) == 100):
            raise ValueError("Unexpected cluster label counts")
        result = {"classes": classes.tolist()}
        for name, (x, z) in methods.items():
            pred = align(y, z)
            result[name] = dict(acc=float(np.mean(pred == y)),
                                ari=metrics.adjusted_rand_score(y, z),
                                nmi=metrics.normalized_mutual_info_score(y, z),
                                silhouette=float(metrics.silhouette_score(x, z)),
                                confusion=metrics.confusion_matrix(y, pred).tolist())
        result["acc_by_seed"] = {str(SEED+i): float(np.mean(align(y, z) == y))
                                 for i, z in enumerate(runs)}
        sil = metrics.silhouette_samples(deep, runs[0])
        result["silhouette_by_class"] = {
            name: np.percentile(sil[y == i], [0, 25, 50, 75, 100]).tolist()
            for i, name in enumerate(classes)}
        save(out / "clustering.json", result)


def split_normal():
    order = np.random.default_rng(SEED).permutation(200)
    return order[:160], order[160:]


def threshold(y, scores):
    # Midpoints avoid assigning a sample exactly on a cutoff. Ties favor sensitivity.
    vals = np.unique(np.asarray(scores, dtype=np.float64))
    cuts = np.r_[vals[0], (vals[1:] + vals[:-1]) / 2, np.nextafter(vals[-1], np.inf)]
    positive = scores[:, None] >= cuts
    tp = positive[y == 1].sum(axis=0)
    tn = (~positive[y == 0]).sum(axis=0)
    quality = tp * (y == 0).sum() + tn * (y == 1).sum()
    return float(cuts[quality.argmax()])


def patch_distances(bank, query):
    # Unit-length rows: squared Euclidean distance = 2 - 2 * cosine similarity.
    mem = torch.from_numpy(bank).flatten(0, 1).T
    q = torch.from_numpy(query).flatten(0, 1)
    best = torch.cat([(block @ mem).amax(dim=1) for block in q.split(512)])
    return (2 - 2 * best).clamp_min(0).sqrt().reshape(query.shape[:2]).numpy()


def summarize(y, scores, cut):
    pred = scores.astype(float) >= cut
    tn, fp, fn, tp = metrics.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(auroc=metrics.roc_auc_score(y, scores),
                ap=metrics.average_precision_score(y, scores),
                precision=metrics.precision_score(y, pred, zero_division=0),
                recall=metrics.recall_score(y, pred),
                f1=metrics.f1_score(y, pred, zero_division=0),
                balanced_acc=metrics.balanced_accuracy_score(y, pred),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def detect(root, out, refresh):
    base = root / "Image_Anomaly_Detection"
    rows, calibration, frozen, locations = [], [], {}, []
    for group in CATEGORIES:
        paths, vectors, patches = extract(root, group, refresh)
        fit, dev = split_normal()
        idx = np.r_[dev, 200:len(paths)]
        y_dev = np.r_[np.zeros(40, dtype=int), np.ones(50, dtype=int)]
        print("Searching normal patches:", group, flush=True)
        d = patch_distances(patches[fit], patches[idx])
        for path, distances in zip(paths[250:], d[90:]):
            for rank, j in enumerate(np.argsort(-distances)[:5], 1):
                locations.append((path.relative_to(base).as_posix(), rank,
                                  j // 20, j % 20, float(distances[j])))
        global_d = np.sqrt(np.maximum(0, 2 - 2 * (vectors[idx] @ vectors[fit].T).max(axis=1)))
        scores = {"global": global_d, "max": d.max(axis=1),
                  "top5": np.partition(d, -5, axis=1)[:, -5:].mean(axis=1)}
        frozen[group] = {}
        for name, values in scores.items():
            cut = threshold(y_dev, values[:90])
            dev_metrics = summarize(y_dev, values[:90], cut)
            frozen[group][name] = (cut, dev_metrics, values[90:].copy())
            for i, label, value in zip(idx[:90], y_dev, values[:90]):
                calibration.append((paths[i].relative_to(base).as_posix(), name, label, float(value)))
        frozen[group]["paths"] = [p.relative_to(base).as_posix() for p in paths[250:]]
    write_csv(out / "calibration.csv", ["image", "model", "label", "score"], calibration)
    write_csv(out / "locations.csv", ["image", "rank", "row", "column", "distance"], locations)
    # The two categories' thresholds and test scores are fixed before reading test labels.
    truth = json.loads((base / "image_anomaly_labels.json").read_text(encoding="utf-8-sig"))
    result = {}
    for group, models in frozen.items():
        names = models.pop("paths")
        y = np.array([{"good": 0, "bad": 1}[truth[p]["label"]] for p in names])
        result[group] = {}
        for name, (cut, val, values) in models.items():
            result[group][name] = dict(threshold=cut, calibration=val, test=summarize(y, values, cut))
            for p, label, score in zip(names, y, values):
                rows.append((p, name, label, float(score), cut, int(float(score) >= cut)))
    write_csv(out / "detection.csv", ["image", "model", "label", "score", "threshold", "prediction"], rows)
    save(out / "anomaly.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--task", choices=["1", "2", "all"], default="all")
    parser.add_argument("--refresh", action="store_true", help="Ignore cached features")
    args = parser.parse_args()
    torch.set_num_threads(6)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.task in ("1", "all"):
        cluster(args.data.resolve(), args.out, args.refresh)
    if args.task in ("2", "all"):
        detect(args.data.resolve(), args.out, args.refresh)
