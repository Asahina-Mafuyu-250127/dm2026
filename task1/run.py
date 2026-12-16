"""Task 1: Unsupervised image clustering."""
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

from features import HERE, extract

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
    paths, deep, pixels = extract(root, refresh)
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
        labels = json.loads((root / "cluster_labels.json").read_text(encoding="utf-8-sig"))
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unsupervised image clustering")
    parser.add_argument("--data", type=Path, default=HERE / "data",
                        help="Path to Cluster or its parent directory")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--refresh", action="store_true", help="Ignore cached features")
    args = parser.parse_args()
    data = args.data.resolve()
    if (data / "Cluster").is_dir():
        data = data / "Cluster"
    if not data.is_dir():
        parser.error(f"Missing Cluster data at {data}. Clone the full task directory or pass --data.")
    print("Dataset:", data, flush=True)
    torch.set_num_threads(6)
    args.out.mkdir(exist_ok=True, parents=True)
    cluster(data, args.out, args.refresh)
