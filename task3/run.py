"""One-step weather forecasting. Run with: python task3/run.py"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
LAG = 12
GRID = (1, 10, 100, 1000, 10000, 100000)


def read_weather(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        rows = list(reader)
    if len(header) != 22 or header[0] != "date" or header[-1] != "CO2 (ppm)":
        raise ValueError("Expected date and 21 indicators ending in CO2 (ppm)")
    times = np.array([datetime.strptime(r[0], "%Y/%m/%d %H:%M") for r in rows],
                     dtype="datetime64[m]")
    x = np.array([r[1:] for r in rows], dtype=float)
    dup = np.diff(times).astype(int) == 0
    if not np.array_equal(x[1:][dup], x[:-1][dup], equal_nan=True):
        raise ValueError("Conflicting records at same time")
    keep = np.r_[True, ~dup]
    x, times = x[keep], times[keep]
    gaps = np.diff(times).astype(int)
    if (gaps < 0).any():
        raise ValueError("Time series must be sorted")
    bad = (x == -9999) | ~np.isfinite(x)
    info = dict(raw=len(rows), duplicates=int(dup.sum()),
                irregular_minutes=gaps[gaps != 10].tolist(),
                invalid={k: int(n) for k, n in zip(header[1:], bad.sum(0)) if n})
    x[bad] = np.nan
    return times, x, info


def target_indices(times, x):
    # Every interval up to and including the target must be ten minutes.
    sliding = np.lib.stride_tricks.sliding_window_view
    regular = sliding(np.diff(times).astype("timedelta64[m]").astype(int), LAG)
    history = sliding(np.isfinite(x[:-1]).all(axis=1), LAG)
    ok = (regular == 10).all(1) & history.all(1) & np.isfinite(x[LAG:, -1])
    return np.flatnonzero(ok) + LAG


def features(x, idx, stop):
    fit = x[:stop]
    mu, sd = np.nanmean(fit, 0), np.nanstd(fit, 0)
    windows = x[idx[:, None] + np.arange(-LAG, 0)]
    z = (windows - mu) / np.where(sd > 0, sd, 1)
    # Explicit short-term slopes help separate rapid movements from levels.
    slopes = np.diff(z[:, -3:, :], axis=1)
    return {"co2": z[:, :, -1],
            "all": np.column_stack((z.reshape(len(idx), -1), slopes.reshape(len(idx), -1)))}


def fit_path(a, b, query, penalties):
    xm, ym = a.mean(0), b.mean()
    centered = a - xm
    gram, rhs = centered.T @ centered, centered.T @ (b - ym)
    return {p: ym + (query - xm) @ np.linalg.solve(gram + p * np.eye(a.shape[1]), rhs)
            for p in penalties}


def metrics(y, pred):
    e = pred - y
    return dict(n=len(y), mae=float(abs(e).mean()), rmse=float(np.sqrt(e @ e / len(e))),
                r2=float(1 - e @ e / ((y - y.mean()) ** 2).sum()),
                bias=float(e.mean()), p95_abs=float(np.quantile(abs(e), .95)))


def run(path, out):
    times, x, report = read_weather(path)
    idx = target_indices(times, x)
    start_val, start_test = len(x) * 7 // 10, len(x) * 8 // 10
    a, b = np.searchsorted(idx, [start_val, start_test])
    report["splits"] = {
        name: dict(n=len(ids), first=str(times[ids[0]]), last=str(times[ids[-1]]))
        for name, ids in zip(("train", "validation", "test"), np.split(idx, [a, b]))
    }
    y, last = x[idx, -1], x[idx - 1, -1]
    delta = y - last
    params, validation = {}, {}
    for name, design in features(x, idx[:b], start_val).items():
        pred = fit_path(design[:a], delta[:a], design[a:], GRID)
        loss = {l: float(np.sqrt(np.mean((d - delta[a:b])**2))) for l, d in pred.items()}
        params[name] = min(loss, key=loss.get)
        validation[name] = loss
    report.update(penalties=params, validation_rmse=validation)
    predictions = {"persistence": last[b:]}
    for name, design in features(x, idx, start_test).items():
        p = params[name]
        change = fit_path(design[:b], delta[:b], design[b:], [p])[p]
        predictions[name] = last[b:] + change
    truth = y[b:]
    report["test"] = {k: metrics(truth, v) for k, v in predictions.items()}
    fast = abs(delta[b:]) >= 5
    for label, mask in [("large_change", fast), ("small_change", ~fast)]:
        report[label] = {k: metrics(truth[mask], v[mask]) for k, v in predictions.items()}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["target_time", "actual", *predictions, "predicted_delta"])
        writer.writerows(zip(times[idx[b:]], truth, *predictions.values(), change))
    (out / "forecast.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=BASE / "data/weather.csv")
    cli.add_argument("--out", type=Path, default=BASE / "results")
    args = cli.parse_args()
    run(args.data, args.out)
