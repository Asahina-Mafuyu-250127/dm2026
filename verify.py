"""Check the bundled files and reproduce independent task runs in subprocesses."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
IMAGE_COUNTS = {"task1": 601, "task2": 603}
CSV_FILES = {
    "task3": {
        "weather.csv": "90728eb9d1be1070f4a35f39bdb38ab4dabf45eacaefbf28556eb2774193c6cb",
    },
    "task4": {
        "thyroid/test-set.csv": "972162af660371d083f96e0084fb0f1d67d94aa49387725f2aaacb9b84349db3",
        "thyroid/train-set.csv": "dc037635fd43626fa57618b5c5635e86515d5647d5e22a943316d58dc9edf22e",
    },
}
TASKS = (*IMAGE_COUNTS, *CSV_FILES)


def verify_data(task):
    base = ROOT / task / "data"
    if task in CSV_FILES:
        files = CSV_FILES[task]
        suffixes = (".csv",)
    else:
        lines = (base / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        files = {name: digest for digest, name in (line.split("  ", 1) for line in lines)}
        if len(files) != IMAGE_COUNTS[task]:
            raise SystemExit(f"{task}: incomplete SHA256SUMS")
        suffixes = (".png", ".json")
    found = {p.relative_to(base).as_posix() for p in base.rglob("*")
             if p.is_file() and p.suffix in suffixes}
    if found != files.keys():
        raise SystemExit(f"{task}: missing or unexpected files: {sorted(found ^ files.keys())[:5]}")
    for name, expected in files.items():
        if hashlib.sha256((base / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{task}: SHA-256 mismatch: {name}")
    print(f"{task}: {len(files)} data files verified", flush=True)


def run_task(task):
    folder = ROOT / task
    for args in (["run.py"], ["-m", "unittest", "-v"]):
        subprocess.run([sys.executable, *args], cwd=folder, check=True)
    results = folder / "results"
    if task == "task1":
        scores = json.loads((results / "clustering.json").read_text())["resnet"]
        print(f"task1: ACC={scores['acc']:.4f} ARI={scores['ari']:.4f} NMI={scores['nmi']:.4f}", flush=True)
    elif task == "task2":
        for category, models in json.loads((results / "anomaly.json").read_text()).items():
            scores = models["top5"]["test"]
            print(f"task2 {category}: AUROC={scores['auroc']:.4f} F1={scores['f1']:.4f} "
                  f"FP={scores['fp']} FN={scores['fn']}", flush=True)
    elif task == "task3":
        scores = json.loads((results / "forecast.json").read_text(encoding="utf-8"))["test"]["all"]
        print(f"task3: MAE={scores['mae']:.4f} RMSE={scores['rmse']:.4f} R2={scores['r2']:.4f}", flush=True)
    elif task == "task4":
        report = json.loads((results / "thyroid.json").read_text(encoding="utf-8"))
        scores = report["robust_knn"]
        point = scores["operating_points"][str(report["primary_alpha"])]
        print(f"task4: AUROC={scores['auc']:.4f} AP={scores['ap']:.4f} F1={point['f1']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-only", action="store_true", help="Check dataset bytes without third-party packages")
    parser.add_argument("--task", choices=TASKS, help="Check only one task")
    options = parser.parse_args()
    tasks = [options.task] if options.task else TASKS
    for item in tasks:
        verify_data(item)
    if not options.data_only:
        for item in tasks:
            run_task(item)
