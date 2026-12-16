"""Check the bundled files and reproduce independent task runs in subprocesses."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EXPECTED = {"task1": 601, "task2": 603}


def verify_data(task):
    base = ROOT / task / "data"
    lines = (base / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    files = {name: digest for digest, name in (line.split("  ", 1) for line in lines)}
    if len(files) != EXPECTED[task]:
        raise SystemExit(f"{task}: incomplete SHA256SUMS")
    found = {p.relative_to(base).as_posix() for p in base.rglob("*")
             if p.is_file() and p.suffix in (".png", ".json")}
    if found != files.keys():
        raise SystemExit(f"{task}: missing or unexpected files: {sorted(found ^ files.keys())[:5]}")
    for name, expected in files.items():
        if hashlib.sha256((base / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{task}: SHA-256 mismatch: {name}")
    print(f"{task}: {len(files)-1} PNG files and one JSON file verified", flush=True)


def run_task(task):
    folder = ROOT / task
    for args in (["run.py"], ["-m", "unittest", "-v"]):
        subprocess.run([sys.executable, *args], cwd=folder, check=True)
    results = folder / "results"
    if task == "task1":
        scores = json.loads((results / "clustering.json").read_text())["resnet"]
        print(f"task1: ACC={scores['acc']:.4f} ARI={scores['ari']:.4f} NMI={scores['nmi']:.4f}", flush=True)
    else:
        for category, models in json.loads((results / "anomaly.json").read_text()).items():
            scores = models["top5"]["test"]
            print(f"task2 {category}: AUROC={scores['auroc']:.4f} F1={scores['f1']:.4f} "
                  f"FP={scores['fp']} FN={scores['fn']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-only", action="store_true", help="Check dataset bytes without third-party packages")
    parser.add_argument("--task", choices=EXPECTED, help="Check only one task")
    options = parser.parse_args()
    tasks = [options.task] if options.task else list(EXPECTED)
    for item in tasks:
        verify_data(item)
    if not options.data_only:
        for item in tasks:
            run_task(item)
