"""Check the original course CSVs, then run the selected experiments and tests."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DIGESTS = {
    'task3/data/weather.csv': '90728eb9d1be1070f4a35f39bdb38ab4dabf45eacaefbf28556eb2774193c6cb',
    'task4/data/thyroid/test-set.csv': '972162af660371d083f96e0084fb0f1d67d94aa49387725f2aaacb9b84349db3',
    'task4/data/thyroid/train-set.csv': 'dc037635fd43626fa57618b5c5635e86515d5647d5e22a943316d58dc9edf22e',
}

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-only", action="store_true")
    cli.add_argument("--task", choices=["task3", "task4"])
    args = cli.parse_args()
    for name, digest in DIGESTS.items():
        if args.task and not name.startswith(args.task):
            continue
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            sys.exit("Data mismatch: " + name)
        print("OK:", name, flush=True)
    if not args.data_only:
        for task in ([args.task] if args.task else ["task3", "task4"]):
            for command in [["run.py"], ["-m", "unittest", "-v"]]:
                subprocess.run([sys.executable, "-B", *command], cwd=ROOT / task, check=True)
