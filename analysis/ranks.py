"""Report the frozen sampling ranks and allocation by bandwidth."""

import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
plan = ROOT / "runs/exact-denominator"
ranks = json.loads((plan / "ranks.json").read_text())
print("Dataset, N, ceil(C), C/N, relative SE of C+1, draws per bandwidth, allocation")
for problem in ("lattice", "chain", "curieweiss"):
    for n in (32, 36, 64, 100, 128, 256):
        key = f"{problem}-{n}-5000-g4"
        if key in ranks:
            item = ranks[key]
            c = item["rank"]
            print(key, 5000, int(np.ceil(c)), c / 5000, item["relative_se"], item["draws"])

for line in (plan / "released_precision.txt").read_text().splitlines():
    name, error = line.split()
    folder = ROOT / "results/released/proportional" / f"{name}-equal-compute-seed666"
    config = yaml.safe_load((folder / "config.yaml").read_text())
    c, n = config["C_joint"], config["S"]
    print(name, n, int(np.ceil(c)), c / n, float(error), "5 x 2048", config["R"])
