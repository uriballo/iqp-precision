"""Summarize conditional IQP Curie-Weiss lattice scaling results (64 to 2048 qubits)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results/condcw_scaling_corrected"
ARMS = (
    "published-fp32",
    "published-bf16",
    "published-fp16",
    "guideline-fp32",
    "guideline-bf16",
    "guideline-fp16",
    "guideline20k-bf16",
    "guideline80k-bf16",
)


def main():
    by_size_arm = defaultdict(list)
    for path in sorted(RESULTS.glob("*.json")):
        rec = json.loads(path.read_text())
        by_size_arm[(rec["n"], rec["arm"])].append(rec)

    for n in sorted({k[0] for k in by_size_arm}):
        print(f"\nn = {n} qubits:")
        pub_by_seed = {r["seed"]: r for r in by_size_arm.get((n, "published-fp32"), [])}
        for arm in ARMS:
            rows = sorted(by_size_arm.get((n, arm), []), key=lambda r: r["seed"])
            if not rows:
                continue
            objs = np.array([r["objective"] for r in rows])
            mmds = np.array([r["mmd_dev_mean"] for r in rows])
            m2a = np.array([r["m2_away_max"] for r in rows])
            pairs = np.mean([r["total_pairs"] for r in rows])
            pub_pairs = np.mean([r["total_pairs"] for r in pub_by_seed.values()])
            ratio = pub_pairs / pairs
            paired_pct = ""
            if arm != "published-fp32" and all(r["seed"] in pub_by_seed for r in rows):
                chg = 100.0 * np.array([r["objective"] / pub_by_seed[r["seed"]]["objective"] - 1.0 for r in rows])
                paired_pct = f"  mean delta={chg.mean():+.2f}%  median delta={np.median(chg):+.2f}%"
            print(
                f"  {arm:18s} (k={len(rows)}) obj={objs.mean():.5f}({objs.std(ddof=1) if len(objs)>1 else 0:.5f})"
                f"  mmd={mmds.mean():.5f}  m2_away={m2a.mean():.4f}  pairs={ratio:5.1f}x less{paired_pct}"
            )


if __name__ == "__main__":
    main()
