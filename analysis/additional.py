"""Reproduce the clock model and 20-qubit results in Table II."""

from pathlib import Path

import numpy as np
from experiments.precision_study.tolotti import exact_score

from experiments.precision_study import bench, hamming, hopfield

ROOT = Path(__file__).resolve().parents[1] / "results"

clock = np.genfromtxt(
    ROOT / "spectral/clock_by_seed.csv",
    delimiter=",",
    names=True,
    dtype=None,
    encoding="utf8",
)
for degree in (1, 2, 3):
    for arm in (
        "theirs",
        "theirs-cos",
        "theirs-cos-eq",
        "guideline",
        "guideline-mixed",
    ):
        rows = clock[(clock["degree"] == degree) & (clock["arm"] == arm)]
        values = rows["test_mmd2"] * 1e4
        print(degree, arm, "MMD² x 10000 (mean, SD)", values.mean(), values.std(ddof=1))

table = np.genfromtxt(
    ROOT / "tolotti/test_mmd.csv",
    delimiter=",",
    names=True,
    dtype=None,
    encoding="utf8",
)
for name, data in [("hopfield", hopfield), ("hamming", hamming)]:
    rows = table[table["dataset"] == name]
    with np.load(ROOT / "tolotti" / f"{name}.npz") as saved:
        spec = str(saved["spec"])
        weights = bench.kernel_weights(spec, 20, bench.kernel(spec, 20))
        gens = bench.student("w2", 20)
        truth = data.law(20)
        print(name, "pair ratio", int(saved["S"]) * saved["R"].sum() / (400 * 3072))
        for arm in ("comparison", "guideline"):
            scores = [exact_score(theta, gens, weights, truth) for theta in saved[arm]]
            np.testing.assert_allclose(scores, rows[arm + "_mmd2"], rtol=1e-6)
            print(arm, "MMD² (mean, SD)", np.mean(scores), np.std(scores, ddof=1))
