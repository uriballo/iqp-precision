"""Recompute the aggregate distance counts used for statistical resolution."""

import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
OUT = Path(__file__).resolve().parents[2] / "results" / "released"


def histogram(x, y):
    """Hamming distances over all ordered pairs, including diagonal pairs."""
    counts = np.zeros(x.shape[1] + 1, dtype=np.int64)
    ones = y.sum(axis=1)
    for start in range(0, len(x), 1024):
        rows = x[start : start + 1024]
        distance = rows.sum(axis=1)[:, None] + ones - 2 * (rows @ y.T)
        counts += np.bincount(distance.astype(np.int32).ravel(), minlength=len(counts))
    return counts


if __name__ == "__main__":
    for name in sys.argv[1:]:
        train = np.load(DATA / f"{name}_train.npy").astype(np.float32)
        counts = {"train": histogram(train, train)}
        if name == "MNIST":
            test = np.load(DATA / f"{name}_test.npy").astype(np.float32)
            counts.update(test=histogram(test, test), cross=histogram(train, test))
        with np.load(OUT / f"{name}_distances.npz") as saved:
            for part, count in counts.items():
                np.testing.assert_array_equal(saved[part], count)
        print(name, "verified", list(counts))
