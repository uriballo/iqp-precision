"""One pretraining rank per data and kernel setting for the cosine runs."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.precision_study import bench


def estimated_rank(rows, spec):
    """Estimate C with an exact denominator and a 1% error target for C + 1."""
    size, n = rows.shape
    rng = np.random.default_rng(0)
    if spec == "conv":
        probs = bench.conv_windows(n)[1]
        windows = []
        for p in probs:
            active = np.flatnonzero(p)
            codes = (rows[:, active] @ (1 << np.arange(len(active)))).astype(int)
            table = np.prod(1 - 2 * p[active] * bench.states(len(active)), axis=1)
            windows.append((codes, table))
        bands, weights = [spec], np.ones(1)
    else:
        widths = bench.widths(spec, n)
        bands = [f"g{x:g}" for x in widths]
        mass = 1 - (1 - widths / n) ** n
        weights = mass / mass.sum()
        counts = rows.sum(1)
    sums = np.empty(size)
    squares = 0.0
    for i in range(0, size, 512):
        sl = slice(i, i + 512)
        if spec == "conv":
            gram = sum(table[codes[sl, None] ^ codes] for codes, table in windows) / n
        else:
            d = counts[sl, None] + counts - 2 * rows[sl] @ rows.T
            gram = (
                sum((1 - 2 * x / n) ** d for x in widths) - (1 - mass).sum()
            ) / mass.sum()
        sums[sl] = gram.sum(1)
        squares += np.sum(gram**2)
    denominator = (squares - 2 * (sums @ sums) / size + sums.mean() ** 2) / size**2
    if denominator <= 0:
        raise ValueError("Sampling rank requires a nonzero centred Gram matrix")
    draws = 0
    totals = np.zeros(len(bands))
    squares = np.zeros(len(bands))
    while True:
        for i, band in enumerate(bands):
            masks = bench.kernel(band, n)(rng, 512)
            t = (1 - 2 * np.mod(rows @ masks.T, 2)).mean(0)
            values = (1 - t**2) ** 2
            totals[i] += values.sum()
            squares[i] += values @ values
        draws += 512
        numerator = weights @ totals / draws
        variances = (squares - totals**2 / draws).clip(min=0) / (draws - 1)
        error = np.sqrt(weights**2 @ variances / draws)
        if error < 0.01 * numerator:
            return numerator / denominator - 1, draws, error / numerator


def main():
    settings = set()
    for path in Path("inputs").glob("*_jobs.txt"):
        for problem, n, _, kernel, _, _, *extra in csv.reader(
            path.open(), skipinitialspace=True
        ):
            size = int(extra[0]) if path.name.startswith("fig") else 5000
            spec = "g" + kernel if kernel.isdigit() else kernel
            if spec != "rmix6":
                settings.add((int(n), problem, size, spec))
    ranks = {}
    for n, problem, size, spec in sorted(settings):
        bench.N_ROWS = size
        rows = bench.problem_data(problem, n, np.random.default_rng(n))[0]
        if n <= 20:
            rank = bench.gram_constant(
                rows, bench.kernel_weights(spec, n, bench.kernel(spec, n))
            )
        else:
            rank, draws, error = estimated_rank(rows, spec)
        key = f"{problem}-{n}-{size}-{spec}"
        ranks[key] = dict(
            rank=float(rank),
            rows=hashlib.sha256(rows.astype(np.uint8).tobytes()).hexdigest(),
        )
        if n > 20:
            ranks[key].update(draws=draws, relative_se=float(error))
        print(key, rank, flush=True)
    Path("ranks.json").write_text(json.dumps(ranks, indent=2) + "\n")


if __name__ == "__main__":
    main()
