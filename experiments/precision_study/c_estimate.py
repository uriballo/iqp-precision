"""How well the drawn observables fix C (2026-12-06). C + 1 = E[Var^2] / E[Cov^2]: the pair term is exact (the kernel's
centred Gram matrix on the rows, closed form), so only E[Var^2], a mean of numbers in [0, 1], depends on the drawn
observables. For every benchmark above 20 qubits (at or below, the library enumerates every observable) and the released
mixtures, this prints C per bandwidth, C_joint of the mixture, C / N, and the relative spread of C + 1 over SEEDS draws at
each count in DRAWS.

    PYTHONPATH=$LIB:. python -m experiments.precision_study.c_estimate [name ...]
Names: lattice<n>, chain<n>, curieweiss<n> (bench's data, data seed n, kernel b4) and the released dwave, genomic-805,
MNIST (files <name>_train.npy in RELEASED, default experiments/published_recipes/data; bandwidths of batch2.DATASETS).
"""

import os
import sys
from pathlib import Path

import numpy as np

from experiments.precision_study import bench
from experiments.published_recipes.curie_weiss.joint_rank import nonidentity_mass, pair_terms, variance_terms

DRAWS, SEEDS = (128, 512, 2048), 5
RELEASED = Path(os.environ.get("RELEASED", Path(__file__).parents[1] / "published_recipes" / "data"))
RELEASED_NAMES = ("dwave", "genomic-805", "MNIST", "scale_free")


def case(name):
    if name in RELEASED_NAMES:
        from experiments.published_recipes.batch2 import DATASETS
        return np.load(RELEASED / f"{name}_train.npy").astype(np.float64), tuple(DATASETS[name][2])
    problem, n = name.rstrip("0123456789"), int(name[len(name.rstrip("0123456789")):])
    rows = bench.problem_data(problem, n, np.random.default_rng(n))[0]
    p = 4 / n  # kernel b4: each bit on with probability 4 / n, the bandwidth with p = (1 - exp(-1/(2 sigma^2))) / 2
    return rows, (float(np.sqrt(-1 / (2 * np.log1p(-2 * p)))),)


def main(names):
    print("case, N, n, C per bandwidth, C_joint, max C/N, relative spread of C + 1 (std over seeds / mean) at", DRAWS)
    for name in names:
        rows, sigmas = case(name)
        N, n = rows.shape
        B = len(sigmas)
        pi = np.full((1, B), 1.0 / B)
        w = pi * nonidentity_mass(n, sigmas)
        own, mix = pair_terms(rows[None], sigmas, pi)
        spread, C = [], None
        for draws in DRAWS:
            num = np.array([variance_terms(rows[None], sigmas, np.random.default_rng(s), draws)[0] for s in range(SEEDS)])
            joint = (num * w**2 / pi).sum(1) * N**2 / mix[0]  # C_joint + 1 per seed, bandwidths weighted as in the loss
            cells = num / own[0]  # C + 1 per seed and bandwidth
            spread.append(max((cells.std(0, ddof=1) / cells.mean(0)).max(), joint.std(ddof=1) / joint.mean()))
            C = (cells.mean(0) - 1, joint.mean() - 1)
        print(f"{name}, {N}, {n}, {np.round(C[0], 1).tolist()}, {C[1]:.1f}, {C[0].max() / N:.3f}, "
              + ", ".join(f"{100 * s:.2f}%" for s in spread), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
