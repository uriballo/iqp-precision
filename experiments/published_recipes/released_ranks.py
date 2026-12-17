"""Joint sampling rank for the mixture law in Appendix A, conditioned on nonidentity."""

import sys

import numpy as np
from experiments.published_recipes import batch2
from experiments.published_recipes.curie_weiss.joint_rank import (
    nonidentity_mass,
    pair_terms,
    variance_terms,
)


def released_rank(name):
    rows = np.load(batch2.DATA / f"{name}_train.npy")
    n = rows.shape[1]
    sigmas = batch2.DATASETS[name][2]
    mass = nonidentity_mass(n, sigmas)
    if n == 16:
        from experiments.precision_study.bench import gram_constant, kernel_weights

        spec = "s" + "-".join(map(str, sigmas))
        return gram_constant(rows.astype(float), kernel_weights(spec, n, None))
    pi = np.full((1, len(sigmas)), 1 / len(sigmas))
    _, mix = pair_terms(rows[None], sigmas, pi, block=512)
    numerator = np.mean(
        [
            variance_terms(rows[None], sigmas, np.random.default_rng(s), 2048)[0]
            for s in range(5)
        ],
        axis=0,
    )
    return (numerator @ mass) * mass.sum() * (len(rows) / len(sigmas)) ** 2 / mix[0] - 1


if __name__ == "__main__":
    for dataset in sys.argv[1:]:
        print(dataset, released_rank(dataset), flush=True)
