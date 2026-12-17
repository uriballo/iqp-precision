"""Check the relative standard error of C + 1 for the frozen draws."""

import numpy as np
from experiments.published_recipes import batch2
from experiments.published_recipes.curie_weiss.joint_rank import masks, nonidentity_mass


def relative_error(name):
    rows = np.load(batch2.DATA / f"{name}_train.npy").astype(float)
    n = rows.shape[1]
    sigmas = batch2.DATASETS[name][2]
    mass = nonidentity_mass(n, sigmas)
    values = np.empty((len(sigmas), 5, 2048))
    for seed in range(5):
        rng = np.random.default_rng(seed)
        for i, sigma in enumerate(sigmas):
            a = masks(rng, n, sigma, 2048)
            t = np.concatenate(
                [
                    (1 - 2 * np.mod(rows @ chunk.T, 2)).mean(0)
                    for chunk in np.split(a, 8)
                ]
            )
            values[i, seed] = (1 - t**2) ** 2
    def relative_se(draws):
        error = np.sqrt(mass**2 @ draws.var(axis=1, ddof=1) / draws.shape[1])
        return error / (mass @ draws.mean(axis=1))

    first = next(n for n in range(512, 2049, 512) if relative_se(values[:, 0, :n]) < 0.01)
    return first, relative_se(values.reshape(len(sigmas), -1))


if __name__ == "__main__":
    for name in ["genomic-805", "dwave", "scale_free", "MNIST"]:
        print(name, relative_error(name), flush=True)
