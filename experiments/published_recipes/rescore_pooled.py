"""Test MMD^2 with pooled test moments (2026-12-09): gpu_recipe.test_mmd's bandwidths, keys, masks and samples, but every
batch is scored against the whole test set instead of one of 20 file-order chunks. The chunked protocol averages the
per-chunk scores, which adds the spread between chunks when the test file is not exchangeable (MNIST: +2.0e-3, about
55 random-partition standard deviations; the other datasets within one). The 20 batches give the Monte Carlo standard
error over masks and samples. Writes test_mmd_pooled.csv next to test_mmd.csv; the released parameters go to
equivalence/published_<name>_gpu_pooled.csv.

    python -m experiments.published_recipes.rescore_pooled RUN_FOLDER [...]
    python -m experiments.published_recipes.rescore_pooled NAME=PARAMS.npy [...]   (released parameters)
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from experiments.published_recipes.gpu_recipe import (
    F64, HERE, TEST_CHUNKS, TEST_KEY, TEST_OPS, TEST_SIGMAS, mask_probability, targets, write_test_mmd,
)


@jax.jit
def _pair_losses(theta, z, masks, test, indices):
    """For the complete 2-local circuit, only pairs crossing the mask contribute."""
    samples, n = z.shape
    pairs = jnp.zeros((n + 1, n + 1), F64).at[jnp.triu_indices(n, 1)].set(theta[n:])
    pairs = pairs + pairs.T
    spins = jnp.pad(1 - 2 * z.T, ((0, 1), (0, 0)))
    fields = pairs @ spins + jnp.pad(theta[:n], (0, 1))[:, None]

    def values(active):
        # Remove interactions with both ends in the mask. Padding selects the zero row.
        inside = pairs[active[:, None], active[None, :]]
        local = spins[active]
        phase = -2 * jnp.sum(local * (fields[active] - inside @ local), axis=0)
        v = jnp.cos(phase)
        return v.sum(), (v * v).sum()

    sums, squares = jax.lax.map(values, indices, batch_size=100)
    t, constant = targets(test, masks.astype(jnp.float32))
    return (sums**2 - squares) / (samples * (samples - 1)) - 2 * sums / samples * t + constant


def pair_losses(theta, z, masks, test):
    rows, cols = np.nonzero(np.asarray(masks))
    sizes = np.bincount(rows, minlength=len(masks))
    width = max(8, 8 * ((sizes.max() + 7) // 8))
    indices = np.full((len(masks), width), masks.shape[1], np.int32)
    indices[rows, np.arange(len(rows)) - (np.cumsum(sizes) - sizes)[rows]] = cols
    return _pair_losses(theta, z, masks, test, indices)


def test_mmd_pooled(name: str, theta) -> list[tuple[float, float, float]]:
    test = jnp.asarray(np.load(HERE / "data" / f"{name}_test.npy").astype(np.float32))
    n = test.shape[1]
    theta = jnp.asarray(theta, F64)
    rows = []
    for b, sigma in enumerate(np.linspace(*TEST_SIGMAS[name], 10).round(5)):
        losses = []
        for c in range(TEST_CHUNKS):
            key = jax.random.split(jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(TEST_KEY), b), c), 2)
            z = jax.random.bernoulli(key[1], 0.5, (TEST_OPS, n)).astype(F64)
            masks = jax.random.bernoulli(key[0], mask_probability(float(sigma)), (TEST_OPS, n)).astype(F64)
            losses.append(float(pair_losses(theta, z, masks, test).mean()))
        rows.append((float(sigma), float(np.mean(losses)), float(np.std(losses, ddof=1) / np.sqrt(TEST_CHUNKS))))
        print(f"  {name} sigma {sigma}: {rows[-1][1]:.6g} +- {rows[-1][2]:.2g}", flush=True)
    return rows


if __name__ == "__main__":
    for target in sys.argv[1:]:
        if "=" in target:
            name, params = target.split("=", 1)
            write_test_mmd(HERE / "equivalence" / f"published_{name}_gpu_pooled.csv",
                           test_mmd_pooled(name, np.load(params, allow_pickle=False)))
        else:
            folder = Path(target)
            name = yaml.safe_load((folder / "config.yaml").read_text())["dataset"]
            with np.load(folder / "run.npz") as arrays:
                write_test_mmd(folder / "test_mmd_pooled.csv", test_mmd_pooled(name, arrays["final_params"]))
