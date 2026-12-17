"""Data floor of the released models' test MMD^2 (2026-12-07): gpu_recipe.test_mmd's protocol and draws, with the
model's moments replaced by the training rows' own (exact, no sample term). Its expectation is MMD^2(training rows,
true law): the score of a model that reproduces the training data exactly.

    PYTHONPATH=. python -m experiments.published_recipes.data_floor [name ...]
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

from experiments.published_recipes.gpu_recipe import HERE, TEST_CHUNKS, TEST_KEY, TEST_OPS, TEST_SIGMAS, mask_probability, targets

jax.config.update("jax_enable_x64", True)

for name in sys.argv[1:] or TEST_SIGMAS:
    train = jnp.asarray(np.load(HERE / "data" / f"{name}_train.npy").astype(np.float32))
    test = np.load(HERE / "data" / f"{name}_test.npy").astype(np.float32)
    n = test.shape[1]
    for b, sigma in enumerate(np.linspace(*TEST_SIGMAS[name], 10).round(5)):
        losses = []
        for c, chunk in enumerate(np.array_split(test, TEST_CHUNKS)):
            key = jax.random.split(jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(TEST_KEY), b), c), 2)
            masks = jax.random.bernoulli(key[0], mask_probability(float(sigma)), (TEST_OPS, n)).astype(jnp.float32)
            m, _ = targets(train, masks)
            t, constant = targets(jnp.asarray(chunk), masks)
            losses.append(float(jnp.mean(m**2 - 2.0 * m * t + constant)))
        print(f"{name},{sigma},{np.mean(losses)},{np.std(losses, ddof=1) / np.sqrt(TEST_CHUNKS)},{len(train)}", flush=True)
