"""Check the pooled evaluator against the original dense matrix product."""

import jax.numpy as jnp
import numpy as np
from experiments.published_recipes.gpu_recipe import gate_pairs, mask_losses
from experiments.published_recipes.rescore_pooled import pair_losses


def test_all_masks_against_dense_evaluator():
    rng = np.random.default_rng(42)
    n = 8
    first, second = map(jnp.asarray, gate_pairs(n))
    theta = jnp.asarray(rng.normal(size=len(first)))
    z = jnp.asarray(rng.integers(2, size=(128, n)), float)
    test = jnp.asarray(rng.integers(2, size=(117, n)), jnp.float32)
    masks = jnp.asarray((np.arange(2**n)[:, None] >> np.arange(n)) & 1, float)
    expected = mask_losses(theta, z, masks, test, first, second)
    np.testing.assert_allclose(
        pair_losses(theta, z, masks, test), expected, atol=1e-12, rtol=0
    )
