"""The training loss of recipe.py with explicit masks and samples, through the iqp-cond library's rounding sites.

IQPopt's estimator (iqpopt.gen_qml.mmd_loss_iqp): per bandwidth, the mean over masks of
(S^2 mu_a^2 - sum v^2) / (S (S-1)) - 2 mu_a t_a + (N t_a^2 - 1) / (N - 1), then the mean over bandwidths, with
v_za = cos(Delta_a f(z)) (times the spin factor with a spin-symmetric start) and t_a the data moment. The products
and roundings go through estimator._phase_differences, estimator._sample_values and the library's _Arithmetic, as in
experiments/data_anchor/run.make_rounded_loss, so the same function runs in fp64 or in any precision recipe.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def data_terms(data, masks):
    """t_a over the data and the unbiased square (N t_a^2 - 1)/(N - 1)."""
    t = (1.0 - 2.0 * jnp.mod(data @ masks.T, 2.0)).mean(0)
    count = data.shape[0]
    return t, (t**2 * count - 1.0) / (count - 1)


def make_loss(gens, data, spin_sym, precision="fp64"):
    """loss(params, masks_list, samples_list, key) for lists of per-bandwidth masks (R, n) and samples (S, n)."""
    import iqp_cond as ciqp
    from iqp_cond._precision import _Arithmetic, _rounding_key
    from iqp_cond.estimator import _phase_differences, _sample_values

    recipe = ciqp.precision(base="fp64") if precision == "fp64" else ciqp.PRECISIONS[precision]
    gens = jnp.asarray(gens, jnp.float64)
    data = jnp.asarray(data, jnp.float64)

    def loss(params, masks_list, samples_list, key):
        arithmetic = _Arithmetic(recipe, _rounding_key(key))
        terms = []
        for masks, samples in zip(masks_list, samples_list):
            S, R = samples.shape[0], masks.shape[0]
            phases = _phase_differences(params, gens, masks, samples, arithmetic)
            ratios = jnp.ones_like(phases, dtype=jnp.float64)
            if spin_sym:
                ratios = ratios * (2.0 - jnp.mod(masks.sum(1), 2.0)[None, :] - 2.0 * jnp.mod(samples.sum(1), 2.0)[:, None])
            values = _sample_values(ratios, phases, arithmetic)
            sums = arithmetic.sum(values, axis=0)
            square_sums = arithmetic.sum(arithmetic.round(values**2, "statistics"), axis=0)
            target, constant = data_terms(data, masks)
            model_squares = arithmetic.round((sums**2 - square_sums) / (S * (S - 1)), "statistics")
            model_means = arithmetic.round(sums / S, "statistics")
            per_mask = arithmetic.round(
                model_squares - 2.0 * model_means * arithmetic.round(target, "statistics")
                + arithmetic.round(constant, "statistics"), "statistics")
            terms.append(arithmetic.sum(per_mask * jnp.asarray(1.0 / R, arithmetic.dtype("statistics")), axis=0))
        return jnp.mean(jnp.stack(terms))

    return loss
