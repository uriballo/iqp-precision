"""Scores and diagnostics of a pilot run, all in fp64.

- pool_loss: the training objective (the library's multiscale MMD on the full training set) on one fixed pool of
  masks and reference samples per dataset (POOL_KEY, POOL_MASKS per (condition, bandwidth), POOL_SAMPLES samples).
- exact_metrics: from the model's exact distribution, the MMD at each training bandwidth to the dataset's reference
  law (true law, or the 8_blobs test set's empirical law) and, where the law is true, the TVD; Curie-Weiss adds the
  mean and largest TVD over the F grid (their mean_tvd and max_tvd).
- diagnostics: on one training-shaped cell per (condition, bandwidth) (S samples, R masks, the full training set),
  the largest |phase| and the fraction of the nonzero entries of the gradient with respect to the phases that fp8
  E4M3 and E5M2 (one amax scale per tensor, round to nearest) flush to zero.
"""

from __future__ import annotations

from functools import cache

import jax
import jax.numpy as jnp
import numpy as np

from iqp_cond._precision import _Arithmetic, quantize
from iqp_cond.encoders.base import _select_condition
from iqp_cond.estimator import _phase_differences, _ratio_sample_values
from iqp_cond.exact import probabilities
from iqp_cond.loss import mmd, target_moments
from iqp_cond.operators import mmd_operator_probability, sample_nonidentity_masks_jax

from .datasets import Dataset, load

POOL_KEY, POOL_MASKS, POOL_SAMPLES, POOL_CHUNK = 20_000, 2048, 8192, 1024
DIAGNOSTIC_KEY = 30_000


@cache
def _pool_loss(name: str):
    data = load(name)
    model, targets = data.model, jnp.asarray(data.targets)

    @jax.jit
    def loss(params):
        return mmd(params, model.generators, model.encoder, targets, jax.random.PRNGKey(POOL_KEY),
                   sigmas=data.sigmas, n_ops=POOL_MASKS, n_samples=POOL_SAMPLES, sample_chunk=POOL_CHUNK).loss

    return loss


def pool_loss(data: Dataset, params: np.ndarray) -> float:
    return float(_pool_loss(data.name)(jnp.asarray(params, jnp.float64)))


def walsh_hadamard(values: np.ndarray) -> np.ndarray:
    """Unnormalised transform along the last axis: the moments <(-1)^{a.x}> of a law, indexed like the states."""
    out = np.array(values, dtype=np.float64)
    h = 1
    while h < out.shape[-1]:
        out = out.reshape(*out.shape[:-1], -1, 2, h)
        out = np.stack((out[..., 0, :] + out[..., 1, :], out[..., 0, :] - out[..., 1, :]), axis=-2)
        out = out.reshape(*values.shape[:-1], -1)
        h *= 2
    return out


def exact_mmd(model_law: np.ndarray, reference: np.ndarray, sigma: float) -> np.ndarray:
    """Squared MMD of the Hamming-RBF kernel per condition: sum over masks a of p^|a| (1-p)^(n-|a|) (mu_a - t_a)^2."""
    n = int(np.log2(model_law.shape[-1]))
    p = float(mmd_operator_probability(sigma))
    weight = np.array([int(a).bit_count() for a in range(2**n)])
    kernel = p**weight * (1 - p) ** (n - weight)
    return (kernel * (walsh_hadamard(model_law) - walsh_hadamard(reference)) ** 2).sum(-1)


def exact_metrics(data: Dataset, params: np.ndarray) -> dict[str, float]:
    law = np.asarray(probabilities(data.model, params))
    out = {}
    for sigma in data.sigmas:
        out[f"exact_mmd_sigma{sigma:.4g}"] = float(exact_mmd(law, data.reference, sigma).mean())
    out["exact_mmd"] = float(np.mean([out[f"exact_mmd_sigma{sigma:.4g}"] for sigma in data.sigmas]))
    if data.reference_is_true:
        out["tvd"] = float((0.5 * np.abs(law - data.reference).sum(-1)).mean())
    if data.grid_model is not None:
        grid = 0.5 * np.abs(np.asarray(probabilities(data.grid_model, params)) - data.grid_laws).sum(-1)
        out["grid_mean_tvd"], out["grid_max_tvd"] = float(grid.mean()), float(grid.max())
    return out


def _cell(params, generators, encoder, rows, sigma, key, n_samples, n_masks):
    """Phases and the gradient of the cell's loss with respect to them, in fp64, for one condition's encoder."""
    mask_key, sample_key = jax.random.split(key)
    masks, weights = sample_nonidentity_masks_jax(mask_key, n_masks, rows.shape[-1], sigma)
    samples = encoder.sample(sample_key, n_samples)
    means, squares = target_moments(rows[None], masks)
    arithmetic = _Arithmetic("fp64")
    phases = _phase_differences(params, generators, masks, samples, arithmetic)

    def loss(phases):
        values = _ratio_sample_values(encoder, samples, masks, phases, arithmetic)[0]
        total, total_squares = values.sum(0), (values**2).sum(0)
        model_squares = (total**2 - total_squares) / (n_samples * (n_samples - 1))
        return jnp.sum((model_squares - 2.0 * total / n_samples * means[0] + squares[0]) * weights)

    return phases, jax.grad(loss)(phases)


def diagnostics(data: Dataset, params: np.ndarray, n_samples: int, n_masks: int) -> dict[str, float]:
    params = jnp.asarray(params, jnp.float64)
    generators = jnp.asarray(data.model.generators, jnp.float64)
    largest, flushed = 0.0, {"fp8_e4m3": [], "fp8_e5m2": []}
    for condition in range(data.targets.shape[0]):
        encoder = _select_condition(data.model.encoder, condition)
        rows = jnp.asarray(data.targets[condition])
        for band, sigma in enumerate(data.sigmas):
            key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(DIAGNOSTIC_KEY), condition), band)
            phases, gradient = _cell(params, generators, encoder, rows, sigma, key, n_samples, n_masks)
            largest = max(largest, float(jnp.abs(phases).max()))
            nonzero = gradient != 0
            for name in flushed:
                zero = (quantize(gradient, name) == 0) & nonzero
                flushed[name].append(float(zero.sum() / jnp.maximum(nonzero.sum(), 1)))
    return {"largest_phase": largest, **{f"phase_gradient_flushed_{k}": float(np.mean(v)) for k, v in flushed.items()}}
