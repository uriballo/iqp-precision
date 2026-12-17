"""The matching ratio gamma at given parameters.

gamma = sum_aa' (grad mu_a . grad mu_a') Cov_z(v_a, v_a') / sum_aa' (grad mu_a . grad mu_a')(t_{a xor a'} - t_a t_a'),
the gradient-weighted covariance of the model's per-sample values over that of the data's characters (Sec. 3 of the
paper). The data side is exact from the data rows; the model side uses fresh uniform samples.
"""

import numpy as np

from experiments.precision_study.step_table import values

Z_COV, Z_GRAD = 16384, 32768


def gamma(params, gens, masks, rows, spin_sym, rng, chunk=1024):
    n = gens.shape[1]
    masks = masks[masks.sum(1) > 0]
    R = len(masks)
    F = np.mod(masks @ gens.T, 2.0)
    # Model side, accumulated over chunks of samples (the published models have up to ~3e5 parameters):
    # the covariance of the per-sample values and, from an independent set of samples, grad mu_a.
    total, outer = np.zeros(R), np.zeros((R, R))
    for _ in range(Z_COV // chunk):
        v, _, _, _ = values(params, gens, masks, (rng.random((chunk, n)) < 0.5).astype(np.float64), spin_sym)
        total += v.sum(0); outer += v.T @ v
    mean = total / Z_COV
    cov_model = (outer - Z_COV * np.outer(mean, mean)) / (Z_COV - 1)
    grad = np.zeros((R, gens.shape[0]))
    for _ in range(Z_GRAD // chunk):
        _, sp, C, _ = values(params, gens, masks, (rng.random((chunk, n)) < 0.5).astype(np.float64), spin_sym)
        grad += sp.T @ C
    grad = grad / Z_GRAD * F                              # grad mu_a, (R, m)
    chars = 1.0 - 2.0 * np.mod(rows @ masks.T, 2.0)      # (N, R): data characters of each mask
    t = chars.mean(0)
    cov_data = chars.T @ chars / len(rows) - np.outer(t, t)   # t_{a xor a'} - t_a t_a', exact from the rows
    gg = grad @ grad.T
    return float((gg * cov_model).sum() / (gg * cov_data).sum())
