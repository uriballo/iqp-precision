"""Why is sigma_1^2 unresolved where it is (2026-11-27, the guideline's open case)? At the start or the final
parameters of <dataset>-balance-bf16-seed1, per bandwidth and repeat (independent masks and samples):
- from R_M masks, with the model's moment gradients J from two independent sample sets (an unbiased cross product):
  the off-diagonal shared parts of the samples near the fit, sigma_J^2 = 4 mean_{a != a'} J_a.J_a' Cov_z(v_a, v_a'),
  and of the data, sigma_d^2 = the same with Cov_x(chi_a, chi_a') over the training set; gamma_off = their ratio; the
  all-pairs gamma of the large-model driver; the mean squared misfit mean_a (mu_a - t_a)^2; the squared gradient
  from distinct mask pairs, 4 mean_{a != a'} (mu_a - t_a)(mu_a' - t_a') J_a.J_a' (cross product of the two sets);
  sigma_J^2 is the part of sigma_1^2 that remains near the fit (no misfit-weighted term);
- at S = gamma_off N, clipped to [2 S_BLOCK, N] (gamma <= 1), the pooled parts (A, sigma_1^2, B) of four tables of R0 masks by 2S samples and their errors.
Writes runs-probe/diagnose-<dataset>-<point>.npz.

    PYTHONPATH=.:src python -m experiments.published_recipes.diagnose DATASET start|final [REPEATS]
"""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from experiments.published_recipes.gpu_recipe import (F32, F64, HERE, R0, R_M, RUNS, S_BLOCK, Z_COV, Z_GRAD, _values,
                                                      flips, gamma, gate_pairs, sample_chunk, table_parts, targets)
from experiments.published_recipes.recipe import DATASETS, mask_probability, start

TABLES = 4
FIELDS = ("gamma_all", "gamma_off", "sigma_J2", "sigma_d2", "misfit2", "grad2", "S", "A", "sigma1", "B",
          "se_A", "se_sigma1", "se_B")


def moments(theta, masks, data, first, second, key, blocks=0):
    """sigma_J^2, sigma_d^2, mean squared misfit and |g|^2 on these masks; with blocks > 0 also gamma_off's standard
    error from `blocks` contiguous mask blocks (the spread of the blocks' own off-diagonal ratios over sqrt(blocks))."""
    R, n = masks.shape
    F = flips(masks, first, second)
    block = sample_chunk(len(first))
    keys = iter(jax.random.split(key, (Z_COV + Z_GRAD) // block))
    total, outer = jnp.zeros(R), jnp.zeros((R, R))
    for _ in range(Z_COV // block):
        v, _, _ = _values(theta, jax.random.bernoulli(next(keys), 0.5, (block, n)).astype(F64), F, first, second)
        total, outer = total + v.sum(0), outer + v.T @ v
    mu = total / Z_COV
    cov_model = (outer - Z_COV * jnp.outer(mu, mu)) / (Z_COV - 1)
    halves = []
    for _ in range(2):
        J = jnp.zeros(F.shape)
        for _ in range(Z_GRAD // block // 2):
            _, sp, C = _values(theta, jax.random.bernoulli(next(keys), 0.5, (block, n)).astype(F64), F, first, second)
            J = J + sp.T @ C
        halves.append(J / (Z_GRAD // 2) * F)
    chars = 1.0 - 2.0 * jnp.mod(data.astype(F64) @ masks.T, 2.0)
    t = chars.mean(0)
    cov_data = chars.T @ chars / data.shape[0] - jnp.outer(t, t)
    gg = (halves[0] @ halves[1].T + halves[1] @ halves[0].T) / 2
    off = 1.0 - jnp.eye(R)
    pairs = R * (R - 1)
    sigma_J2 = 4.0 * float((gg * cov_model * off).sum()) / pairs
    sigma_d2 = 4.0 * float((gg * cov_data * off).sum()) / pairs
    alpha = mu - t
    grad2 = 4.0 * float((jnp.outer(alpha, alpha) * gg * off).sum()) / pairs
    if not blocks:
        return sigma_J2, sigma_d2, float(jnp.mean(alpha**2)), grad2
    size = R // blocks
    ratios = []
    for i in range(blocks):
        sl = slice(i * size, (i + 1) * size)
        o = 1.0 - jnp.eye(size)
        ratios.append(float((gg[sl, sl] * cov_model[sl, sl] * o).sum() / (gg[sl, sl] * cov_data[sl, sl] * o).sum()))
    se = float(np.std(ratios, ddof=1) / np.sqrt(blocks))
    return sigma_J2, sigma_d2, float(jnp.mean(alpha**2)), grad2, se


def main() -> None:
    name, point = sys.argv[1], sys.argv[2]
    repeats = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    sigmas = DATASETS[name][2]
    params, _, data_np = start(name, 1)
    with np.load(RUNS / f"{name}-balance-bf16-seed1" / "run.npz") as saved:
        final = saved["final_params"]
    first, second = (jnp.asarray(x) for x in gate_pairs(data_np.shape[1]))
    data = jnp.asarray(data_np, F32)
    n, N = data_np.shape[1], data_np.shape[0]
    theta = jnp.asarray({"start": params, "final": final}[point], F64)
    rows = []  # repeat, band, then FIELDS
    for r in range(repeats):
        for b, sigma in enumerate(sigmas):
            clock = time.time()
            k = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(5000 + 1000 * (point == "final") + r), b), 4 + 2 * TABLES)
            p = mask_probability(sigma)
            masks = jax.random.bernoulli(k[0], p, (R_M, n)).astype(F64)
            masks = masks[masks.sum(1) > 0]
            g_all = gamma(theta, masks, data, first, second, k[1])
            sJ, sd, misfit2, grad2 = moments(theta, masks, data, first, second, k[2])
            g_off = sJ / sd if sd != 0.0 else float("nan")
            S = int(np.clip(round(g_off * N / S_BLOCK) if np.isfinite(g_off) else 0, 2, N // S_BLOCK)) * S_BLOCK
            tables = []
            for i in range(TABLES):
                tm = jax.random.bernoulli(k[4 + 2 * i], p, (R0, n)).astype(F64)
                tt, _ = targets(data, tm.astype(F32))
                z = jax.random.bernoulli(k[5 + 2 * i], 0.5, (2 * S, n)).astype(F64)
                tables.append(table_parts(theta, tm, tt, z, first, second))
            tables = np.array(tables)
            parts, se = tables.mean(0), tables.std(0, ddof=1) / np.sqrt(TABLES)
            rows.append((r, b, g_all, g_off, sJ, sd, misfit2, grad2, S, *parts, *se))
            print(f"{name} {point} r{r} sigma {sigma:.3f}: gamma all {g_all:.3f} off {g_off:.3f}, sigma_J2 {sJ:.3g}, "
                  f"sigma_d2 {sd:.3g}, misfit2 {misfit2:.3g}, grad2 {grad2:.3g}, S {S}, A {parts[0]:.3g}, "
                  f"sigma1 {parts[1]:.3g} +- {se[1]:.2g}, B {parts[2]:.3g}, {time.time() - clock:.0f} s", flush=True)
            out = HERE / "runs-probe"
            out.mkdir(exist_ok=True)
            np.savez(out / f"diagnose-{name}-{point}.npz", rows=np.array(rows, dtype=np.float64),
                     fields=np.array(FIELDS), sigmas=np.array(sigmas), N=N)


if __name__ == "__main__":
    main()
