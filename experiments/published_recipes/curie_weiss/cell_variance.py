"""Between-condition and within-condition gradient variance along a saved scaling.py trajectory (2026-12-04).

A step that draws K of the M training conditions uniformly without replacement, and evaluates both bandwidths of each
at their own guideline counts (S = N, R = max(2, ceil(C)) per cell), has gradient variance (summed over parameters)

    Var(K) = (M - K) / (K (M - 1)) V_between + sum_c W_c / (K M),

with g_c the mean gradient of condition c's loss (the mean of its two bandwidth cells), V_between = mean_c |g_c - g|^2
and W_c the variance of condition c's one-step estimate. K = M is every condition in every step (RULE=all). ciqp.train
draws one (condition, bandwidth) cell per step instead; its variance is the same formula over the M B cells with K = 1,
V_cells + mean_cb W_cb, also recorded. The counts are the per-cell guideline's (S = N, R = max(2, ceil(C)) per cell),
evaluated at the parameters of whatever trajectory FOLDER holds (for guideline-rmax, rule A's). At every checkpoint
this repeats each cell's one-step gradient J times with fresh reference samples, observables and minibatch rows (the
two cells of a condition share a minibatch, as in ciqp.train): the W are variances over the repeats and the V the
spread of the repeat means, less its finite-J bias.

Data-only proxy, per condition and bandwidth: the squared MMD of the uniform distribution to the condition's pool,
sum_{a != 0} P(a) t_a^2 = mean over pairs of rows of (1 - 2p)^hamming - (1 - p)^n (pairs of distinct rows).

Usage, from the repository root, with LIB the iqp-cond v0.12.0 src tree:
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.curie_weiss.cell_variance FOLDER N SEED
FOLDER is a runs/scaling/<arm> folder (its n<N>-s<SEED>.npz checkpoints). Writes FOLDER/cell_variance/n<N>-s<SEED>.npz
and .json. REPEATS=<J> (default 16).
"""

import functools
import json
import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import iqp_cond as ciqp
from iqp_cond.encoders.base import select_condition
from iqp_cond.loss import mmd
from iqp_cond.operators import expected_mean_weight_sigmas

from .scaling import ALL_BETAS, BATCH, PRECISION, SEEDS, angles, ansatz, pools

REPEATS = int(os.environ.get("REPEATS", 16))
PAIRS = 4000  # rows per condition for the uniform-distribution proxy


def uniform_mmd(rows, sigma):
    """sum_{a != 0} P(a) t_a^2 for the Gaussian kernel of bandwidth sigma, over distinct pairs of `rows`."""
    n = rows.shape[1]
    p = (1 - np.exp(-1 / (2 * sigma**2))) / 2
    s = 1.0 - 2.0 * rows
    hamming = (n - s @ s.T) / 2
    kernel = (1 - 2 * p) ** hamming
    m = len(rows)
    return float((kernel.sum() - np.trace(kernel)) / (m * (m - 1)) - (1 - p) ** n)


def main(folder, n, seed):
    name = f"n{n}-s{seed}"
    with np.load(folder / f"{name}.npz") as run:
        steps, checkpoints = run["steps"], run["params"]
    settings = json.loads((folder / f"{name}.json").read_text())
    assert tuple(settings["training_betas"]) == ALL_BETAS
    targets = pools(n, seed)
    model = ciqp.ConditionalModel(ansatz(n), ciqp.ParityEncoder(angles(ALL_BETAS, n), n_qubits=n))
    sigmas = expected_mean_weight_sigmas(n, (2.0, 4.0))
    ranks = ciqp.sampling_ranks(targets, sigmas)
    R = np.maximum(2, np.ceil(ranks)).astype(int)  # the per-cell guideline
    S = targets.shape[1]
    M, B = R.shape
    precision = ciqp.Precision(**PRECISION)
    pool = jnp.asarray(targets)
    stream = SEEDS["streams"] + n + 100_000 * (seed + 1) + 7_000_000  # its own stream, not the training run's

    def cell_loss(params, pool, c, b, batch, key):
        return mmd(params, model.generators, select_condition(model.encoder, c), pool[c, batch][None], key,
                   sigmas=(sigmas[b],), n_observables=int(R[c, b]), n_samples=S, shared_samples=True,
                   precision=precision, sample_chunk=256).loss

    @functools.partial(jax.jit, static_argnums=2)
    def cell_gradients(params, pool, c, batch, key):  # B x params, the gradients of condition c's cells
        return jnp.stack([jax.grad(cell_loss)(params, pool, c, b, batch, jax.random.fold_in(key, b)) for b in range(B)])

    def between(means, W):
        """mean_k |m_k - m|^2 over the rows of means, less the bias from the repeats' noise."""
        k = len(means)
        return ((means - means.mean(0)) ** 2).sum(1).mean() - (k - 1) / k**2 * (W / REPEATS).sum()

    rng = np.random.default_rng(stream)
    root = jax.random.PRNGKey(stream)
    rows = []
    tick = time.perf_counter()
    for i, theta in enumerate(checkpoints):
        theta = jnp.asarray(theta)
        repeats = np.empty((M, REPEATS, B, theta.size))
        for c in range(M):
            for j in range(REPEATS):
                batch = jnp.asarray(rng.integers(0, S, size=BATCH))
                key = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(root, i), c), j)
                repeats[c, j] = np.asarray(cell_gradients(theta, pool, c, batch, key))
        conditions = repeats.mean(2)                              # M x J x params, each condition's one-step gradient
        means = conditions.mean(1)
        W = conditions.var(1, ddof=1).sum(1)                      # M, the one-step variance of each condition
        V_between = between(means, W)
        cell_means = repeats.mean(1).reshape(M * B, -1)
        W_cells = repeats.var(1, ddof=1).sum(2).reshape(-1)       # M B, the one-step variance of each cell
        V_cells = between(cell_means, W_cells)
        rows.append(dict(step=int(steps[i]), W=W.tolist(), V_between=float(V_between),
                         W_cells=W_cells.tolist(), V_cells=float(V_cells),
                         var_one_cell=float(V_cells + W_cells.mean()),
                         mean_norm2=(means**2).sum(1).tolist(),
                         var_K={K: float((M - K) / (K * (M - 1)) * V_between + W.sum() / (K * M))
                                for K in range(1, M + 1)}))
        print(f"step {steps[i]}: V_between {V_between:.3e}, W {np.round(W, 6).tolist()}, "
              f"Var(1)/Var(M) {rows[-1]['var_K'][1] / rows[-1]['var_K'][M]:.1f}, one cell/Var(M) "
              f"{rows[-1]['var_one_cell'] / rows[-1]['var_K'][M]:.1f}", flush=True)
    seconds = time.perf_counter() - tick
    proxy_rng = np.random.default_rng(stream + 1)
    proxy = [[uniform_mmd(targets[c, proxy_rng.choice(S, PAIRS, replace=False)], s) for s in sigmas]
             for c in range(M)]
    out = folder / "cell_variance"
    out.mkdir(exist_ok=True)
    np.savez(out / f"{name}.npz", steps=steps, V_between=[r["V_between"] for r in rows], W=[r["W"] for r in rows],
             V_cells=[r["V_cells"] for r in rows], W_cells=[r["W_cells"] for r in rows],
             mean_norm2=[r["mean_norm2"] for r in rows], uniform_mmd=proxy, ranks=ranks)
    (out / f"{name}.json").write_text(json.dumps(dict(
        folder=str(folder), size=n, seed=seed, betas=ALL_BETAS, sigmas=list(sigmas), ranks=ranks.tolist(),
        observables=R.tolist(), reference_samples=S, batch_size=BATCH, repeats=REPEATS, precision=PRECISION,
        stream=stream, uniform_mmd=proxy, checkpoints=rows, seconds=seconds), indent=2) + "\n")
    print(f"{name}: {len(rows)} checkpoints in {seconds:.0f} s; uniform MMD^2 per condition {np.round(proxy, 5).tolist()}",
          flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
