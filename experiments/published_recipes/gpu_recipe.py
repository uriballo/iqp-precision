"""recipe.py on the large models (D-Wave, MNIST, genomic-805, scale-free): our S and R with the native bf16 step, on GPU.

Everything but S, R and the number format is Armengol et al.'s (recipe.DATASETS: gates of weight one and two,
initialize_from_data and their seed handling, mmd_loss_iqp averaged over their bandwidths on the whole training set,
Adam at a constant 1e-3 on fp64 parameters, fresh masks and samples every step and bandwidth, their stopping rule).
The fp64 reference is their published run.

Arms added later (see EXTRA): fp16 and fp32 steps, fixed (S, R) arms, and the cost-optimal settings (costopt-k2-bf16:
the cheapest common S and R at twice the data's gradient noise, from smoothed parts; cost_optimal). The balance and
cost-optimal-R arms below fix S = gamma N.

Every 100 steps, at the current parameters (fp64, chunked over samples):
- per bandwidth b, gamma_b (the matching ratio; gamma_survey.gamma) and S_b = gamma_b N;
- per bandwidth, the one-step parts A_b, sigma_b^2, B_b at S_b (step_table.table_parts at S_b and S_b/2 on R0 masks,
  1.5 v(S) - 0.5 v(S/2));
- one R for all bandwidths, as in their setup, from the parts of the step (the loss is the mean of independent
  per-bandwidth estimators, so its gradient noise is the sum of theirs): balance R* = sum_b (A_b + B_b / S_b) /
  sum_b (sigma_b^2 / S_b), cost-optimal R = sum_b A_b / sum_b (sigma_b^2 / S_b). Per bandwidth, sigma_b^2 can vanish
  (the smallest bandwidths of these models at their initialization), which leaves the per-bandwidth rule undefined.
  A non-positive estimate keeps the previous R (flagged).

The step (bf16 arms): the timed native arithmetic of gemm_timing.full_step: bf16 flips and characters, GEMM
with fp32 accumulation, phases and per-sample values stored in bf16, sums in fp32, the backward GEMM on bf16 operands
with fp32 accumulation. Their stopping rule can fire only on scale-free (interval 500 of at most 2000 steps; elsewhere
the interval equals the step budget); there the logged loss, which the rule reads, is recomputed in fp32 on the same
masks and samples, elsewhere it is the step's own loss. Masks are streamed in chunks (about 4e8 / m), so R is limited
by time, not memory; the characters (S x m, bf16) stay on the GPU, built in blocks of 256 samples, so S = gamma N is
rounded to a multiple of 64 (the fixed arms keep their S). In the arms of STREAMED they would not fit and are rebuilt
from the samples, one block at a time, inside each GEMM. R is capped at R_MAX (time; flagged).

Usage, from the repository root:
    PYTHONPATH=.:src python -m experiments.published_recipes.gpu_recipe --list
    PYTHONPATH=.:src python -m experiments.published_recipes.gpu_recipe --index I [--hours H]
    PYTHONPATH=.:src python -m experiments.published_recipes.gpu_recipe --probe DATASET   # one measurement and step
Runs go to experiments/published_recipes/runs/<dataset>-<arm>-seed<seed>/ (config.yaml, run.npz, NOTE.md); a run
checkpoints every 100 steps and, with --hours, stops with exit status 85 (requeue) and resumes.
"""

from __future__ import annotations

import argparse
import itertools
import os
import time
import zlib
from functools import partial
from pathlib import Path

# The asynchronous allocator avoids the fragmentation seen in the scale-free measurement. (GEMM autotuning stays on:
# without it the bf16 step was 30 times slower; its scratch is bounded by keeping the characters in row blocks.)
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
import yaml  # noqa: E402

jax.config.update("jax_enable_x64", True)

from experiments.published_recipes.recipe import DATASETS, converged, mask_probability, start  # noqa: E402

HERE = Path(__file__).parent
RUNS = HERE / "runs"
LARGE = ("dwave", "genomic-805", "MNIST", "scale_free")
ARMS = ("balance-bf16", "costopt-bf16")
# Added 2026-11-21 after the precision study, appended to the job list so earlier indices keep their runs: the balance
# arm with the native fp32 step on genomic-805 (the check against fp32), and with the native fp16 step on every model.
EXTRA = [("genomic-805", "balance-fp32", seed) for seed in (666, 1, 2, 3)] + \
    [(name, "balance-fp16", seed) for name, seed in itertools.product(("dwave", "genomic-805", "MNIST", "scale_free"), (666, 1, 2, 3))]
# Added 2026-11-21: arms with S = R fixed for every bandwidth and no
# measurement. theirs-fp32 is their configuration (S = R = 1000) in true fp32; equal-bf16 spends the multiply-adds of
# the guideline runs on genomic-805 with S = R.
FIXED = {"theirs-fp32": (1000, 1000), "equal-bf16": (12000, 12000)}  # arm -> (S, R)
EXTRA += [(name, "theirs-fp32", seed) for name, seed in itertools.product(("dwave", "genomic-805", "scale_free"), (666, 1, 2, 3))] + \
    [("genomic-805", "equal-bf16", seed) for seed in (666, 1, 2, 3)]
# Added 2026-11-21: fixed (S, R) on genomic-805, bf16.
FIXED |= {"s3000-r48000-bf16": (3000, 48000), "s48000-r3000-bf16": (48000, 3000), "s6000-r6000-bf16": (6000, 6000),
          "s3500-r3500-bf16": (3500, 3500), "s24000-r24000-bf16": (24000, 24000)}
EXTRA += [("genomic-805", arm, seed) for arm in ("s3000-r48000-bf16", "s48000-r3000-bf16", "s6000-r6000-bf16",
                                                 "s3500-r3500-bf16") for seed in (666, 1)] + \
    [("genomic-805", "s24000-r24000-bf16", 666)]
STREAMED = {"s48000-r3000-bf16"}  # its characters (29 GiB in bf16) and the GEMMs' scratch do not fit on the GPU
# The cost-optimal settings at a step variance of KAPPA times the data's (V_data = sum_b sigma_b^2 / (gamma_b N)),
# from parts smoothed across measurements; genomic-805 then D-Wave.
KAPPA, SMOOTH, S_MAX, ATTEMPTS_KAPPA = {"costopt-k2-bf16": 2.0}, 0.5, 32768, 8
EXTRA += [(name, "costopt-k2-bf16", seed) for name in ("genomic-805", "dwave") for seed in (666, 1, 2, 3)]
# Added 2026-11-27, for the cost on the large models:
# the equal split at the noise-matched runs' multiply-adds on D-Wave (sqrt of the mean of S_b R over steps and
# bandwidths, as for genomic's 12 000), the cost-optimal settings on scale-free, and their configuration in fp64 (as
# published), one seed each, for the wall-clock comparison.
FIXED |= {"s13000-r13000-bf16": (13000, 13000), "theirs-fp64": (1000, 1000)}
EXTRA += [("dwave", "s13000-r13000-bf16", seed) for seed in (666, 1)] + \
    [("scale_free", "costopt-k2-bf16", seed) for seed in (666, 1)] + \
    [(name, "theirs-fp64", 666) for name in ("dwave", "genomic-805", "scale_free")]
# The one recipe (2026-11-28, precision paper notes "Rerun plan"; not yet approved for launch): measured at steps
# 0, 1, 2, 4, 8, ... with the pooled four-table estimator; S = gamma N per bandwidth with gamma over distinct mask pairs
# where gamma exceeds two standard errors (four mask blocks), else S = N (streamed when large); one R for the step,
# R* from the summed parts where the summed sigma_1^2 exceeds two standard errors, else the data-only R_0 (step level,
# from the training rows); the step in fp16 (run with XLA_FLAGS=--xla_allow_excess_precision=false). Appended so
# earlier indices keep their runs.
RECIPE_ARM, TABLES = "recipe-fp16", 4
EXTRA += [(name, RECIPE_ARM, seed) for name in ("dwave", "MNIST", "genomic-805", "scale_free") for seed in (666, 1)]
SEEDS = (666, 1, 2, 3)
LEARNING_RATE, EVERY, R0, R_M, Z_COV, Z_GRAD = 1e-3, 100, 512, 256, 16384, 32768
S_BLOCK, C_ROWS, STREAM_ROWS, R_MAX, ATTEMPTS = 64, 4096, 2000, 2**19, 3
REQUEUE = 85
BF16, F16, F32, F64 = jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64
FORMATS = {"bf16": BF16, "fp16": F16, "fp32": F32}  # the step's format; parameters, optimizer and targets stay fp64


def gate_pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    """local_gates(n, 2) as index pairs: (i, -1) for weight one, then (i, k) in combinations order."""
    pairs = np.array(list(itertools.combinations(range(n), 2)))
    return np.concatenate([np.arange(n), pairs[:, 0]]), np.concatenate([np.full(n, -1), pairs[:, 1]])


def characters(z, first, second):
    """C_zj = prod over gate j's qubits of (1 - 2 z_i), shape (S, m), in z's dtype."""
    s = 1 - 2 * z
    return s[:, first] * jnp.where(second >= 0, s[:, jnp.maximum(second, 0)], 1)


def flips(a, first, second):
    """F_aj = parity of mask a on gate j's qubits, shape (R, m), in a's dtype."""
    return jnp.mod(a[:, first] + jnp.where(second >= 0, a[:, jnp.maximum(second, 0)], 0), 2)


def targets(data, masks):
    """t_a over the data and the unbiased square (N t_a^2 - 1)/(N - 1) (parities exact in fp32 up to 2^24)."""
    t = jnp.mean(1.0 - 2.0 * jnp.mod(data @ masks.T, 2.0), axis=0, dtype=F64).astype(F64)
    N = data.shape[0]
    return t, (N * t**2 - 1.0) / (N - 1)


def sample_chunk(m: int) -> int:
    """Samples per block in the fp64 measurement: the power of two nearest 3e8 / m, between 256 and 2048."""
    return int(np.clip(2 ** np.round(np.log2(3e8 / m)), 256, 2048))


def mask_chunk(m: int) -> int:
    """Masks per chunk: the power of two nearest 4e8 / m (a chunk's flips are about 4e8 entries)."""
    return int(2 ** np.round(np.log2(4e8 / m)))


@partial(jax.jit, static_argnames=("low", "fp32_loss"))
def chunk_step(theta, C, masks, weight, data, first, second, low, fp32_loss):
    """Sum over a chunk of masks of the per-mask loss and its parameter gradient (weight 0 pads the last chunk).
    C is a tuple of row blocks of the characters (each GEMM, and its autotuning scratch, sees one block), or, streamed,
    the samples as an array (blocks, rows, n), whose characters exist for one block at a time (lax.map, lax.scan).
    low is None (fp64) or a key of FORMATS: flips, phases, cosines and the gradient with respect to the phases are
    stored in that format, both GEMMs take it as input and accumulate in fp32 (fp32: at HIGHEST precision, so no tf32),
    and the sums and statistics are fp32. In fp16 the gradient with respect to the phases is scaled per chunk by a power
    of two that puts its largest entry near 2^14 before the cast, and the product is unscaled exactly.
    Returns (loss sum, gradient in the step's arithmetic, logged loss sum: fp32 with fp32_loss, else the loss)."""
    streamed = not isinstance(C, tuple)
    if streamed:
        S = C.shape[0] * C.shape[1]
    else:
        S = sum(block.shape[0] for block in C)
        edges = np.cumsum([0] + [block.shape[0] for block in C])

    precision = jax.lax.Precision.HIGHEST if low == "fp32" else None

    def build(rows):
        return characters(rows.astype(FORMATS[low] if low else F64), first, second)

    def left(x, **kw):  # C @ x.T, (S, chunk)
        if streamed:
            return jax.lax.map(lambda rows: jnp.matmul(build(rows), x.T, precision=precision, **kw), C).reshape(S, -1)
        return jnp.concatenate([jnp.matmul(block, x.T, precision=precision, **kw) for block in C])

    def right(d, **kw):  # d.T @ C, (chunk, m)
        if streamed:
            def add(total, block):
                rows, d_rows = block
                return total + jnp.matmul(d_rows.T, build(rows), precision=precision, **kw), None

            total = jnp.zeros((d.shape[1], len(first)), kw.get("preferred_element_type", d.dtype))
            return jax.lax.scan(add, total, (C, d.reshape(*C.shape[:2], -1)))[0]
        return sum(jnp.matmul(d[lo:hi].T, block, precision=precision, **kw) for block, lo, hi in zip(C, edges[:-1], edges[1:]))

    norm = S * (S - 1.0)
    t, constant = targets(data, masks.astype(F32))

    def mmd(v, wide):
        sums, squares = v.sum(0, dtype=wide), (v * v).sum(0, dtype=wide)
        return sums, ((sums**2 - squares) / norm - 2.0 * sums / S * t.astype(wide) + constant.astype(wide))

    if low is None:
        F = flips(masks.astype(F64), first, second)
        P = left(-2.0 * F * theta[None, :])
        v = jnp.cos(P)
        sums, per_mask = mmd(v, F64)
        d_P = -jnp.sin(P) * ((2.0 * sums / norm - 2.0 * t / S)[None, :] - 2.0 / norm * v) * weight[None, :]
        grad = (-2.0 * F * right(d_P)).sum(0)
        loss = (weight * per_mask).sum()
        return loss, grad, loss
    F = flips(masks.astype(F32), first, second)
    dtype = FORMATS[low]
    W32 = -2.0 * F * theta.astype(F32)[None, :]
    P = left(W32.astype(dtype), preferred_element_type=F32).astype(dtype).astype(F32)
    v = jnp.cos(P).astype(dtype).astype(F32)
    sums, per_mask = mmd(v, F32)
    d_v = (2.0 * sums / norm - 2.0 * t.astype(F32) / S)[None, :] - (2.0 / norm) * v
    d_P = -jnp.sin(P) * d_v * weight[None, :].astype(F32)
    scale = 1.0
    if low == "fp16":
        largest = jnp.max(jnp.abs(d_P))
        scale = jnp.where(largest > 0, 2.0 ** jnp.floor(jnp.log2(2.0**14 / jnp.where(largest > 0, largest, 1.0))), 1.0)
    dW = right((d_P * scale).astype(dtype), preferred_element_type=F32) / scale
    grad = (-2.0 * F * dW).sum(0).astype(F64)
    loss = (weight * per_mask).sum().astype(F64)
    if not fp32_loss or low == "fp32":  # an fp32 step's loss is already the fp32 loss
        return loss, grad, loss
    # fp32-level phases at tensor-core speed: W32 = hi + mid + lo in terms of the step's format, C exact in it (in
    # fp16 the smallest term can fall below the range, an error below 1e-8 rad).
    hi = W32.astype(dtype)
    rest = W32 - hi.astype(F32)
    mid = rest.astype(dtype)
    lo = (rest - mid.astype(F32)).astype(dtype)
    P32 = sum(left(x, preferred_element_type=F32) for x in (hi, mid, lo))
    _, logged = mmd(jnp.cos(P32), F64)
    return loss, grad, (weight * logged).sum()


@partial(jax.jit, static_argnames=("dtype",))
def build_characters(z, first, second, dtype):
    """characters(z) in blocks of S_BLOCK samples (S a multiple of S_BLOCK), written once into the (S, m) output."""
    blocks = z.reshape(-1, S_BLOCK, z.shape[1]).astype(dtype)
    return jax.lax.map(lambda b: characters(b, first, second), blocks).reshape(z.shape[0], -1)


def bandwidth_step(theta, z, draw, R, data, first, second, low, fp32_loss=False, chunk=None, streamed=False):
    """Mean over R masks of one bandwidth: loss, gradient, logged loss. Masks are streamed in chunks; draw(lo, size)
    returns masks lo, ..., lo + size - 1, so all R masks are never held at once. Streamed, the characters are never
    held either (S a multiple of STREAM_ROWS)."""
    dtype = FORMATS[low] if low else F64
    if streamed:
        C = z.reshape(-1, STREAM_ROWS, z.shape[1])
    else:
        C = tuple(build_characters(z[lo:lo + C_ROWS], first, second, dtype) if min(C_ROWS, z.shape[0] - lo) % S_BLOCK == 0
                  else characters(z[lo:lo + C_ROWS].astype(dtype), first, second) for lo in range(0, z.shape[0], C_ROWS))
    chunk = chunk or min(mask_chunk(len(first)), R)
    loss = logged = 0.0
    grad = jnp.zeros_like(theta)
    for lo in range(0, R, chunk):
        part = draw(lo, min(chunk, R - lo))
        weight = jnp.ones(chunk, F64).at[len(part):].set(0.0)
        part = jnp.pad(part, ((0, chunk - len(part)), (0, 0)))
        l, g, e = chunk_step(theta, C, part, weight, data, first, second, low, fp32_loss)
        loss, grad, logged = loss + l, grad + g, logged + e
    return loss / R, grad / R, logged / R


# Test MMD (Armengol et al.'s evaluation, paper/plots/calc_mmd_loss.py), fp64 on GPU.

TEST_SIGMAS = {"dwave": (3.92810387, 7.76208735), "MNIST": (3.38969025, 9.88685997),
               "genomic-805": (4.26859077, 10.0187221), "scale_free": (3.82475343, 11.16914648)}
TEST_OPS, TEST_CHUNKS, TEST_KEY = 3000, 20, 666


@jax.jit
def _value_sums(theta, z, masks, first, second):
    v = jnp.cos(characters(z, first, second) @ (-2.0 * flips(masks, first, second) * theta[None, :]).T)
    return v.sum(0), (v * v).sum(0)


def mask_losses(theta, z, masks, data, first, second, block=500):
    """Per-mask unbiased MMD terms (the loss of chunk_step's fp64 path, without its gradient), streamed over blocks
    of samples so that no (S, m) matrix is held."""
    S = z.shape[0]
    sums = squares = 0.0
    for lo in range(0, S, block):
        a, b = _value_sums(theta, z[lo:lo + block], masks, first, second)
        sums, squares = sums + a, squares + b
    t, constant = targets(data, masks.astype(F32))
    return (sums**2 - squares) / (S * (S - 1.0)) - 2.0 * sums / S * t + constant


def test_mmd(name: str, theta) -> list[tuple[float, float, float]]:
    """Their protocol: 10 bandwidths linspace(min, max trained sigma, 10).round(5); per bandwidth, the test set in 20
    chunks (np.array_split), each scored with 3000 masks and 3000 samples; mean and std / sqrt(20). The draws come from
    fold_in(PRNGKey(666), bandwidth, chunk), the same for every model (theirs differ; IQPopt's estimator is the same)."""
    test = np.load(HERE / "data" / f"{name}_test.npy").astype(np.float32)
    n = test.shape[1]
    first, second = (jnp.asarray(x) for x in gate_pairs(n))
    theta = jnp.asarray(theta, F64)
    rows = []
    for b, sigma in enumerate(np.linspace(*TEST_SIGMAS[name], 10).round(5)):
        losses = []
        for c, chunk in enumerate(np.array_split(test, TEST_CHUNKS)):
            key = jax.random.split(jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(TEST_KEY), b), c), 2)
            z = jax.random.bernoulli(key[1], 0.5, (TEST_OPS, n)).astype(F64)
            masks = jax.random.bernoulli(key[0], mask_probability(float(sigma)), (TEST_OPS, n)).astype(F64)
            step = max(mask_chunk(len(first)) // 2, 1)
            terms = [mask_losses(theta, z, masks[lo:lo + step], jnp.asarray(chunk), first, second)
                     for lo in range(0, TEST_OPS, step)]
            losses.append(float(jnp.concatenate(terms).mean()))
        rows.append((float(sigma), float(np.mean(losses)), float(np.std(losses, ddof=1) / np.sqrt(TEST_CHUNKS))))
        print(f"  {name} sigma {sigma}: {rows[-1][1]:.6g} +- {rows[-1][2]:.2g}", flush=True)
    return rows


def write_test_mmd(path: Path, rows) -> None:
    with open(path, "w") as handle:
        handle.write("sigma,loss,se\n" + "".join(f"{s},{l},{e}\n" for s, l, e in rows))


# Measurement, fp64, chunked over samples.

@jax.jit
def _values(theta, z, F, first, second):
    C = characters(z, first, second)
    phase = C @ (2.0 * F * theta[None, :]).T
    return jnp.cos(phase), -2.0 * jnp.sin(phase), C


def gamma(theta, masks, data, first, second, key):
    """gamma_survey.gamma, chunked: the gradient-weighted Cov_z(v_a, v_a') over the data's (t_{a xor a'} - t_a t_a')."""
    masks = masks[masks.sum(1) > 0]
    R, n = masks.shape
    F = flips(masks, first, second)
    block = sample_chunk(len(first))
    total, outer = jnp.zeros(R), jnp.zeros((R, R))
    keys = iter(jax.random.split(key, (Z_COV + Z_GRAD) // block))
    for _ in range(Z_COV // block):
        v, _, _ = _values(theta, jax.random.bernoulli(next(keys), 0.5, (block, n)).astype(F64), F, first, second)
        total, outer = total + v.sum(0), outer + v.T @ v
    mean = total / Z_COV
    cov_model = (outer - Z_COV * jnp.outer(mean, mean)) / (Z_COV - 1)
    grad = jnp.zeros(F.shape)
    for _ in range(Z_GRAD // block):
        _, sp, C = _values(theta, jax.random.bernoulli(next(keys), 0.5, (block, n)).astype(F64), F, first, second)
        grad = grad + sp.T @ C
    grad = grad / Z_GRAD * F
    chars = 1.0 - 2.0 * jnp.mod(data.astype(F64) @ masks.T, 2.0)
    t = chars.mean(0)
    cov_data = chars.T @ chars / data.shape[0] - jnp.outer(t, t)
    gg = grad @ grad.T
    return float((gg * cov_model).sum() / (gg * cov_data).sum())


def table_parts(theta, masks, t, z, first, second):
    """step_table.table_parts (spin_sym False), chunked over the samples in two passes."""
    R, S = masks.shape[0], z.shape[0]
    F = flips(masks, first, second)
    size = sample_chunk(len(first))
    blocks = [slice(lo, min(lo + size, S)) for lo in range(0, S, size)]
    sums, squares, sC = jnp.zeros(R), jnp.zeros(R), jnp.zeros(F.shape)
    for b in blocks:
        v, s, C = _values(theta, z[b], F, first, second)
        sums, squares, sC = sums + v.sum(0), squares + (v**2).sum(0), sC + s.T @ C
    mu = sums / S
    alpha = 2.0 * (mu - t)
    D = sC / S * F
    rows = alpha[:, None] * D
    grand = rows.mean(0)
    D2 = (D**2).sum(1)
    FD = F * D
    term1 = cross = term3 = ss_cols = 0.0
    for b in blocks:
        v, s, C = _values(theta, z[b], F, first, second)
        beta = 2.0 * (v - mu[None, :])
        cols = C * ((s * alpha[None, :]) @ F) / R + beta @ D / R
        term1 = term1 + ((alpha[None, :] * s) ** 2 * F.sum(1)[None, :]).sum()
        cross = cross + 2.0 * (alpha[None, :] * s * beta * (C @ FD.T)).sum()
        term3 = term3 + (beta**2 * D2[None, :]).sum()
        ss_cols = ss_cols + R * ((cols - grand[None, :]) ** 2).sum()
    total = term1 + cross + term3 - R * S * grand @ grand
    ss_rows = S * ((rows - grand[None, :]) ** 2).sum()
    ss_res = total - ss_rows - ss_cols
    var_beta = 4.0 * (squares - S * mu**2) / (S - 1)
    ms_rows = ss_rows / (R - 1) + (D2 * var_beta).mean()
    ms_cols = ss_cols / (S - 1)
    ms_res = ss_res / ((R - 1) * (S - 1))
    return np.array([(ms_rows - ms_res) / S, (ms_cols - ms_res) / R, ms_res], dtype=np.float64)


def measure(theta, data, sigmas, first, second, key):
    """Per bandwidth: gamma, S = gamma N, and the effective one-step parts (A, sigma_1^2, B) at S."""
    n, N = data.shape[1], data.shape[0]
    out = []
    for b, sigma in enumerate(sigmas):
        k = jax.random.split(jax.random.fold_in(key, b), 6)
        p = mask_probability(sigma)
        g = gamma(theta, jax.random.bernoulli(k[0], p, (R_M, n)).astype(F64), data, first, second, k[1])
        S = max(int(round(g * N / S_BLOCK)), 2) * S_BLOCK
        parts = {}
        for size, km, kz in ((S, k[2], k[3]), (S // 2, k[4], k[5])):
            masks = jax.random.bernoulli(km, p, (R0, n)).astype(F64)
            t, _ = targets(data, masks.astype(F32))
            parts[size] = table_parts(theta, masks, t, jax.random.bernoulli(kz, 0.5, (size, n)).astype(F64), first, second)
        out.append((g, S, 1.5 * parts[S] - 0.5 * parts[S // 2]))
    return out


def cost_optimal(records, n_bands: int, N: int, kappa: float, previous):
    """(S, R, flag) of the cheapest common S and R whose predicted step variance sum_b (A_b/R + sigma_b^2/S + B_b/(R S))
    equals kappa V_data. Per bandwidth the parts are smoothed exponentially (weight SMOOTH on the newest) over the
    measurement records; then R = a S with a = sum A / sum sigma^2, and S solves V_T S^2 - 2 sum sigma^2 S
    - sum B sum sigma^2 / sum A = 0. Flag 0 estimated, 1 capped, 2 invalid (previous (S, R) kept)."""
    rows = np.asarray(records, dtype=np.float64).reshape(-1, 9)
    smooth, v_data = np.zeros((n_bands, 3)), 0.0
    for b in range(n_bands):
        mine = rows[b::n_bands]
        steps = np.unique(mine[:, 0])
        per_step = [mine[mine[:, 0] == s, 4:7].mean(0) for s in steps]  # attempts at one step weigh equally
        value = per_step[0]
        for parts in per_step[1:]:
            value = SMOOTH * parts + (1 - SMOOTH) * value
        smooth[b] = value
        v_data += max(value[1], 0.0) / (mine[-1, 2] * N)  # a band whose sigma^2 is not resolved adds no data noise
    A, s1, B = smooth.sum(0)
    if not (A > 0 and s1 > 0 and v_data > 0):
        return (*previous, 2) if previous else (None, None, 2)
    v_t = kappa * v_data
    S = (s1 + np.sqrt(s1**2 + v_t * B * s1 / A)) / v_t
    R = A / s1 * S
    flag = 0
    if S > S_MAX:  # re-solve R at the capped S: A/R + s1/S + B/(R S) = v_t
        S, flag = S_MAX, 1
        R = (A + B / S) / (v_t - s1 / S) if v_t > s1 / S else R_MAX
    S_r = int(np.clip(round(S / S_BLOCK), 1, S_MAX // S_BLOCK)) * S_BLOCK
    R_r = int(np.clip(round(R), 2, R_MAX))
    return S_r, R_r, max(flag, int(R_r == R_MAX))


def data_r0(data_np, sigmas, key) -> int:
    """The step-level data-only R_0: summed numerators over summed denominators of r0_data.parts over the bandwidths."""
    from experiments.published_recipes.r0_data import parts as r0_parts

    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))
    per = [r0_parts(data_np.astype(np.float32), mask_probability(s), rng) for s in sigmas]
    return max(int(round(sum(a for a, _ in per) / sum(b for _, b in per) - 1)), 2)


def measure_recipe(theta, data, sigmas, first, second, key, r0):
    """The recipe's measurement: per bandwidth gamma over distinct mask pairs (diagnose.moments), S = gamma N in
    blocks of S_BLOCK where gamma exceeds two of its standard errors (TABLES mask blocks), else S = N; and the pooled
    parts of TABLES tables of R0 masks
    by 2S samples; one R for the step, R* where the summed sigma_1^2 exceeds two standard errors, else r0. Returns
    (per bandwidth (gamma, S, parts)), R, flag (0 estimated, 1 capped at R_MAX, 4 unresolved: r0)."""
    from experiments.published_recipes.diagnose import moments

    n, N = data.shape[1], data.shape[0]
    measured, se = [], []
    for b, sigma in enumerate(sigmas):
        k = jax.random.split(jax.random.fold_in(key, b), 2 + 2 * TABLES)
        p = mask_probability(sigma)
        masks = jax.random.bernoulli(k[0], p, (R_M, n)).astype(F64)
        sJ, sd, _, _, g_se = moments(theta, masks[masks.sum(1) > 0], data, first, second, k[1], blocks=TABLES)
        g = sJ / sd if sd != 0.0 else float("nan")
        if np.isfinite(g) and g > 2.0 * g_se:  # gamma resolved: S = gamma N in blocks of S_BLOCK, at most N
            S = int(np.clip(round(g * N / S_BLOCK), 1, N // S_BLOCK)) * S_BLOCK
        else:  # unresolved: S = N (in whole streamed blocks where N allows streaming)
            S = N if N % STREAM_ROWS == 0 else N // S_BLOCK * S_BLOCK
        tables = []
        for i in range(TABLES):
            tm = jax.random.bernoulli(k[2 + 2 * i], p, (R0, n)).astype(F64)
            tt, _ = targets(data, tm.astype(F32))
            z = jax.random.bernoulli(k[3 + 2 * i], 0.5, (2 * S, n)).astype(F64)
            tables.append(table_parts(theta, tm, tt, z, first, second))
        tables = np.array(tables)
        measured.append((g, S, tables.mean(0)))
        se.append(tables.std(0, ddof=1)[1] / np.sqrt(TABLES))
    shared = sum(parts[1] / S for _, S, parts in measured)
    se_shared = np.sqrt(sum((e / S) ** 2 for e, (_, S, _) in zip(se, measured)))
    mask = sum(parts[0] + parts[2] / S for _, S, parts in measured)
    if not (mask > 0 and shared > 2.0 * se_shared):
        return measured, r0, 4
    if mask / shared >= R_MAX:
        return measured, R_MAX, 1
    return measured, max(int(round(mask / shared)), 2), 0


def choose_r(arm: str, measured, previous: int | None) -> tuple[int | None, int]:
    """One R for the step from the per-bandwidth parts; flag 0 estimated, 1 capped at R_MAX, 2 invalid (previous R
    kept)."""
    sample = sum(parts[1] / S for _, S, parts in measured)
    mask = sum(parts[0] + (parts[2] / S if arm.startswith("balance") else 0.0) for _, S, parts in measured)
    if not (sample > 0 and mask > 0):
        return previous, 2
    if mask / sample >= R_MAX:
        return R_MAX, 1
    return max(int(round(mask / sample)), 2), 0


def train(name: str, arm: str, seed: int, folder: Path, budget_seconds: float = float("inf")) -> dict | None:
    _, spin_sym, sigmas, _, _, n_iters, interval = DATASETS[name]
    assert not spin_sym
    params, random_state, data_np = start(name, seed)
    first, second = (jnp.asarray(x) for x in gate_pairs(data_np.shape[1]))
    data = jnp.asarray(data_np, F32)
    n = data.shape[1]
    fp32_loss = 2 * interval < n_iters  # their rule can fire (scale-free)
    optimizer = optax.adam(LEARNING_RATE)
    theta = jnp.asarray(params, F64)
    state = optimizer.init(theta)
    key = jax.random.split(jax.random.PRNGKey(random_state), 2)[0]
    measure_key = jax.random.PRNGKey(zlib.crc32(f"run12-{name}-{arm}-{seed}".encode()))
    losses, step_losses, schedule, records = [], [], [], []
    first_step, earlier, R, sizes, measured_at = 0, 0.0, None, None, -1
    checkpoint = folder / "checkpoint.npz"
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            first_step, theta, earlier = int(saved["step"]), jnp.asarray(saved["theta"]), float(saved["seconds"])
            treedef = jax.tree_util.tree_structure(state)
            state = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(saved[f"adam_{i}"]) for i in range(treedef.num_leaves)])
            key = jnp.asarray(saved["key"])
            losses, step_losses = list(saved["train_losses"]), list(saved["step_losses"])
            schedule, records = [list(r) for r in saved["schedule"]], [tuple(r) for r in saved["measurements"]]
            R, sizes, measured_at = int(saved["R"]), [int(x) for x in saved["sizes"]], int(saved["measured_at"])
            R, sizes = (None, None) if R < 0 else (R, sizes)
        print(f"  resumed at step {first_step}", flush=True)
    started = time.time()
    measure_seconds = 0.0
    r0 = data_r0(data_np, sigmas, jax.random.fold_in(measure_key, 10**6)) if arm == RECIPE_ARM else None

    def save_checkpoint(step):
        leaves = {f"adam_{i}": np.asarray(x) for i, x in enumerate(jax.tree_util.tree_leaves(state))}
        np.savez(folder / "checkpoint.partial.npz", step=step, theta=np.asarray(theta), seconds=earlier + time.time() - started,
                 key=np.asarray(key), train_losses=np.array(losses), step_losses=np.array(step_losses),
                 schedule=np.array(schedule), measurements=np.array(records, dtype=np.float64),
                 R=-1 if R is None else R, sizes=np.array(sizes or [], dtype=np.int64), measured_at=measured_at, **leaves)
        (folder / "checkpoint.partial.npz").replace(checkpoint)

    if arm in FIXED:
        S_fixed, R = FIXED[arm]
        sizes, measured_at = [S_fixed] * len(sigmas), first_step
    for step in range(first_step, n_iters):
        if (arm in FIXED or arm == RECIPE_ARM) and step % EVERY == 0 and step > first_step:
            save_checkpoint(step)
        due = (step & (step - 1) == 0) if arm == RECIPE_ARM else step % EVERY == 0  # doublings: 0, 1, 2, 4, ...
        if due and measured_at != step and arm not in FIXED:
            if time.time() - started + measure_seconds > budget_seconds:  # not enough time left to measure
                save_checkpoint(step)
                print(f"  time budget reached; checkpoint at step {step}", flush=True)
                return None
            clock = time.time()
            previous = R
            for attempt in range(ATTEMPTS_KAPPA if arm in KAPPA else ATTEMPTS):
                if arm == RECIPE_ARM:
                    measured, R, flag = measure_recipe(theta, data, sigmas, first, second,
                                                       jax.random.fold_in(measure_key, len(records)), r0)
                    records.extend((step, sigma, g, S, *parts, R, flag) for sigma, (g, S, parts) in zip(sigmas, measured))
                    break
                measured = measure(theta, data, sigmas, first, second, jax.random.fold_in(measure_key, len(records)))
                if arm in KAPPA:
                    records.extend((step, sigma, g, S, *parts, -1, -1) for sigma, (g, S, parts) in zip(sigmas, measured))
                    common, R, flag = cost_optimal(records, len(sigmas), data.shape[0], KAPPA[arm],
                                                   (sizes[0], previous) if previous else None)
                    for i in range(len(records) - len(sigmas), len(records)):
                        records[i] = (*records[i][:7], -1 if R is None else R, flag)
                else:
                    R, flag = choose_r(arm, measured, previous)
                    records.extend((step, sigma, g, S, *parts, -1 if R is None else R, flag)
                                   for sigma, (g, S, parts) in zip(sigmas, measured))
                if R is not None:
                    break
            else:
                raise RuntimeError(f"no valid estimate of R in {ATTEMPTS} measurements at step {step}")
            sizes = [common] * len(sigmas) if arm in KAPPA else [S for _, S, _ in measured]
            measured_at = step
            measure_seconds = time.time() - clock
            save_checkpoint(step)  # a requeued job resumes without measuring again
            print(f"  step {step}: S {sizes}, R {R}, measured in {measure_seconds:.0f} s", flush=True)
        elif step > first_step and time.time() - started > budget_seconds:
            save_checkpoint(step)
            print(f"  time budget reached; checkpoint at step {step}", flush=True)
            return None
        key, subkey = jax.random.split(key, 2)
        draws = jax.random.split(subkey, 2 * len(sigmas))
        loss = exact = 0.0
        grad = jnp.zeros_like(theta)
        for b, (sigma, S) in enumerate(zip(sigmas, sizes)):
            p = mask_probability(sigma)
            draw = partial(lambda k, p, lo, size: jax.random.bernoulli(jax.random.fold_in(k, lo), p, (size, n)).astype(F64),
                           draws[2 * b], p)
            z = jax.random.bernoulli(draws[2 * b + 1], 0.5, (S, n)).astype(F64)
            stream = arm in STREAMED or (arm == RECIPE_ARM and S % STREAM_ROWS == 0 and S * len(first) * 2 > 16 * 2**30)
            l, g, e = bandwidth_step(theta, z, draw, R, data, first, second, step_low(arm), fp32_loss, streamed=stream)
            loss, grad, exact = loss + l / len(sigmas), grad + g / len(sigmas), exact + e / len(sigmas)
        updates, state = optimizer.update(grad, state, theta)
        theta = optax.apply_updates(theta, updates)
        losses.append(float(exact))
        step_losses.append(float(loss))
        schedule.append([step, R, *sizes])
        if converged(losses, interval):
            print(f"  converged after {step} steps", flush=True)
            break
    return {"final_params": np.asarray(theta, np.float64), "train_losses": np.array(losses),
            "data_r0": np.array(-1 if r0 is None else r0),
            "step_losses": np.array(step_losses), "schedule": np.array(schedule),
            "measurements": np.array(records, dtype=np.float64).reshape(-1, 9), "seconds": earlier + time.time() - started}


def step_low(arm: str) -> str | None:
    """The step's format from the arm's suffix: a key of FORMATS, or None for the fp64 step."""
    low = arm.rsplit("-", 1)[1]
    return None if low == "fp64" else low


def runs() -> list[tuple[str, str, str, int]]:
    first = [(name, arm, seed) for name, seed, arm in itertools.product(LARGE, SEEDS, ARMS)]
    return [(f"{name}-{arm}-seed{seed}", name, arm, seed) for name, arm, seed in first + EXTRA]


def save(folder: Path, name: str, arm: str, seed: int, result: dict) -> None:
    _, _, sigmas, scale, noise, n_iters, interval = DATASETS[name]
    config = {"dataset": name, "arm": arm, "seed": seed, "max_weight": 2, "spin_sym": False, "sigmas": list(sigmas),
              "init_scale": scale, "param_noise": noise, "n_iters": n_iters, "convergence_interval": interval,
              "learning_rate": LEARNING_RATE,
              "measured_at": "doublings 0, 1, 2, 4, ..." if arm == RECIPE_ARM else f"every {EVERY} steps",
              "table_masks": R0, "data_r0": int(result.get("data_r0", -1)),
              "seconds": round(result["seconds"])}
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    np.savez(folder / "run.partial.npz", **{k: v for k, v in result.items() if isinstance(v, np.ndarray)})
    (folder / "run.partial.npz").replace(folder / "run.npz")
    flags = result["measurements"].reshape(-1, 9)[:, -1]
    step_format = arm.rsplit("-", 1)[1]
    rule = ("the one recipe: pooled four-table measurement at steps 0, 1, 2, 4, ...; S = gamma N per bandwidth (gamma over "
            "distinct mask pairs); one R for the step, R* where the summed sigma_1^2 is resolved, else the data-only R_0 "
            "(flag 4)" if arm == RECIPE_ARM else
            f"S = {FIXED[arm][0]}, R = {FIXED[arm][1]} for every bandwidth, no measurement" if arm in FIXED else
            f"the cheapest common S and R at {KAPPA[arm]:g} times the data's gradient noise, from parts smoothed across "
            f"measurements every {EVERY} steps" if arm in KAPPA else
            f"S = gamma N per bandwidth and one R for the step ({'balance R*' if arm.startswith('balance') else 'cost-optimal R'} "
            f"from the summed one-step parts), recomputed every {EVERY} steps")
    (folder / "NOTE.md").write_text(
        f"# {folder.name}\n\nrecipe.py on the {name} IQP model of Armengol et al.: "
        f"their configuration except S, R and the number format. Arm {arm}: {rule}; native {step_format} step "
        f"(gpu_recipe.py); seed {seed} used as theirs.\n\n"
        f"Stopped after {len(result['train_losses'])} steps (their rule, interval {interval}, at most {n_iters}); final "
        f"logged training loss {result['train_losses'][-1]:.4e} ({'fp32 recompute' if 2 * interval < n_iters and step_low(arm) is not None else 'the step loss'}); "
        f"{int((flags == 1).sum())} measurement rows capped (R = {R_MAX}, or S = {S_MAX} for the cost-optimal arm), "
        f"{int((flags == 2).sum())} invalid (previous settings kept), {int((flags == 4).sum())} unresolved (the data-only "
        f"R_0 = {int(result.get('data_r0', -1))}). "
        f"{result['seconds'] / 3600:.1f} GPU-hours.\n\nTest MMD: test_mmd.csv (reproduce_eval.py). `schedule` rows "
        "(step, R, S per bandwidth); `measurements` rows (step, sigma, gamma, S, A, sigma_1^2, B, R, flag). Load with "
        "`experiments.published_recipes.recipe.load(folder)`.\n")


def probe(name: str) -> None:
    """One measurement at their initialization and one balance step at the measured sizes: time and peak memory."""
    _, _, sigmas, _, _, n_iters, interval = DATASETS[name]
    params, _, data_np = start(name, 666)
    first, second = (jnp.asarray(x) for x in gate_pairs(data_np.shape[1]))
    data, theta, n = jnp.asarray(data_np, F32), jnp.asarray(params, F64), data_np.shape[1]
    clock = time.time()
    measured = measure(theta, data, sigmas, first, second, jax.random.PRNGKey(0))
    print(f"{name}: measurement {time.time() - clock:.0f} s", flush=True)
    for sigma, (g, S, parts) in zip(sigmas, measured):
        print(f"  sigma {sigma:.3f}: gamma {g:.3f}, S {S}, A {parts[0]:.3g}, sigma1^2 {parts[1]:.3g}, B {parts[2]:.3g}", flush=True)
    for arm in ARMS:
        print(f"  {arm}: R {choose_r(arm, measured, None)}", flush=True)
    for low in FORMATS:
        probe_steps(low, theta, data, first, second, sigmas, measured, n, 2 * interval < n_iters)


def probe_steps(low, theta, data, first, second, sigmas, measured, n, fp32_loss) -> None:
    """Time one step of each bandwidth in format low at the measured S, and its peak memory."""
    R = 2 * mask_chunk(len(first))
    for b, (sigma, (_, S, _)) in enumerate(zip(sigmas, measured)):
        p = mask_probability(sigma)
        draw = partial(lambda p, lo, size: jax.random.bernoulli(jax.random.PRNGKey(lo), p, (size, n)).astype(F64), p)
        z = jax.random.bernoulli(jax.random.PRNGKey(10 + b), 0.5, (S, n)).astype(F64)
        for repeat in range(2):  # the first includes compilation
            clock = time.time()
            jax.block_until_ready(bandwidth_step(theta, z, draw, R, data, first, second, low, fp32_loss))
            seconds = time.time() - clock
        stats = jax.devices()[0].memory_stats() or {}
        print(f"  sigma {sigma:.3f}: {low} step at S {S}, R {R}: {seconds:.2f} s, {seconds / R * 1000:.3f} ms per mask; "
              f"peak memory {stats.get('peak_bytes_in_use', 0) / 2**30:.1f} GiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--probe")
    parser.add_argument("--index", type=int, nargs="*", default=[])
    parser.add_argument("--hours", type=float, default=float("inf"))
    parser.add_argument("--evaluate", nargs="*", help="run folders, or dataset names for their published parameters")
    args = parser.parse_args()
    if args.probe:
        return probe(args.probe)
    if args.evaluate is not None:
        for target in args.evaluate:
            if target in TEST_SIGMAS:  # their released parameters
                theta = np.load(HERE / "external" / f"{target}.npy", allow_pickle=False)
                write_test_mmd(HERE / "equivalence" / f"published_{target}_gpu.csv", test_mmd(target, theta))
            else:
                folder = Path(target)
                name = yaml.safe_load((folder / "config.yaml").read_text())["dataset"]
                with np.load(folder / "run.npz") as arrays:
                    write_test_mmd(folder / "test_mmd.csv", test_mmd(name, arrays["final_params"]))
        return
    selected = runs()
    if args.list:
        for i, (folder, *_) in enumerate(selected):
            print(i, folder)
        return
    began = time.time()
    for i in args.index:
        folder_name, name, arm, seed = selected[i]
        folder = RUNS / folder_name
        if (folder / "run.npz").exists():
            print(f"skip {folder_name}: done", flush=True)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        print(folder_name, flush=True)
        result = train(name, arm, seed, folder, args.hours * 3600 - (time.time() - began))
        if result is None:
            raise SystemExit(REQUEUE)
        save(folder, name, arm, seed, result)
        (folder / "checkpoint.npz").unlink(missing_ok=True)
        print(f"{folder_name}: {len(result['train_losses'])} steps, {result['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
