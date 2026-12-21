"""Conditional IQP Curie-Weiss lattice scaling benchmark (64 to 2048 qubits).

Reproduces the S1-005 protocol of the conditional IQP paper across
n in {64, 128, 256, 512, 1024, 2048} on open rectangular lattices using
iqp_cond's emulated precision path, comparing:
  - published-fp32 / published-bf16 / published-fp16: S1-005 sqrt(n) counts
  - guideline-fp32 / guideline-bf16 / guideline-fp16: minibatch-matched S=B=450, R=ceil(C_B)
  - guideline20k-bf16: minibatch-matched guideline at 20,000 steps (4x steps, still 36x fewer pairs at 2048q)

Usage:
    python -u cond_cw_scaling.py SIZE SEED ARM OUTDIR
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

import iqp_cond as ciqp
from iqp_cond.estimator import _generator_supports
from iqp_cond.loss import _Entries, _mmd_from_entries
from iqp_cond.operators import sample_nonidentity_masks_jax
from experiments.precision_study import curie_weiss

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

HP = dict(
    learning_rate=0.04090441670975077,
    init_scale=0.08178631291169824,
    b1=0.9001566173146538,
    b2=0.9567945212955847,
    final_ratio=0.08803903533860938,
    n_ops=512,
    mc_samples=1024,
    alpha=0.5,
    tmax=1.5934248739010022,
    k=2.5642661795229156,
    b0=1.2135062404121004,
    gamma=0.040495024914032396,
)
TRAIN_BETAS = np.array([0.6, 0.8, 1.2, 1.4], dtype=np.float64)
DEV_BETAS = np.array([0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7], dtype=np.float64)
DENSE_BETAS = np.round(np.linspace(0.0, 2.0, 21), 2)
BODY_TARGETS = (2.0, 4.0)
N_TRAIN = 10_000
BATCH_SIZE = 450
RECT_SHAPES = {
    64: (8, 8),
    128: (8, 16),
    256: (16, 16),
    512: (16, 32),
    1024: (32, 32),
    2048: (32, 64),
}


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ParityEncoder:
    betas: jax.Array
    width: int
    scale: float = 1.0

    def tree_flatten(self):
        return (self.betas,), (self.width, self.scale)

    @classmethod
    def tree_unflatten(cls, metadata, children):
        return cls(children[0], metadata[0], metadata[1])

    @property
    def n_conditions(self):
        return int(self.betas.shape[0])

    @property
    def n_qubits(self):
        return self.width

    def sample(self, key, n_samples):
        t = self.scale * self.betas[:, None, None]
        leaves = jax.random.bernoulli(
            key, jnp.sin(t / 2) ** 2, (self.n_conditions, n_samples, self.width - 1)
        ).astype(jnp.float64)
        root = jnp.mod(jnp.sum(leaves, axis=-1), 2)[..., None]
        return jnp.concatenate([leaves, root], axis=-1)

    def amplitude_ratios(self, samples, masks):
        z = jnp.asarray(samples, jnp.float32)
        a = jnp.asarray(masks, jnp.float32)
        odd = jnp.mod(jnp.sum(a, axis=1), 2) == 1
        delta = jnp.sum(a[..., :-1], axis=1)[None, None, :] - 2.0 * jnp.einsum(
            "csn,mn->csm", z[..., :-1], a[..., :-1]
        )
        tan = jnp.tan((self.scale * self.betas) / 2)[:, None, None]
        safe_base = jnp.where(tan == 0, 1.0 + 0j, -1j * tan)
        ratios = jnp.where(
            tan == 0,
            jnp.where(delta == 0, 1.0 + 0j, 0.0 + 0j),
            jnp.power(safe_base, delta.astype(jnp.float64)),
        )
        return jnp.where(odd[None, None, :], 0.0 + 0j, ratios)


def schedule_s1(betas, n):
    b = np.asarray(betas, dtype=np.float64)
    k = HP["k"] * (n / 64.0) ** HP["gamma"]
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))
    s0 = sig(-k * HP["b0"])
    t = HP["tmax"] * (sig(k * (b - HP["b0"])) - s0) / (1.0 - s0)
    return np.clip(t, 0.0, np.pi)


def grown(value, n, exponent):
    scaled = value * (n / 64.0) ** exponent
    return int(max(64, 64 * round(scaled / 64)))


def rectangular_lattice_gens(n):
    r, c = RECT_SHAPES[n]
    edges = []
    for i in range(r):
        for j in range(c):
            u = i * c + j
            if j + 1 < c:
                edges.append((u, u + 1))
            if i + 1 < r:
                edges.append((u, u + c))
    G = np.zeros((n + len(edges), n), dtype=np.float64)
    G[np.arange(n), np.arange(n)] = 1.0
    for idx, (u, v) in enumerate(edges, start=n):
        G[idx, u] = 1.0
        G[idx, v] = 1.0
    return G


def make_precision(fmt: str) -> ciqp.Precision:
    if fmt == "fp32":
        return ciqp.Precision(
            gemm_inputs="fp32", phases="fp32", cosines="fp32", ratios="fp32",
            phase_gradient="fp32", statistics="fp32", gemm_accumulate="fp32",
            backward_accumulate="fp32", variant="split", accumulation="hardware",
            rounding="nearest",
        )
    if fmt == "bf16":
        return ciqp.Precision(
            gemm_inputs="bf16", phases="bf16", cosines="bf16", ratios="bf16",
            phase_gradient="nvfp4", statistics="fp32", gemm_accumulate="fp32",
            backward_accumulate="fp32", variant="split", accumulation="hardware",
            rounding="nearest",
        )
    if fmt == "fp16":
        return ciqp.Precision(
            gemm_inputs="fp16", phases="fp16", cosines="fp16", ratios="bf16",
            phase_gradient="nvfp4", statistics="fp32", gemm_accumulate="fp32",
            backward_accumulate="fp32", variant="split", accumulation="hardware",
            rounding="nearest",
        )
    raise ValueError(f"Unknown precision format: {fmt}")


def sample_masks_cpu(rng, size, n, bodyness):
    p = bodyness / n
    out = np.zeros((0, n), dtype=np.float32)
    while len(out) < size:
        a = (rng.random((2 * size, n)) < p).astype(np.float32)
        out = np.concatenate([out, a[a.sum(1) > 0]])
    return out[:size]


def r_gamma(e, grid):
    e, grid = np.asarray(e, float), np.asarray(grid, float)
    avg = np.trapezoid(e, grid) / (grid[-1] - grid[0])
    return float((2 * np.max(e) + avg) / 3)


def eval_truth_mmd(theta, G_f32, betas, n, eval_masks_by_b, eval_S=4096):
    t_angles = schedule_s1(betas, n)
    th_f32 = theta.astype(jnp.float32)

    @jax.jit
    def moments_chunk(z_f32, a_f32, beta_angle):
        C = 1.0 - 2.0 * jnp.mod(z_f32 @ G_f32.T, 2.0)
        F = jnp.mod(a_f32 @ G_f32.T, 2.0)
        phases = C @ (-2.0 * F * th_f32[None, :]).T
        enc = ParityEncoder(jnp.asarray([beta_angle]), n, 1.0)
        ratios = enc.amplitude_ratios(z_f32[None, :, :], a_f32)[0]
        v = (jnp.real(ratios) * jnp.cos(phases) - jnp.imag(ratios) * jnp.sin(phases)).astype(jnp.float64)
        return v.sum(0), (v * v).sum(0)

    out = []
    for idx, beta in enumerate(betas):
        exact_t = curie_weiss.moments(n, float(beta))
        enc = ParityEncoder(jnp.asarray([t_angles[idx]]), n, 1.0)
        z_f32 = enc.sample(jax.random.PRNGKey(900_000 + n + idx), eval_S)[0].astype(jnp.float32)
        angle_j = jnp.asarray(t_angles[idx], dtype=jnp.float64)
        b_scores = []
        for a_all in eval_masks_by_b:
            total = 0.0
            for lo in range(0, len(a_all), 512):
                a_f32 = jnp.asarray(a_all[lo:lo + 512])
                s1, s2 = moments_chunk(z_f32, a_f32, angle_j)
                wt = np.asarray(a_all[lo:lo + 512].sum(1), dtype=np.int32)
                t_true = jnp.asarray(exact_t[wt])
                total += float(jnp.sum((s1**2 - s2) / (eval_S * (eval_S - 1)) - 2.0 * t_true * s1 / eval_S + t_true**2))
            b_scores.append(total / len(a_all))
        out.append(float(np.mean(b_scores)))
    return np.array(out, dtype=np.float64)


def eval_m2_dense(theta, G_f32, n, banks=5, n_pairs=256, n_samples=4096):
    t_angles = schedule_s1(DENSE_BETAS, n)
    th_f32 = theta.astype(jnp.float32)
    rng = np.random.default_rng(777_000 + n)
    pair_banks = []
    for _ in range(banks):
        a = np.zeros((n_pairs, n), dtype=np.float32)
        for k in range(n_pairs):
            i, j = rng.choice(n, 2, replace=False)
            a[k, i] = 1.0
            a[k, j] = 1.0
        pair_banks.append(jnp.asarray(a))

    @jax.jit
    def mean_pair_corr(z_f32, a_f32, beta_angle):
        C = 1.0 - 2.0 * jnp.mod(z_f32 @ G_f32.T, 2.0)
        F = jnp.mod(a_f32 @ G_f32.T, 2.0)
        phases = C @ (-2.0 * F * th_f32[None, :]).T
        enc = ParityEncoder(jnp.asarray([beta_angle]), n, 1.0)
        ratios = enc.amplitude_ratios(z_f32[None, :, :], a_f32)[0]
        v = (jnp.real(ratios) * jnp.cos(phases) - jnp.imag(ratios) * jnp.sin(phases)).astype(jnp.float64)
        return jnp.mean(v)

    est = []
    exact = []
    for idx, beta in enumerate(DENSE_BETAS):
        enc = ParityEncoder(jnp.asarray([t_angles[idx]]), n, 1.0)
        angle_j = jnp.asarray(t_angles[idx], dtype=jnp.float64)
        corrs = []
        for b_idx, a_f32 in enumerate(pair_banks):
            z_f32 = enc.sample(jax.random.PRNGKey(800_000 + 100 * idx + b_idx), n_samples)[0].astype(jnp.float32)
            corrs.append(float(mean_pair_corr(z_f32, a_f32, angle_j)))
        est.append(1.0 / n + (n - 1.0) / n * float(np.mean(corrs)))
        exact.append(curie_weiss.m2(n, float(beta)))
    return np.array(est, dtype=np.float64), np.array(exact, dtype=np.float64)


def main():
    n = int(sys.argv[1])
    seed = int(sys.argv[2])
    arm = sys.argv[3]
    out_dir = Path(sys.argv[4])
    out_dir.mkdir(parents=True, exist_ok=True)

    tag = f"condcw-n{n}-{arm}-seed{seed}"
    out_json = out_dir / f"{tag}.json"
    out_npz = out_dir / f"{tag}.npz"
    if out_json.exists():
        print(f"skip {tag}: already done", flush=True)
        return

    budget_kind, fmt = arm.split("-")
    precision = make_precision(fmt)
    steps = 80_000 if budget_kind == "guideline80k" else 20_000 if budget_kind == "guideline20k" else 5_000

    clock = time.time()
    G_np = rectangular_lattice_gens(n)
    G = jnp.asarray(G_np)
    G_f32 = jnp.asarray(G_np, dtype=jnp.float32)
    supports = _generator_supports(G)
    m = len(G_np)

    data_rng = np.random.default_rng([20261015, n, seed])
    train_pools = np.stack([curie_weiss.sample(n, float(b), N_TRAIN, data_rng) for b in TRAIN_BETAS])
    train_pools_f32 = jnp.asarray(train_pools, dtype=jnp.float32)

    sigmas = tuple(float(1.0 / np.sqrt(-2.0 * np.log(1.0 - 2.0 * b / n))) for b in BODY_TARGETS)
    if budget_kind == "published":
        S = grown(HP["mc_samples"], n, HP["alpha"])
        R_base = grown(HP["n_ops"], n, HP["alpha"])
        R_table = np.full((len(TRAIN_BETAS), len(BODY_TARGETS)), R_base, dtype=np.int64)
        C_table = np.full((len(TRAIN_BETAS), len(BODY_TARGETS)), np.nan)
    elif budget_kind in ("guideline", "guideline20k", "guideline80k"):
        S = BATCH_SIZE
        C_table = ciqp.sampling_ranks(train_pools[:, :BATCH_SIZE], sigmas, seed=0)
        R_table = np.maximum(2, np.ceil(C_table)).astype(np.int64)
    else:
        raise ValueError(f"Unknown budget kind: {budget_kind}")

    t_train = schedule_s1(TRAIN_BETAS, n)
    encoders = [ParityEncoder(jnp.asarray([t_train[c]]), n, 1.0) for c in range(len(TRAIN_BETAS))]

    lr_sched = optax.cosine_decay_schedule(HP["learning_rate"], steps, alpha=HP["final_ratio"])
    optimizer = optax.adam(lr_sched, b1=HP["b1"], b2=HP["b2"], eps=1e-8)

    # Compile a fused GPU step function per unique (R, sigma) so mask + sample draws stay 100% on GPU
    step_fns = {}
    for R_val in sorted(set(int(x) for x in R_table.ravel())):
        for b_idx, sigma in enumerate(sigmas):
            def _make_step(R_static=R_val, sigma_static=sigma):
                def loss(th, masks, z, rows_f32, rkey, enc):
                    t = jnp.mean(1.0 - 2.0 * jnp.mod(rows_f32 @ masks.astype(jnp.float32).T, 2.0), axis=0, dtype=jnp.float64)
                    B = rows_f32.shape[0]
                    t_sq = (B * t**2 - 1.0) / (B - 1)
                    w = jnp.full((1, R_static), 1.0 / R_static)
                    entries = _Entries(masks[None], w, z[None, None], t[None], t_sq[None])
                    return _mmd_from_entries(th, G, supports, enc, (entries,), precision=precision, rounding_key=rkey).loss

                grad_loss = jax.grad(loss)

                sigma_vec = jnp.full((n,), sigma_static, dtype=jnp.float64)

                @jax.jit
                def step_fn(th, opt_state, rows_f32, enc, mkey, zkey, rkey):
                    masks = sample_nonidentity_masks_jax(mkey, R_static, n, sigma_vec)[0].astype(jnp.float64)
                    z = enc.sample(zkey, S)[0]
                    g = grad_loss(th, masks, z, rows_f32, rkey, enc)
                    updates, new_state = optimizer.update(g, opt_state)
                    return optax.apply_updates(th, updates), new_state

                return step_fn

            step_fns[(R_val, b_idx)] = _make_step()

    stream = 50_000 + n + 100_000 * (seed + 1)
    theta = jnp.asarray(np.random.default_rng([stream, 1]).normal(0.0, HP["init_scale"], m))
    opt_state = optimizer.init(theta)

    batch_rng = np.random.default_rng(stream + 1)
    band_rng = np.random.default_rng(stream + 2)
    cond_rng = np.random.default_rng(stream + 3)
    mask_key = jax.random.PRNGKey(stream + 4)
    ref_key = jax.random.PRNGKey(stream + 5)

    cond_seq = cond_rng.integers(0, len(TRAIN_BETAS), size=steps)
    band_seq = band_rng.integers(0, len(BODY_TARGETS), size=steps)

    print(f"{tag}: m={m}, S={S}, R_mean={R_table.mean():.1f}, R_table={R_table.tolist()}, steps={steps} (setup {time.time()-clock:.1f}s)", flush=True)

    total_pairs = 0
    t_train_start = time.time()
    for step in range(steps):
        c = int(cond_seq[step])
        b_idx = int(band_seq[step])
        R = int(R_table[c, b_idx])
        idx = batch_rng.integers(0, N_TRAIN, size=BATCH_SIZE)
        rows_b = train_pools_f32[c, idx]
        mask_key, msub = jax.random.split(mask_key)
        ref_key, zsub = jax.random.split(ref_key)
        rkey = jax.random.fold_in(jax.random.key(20_000 + seed), step)
        theta, opt_state = step_fns[(R, b_idx)](theta, opt_state, rows_b, encoders[c], msub, zsub, rkey)
        total_pairs += S * R
        if (step + 1) % 1000 == 0:
            jax.block_until_ready(theta)
            print(f"  {tag} step {step+1}/{steps} ({time.time()-t_train_start:.1f}s)", flush=True)

    jax.block_until_ready(theta)
    train_seconds = time.time() - t_train_start
    finite = bool(jnp.all(jnp.isfinite(theta)))

    eval_rng = np.random.default_rng(424242 + n)
    eval_masks_by_b = [sample_masks_cpu(eval_rng, 4096, n, b) for b in BODY_TARGETS]

    t_eval_start = time.time()
    if finite:
        mmd_dev = eval_truth_mmd(theta, G_f32, DEV_BETAS, n, eval_masks_by_b, eval_S=4096)
        obj = r_gamma(mmd_dev, DEV_BETAS)
        m2_est, m2_exact = eval_m2_dense(theta, G_f32, n)
        away = (DENSE_BETAS <= 0.5) | (DENSE_BETAS >= 1.5)
        m2_away_max = float(np.max(np.abs(m2_est[away] - m2_exact[away])))
        m2_all_max = float(np.max(np.abs(m2_est - m2_exact)))
        m2_crit_err = float(abs(m2_est[DENSE_BETAS == 1.0][0] - m2_exact[DENSE_BETAS == 1.0][0]))
    else:
        mmd_dev = np.full(len(DEV_BETAS), np.nan)
        obj = float("inf")
        m2_est = np.full(len(DENSE_BETAS), np.nan)
        m2_exact = np.array([curie_weiss.m2(n, float(b)) for b in DENSE_BETAS])
        m2_away_max = m2_all_max = m2_crit_err = float("inf")
    eval_seconds = time.time() - t_eval_start

    receipt = dict(
        tag=tag,
        n=n,
        m=m,
        seed=seed,
        arm=arm,
        budget_kind=budget_kind,
        fmt=fmt,
        steps=steps,
        S=int(S),
        R_table=R_table.tolist(),
        C_table=[[None if np.isnan(x) else float(x) for x in row] for row in C_table],
        R_mean=float(R_table.mean()),
        total_pairs=int(total_pairs),
        finite=finite,
        objective=obj,
        mmd_dev=mmd_dev.tolist(),
        mmd_dev_mean=float(np.mean(mmd_dev)) if finite else float("inf"),
        m2_est=m2_est.tolist(),
        m2_exact=m2_exact.tolist(),
        m2_away_max=m2_away_max,
        m2_all_max=m2_all_max,
        m2_crit_err=m2_crit_err,
        train_seconds=train_seconds,
        eval_seconds=eval_seconds,
        total_seconds=time.time() - clock,
    )
    np.savez(out_npz, final_params=np.asarray(theta), mmd_dev=mmd_dev, m2_est=m2_est, m2_exact=m2_exact)
    out_json.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"done {tag}: obj={obj:.6f}, mmd_mean={receipt['mmd_dev_mean']:.6f}, m2_away={m2_away_max:.4f}, train={train_seconds:.1f}s, eval={eval_seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
