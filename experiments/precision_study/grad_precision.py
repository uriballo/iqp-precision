"""Is one training step at S = N and R = C as accurate as the data allow? A fixed-parameter test on the 25 16-qubit
settings of the exact-training comparison.

One setting and one initialization per run: gap_to_exact's data (N = 5000, DATA_SEED 16), student, kernel and init
(seed), exact training (whole kernel, exact moments, Adam 1e-3 cosine over 16 000 steps). At log-spaced checkpoints,
with g(theta; t) the exact gradient of sum_a w_a (mu_a - t_a)^2 (normalized kernel weights):
  data    RMS over 32 fresh size-N datasets of ||g(t_D) - g(t_truth)||   (the gradient error N data points leave)
  S-only  RMS over 32 draws of ||g_hat - g(t_train)||, S = N reference samples, whole kernel
  R-only  the same, R = max(2, ceil(C)) observables from the kernel's law, exact moments
  joint   the same, S = N and R = max(2, ceil(C))
Per checkpoint the JSON also keeps the per-coordinate vectors (g_train, Adam's bias-corrected sqrt(v) + eps of the
exact run, and each error's per-coordinate mean square), so any coordinatewise normalization can be chosen afterwards
(the exact run's v fades once it converges, so it is not by itself the size of a noisy run's update). All estimators are unbiased: their RMS error is their
standard deviation. C from scan_p1.data_r0 on the training rows (gap_to_exact's draw for the seed).

    python -m experiments.precision_study.grad_precision PROBLEM STUDENT KERNEL SEED
Writes experiments/precision_study/grad_precision/<problem>-<student>-<kernel>-seed<seed>.json.
"""
import json
import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.precision_study.scan_p1 import X, data_r0, kernel, law, n, problem_data, student, wht

jax.config.update("jax_enable_x64", True)
OUT = Path(__file__).parent / "grad_precision"
N, STEPS, LR, EPS = 5000, 16000, 1e-3, 1e-8
CHECKS, FRESH, DRAWS, CHUNK = (0, 125, 250, 500, 1000, 2000, 4000, 8000, 16000), range(17, 49), 32, 250


def main(problem, name, spec, seed):
    data, truth, own = problem_data(problem, np.random.default_rng(16), N)
    gens = student(name, own)
    m = len(gens)
    w, sample = kernel(spec)
    C = data_r0(data, np.random.default_rng(40000 + seed), sample)
    R = max(2, math.ceil(C))
    W, G = jnp.asarray(w), jnp.asarray(gens)
    cdf = jnp.asarray(np.cumsum(w))
    index = jnp.asarray((gens @ (2 ** np.arange(n))).astype(int))

    def targets(rows):
        return wht(jnp.asarray(np.bincount((rows @ (2 ** np.arange(n))).astype(int), minlength=2**n) / len(rows)), n)

    t, t_truth = targets(data), wht(jnp.asarray(truth), n)
    exact_grad = jax.jit(jax.grad(lambda th, tt: jnp.sum(W * (wht(law(th, G, False), n) - tt) ** 2)))

    def s_loss(th, key):
        z = jax.random.bernoulli(key, 0.5, (N, n)).astype(jnp.float64).reshape(-1, CHUNK, n)

        def sums(zc):
            Cz = 1.0 - 2.0 * jnp.mod(zc @ G.T, 2.0)
            f = jnp.zeros((zc.shape[0], 2**n)).at[:, index].add(th[None, :] * Cz)
            v = jnp.cos((th[None, :] * Cz).sum(1)[:, None] - wht(f, n))
            return v.sum(0), (v * v).sum(0)

        s1, s2 = jax.lax.map(jax.checkpoint(sums), z)
        s1, s2 = s1.sum(0), s2.sum(0)
        return jnp.sum(W * ((s1**2 - s2) / (N * (N - 1)) - 2.0 * t * s1 / N))

    def r_loss(th, key):
        a = jnp.searchsorted(cdf, jax.random.uniform(key, (R,)), side="right")
        return jnp.mean((wht(law(th, G, False), n)[a] - t[a]) ** 2)

    def j_loss(th, key):
        km, kz = jax.random.split(key)
        a = jnp.searchsorted(cdf, jax.random.uniform(km, (R,)), side="right")
        F = jnp.mod(jnp.asarray(X)[a] @ G.T, 2.0)
        z = jax.random.bernoulli(kz, 0.5, (N, n)).astype(jnp.float64)
        v = jnp.cos((1.0 - 2.0 * jnp.mod(z @ G.T, 2.0)) @ (2.0 * F * th[None, :]).T)
        s1, s2 = v.sum(0), (v * v).sum(0)
        return jnp.mean((s1**2 - s2) / (N * (N - 1)) - 2.0 * t[a] * s1 / N)

    estimators = {k: jax.jit(jax.grad(f)) for k, f in (("S-only", s_loss), ("R-only", r_loss), ("joint", j_loss))}

    theta = jnp.asarray(np.random.default_rng(1000 + seed).normal(0.0, 1.0 / np.sqrt(m), m))
    opt = optax.adam(optax.cosine_decay_schedule(LR, STEPS), eps=EPS)
    state, checkpoints = opt.init(theta), {}
    for step in range(STEPS + 1):
        if step in CHECKS:
            nu = state[0].nu
            scale = jnp.sqrt(nu / (1.0 - 0.999**step)) + EPS if step else None
            checkpoints[step] = (theta, scale)
        if step == STEPS:
            break
        updates, state = opt.update(exact_grad(theta, t), state, theta)
        theta = optax.apply_updates(theta, updates)

    fresh = [targets(problem_data(problem, np.random.default_rng(d), N)[0]) for d in FRESH]
    rows = []
    for step, (th, scale) in checkpoints.items():
        g_train, g_truth = exact_grad(th, t), exact_grad(th, t_truth)

        def rms(diffs):
            per = np.mean([np.asarray(d) ** 2 for d in diffs], axis=0)
            return float(np.sqrt(per.sum())), per.tolist()

        row = {"step": step, "grad_norm": float(jnp.linalg.norm(g_train)),
               "train_vs_truth": float(jnp.linalg.norm(g_train - g_truth)),
               "g_train": np.asarray(g_train).tolist(), "adam_scale": None if scale is None else np.asarray(scale).tolist()}
        row["data"], row["data_coord"] = rms([exact_grad(th, tf) - g_truth for tf in fresh])
        for k, f in estimators.items():
            keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), step), DRAWS)
            row[k], row[k + "_coord"] = rms([f(th, key) - g_train for key in keys])
        print(json.dumps({k: v for k, v in row.items() if not isinstance(v, list)}), flush=True)
        rows.append(row)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{problem}-{name}-{spec}-seed{seed}.json").write_text(json.dumps(
        {"problem": problem, "student": name, "kernel": spec, "seed": seed, "N": N, "C": C, "R": R, "m": m,
         "steps": STEPS, "lr": LR, "draws": DRAWS, "fresh": len(FRESH), "rows": rows}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
