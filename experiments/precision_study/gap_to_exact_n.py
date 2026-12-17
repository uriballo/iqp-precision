"""The gap to exact training at other sizes (2026-11-28; the size check of gap_to_exact.py). As gap_to_exact.py, with
ansatz_scan_n.py's problems (teacher, ising), students (w2, square) and the Gaussian kernel of expected mask weight
`bodyness` (bit probability bodyness/n) at n in {12, 16, 20} (the size check queues n = 20); modes "exact", "R<size>" (exact moments, sampled masks)
and "J<S>x<R>" (both sampled), and "final" (added 2026-11-29, gap_to_exact.py's: from S = N, R = R_0, at steps 0,
1, 2, 4, ... S = gamma_off N from the step's own table and R by the rule's update at that S). The S-only mode is
omitted (one 2^n transform per sample is too costly at n = 20). Added 2026-11-30, the masks at 20 qubits (S = N, as
gap_to_exact.py): "normNef" (at doublings, a table of N samples x the current R masks; R <- R M / (max(G2, 0) + Q_off),
never below the data-only R_0) and "normE" (the every-step version: the training step's own table, exponential
averages at Adam's b2, R the power of two at or above the smoothed target and R_0).
Writes gap_to_exact_n/<problem>-n<n>-<student>-b<b>-<mode>-seed<seed>.npz.

Environment options as gap_to_exact.py (added 2026-11-29): SCHEDULE=cosine (tag -cos) and DATA_SEED (default n,
tag -D<seed>), and FORMAT=fp16 (the reference fp16 step of the reruns for the sampled modes, tag -fp16; see
gap_to_exact.py).

    PYTHONPATH=. python -m experiments.precision_study.gap_to_exact_n PROBLEM N_QUBITS STUDENT BODYNESS MODE SEED
"""

import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.precision_study.ansatz_scan_n import data_r0, law, masks, problem_data, states, student, wht
from experiments.precision_study.validate_split import noises, rule_update

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
STEPS, EVAL, LR, MAX_TABLE = 16000, 500, 1e-3, 5e7


def main() -> None:
    problem, n, name, bodyness, mode, seed = (sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5],
                                              int(sys.argv[6]))
    p = bodyness / n
    X = states(n)
    data_seed = int(os.environ.get("DATA_SEED", n))
    cosine = os.environ.get("SCHEDULE") == "cosine"
    fp16 = os.environ.get("FORMAT") == "fp16"
    data, truth, own = problem_data(problem, n, X, np.random.default_rng(data_seed))
    gens = student(name, n, own)
    m = len(gens)
    w = p ** X.sum(1) * (1 - p) ** (n - X.sum(1))
    w[0] = 0.0
    w /= w.sum()
    weights, G, Xj = jnp.asarray(w), jnp.asarray(gens), jnp.asarray(X)
    N = len(data)
    t = wht(jnp.asarray(np.bincount((data @ (2 ** np.arange(n))).astype(int), minlength=2**n) / N), n)
    t_truth, truth_j = wht(jnp.asarray(truth), n), jnp.asarray(truth)
    cdf = jnp.asarray(np.cumsum(w))

    def exact_mmd(theta, target):
        return jnp.sum(weights * (wht(law(theta, G, Xj), n) - target) ** 2)

    if mode == "exact":
        def loss(theta, key):
            return exact_mmd(theta, t)
    elif mode.startswith("J") or mode in ("final", "normNef", "normE", "normE2"):
        def joint(theta, key, S, R):
            km, kz = jax.random.split(key)
            a = jnp.searchsorted(cdf, jax.random.uniform(km, (R,)), side="right")
            F = jnp.mod(Xj[a] @ G.T, 2.0)
            z = jax.random.bernoulli(kz, 0.5, (S, n)).astype(jnp.float64)
            C = 1.0 - 2.0 * jnp.mod(z @ G.T, 2.0)
            v = jnp.cos(C @ (2.0 * F * theta[None, :]).T)
            s1, s2 = v.sum(0), (v * v).sum(0)
            return jnp.mean((s1**2 - s2) / (S * (S - 1)) - 2.0 * t[a] * s1 / S)

        if mode in ("final", "normNef", "normE", "normE2"):
            sizes = [N, max(2, int(round(data_r0(data, np.random.default_rng(40000 + seed), p))))]
            R_start = sizes[1]
            if mode in ("normE", "normE2"):
                from experiments.precision_study.step_noise_jax import table as step_table

                sizes = [N, int(2 ** np.ceil(np.log2(R_start)))]
                B2, e_num, e_den, e_g2, e_q = 0.999, 0.0, 0.0, 0.0, 0.0
        else:
            sizes = [int(x) for x in mode[1:].split("x")]
        joint_grad = jax.jit(jax.grad(joint), static_argnums=(2, 3))
        if fp16:
            from experiments.published_recipes import gpu_recipe

            weight = gens.sum(1)
            assert weight.max() <= 2, "the reference step takes gates of weight one or two"
            first = jnp.asarray(np.argmax(gens, 1))
            second = jnp.asarray(np.where(weight == 2, n - 1 - np.argmax(gens[:, ::-1], 1), -1))
            data_j = jnp.asarray(data)

            def joint_grad(theta, key, S, R):  # the same draws as joint(), the reference fp16 arithmetic
                km, kz = jax.random.split(key)
                a = jnp.searchsorted(cdf, jax.random.uniform(km, (R,)), side="right")
                masks = Xj[a]
                z = jax.random.bernoulli(kz, 0.5, (S, n)).astype(jnp.float64)
                return gpu_recipe.bandwidth_step(theta, z, lambda lo, size: masks[lo:lo + size], R, data_j, first,
                                                 second, "fp16")[1]
    else:
        R = int(mode[1:])

        def loss(theta, key):
            a = jnp.searchsorted(cdf, jax.random.uniform(key, (R,)), side="right")
            mu = wht(law(theta, G, Xj), n)
            return jnp.mean((mu[a] - t[a]) ** 2)

    if mode.startswith("J") or mode in ("final", "normNef", "normE", "normE2"):
        grad = lambda th, key: joint_grad(th, key, sizes[0], sizes[1])
    else:
        grad = jax.jit(jax.grad(loss))
    score = jax.jit(lambda th: (exact_mmd(th, t), exact_mmd(th, t_truth),
                                0.5 * jnp.sum(jnp.abs(law(th, G, Xj) - truth_j))))
    theta = jnp.asarray(np.random.default_rng(1000 + seed).normal(0.0, 1.0 / np.sqrt(m), m))
    optimizer = optax.adam(optax.cosine_decay_schedule(LR, STEPS) if cosine else LR)
    state = optimizer.init(theta)
    key = jax.random.PRNGKey(seed)
    curve, log, cost, clock = [], [], 0, time.time()
    for step in range(STEPS + 1):
        if step % EVAL == 0:
            curve.append((step, *map(float, score(theta))))
        if step == STEPS:
            break
        if mode == "final" and (step == 0 or step & (step - 1) == 0):
            S, R = sizes
            mrng = np.random.default_rng([seed, step])
            th = np.asarray(theta)
            g_off = noises(th, gens, data, masks(mrng, R, n, p), (mrng.random((S, n)) < 0.5).astype(np.float64))["gamma_off"]
            S_g = max(4, int(round(g_off * N))) if np.isfinite(g_off) and g_off > 0 else S
            S = S_g if S_g * R <= MAX_TABLE else S
            x = noises(th, gens, data, masks(mrng, R, n, p), (mrng.random((S, n)) < 0.5).astype(np.float64))
            R_new = rule_update(S, R, x)[1] if np.isfinite(x["M_K"] + x["D_K"]) and x["D"] > 0 else R
            held = S * R_new > MAX_TABLE
            sizes = [S, R if held else R_new]
            log.append((step, S, R, *(x[k] for k in ("M", "M_K", "W", "Q", "D", "D_W", "D_K")), g_off, held))
            print(f"  step {step}: S {S} R {R} -> {sizes[1]}" + (" (held)" if held else ""), flush=True)
        if mode == "normNef" and (step == 0 or step & (step - 1) == 0):
            S, R = sizes
            mrng = np.random.default_rng([seed, step])
            mtab = masks(mrng, R, n, p)  # can return fewer rows than R (zero masks dropped)
            Rt = len(mtab)
            x = noises(np.asarray(theta), gens, data, mtab, (mrng.random((N, n)) < 0.5).astype(np.float64))
            G2 = float(x["g"] @ x["g"]) - x["M"] - x["Q"]
            Q_off = (Rt * x["Q"] - x["W"]) / (Rt - 1) if Rt > 1 else np.nan
            target = Rt * x["M"] / (max(G2, 0.0) + Q_off) if Rt > 1 and Q_off > 0 else np.nan
            R_new = max(2, int(round(max(target, R_start)))) if np.isfinite(target) else R
            held = N * R_new > MAX_TABLE
            sizes = [S, max(2, int(MAX_TABLE // N)) if held else R_new]
            cost += N * R
            log.append((step, S, R, sizes[1], target, x["M"], G2, Q_off, held))
            print(f"  step {step}: S {S} R {R} -> {sizes[1]}" + (" (held)" if held else ""), flush=True)
        key, sub = jax.random.split(key)
        if mode.startswith("J") or mode in ("final", "normNef", "normE", "normE2"):
            cost += sizes[0] * sizes[1]
        if mode in ("normE", "normE2"):
            S, R = sizes
            km, kz = jax.random.split(sub)
            a = jnp.searchsorted(cdf, jax.random.uniform(km, (R,)), side="right")
            z = jax.random.bernoulli(kz, 0.5, (S, n)).astype(jnp.float64)
            g, M, Q, W, M_K = step_table(theta, G, Xj[a], z, t[a])
            G2 = float(g @ g - M - Q)
            Q_off = float((R * Q - W) / (R - 1))
            e_num = B2 * e_num + (1.0 - B2) * float(R * M)
            if mode == "normE2":  # G2 averaged signed, truncated after averaging (2026-11-30: no upward bias)
                e_g2 = B2 * e_g2 + (1.0 - B2) * G2
                e_q = B2 * e_q + (1.0 - B2) * Q_off
                e_den = max(e_g2, 0.0) + e_q
            else:
                e_den = B2 * e_den + (1.0 - B2) * (max(G2, 0.0) + Q_off)
            target = e_num / e_den if e_den > 0 else np.nan
            if np.isfinite(target):
                R_new = int(2 ** np.ceil(np.log2(max(target, R_start, 2.0))))
                R_new = min(R_new, int(2 ** np.floor(np.log2(MAX_TABLE / N))))
                if R_new != R or step % EVAL == 0:
                    log.append((step, S, R, R_new, target, float(R * M), max(G2, 0.0) + Q_off, G2, Q_off))
                sizes = [S, R_new]
            updates, state = optimizer.update(g, state)
            theta = optax.apply_updates(theta, updates)
            continue
        updates, state = optimizer.update(grad(theta, sub), state)
        theta = optax.apply_updates(theta, updates)
    out = HERE / "gap_to_exact_n"
    out.mkdir(exist_ok=True)
    curve = np.array(curve)
    tag = (f"{problem}-n{n}-{name}-b{bodyness}-{mode}-seed{seed}" + ("-cos" if cosine else "")
           + (f"-D{data_seed}" if data_seed != n else "") + ("-fp16" if fp16 else ""))
    np.savez(out / f"{tag}.npz", curve=curve,
             final_params=np.asarray(theta), seconds=time.time() - clock,
             rule_log=np.array(log), cost=cost)
    print(f"{problem}-n{n}-{name}-b{bodyness} {mode} seed {seed}: MMD^2 data {curve[-1, 1]:.5g}, truth {curve[-1, 2]:.5g}, "
          f"TVD {curve[-1, 3]:.4g}, {time.time() - clock:.0f} s", flush=True)


if __name__ == "__main__":
    main()
