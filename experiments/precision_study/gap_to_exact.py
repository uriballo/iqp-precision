"""How far are finite samples and masks from exact training (2026-11-28: the ideal is infinite S and R; find
practical sizes for each, separately)? At 16 qubits (scan_p1.py's problems, students and kernels), Adam (lr 1e-3)
from N(0, 1/m) for STEPS steps in one of three modes, all fp64:
- "exact": every moment exact (Walsh-Hadamard transform of the exact law) and the whole kernel (every mask weighted);
- "S<size>": the whole kernel, the moments sampled: per step `size` uniform samples z, every mask's value
  v_a(z) = cos(phase_a(z)) for all 2^16 masks at once (phase_a(z) = sum_j theta_j C_zj - WHT(f_z)(a), f_z[g_j] =
  theta_j C_zj, so one transform per sample), the unbiased pair estimate per mask weighted by the kernel;
- "R<size>": the moments exact, the kernel sampled: per step `size` masks from the kernel's law, the mean of
  (mu_a - t_a)^2 over them;
- "J<S>x<R>" (joint check): both sampled, the ordinary step (R masks from the kernel's law, S samples, the per-mask
  pair estimate averaged over the masks);
- "rule" (added 2026-11-28, the closed-loop test of the candidate rule): the ordinary step from S = N and R = R_0 (the
  data-only start); at steps 0, 1, 2, 4, ... a fresh table of the step's size gives M, M_K, Q, D, D_K
  (validate_split.noises) and S, R <- validate_split.rule_update; held, and flagged, if S R would exceed MAX_TABLE
  entries (memory). Logged per measurement: step, S, R, M, M_K, W, Q, D, D_W, D_K;
- "gamma" (added 2026-11-29, after the rule's S failed in training): as "rule", but S is set directly to gamma_off N
  (scan_p1.gamma_both, the moments-only noise; floor 4, no ceiling) at each measurement, and only R follows the rule's
  update, measured on a table at the new S;
- "final" (added 2026-11-29, the guideline candidate): as "gamma", but gamma_off comes from the step's own table at
  the current sizes (validate_split.noises; kept when not positive), with no separate measurement; the R update then
  uses a second table at the new S;
- "norm", "normN", "normG" (added 2026-11-29, the reframed rule: a norm test capped by the data): at steps 0, 1, 2, 4, ... one measurement table of N samples (whose sample noise is the cap's
  level) and the current R masks, independent of the training S; P_off = (R P - P_W)/(R - 1) (moments-only sample
  noise), D_off = (R D - D_W)/(R - 1) (data noise), Q_off = (R Q - W)/(R - 1) (full sample noise), all over distinct
  mask pairs, and G2 = |g|^2 - M - Q. "norm": S <- max(S, 4, N P_off / max(G2, D_off)) (ratcheted, from 4); "normN":
  S = N; "normG": S = N P_off / D_off (gamma_off N); "normD" (added 2026-11-29 after the readout: the adaptive start
  with the terminal value N): S <- max(S, 4, N min(1, D_off / G2)), N while G2 <= D_off; "normV" (added 2026-11-29,
  S can also decay): the same target without the ratchet, S <- max(4, N min(1, D_off / G2));
  "normNd", "normNe" (added 2026-11-29, the masks stage; S = N as "normN"): the adaptive R with the misfit term,
  from the measurement table at S = N (whose mask noise is M = A/R + B/(R N)): "normNd" R <- R M / D (the masks add no
  more noise than the data), "normNe" R <- R M / (max(G2, 0) + Q_off) (no more than the whole-kernel step's
  energy); "normNf" (2026-11-29 evening, the early-phase check): normN's target but never below the start R_0;
  "normNef" (2026-11-30, the R candidate): normNe's target, never below the data-only start R_0;
  "normE" (2026-11-30, the every-step rule): S = N; every step the training step's own table (step_noise_jax.table,
  the step's masks and samples, which also gives the step's gradient) yields num = R M and den = max(G2, 0) + Q_off;
  both are smoothed as exponential averages at Adam's second-moment rate (b2 = 0.999; bias correction cancels in the ratio); R is the power
  of two at or above max(num/den, R_0, 2) (so R changes only when the smoothed target crosses a power of two), clamped
  by memory; logged when R changes and every EVAL steps;
  "normE2" (2026-11-30): normE with G2 averaged signed and truncated after averaging (max(G2, 0) averaged step by
  step biases the denominator up and the target down);
  "normNa": normN's target averaged geometrically with the previous measurement's (the averaging guard). NOISELOG=1 makes the J<S>x<R> modes log the same measurement at doublings without changing S or R. All: R <- max(2, R M_K / Q_off) (mask-by-sample noise equal
  to the sample noise it accompanies; S cancels; normNd and normNe use their own targets, below), clamped to
  MAX_TABLE / max(N, S) and flagged when the table would exceed the job's memory. Start R = R_0. Logged per
  measurement: step, S, R, G2, M, Q, W, M_K, P_off, D_off, Q_off, gamma_off N, R M_K / Q_off, the moments-only
  intercept, A_hat = R (M - M_K), branch (1: the gradient set S), resolved, held; cost = sum of S R over steps plus
  N R per measurement.
Same start and data in every mode for a seed. Readout every EVAL steps: the exact MMD^2 to the data and to the truth
(training kernel) and the total-variation distance to the truth. Writes gap_to_exact/<problem>-<student>-<kernel>-
<mode>-seed<seed>[-N<N>].npz. N rows (default 5000; the option was added 2026-11-28,
so the S-knee can be read against gamma N at a second N).

Environment options (added 2026-11-29): SCHEDULE=cosine decays the learning rate from LR to 0 over STEPS (cosine; the
schedule check: is the gap at S = gamma N the constant-rate noise floor?), tag suffix -cos; DATA_SEED (default 16)
draws a different dataset of N rows (the tolerance: the spread of exact training across fresh datasets), tag suffix
-D<seed>. STEPS and LR (added 2026-11-29 for the S test; defaults 16 000 and 1e-3) set the budget and the rate, tag
suffixes -T<steps> and -lr<rate>. FORMAT=fp16 (added 2026-11-29, the numerics validation) computes the gradient of the sampled modes (J, rule,
gamma, final) with the reference step of the reruns, experiments.published_recipes.gpu_recipe.bandwidth_step with
low = "fp16" (flips, phases, cosines and the phase gradient in fp16, fp32 accumulation and statistics, the phase
gradient scaled per chunk; parameters, optimizer and targets fp64; run with XLA_FLAGS=--xla_allow_excess_precision=
false), on the same masks and samples as the fp64 run of the same seed; tag suffix -fp16. Students up to weight two.

    PYTHONPATH=. python -m experiments.precision_study.gap_to_exact PROBLEM STUDENT KERNEL MODE SEED [N]
"""

import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.precision_study.scan_p1 import X, data_r0, gamma_both, kernel, law, n, problem_data, student, wht
from experiments.precision_study.validate_split import noises, rule_update

jax.config.update("jax_enable_x64", os.environ.get("PRECISION") != "fp32")  # PRECISION=fp32: training, draws and scoring in fp32, so draws differ from the fp64 run of the same seed
HERE = Path(__file__).parent
STEPS, EVAL, LR, CHUNK, MAX_TABLE = 16000, 500, 1e-3, 256, 5e7
NORM = ("norm", "normN", "normG", "normD", "normV", "normNd", "normNe", "normNf", "normNa", "normNef", "normE", "normE2")


def gram_constant(rows, P):
    """Exact sampling rank C of the mask law P (P[0] = 0) on the rows, C + 1 = E[Var^2] / E[Cov^2], as bench.gram_constant."""
    N = len(rows)
    H = lambda f: np.asarray(wht(jnp.asarray(f), n))
    h = np.bincount((rows @ (1 << np.arange(n))).astype(np.int64), minlength=2**n) / N
    t = H(h)
    m = H(P * t)
    pairs = H(P) ** 2 @ (H(t**2) / 2**n) - 2.0 * h @ m**2 + (h @ m) ** 2
    return float(P @ (1.0 - t**2) ** 2 / pairs - 1.0)


def main() -> None:
    problem, name, spec, mode, seed = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    size = int(sys.argv[6]) if len(sys.argv) > 6 else 5000
    data_seed = int(os.environ.get("DATA_SEED", 16))
    cosine = os.environ.get("SCHEDULE") == "cosine"
    fp16 = os.environ.get("FORMAT") == "fp16"
    steps, lr = int(os.environ.get("STEPS", STEPS)), float(os.environ.get("LR", LR))
    data, truth, own = problem_data(problem, np.random.default_rng(data_seed), size)
    gens = student(name, own)
    m = len(gens)
    w, sample = kernel(spec)
    weights, G = jnp.asarray(w), jnp.asarray(gens)
    N = len(data)
    t = wht(jnp.asarray(np.bincount((data @ (2 ** np.arange(n))).astype(int), minlength=2**n) / N), n)
    t_truth = wht(jnp.asarray(truth), n)
    truth_j = jnp.asarray(truth)
    index = jnp.asarray((gens @ (2 ** np.arange(n))).astype(int))  # each generator's index among the 2^n states

    def exact_mmd(theta, target):
        return jnp.sum(weights * (wht(law(theta, G, False), n) - target) ** 2)

    def tvd(theta):
        return 0.5 * jnp.sum(jnp.abs(law(theta, G, False) - truth_j))

    if mode == "exact":
        def loss(theta, key):
            return exact_mmd(theta, t)
    elif mode.startswith("J") or mode in ("rule", "gamma", "final", *NORM):  # both sampled: J<S>x<R> (added 2026-11-28 for the joint check)
        cdf = jnp.asarray(np.cumsum(w))

        def joint(theta, key, S, R):
            km, kz = jax.random.split(key)
            a = jnp.searchsorted(cdf, jax.random.uniform(km, (R,)), side="right")
            F = jnp.mod(jnp.asarray(X)[a] @ G.T, 2.0)
            z = jax.random.bernoulli(kz, 0.5, (S, n)).astype(jnp.float64)
            C = 1.0 - 2.0 * jnp.mod(z @ G.T, 2.0)
            v = jnp.cos(C @ (2.0 * F * theta[None, :]).T)
            s1, s2 = v.sum(0), (v * v).sum(0)
            return jnp.mean((s1**2 - s2) / (S * (S - 1)) - 2.0 * t[a] * s1 / S)

        if mode in ("rule", "gamma", "final", *NORM):
            sizes = [4 if mode in ("norm", "normD", "normV") else N, max(2, int(round(data_r0(data, np.random.default_rng(40000 + seed), sample))))]
        elif mode == "JC":  # 2026-12-08, the N sweep: the guideline, S = N and R = max(2, ceil(C)) with C exact on the rows
            sizes = [N, max(2, int(np.ceil(gram_constant(data, w))))]
        else:
            sizes = [int(x) for x in mode[1:].split("x")]
        joint_grad = jax.jit(jax.grad(joint), static_argnums=(2, 3))
        R_start = sizes[1]
        if mode in ("normE", "normE2"):
            from experiments.precision_study.step_noise_jax import table as step_table

            X_j = jnp.asarray(X)
            sizes = [N, int(2 ** np.ceil(np.log2(max(R_start, 2))))]
            B2, e_num, e_den, e_g2, e_q = 0.999, 0.0, 0.0, 0.0, 0.0
        if fp16:
            from experiments.published_recipes import gpu_recipe

            weight = gens.sum(1)
            assert weight.max() <= 2, "the reference step takes gates of weight one or two"
            first = jnp.asarray(np.argmax(gens, 1))
            second = jnp.asarray(np.where(weight == 2, n - 1 - np.argmax(gens[:, ::-1], 1), -1))
            data_j, X_j = jnp.asarray(data), jnp.asarray(X)

            def joint_grad(theta, key, S, R):  # the same draws as joint(), the reference fp16 arithmetic
                km, kz = jax.random.split(key)
                a = jnp.searchsorted(cdf, jax.random.uniform(km, (R,)), side="right")
                masks = X_j[a]
                z = jax.random.bernoulli(kz, 0.5, (S, n)).astype(jnp.float64)
                return gpu_recipe.bandwidth_step(theta, z, lambda lo, size: masks[lo:lo + size], R, data_j, first,
                                                 second, "fp16")[1]
    elif mode.startswith("R"):
        R = int(mode[1:])
        cdf = jnp.asarray(np.cumsum(w))

        def loss(theta, key):
            a = jnp.searchsorted(cdf, jax.random.uniform(key, (R,)), side="right")
            mu = wht(law(theta, G, False), n)
            return jnp.mean((mu[a] - t[a]) ** 2)
    else:
        S = int(mode[1:])

        def chunk_sums(theta, z):
            C = 1.0 - 2.0 * jnp.mod(z @ G.T, 2.0)  # (chunk, m)
            f = jnp.zeros((z.shape[0], 2**n)).at[:, index].add(theta[None, :] * C)
            phase = (theta[None, :] * C).sum(1)[:, None] - wht(f, n)
            v = jnp.cos(phase)
            return v.sum(0), (v * v).sum(0)

        chunk_sums = jax.checkpoint(chunk_sums)

        def loss(theta, key):
            z = jax.random.bernoulli(key, 0.5, (S, n)).astype(jnp.float64).reshape(-1, max(d for d in range(1, CHUNK + 1) if S % d == 0), n)
            s1, s2 = jax.lax.map(lambda zc: chunk_sums(theta, zc), z)
            s1, s2 = s1.sum(0), s2.sum(0)
            return jnp.sum(weights * ((s1**2 - s2) / (S * (S - 1)) - 2.0 * t * s1 / S))

    if mode.startswith("J") or mode in ("rule", "gamma", "final", *NORM):
        grad = lambda th, key: joint_grad(th, key, sizes[0], sizes[1])
    else:
        grad = jax.jit(jax.grad(loss))
    score = jax.jit(lambda th: (exact_mmd(th, t), exact_mmd(th, t_truth), tvd(th)))
    theta = jnp.asarray(np.random.default_rng(1000 + seed).normal(0.0, 1.0 / np.sqrt(m), m))
    optimizer = optax.adam(optax.cosine_decay_schedule(lr, steps) if cosine else lr)
    state = optimizer.init(theta)
    key = jax.random.PRNGKey(seed)
    curve, log, cost, clock = [], [], 0, time.time()
    for step in range(steps + 1):
        if step % EVAL == 0:
            curve.append((step, *map(float, score(theta))))
        if step == steps:
            break
        fixed = mode.startswith("J") and os.environ.get("NOISELOG") == "1"
        if ((mode in NORM and mode not in ("normE", "normE2")) or fixed) and (step == 0 or step & (step - 1) == 0):
            S, R = sizes
            mrng = np.random.default_rng([seed, step])
            x = noises(np.asarray(theta), gens, data, sample(mrng, R), (mrng.random((N, n)) < 0.5).astype(np.float64))
            P_off = (R * x["P"] - x["P_W"]) / (R - 1)
            D_off = (R * x["D"] - x["D_W"]) / (R - 1)
            Q_off = (R * x["Q"] - x["W"]) / (R - 1)
            G2 = float(x["g"] @ x["g"]) - x["M"] - x["Q"]
            valid = np.isfinite(P_off * D_off * G2) and P_off > 0 and D_off > 0
            S_old = S
            if mode == "norm" and valid:
                S = max(S, 4, int(round(N * P_off / max(G2, D_off))))
            elif mode == "normG" and valid:
                S = max(4, int(round(N * P_off / D_off)))
            elif mode in ("normN", "normNd", "normNe", "normNf", "normNa", "normNef", "normE", "normE2"):
                S = N
            elif mode == "normV" and valid:
                S = max(4, int(round(N * min(1.0, D_off / G2)))) if G2 > D_off else N
            elif mode == "normD" and valid:
                S = max(S, 4, int(round(N * min(1.0, D_off / G2)))) if G2 > D_off else N
            if S * R > MAX_TABLE:  # memory: keep the old S
                S = S_old
            if mode == "normNd":
                r_target = R * x["M"] / x["D"] if x["D"] > 0 else np.nan
            elif mode in ("normNe", "normNef"):
                r_target = R * x["M"] / (max(G2, 0.0) + Q_off) if Q_off > 0 else np.nan
            else:
                r_target = R * x["M_K"] / Q_off if np.isfinite(x["M_K"] / Q_off) and x["M_K"] > 0 and Q_off > 0 else np.nan
            if not np.isfinite(r_target):
                r_target = np.nan
            if mode == "normNa" and np.isfinite(r_target):
                previous = [row[12] for row in log if np.isfinite(row[12])]
                r_target = float(np.sqrt(r_target * previous[-1])) if previous else r_target
            if mode in ("normNf", "normNef") and np.isfinite(r_target):
                r_target = max(r_target, R_start)
            if fixed:
                r_target = np.nan
            R_new = max(2, int(round(r_target))) if np.isfinite(r_target) else R
            held = max(N, S) * R_new > MAX_TABLE
            if held:  # memory: clamp to the largest table the job holds and flag it, not a cap in the rule
                R_new = max(2, int(MAX_TABLE // max(N, S)))
            sizes = [S, R_new]
            cost += 0 if fixed else N * R
            log.append((step, S, R, G2, x["M"], x["Q"], x["W"], x["M_K"], P_off, D_off, Q_off, x["gamma_off"] * N,
                        r_target, x["intercept"], R * (x["M"] - x["M_K"]), float(G2 > D_off),
                        float(G2 >= x["M"] + x["Q"] or x["M"] + x["Q"] <= D_off), held, x["D"]))
            print(f"  step {step}: S {S} R {R} -> {sizes[1]}" + (" (held)" if held else ""), flush=True)
        if mode in ("rule", "gamma", "final") and (step == 0 or step & (step - 1) == 0):
            S, R = sizes
            mrng = np.random.default_rng([seed, step])
            th = np.asarray(theta)
            if mode == "gamma":
                g_off = gamma_both(th, gens, data, mrng, sample, False)[1]
                S_g = max(4, int(round(g_off * N))) if np.isfinite(g_off) else S
                S = S_g if S_g * R <= MAX_TABLE else S  # memory: keep the old S
            extra = (np.nan, np.nan, np.nan)
            if mode == "final":
                x0 = noises(th, gens, data, sample(mrng, R), (mrng.random((S, n)) < 0.5).astype(np.float64))
                g_off = x0["gamma_off"]
                S_g = max(4, int(round(g_off * N))) if np.isfinite(g_off) and g_off > 0 else S
                S = S_g if S_g * R <= MAX_TABLE else S
            x = noises(th, gens, data, sample(mrng, R), (mrng.random((S, n)) < 0.5).astype(np.float64))
            finite = all(np.isfinite(x[k]) for k in ("M_K", "D_K", "D", "Q")) and x["D"] > 0
            S_new, R_new = rule_update(S, R, x) if finite else (S, R)
            if mode in ("gamma", "final", "norm"):
                S_new = S
            held = S_new * R_new > MAX_TABLE
            if mode == "rule":
                sizes = sizes if held else [S_new, R_new]
            else:  # keep the new S and hold R, as gap_to_exact_n.py
                sizes = [S, R if held else R_new]
            log.append((step, S, R, *(x[k] for k in ("M", "M_K", "W", "Q", "D", "D_W", "D_K")),
                        g_off if mode != "rule" else np.nan, held, *extra))
            print(f"  step {step}: S {S} R {R} -> {sizes[0]} {sizes[1]}" + (" (held: table too large)" if held else ""),
                  flush=True)
        if mode.startswith("J") or mode in ("rule", "gamma", "final", *NORM):
            cost += sizes[0] * sizes[1]
        key, sub = jax.random.split(key)
        if mode in ("normE", "normE2"):
            S, R = sizes
            km, kz = jax.random.split(sub)
            a = jnp.searchsorted(cdf, jax.random.uniform(km, (R,)), side="right")
            z = jax.random.bernoulli(kz, 0.5, (S, n)).astype(jnp.float64)
            g, M, Q, W, M_K = step_table(theta, G, X_j[a], z, t[a])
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
    out = HERE / "gap_to_exact"
    out.mkdir(exist_ok=True)
    curve = np.array(curve)
    tag = (f"{problem}-{name}-{spec}-{mode}-seed{seed}" + (f"-N{N}" if N != 5000 else "") + ("-cos" if cosine else "")
           + (f"-D{data_seed}" if data_seed != 16 else "") + ("-fp16" if fp16 else "")
           + (f"-T{steps}" if steps != STEPS else "") + (f"-lr{lr:g}" if lr != LR else "")
           + ("-fp32" if os.environ.get("PRECISION") == "fp32" else ""))
    np.savez(out / f"{tag}.npz", curve=curve, final_params=np.asarray(theta), seconds=time.time() - clock,
             rule_log=np.array(log), cost=cost, C=gram_constant(data, w))
    print(f"{problem}-{name}-{spec} {mode} seed {seed}: MMD^2 data {curve[-1, 1]:.5g}, truth {curve[-1, 2]:.5g}, "
          f"TVD {curve[-1, 3]:.4g}, {time.time() - clock:.0f} s", flush=True)


if __name__ == "__main__":
    main()
