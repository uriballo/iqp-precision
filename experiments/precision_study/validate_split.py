"""Validation of the data-anchored rule for S and R (2026-11-28; split-half
reformulation). At fixed parameters (refit checkpoints, scan_refit/), from one
step's own table of R masks by S samples (the unbiased pair estimator per mask, L_a = (s1^2 - s2)/(S(S-1)) - 2 t_a s1/S):
- mask noise  M = sum_a |g_a - g|^2 / (R(R-1)), g_a = grad L_a, g = mean_a g_a (all mask half-splits, closed form);
- sample noise Q = (S-1)/S sum_j |g_(-j) - mean g_(-j)|^2, the leave-one-sample-out jackknife (closed form);
- data noise  D = Var_n(d_n)/N, d_n = sum_a chi_a(x_n) dg/dt_a, dg/dt_a = -2 G1_a/(S R) (the gradient is linear in t).
Checks: (1) at (S, R) = (512, 256), M, Q and D against the variance of the step's gradient over REDRAWS redraws of the
masks (samples fixed), of the samples (masks fixed) and of the data (N fresh rows from the truth law, or bootstrap rows
without a truth); (2) the rule's fixed point at fixed parameters: S <- S Q/D, R <- R M/D from S = N and R = 256 until
both change by less than 1% (at most 30 iterations, stopped if S R > 5e8; the median of the last 10 iterates is
reported, the whole path saved), against gamma_off N and R* from four pooled tables at 2S (scan_p1's estimator). Writes
validate_split/<case>.npz.

    PYTHONPATH=. python -m experiments.precision_study.validate_split PROBLEM STUDENT KERNEL
"""

import sys
from pathlib import Path

import numpy as np

from experiments.precision_study.scan_p1 import gamma_both, kernel, n, pooled, problem_data, student
from experiments.precision_study.step_table import values

HERE = Path(__file__).parent
POINTS, REDRAWS, S0, R0_CHECK, ITERATIONS = (0, 4, 7, 9), 50, 512, 256, 30


def noises(theta, gens, data, masks, z, spin=False):
    """The step's noises from one table: masks (R, n), samples z (S, n), data rows (N, n). Returns a dict with M, Q, D
    and the gradient g, and (added 2026-11-28, the estimator for the candidate rule) W, the mean per-mask sample
    noise (each mask's own leave-one-sample-out jackknife), M_K = (W - Q)/(R - 1), the mask-by-sample (kernel) part
    of M, and on the data side D_W, the mean per-mask data noise, and D_K = (D_W - D)/(R - 1)."""
    S, R = len(z), len(masks)
    v, s, C, F = values(theta, gens, masks, z, spin)  # v, s: (S, R); C: (S, m); F: (R, m)
    chi = 1.0 - 2.0 * np.mod(data @ masks.T, 2.0)  # (N, R)
    N = len(data)
    t = chi.mean(0)
    s1 = v.sum(0)
    G1 = (s.T @ C) * F  # sum_z grad v_za, (R, m)
    G2 = ((2.0 * v * s).T @ C) * F
    ga = (2.0 * s1[:, None] * G1 - G2) / (S * (S - 1)) - 2.0 * (t / S)[:, None] * G1
    g = ga.mean(0)
    M = ((ga - g) ** 2).sum() / (R * (R - 1))
    K1, K2 = S - 1, (S - 1) * (S - 2)
    coef = (-2.0 * s1[None, :] + 4.0 * v) / K2 + 2.0 * t[None, :] / K1  # (S, R)
    sc = s * coef
    delta = (-(2.0 / K2) * (v @ G1) + C * (sc @ F)) / R  # j-dependent part of g_(-j), (S, m)
    Q = (S - 1) / S * ((delta - delta.mean(0)) ** 2).sum()
    # per mask: delta_ja = -(2/K2) v_ja G1_a + sc_ja (C_j * F_a); its squared norm and its mean over j, in closed form
    sq = ((4.0 / K2**2) * v**2 * (G1**2).sum(1)[None, :] - (4.0 / K2) * v * sc * (C @ (F * G1).T)
          + sc**2 * F.sum(1)[None, :])
    dbar = (-(2.0 / K2) * s1[:, None] * G1 + (sc.T @ C) * F) / S  # (R, m)
    W = (S - 1) / (S * R) * (sq.sum() - S * (dbar**2).sum())
    u = -2.0 * G1 / S  # dg_a/dt_a, (R, m)
    d = chi @ (u / R)  # (N, m)
    D = d.var(0, ddof=1).sum() / N
    D_W = ((1.0 - t**2) * (u**2).sum(1)).sum() / (R * (N - 1))
    # moments-only sample noise at the plug-in Jacobian u (added 2026-11-29): e_j = sum_a v_ja u_a / R; P its
    # variance over samples / S, P_W the same-mask part times R. gamma_off and the intercept B/sigma_1^2 (S
    # cancels) use only distinct mask pairs: R P - P_W and R D - D_W.
    e = v @ (u / R)
    P = e.var(0, ddof=1).sum() / S
    P_W = (v.var(0, ddof=1) * (u**2).sum(1)).sum() / (R * S)
    M_K = (W - Q) / (R - 1)
    return dict(M=M, Q=Q, D=D, g=g, W=W, M_K=M_K, D_W=D_W, D_K=(D_W - D) / (R - 1), P=P, P_W=P_W,
                gamma_off=(S / N) * (R * P - P_W) / (R * D - D_W), intercept=R * (R - 1) * M_K / (R * P - P_W))


def rule_update(S, R, x):
    """The candidate rule (2026-11-28): R <- R (M_K + D_K)/D, fixed point the kernel intercept B/sigma_1^2 at
    S = gamma N; S <- S [(Q + D_K)/(D + M_K)]^(1/2), fixed point gamma N (exponent 1/2, the pair estimator's order).
    Floors R >= 2 and S >= 4, the estimator's definitional minima."""
    R_new = max(2, int(round(R * (x["M_K"] + x["D_K"]) / x["D"])))
    S_new = max(4, int(round(S * np.sqrt((x["Q"] + x["D_K"]) / (x["D"] + x["M_K"])))))
    return S_new, R_new

def main() -> None:
    problem, name, spec = sys.argv[1], sys.argv[2], sys.argv[3]
    data, truth, own = problem_data(problem, np.random.default_rng(16), 5000)
    N = len(data)
    gens = student(name, own)
    _, sample = kernel(spec)
    kept = np.load(HERE / "scan_refit" / f"{problem}-{name}-{spec}-seed0.npz")
    out = HERE / "validate_split"
    out.mkdir(exist_ok=True)
    rows = []
    for point in POINTS:
        theta = kept["kept"][int(kept["best"]), point]
        rng = np.random.default_rng(100 + point)
        masks = sample(rng, R0_CHECK)
        z = (rng.random((S0, n)) < 0.5).astype(np.float64)
        x = noises(theta, gens, data, masks, z)
        M, Q, D = x["M"], x["Q"], x["D"]
        g_masks = [noises(theta, gens, data, sample(rng, R0_CHECK), z)["g"] for _ in range(REDRAWS)]
        g_samples = [noises(theta, gens, data, masks, (rng.random((S0, n)) < 0.5).astype(np.float64))["g"]
                     for _ in range(REDRAWS)]
        if truth is not None:
            states = np.array([[(k >> i) & 1 for i in range(n)] for k in range(2**n)], dtype=np.float64)
            fresh = lambda: states[rng.choice(2**n, size=N, p=truth)]
        else:
            fresh = lambda: data[rng.integers(0, N, N)]
        g_data = [noises(theta, gens, fresh(), masks, z)["g"] for _ in range(REDRAWS)]
        emp = [np.var(np.array(x), axis=0, ddof=1).sum() for x in (g_masks, g_samples, g_data)]
        S, R, path = N, 256, []
        for _ in range(ITERATIONS):
            x = noises(theta, gens, data, sample(rng, R), (rng.random((S, n)) < 0.5).astype(np.float64))
            m_, q_, d_ = x["M"], x["Q"], x["D"]
            path.append((S, R, m_, q_, d_))
            S_new = int(np.clip(round(S * q_ / d_), 4, None))
            R_new = int(np.clip(round(R * m_ / d_), 2, None))
            if S_new * R_new > 5e8:  # memory: stop and report the last size 
                break
            done = abs(S_new - S) < 0.01 * S and abs(R_new - R) < 0.01 * R
            S, R = S_new, R_new
            if done:
                break
        tail = np.array(path[-10:])
        S, R = int(np.median(tail[:, 0])), int(np.median(tail[:, 1]))  # the iteration redraws its table each time
        _, g_off = gamma_both(theta, gens, data, rng, sample, False)
        S_ref = int(np.clip(round(g_off * N), 64, N)) if np.isfinite(g_off) else 64
        (A, s1, B), se = pooled(theta, gens, data, S_ref, rng, sample, False)
        R_ref = (A * S_ref + B) / s1 if s1 > 0 else np.inf
        rows.append((point, M, Q, D, *emp, S, R, S_ref, R_ref, s1 / se[1], g_off, len(path)))
        np.save(out / f"{problem}-{name}-{spec}-path{point}.npy", np.array(path))
        print(f"{problem}-{name}-{spec} point {point}: M/emp {M / emp[0]:.2f}, Q/emp {Q / emp[1]:.2f}, D/emp "
              f"{D / emp[2]:.2f}; rule S {S} R {R} against gamma N {S_ref} R* {R_ref:.4g} (t {s1 / se[1]:.1f})",
              flush=True)
        np.savez(out / f"{problem}-{name}-{spec}.npz", rows=np.array(rows))


if __name__ == "__main__":
    main()
