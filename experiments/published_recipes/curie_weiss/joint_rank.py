"""Sampling rank of the joint kernel over (condition, bandwidth) cells, and the observable splits it implies (2026-12-05).

The conditional loss sum_c w_c sum_b v_b MMD_{c,b}^2 is one MMD over (condition, bit string) with kernel
1[c = c'] (w_c / q_c^2) sum_b v_b K_b (uniform conditions: a constant). Centred within each condition, its Gram matrix is
block-diagonal. Under the proportional sampler (cell s = (c, b) with probability pi_s = w_c v_b, then a ~ P_b), one
observable is the vector z = chi~_a on block c and zero elsewhere, and C_joint + 1 = E|z|^4 / |E z z^T|_F^2:

    E|z|^4         = sum_s pi_s N_c^2 E_{a~P_b}[Var_c(chi_a)^2]
    |E z z^T|_F^2  = sum_c N_c^2 sum_{b,b'} pi_{c,b} pi_{c,b'} E_{a~P_b, a'~P_b'}[Cov_c(chi_a, chi_a')^2]

per cell, C_s + 1 = E[Var^2] / E[Cov^2] on its own (the library's sampling rank). Expectations over observables use
MASKS draws per bandwidth (off-diagonal pairs within one draw set). Splits of a step's observables over cells, as the
expected count per cell per step: per-cell C with one cell per step (the published code), the shared maximum, the
published counts, every cell at its own C, C_joint split proportionally, and C_joint split by the data-only Neyman proxy
R_s ~ pi_s sqrt(E_a[t_a^2]) (t_a the condition's data moment; assumes initial model moments near zero and equal Jacobian
scales across cells).

    PYTHONPATH=$LIB:. python -m experiments.published_recipes.curie_weiss.joint_rank [N ...]
"""

import json
import sys
from pathlib import Path

import numpy as np


MASKS = 4096
HERE = Path(__file__).parent


def nonidentity_mass(n, sigmas):
    """m_b = 1 - (1 - p_b)^n: the loss weights bandwidth b's nonidentity observables by m_b (identity terms cancel)."""
    return np.array([1 - (1 - (1 - np.exp(-1 / (2 * s**2))) / 2) ** n for s in sigmas])


def masks(rng, n, sigma, count):
    p = (1 - np.exp(-1 / (2 * sigma**2))) / 2
    out = np.zeros((0, n), np.float32)
    while len(out) < count:
        a = (rng.random((2 * count, n)) < p).astype(np.float32)
        out = np.concatenate([out, a[a.sum(1) > 0]])
    return out[:count]


def joint_rank(data, sigmas, seed, pi=None):
    """(C per cell, C_joint, E[t_a^2] per cell) for data of shape conditions x N x n; pi the cells' law (uniform)."""
    M, N, n = data.shape
    B = len(sigmas)
    pi = np.full((M, B), 1.0 / (M * B)) if pi is None else pi
    rng = np.random.default_rng(seed)
    draws = [masks(rng, n, s, MASKS) for s in sigmas]
    num, t2, cov2 = np.zeros((M, B)), np.zeros((M, B)), np.zeros((M, B, B))
    for c in range(M):
        X = [1 - 2 * np.mod(data[c].astype(np.float32) @ a.T, 2) for a in draws]  # N x MASKS parities per bandwidth
        t = [x.mean(0) for x in X]
        Xc = [x - m for x, m in zip(X, t)]
        for b in range(B):
            num[c, b] = np.mean((Xc[b] ** 2).mean(0) ** 2)
            t2[c, b] = np.mean(t[b] ** 2)
            for b2 in range(B):
                K2 = ((Xc[b].T @ Xc[b2]) / N) ** 2
                cov2[c, b, b2] = (K2.sum() - np.trace(K2)) / (MASKS * (MASKS - 1)) if b == b2 else K2.mean()
    C_cell = num / np.einsum("cbb->cb", cov2) - 1
    w = pi * nonidentity_mass(n, sigmas)  # the cells' weights in the loss; observables are still drawn with law pi
    C_joint = np.sum(w**2 / pi * num) / np.sum(np.einsum("cb,cd,cbd->c", w, w, cov2)) - 1
    return C_cell, float(C_joint), t2


def variance_terms(data, sigmas, rng, n_draws=512):
    """E_a[Var(chi_a)^2] per (condition, bandwidth) cell from n_draws drawn observables: the only sampled part of C."""
    M, N, n = data.shape
    num = np.zeros((M, len(sigmas)))
    for c in range(M):
        rows = data[c].astype(np.float64)
        for b, s in enumerate(sigmas):
            t = (1 - 2 * np.mod(rows @ masks(rng, n, s, n_draws).T.astype(np.float64), 2)).mean(0)
            num[c, b] = np.mean((1 - t**2) ** 2)
    return num


def pair_terms(data, sigmas, pi, block=4096):
    """Closed-form pair terms, as iqp_cond.guidelines._drawn_constant: E[Cov^2] per cell, ||H K_b H||_F^2 / N^2 with K_b
    the kernel of the nonidentity law on the rows, and per condition ||H (sum_b pi_cb m_b K_b) H||_F^2 (unnormalised), m_b the nonidentity mass."""
    from iqp_cond.operators import mmd_operator_probability

    M, N, n = data.shape
    B = len(sigmas)
    p = [float(mmd_operator_probability(s)) for s in sigmas]
    ident = [(1 - q) ** n for q in p]
    own, mix = np.zeros((M, B)), np.zeros(M)
    for c in range(M):
        rows = data[c].astype(np.float64)
        w = [rows * np.log1p(-2 * q) for q in p]  # the kernel is the product of (1 - 2p) over differing bits
        sums, squares = np.zeros((B + 1, N)), np.zeros(B + 1)
        for lo in range(0, N, block):
            x = slice(lo, lo + block)
            grams = [(np.exp(w[b][x].sum(1)[:, None] + w[b].sum(1)[None, :] - 2 * w[b][x] @ rows.T) - ident[b]) / (1 - ident[b])
                     for b in range(B)]
            grams.append(sum(pi[c, b] * (1 - ident[b]) * g for b, g in enumerate(grams)))
            for k, g in enumerate(grams):
                sums[k, x] = g.sum(1)
                squares[k] += np.sum(g**2)
        centred = squares - 2 / N * np.sum(sums**2, 1) + sums.sum(1) ** 2 / N**2
        own[c], mix[c] = centred[:B] / N**2, centred[B]
    return own, mix


def joint_rank_exact(data, sigmas, seed, n_draws=512, pi=None):
    """(C per cell, C_joint) with the pair terms in closed form; only E[Var^2], a mean of numbers in [0, 1], is drawn."""
    M, N, _ = data.shape
    pi = np.full((M, len(sigmas)), 1.0 / (M * len(sigmas))) if pi is None else pi
    num = variance_terms(data, sigmas, np.random.default_rng(seed), n_draws)
    own, mix = pair_terms(data, sigmas, pi)
    w = pi * nonidentity_mass(data.shape[2], sigmas)
    return num / own - 1, float(np.sum(w**2 / pi * num) * N**2 / np.sum(mix) - 1)


def main(sizes):
    from iqp_cond.operators import expected_mean_weight_sigmas

    from .scaling import ALL_BETAS, pools

    rows = []
    for n in sizes:
        data = pools(n, 0)  # conditions x N x n, seed 0 of their pools
        M, N = data.shape[:2]
        sigmas = expected_mean_weight_sigmas(n, (2.0, 4.0))
        B = len(sigmas)
        pi = np.full((M, B), 1.0 / (M * B))
        C_cell, C_joint, t2 = joint_rank(data, sigmas, n, pi)
        R_cell = np.maximum(2, np.ceil(C_cell))
        theirs = json.loads((HERE / f"runs/scaling/theirs/n{n}-s100.json").read_text())
        lib = np.array(json.loads(theirs["sampling_ranks"]) if isinstance(theirs["sampling_ranks"], str) else theirs["sampling_ranks"])
        R_theirs = np.array(theirs["observables"]).max()
        total = np.ceil(C_joint)
        proxy = pi * np.sqrt(t2)
        splits = {
            "per-cell C, one cell per step": R_cell / (M * B),
            "shared max, one cell per step": np.full((M, B), R_cell.max() / (M * B)),
            "published, one cell per step": np.full((M, B), R_theirs / (M * B)),
            "every cell at its own C": R_cell,
            "C_joint, proportional": total * pi,
            "C_joint, data-only Neyman": total * proxy / proxy.sum(),
        }
        print(f"\nn = {n}: C per cell (rows beta {ALL_BETAS}, cols weight 2, 4)\n{np.round(C_cell).astype(int).tolist()}"
              f"\n  library {np.round(lib).astype(int).tolist()}\n  C_joint {C_joint:.1f};  E[t^2] per cell {np.round(t2, 3).tolist()}")
        print(f"  {'expected observables per cell per step':44s}  beta 1.2 (w2, w4)   beta 1.4 (w2, w4)   per step")
        for name, E in splits.items():
            print(f"  {name:44s}  {E[2, 0]:7.1f} {E[2, 1]:7.1f}   {E[3, 0]:7.1f} {E[3, 1]:7.1f}   {E.sum():8.0f}")
        rows.append(dict(n=n, C_cell=C_cell.tolist(), library=lib.tolist(), C_joint=float(C_joint), t2=t2.tolist(),
                         splits={k: v.tolist() for k, v in splits.items()}))
    out = HERE / "runs/joint_rank.json"
    out.write_text(json.dumps(dict(masks=MASKS, pool_seed=0, betas=ALL_BETAS, rows=rows), indent=1) + "\n")


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or [64, 128, 256, 512, 1024, 2048])
