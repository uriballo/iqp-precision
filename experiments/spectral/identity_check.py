"""The Gram identity of DERIVATION.md on a case small enough to enumerate (seconds on a CPU, numpy only).

d = 4 and 4 sites (all 256 characters), complete-graph heat kernel, rows from the 4-site clock ring at T = 0.7: K from
the characters equals r^Hamming; C and C_re by enumeration equal potts.gram_rank; the Gram-matrix error of R drawn
characters, E||H(K_R - K)H||_F^2 / ||HKH||_F^2, is C / R for the complex Gram matrix and C_re / R for its real part
(Monte Carlo over draws).

    python -m experiments.spectral.identity_check
"""

import itertools

import numpy as np

from experiments.spectral import potts


def ring_rows(d, n, T, N, rng):
    states = np.array(list(itertools.product(range(d), repeat=n)))
    energy = -np.cos(2 * np.pi * (states - np.roll(states, 1, 1)) / d).sum(1)
    p = np.exp(-energy / T)
    return states[rng.choice(len(states), N, p=p / p.sum())]


def gram_identity():
    d, n, N, weight = 4, 4, 300, 1.0
    rows = ring_rows(d, n, 0.7, N, np.random.default_rng(1))
    law, _ = potts.site_law(weight, n, d)
    chars = np.array(list(itertools.product(range(d), repeat=n)))
    P = np.prod(law[chars], 1)
    X = np.exp(2j * np.pi * ((chars @ rows.T) % d) / d)  # (characters, rows)
    K = np.einsum("k,kx,ky->xy", P, X, X.conj())
    r = law[0] - (1 - law[0]) / (d - 1)
    hamming = (rows[:, None, :] != rows[None, :, :]).sum(2)
    H = np.eye(N) - 1 / N
    HKH = H @ K.real @ H
    pair = np.sum(HKH**2)
    G = X @ H  # centred features g_k, (characters, rows)
    complex_err = np.array([np.sum(np.abs(g) ** 2) ** 2 for g in G])  # ||g g^*||_F^2 = |g|^4
    real_err = np.array([(np.sum(np.abs(g) ** 2) ** 2 + np.abs(np.sum(g * g)) ** 2) / 2 for g in G])  # ||Re g g^*||^2
    C, C_re = P @ complex_err / pair - 1, P @ real_err / pair - 1
    est = np.array([potts.gram_rank(rows, weight, seed=s, n_draws=20_000, d=d) for s in range(4)]).mean(0)
    print(f"d {d}, {n} sites, N {N}: max |Im K| {np.abs(K.imag).max():.1e}, max |K - r^Hamming| "
          f"{np.abs(K.real - r**hamming).max():.1e}")
    print(f"   enumerated C {C:.3f}, C_re {C_re:.3f}; gram_rank (4 x 20000 draws) {est[0]:.3f}, {est[1]:.3f}")
    rng = np.random.default_rng(2)
    print("   R, relative Gram error: complex (MC, C/R), real part (MC, C_re/R)")
    for R in (4, 16, 64):
        errs = []
        for _ in range(4000):
            idx = rng.choice(len(chars), R, p=P)
            KR = G[idx].T @ G[idx].conj() / R  # H K_R H, complex
            errs.append((np.sum(np.abs(KR - HKH) ** 2) / pair, np.sum((KR.real - HKH) ** 2) / pair))
        errs = np.array(errs).mean(0)
        print(f"   {R:3d}  {errs[0]:.4f} ({C / R:.4f})   {errs[1]:.4f} ({C_re / R:.4f})")


if __name__ == "__main__":
    gram_identity()
