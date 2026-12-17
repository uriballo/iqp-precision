"""Hopfield Boltzmann data (2026-12-05), the boosting paper's second target (iqp-boost src/datasets/hopfield.py, its
HPO configs configs/hpo/hopfield/*): P patterns xi drawn uniformly from {-1, +1}^n with default_rng(PATTERN_SEED),
Hebbian couplings J = sum_mu xi xi^T / n with zero diagonal, p(s) ~ exp(BETA s^T J s / 2), spins s = 2x - 1. Exact
law and samples for n <= 20.
"""

import numpy as np

P, BETA, PATTERN_SEED = 2, 1.5, 42  # the study hopfield_20q_p2_b15 (the paper's smoother two-pattern target)


def couplings(n: int) -> np.ndarray:
    xi = np.random.default_rng(PATTERN_SEED).choice([-1.0, 1.0], size=(P, n))
    J = xi.T @ xi / n
    np.fill_diagonal(J, 0.0)
    return J


def law(n: int) -> np.ndarray:
    """Probabilities of all 2^n bit strings (bit i of the index is qubit i)."""
    s = 2.0 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) - 1.0
    e = BETA * 0.5 * ((s @ couplings(n)) * s).sum(1)
    w = np.exp(e - e.max())
    return w / w.sum()


def sample(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """`size` exact samples as a (size, n) array of 0/1."""
    idx = rng.choice(2**n, size=size, p=law(n))
    return ((idx[:, None] >> np.arange(n)) & 1).astype(np.float64)
