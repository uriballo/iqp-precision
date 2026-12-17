"""Hamming-ball data at any size (2026-12-05), the iqp-boost benchmark (src/datasets/hamming_balls.py): K centres drawn
uniformly from {0, 1}^n with default_rng(pattern seed), each sample a uniformly chosen centre with every bit flipped
independently with probability p. A parity moment has the closed form t_a = (1 - 2p)^|a| mean_k (-1)^(a.c_k).
"""

import numpy as np

K, P, PATTERN_SEED = 4, 0.08, 0  # the boosting paper's configs (configs/datasets/hamming_balls/*_K4_p008*)


def centres(n: int) -> np.ndarray:
    return np.random.default_rng(PATTERN_SEED).integers(0, 2, size=(K, n), dtype=np.int8).astype(np.float64)  # as iqp-boost


def sample(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """`size` exact samples as a (size, n) array of 0/1."""
    c = centres(n)
    return np.abs(c[rng.integers(0, K, size=size)] - (rng.random((size, n)) < P))


def law(n: int) -> np.ndarray:
    """Probabilities of all 2^n bit strings (bit i of the index is qubit i), for small n."""
    x = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    d = (x[:, None, :] != centres(n)[None]).sum(2)
    return (P**d * (1 - P) ** (n - d)).mean(1)
