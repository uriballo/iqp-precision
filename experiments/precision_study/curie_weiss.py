"""Curie-Weiss data at any size: p(s) proportional to exp(beta M^2 / (2 n)), spins s_i = 1 - 2 x_i, M = sum_i s_i,
critical at beta = 1. The law depends on x only through the number of ones u, so exact samples draw u from its
one-dimensional law and place the ones uniformly, and a parity moment t_a = E[(-1)^(a.x)] depends only on k = |a|.
"""

import numpy as np
from scipy.special import gammaln, logsumexp


def _log_weights(n: int, beta: float) -> np.ndarray:
    """Log-probability of u ones, u = 0..n."""
    u = np.arange(n + 1)
    log_binom = gammaln(n + 1) - gammaln(u + 1) - gammaln(n - u + 1)
    log_w = log_binom + beta * (n - 2 * u) ** 2 / (2 * n)
    return log_w - logsumexp(log_w)


def sample(n: int, beta: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """`size` exact samples as a (size, n) array of 0/1."""
    ones = rng.choice(n + 1, size=size, p=np.exp(_log_weights(n, beta)))
    keys = rng.random((size, n))
    ranks = np.argsort(np.argsort(keys, axis=1), axis=1)
    return (ranks < ones[:, None]).astype(np.float64)


def moments(n: int, beta: float, max_weight: int | None = None) -> np.ndarray:
    """t[k] = E[(-1)^(a.x)] for masks of weight k through max_weight (default n).

    Given u ones, the k qubits of a hold j ones with hypergeometric probability C(u, j) C(n - u, k - j) / C(n, k), and
    the parity is (-1)^j.
    """
    log_pu = _log_weights(n, beta)
    lg = lambda a: gammaln(np.asarray(a, dtype=np.float64) + 1)  # noqa: E731
    t = np.empty((n if max_weight is None else max_weight) + 1)
    u = np.arange(n + 1)[:, None]
    for k in range(len(t)):
        j = np.arange(k + 1)[None, :]
        valid = (j <= u) & (k - j <= n - u)
        log_h = np.where(valid, lg(u) - lg(j) - lg(np.maximum(u - j, 0)) + lg(n - u) - lg(np.maximum(k - j, 0))
                         - lg(np.maximum(n - u - k + j, 0)) - (lg(n) - lg(k) - lg(n - k)), -np.inf)
        t[k] = np.sum(np.exp(log_pu[:, None] + log_h) * (-1.0) ** j)
    return t


def m2(n: int, beta: float) -> float:
    """E[m^2] with m = M / n."""
    u = np.arange(n + 1)
    return float(np.exp(_log_weights(n, beta)) @ ((n - 2 * u) / n) ** 2)
