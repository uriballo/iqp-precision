"""Random-bond Ising chain (2026-12-05): n spins on an open line, p(s) ~ exp(beta sum_i J_i s_i s_(i+1)), no field,
couplings J_i of random sign and magnitude uniform on [0.5, 1.5] drawn with default_rng(COUPLING_SEED). beta sets the
correlation length to n/4, the typical gap between the bits of a weight-4 mask: mean_i ln|t_i| = -4/n (beta 1.2 at
16 qubits, 2.4 at 128), so the data keep the same distance from uniform under the Gaussian kernel at every size. The bonds
b_i = s_i s_(i+1) are independent with mean t_i = tanh(beta J_i), so exact samples follow the line from a uniform first
spin, and a parity moment has the closed form: zero for odd |a|, else the product of t_i over the bonds i with an odd
number of mask bits at or before i. Bit x_i = (1 - s_i) / 2.
"""

import numpy as np
from scipy.optimize import brentq

COUPLING_SEED = 0


def bonds(n: int) -> np.ndarray:
    """t_i = tanh(beta J_i) for the n - 1 bonds."""
    rng = np.random.default_rng(COUPLING_SEED)
    sign, size = rng.choice((-1.0, 1.0), n - 1), rng.uniform(0.5, 1.5, n - 1)
    beta = brentq(lambda b: np.mean(np.log(np.tanh(b * size))) + 4 / n, 1e-3, 50)
    return np.tanh(beta * sign * size)


def sample(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """`size` exact samples as a (size, n) array of 0/1."""
    flips = rng.random((size, n - 1)) < (1 - bonds(n)) / 2  # bond b_i = -1
    first = rng.integers(0, 2, (size, 1))
    return np.concatenate([first, first ^ np.cumsum(flips, 1) % 2], 1).astype(np.float64)


def moments(a, t, xp=np):
    """Parity moments E[(-1)^(a.x)] of masks a (rows), t = bonds(n); xp = np or jax.numpy."""
    covered = xp.mod(xp.cumsum(a, 1)[:, :-1], 2) == 1
    return xp.where(xp.mod(a.sum(1), 2) == 0, xp.prod(xp.where(covered, t, 1.0), 1), 0.0)


def law(n: int) -> np.ndarray:
    """Probabilities of all 2^n bit strings (bit i of the index is qubit i), for small n."""
    s = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
    w = np.exp(np.arctanh(bonds(n)) @ (s[:, :-1] * s[:, 1:]).T)
    return w / w.sum()
