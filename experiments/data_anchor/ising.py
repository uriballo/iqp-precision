"""The 4x4 periodic Ising dataset of Recio-Armengol et al. and its exact law.

The data (``data/ising_4_4_T_3_{train,test}.csv``, 5000 and 50000 rows of
16 bits) come from XanaduAI/scaling-gqml (Apache-2.0),
``paper/datasets/ising/2d_random_lattice_dataset``.  Their generator draws the
couplings as ``adjacency * 2 * rand(16, 16)`` right after
``np.random.seed(666)``, and samples p(s) ~ exp(-H(s)/T) with
H(s) = -s^T J s / 2, T = 3, spins s = 2x - 1.  At 16 spins the law is exact
over all 2^16 states.

State ``k`` has bits ``(k >> (15 - i)) & 1`` for column ``i``, so the
Walsh--Hadamard transform of a law indexed by ``k`` gives its moments
<(-1)^{a.x}> indexed the same way.
"""

from pathlib import Path

import networkx as nx
import numpy as np

DATA = Path(__file__).parent / "data"
N_BITS, TEMPERATURE = 16, 3.0


def dataset(split: str) -> np.ndarray:
    """The published ``train`` or ``test`` rows, binary, ``(rows, 16)``."""
    return np.loadtxt(DATA / f"ising_4_4_T_3_{split}.csv", delimiter=",").astype(np.int8)


def states() -> np.ndarray:
    index = np.arange(2**N_BITS)
    return ((index[:, None] >> np.arange(N_BITS)[::-1]) & 1).astype(np.int8)


def couplings() -> np.ndarray:
    np.random.seed(666)
    graph = nx.grid_2d_graph(4, 4, periodic=True)
    return nx.adjacency_matrix(graph).toarray() * np.random.rand(N_BITS, N_BITS) * 2


def exact_law() -> np.ndarray:
    """p(state k) for every k."""
    spins = 2.0 * states() - 1.0
    energy = -np.einsum("ki,kj,ij->k", spins, spins, couplings()) / 2.0
    weights = np.exp(-(energy - energy.min()) / TEMPERATURE)
    return weights / weights.sum()


def walsh_hadamard(values: np.ndarray) -> np.ndarray:
    """Unnormalised transform along the last axis (length a power of two)."""
    out = np.array(values, dtype=np.result_type(values, np.float64))
    h = 1
    while h < out.shape[-1]:
        out = out.reshape(*out.shape[:-1], -1, 2, h)
        a, b = out[..., 0, :], out[..., 1, :]
        out = np.stack((a + b, a - b), axis=-2).reshape(*values.shape[:-1], -1)
        h *= 2
    return out


def moments(law: np.ndarray) -> np.ndarray:
    """<(-1)^{a.x}> for every mask a, from a law over the 2^16 states."""
    return walsh_hadamard(law)


def draw(law: np.ndarray, count: int, seed: int) -> np.ndarray:
    """``count`` exact samples from ``law``, binary rows."""
    rng = np.random.default_rng(seed)
    return states()[rng.choice(law.size, size=count, p=law)]
