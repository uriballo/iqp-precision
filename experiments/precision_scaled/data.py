"""2D Ising lattices for the scaled precision check, in the style of Armengol et al.'s 4x4 dataset: an L x L periodic
lattice, couplings J = adjacency * U[0, 2) drawn as a full (not symmetrized) matrix, no field, T = 3, sampled by
checkerboard Metropolis. Their J cannot be rebuilt from their repository and their energy convention is not
documented, so each bond carries COUPLING_SCALE (J_ij + J_ji), with the scale fixed so that the exact 4 x 4 law
matches the mean spin correlation of their dataset (0.456); the same scale is used at every L. The model is Z2-symmetric, so each
sample is flipped globally with probability 1/2 (an exact symmetry) to remove the ordered phase's slow global flips.
Bits are 0/1 with spin s = 1 - 2 x.

    PYTHONPATH=.:<per-op-precision>/src python -m experiments.precision_scaled.data L [L ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DATA = HERE / "data"
TEMPERATURE, COUPLING_SEED, COUPLING_SCALE, N_TRAIN, N_TEST = 3.0, 666, 0.6194, 5000, 5000
CHAINS, BURN_IN, THIN = 1000, 3000, 20


def couplings(L: int) -> np.ndarray:  # noqa: N803 (lattice side)
    """Symmetric bond strengths K = COUPLING_SCALE (J + J^T) on the periodic L x L lattice, J = adjacency U[0, 2)."""
    n = L * L
    adjacency = np.zeros((n, n))
    for r in range(L):
        for c in range(L):
            i = r * L + c
            for j in (r * L + (c + 1) % L, ((r + 1) % L) * L + c):
                adjacency[i, j] = adjacency[j, i] = 1.0
    J = adjacency * np.random.default_rng(COUPLING_SEED).uniform(0, 2, (n, n))  # noqa: N806
    return COUPLING_SCALE * (J + J.T)


def energy(spins: np.ndarray, K: np.ndarray) -> np.ndarray:  # noqa: N803
    """E(s) = -1/2 sum_ij K_ij s_i s_j, i.e. -sum over bonds of (J_ij + J_ji) s_i s_j."""
    return -0.5 * np.einsum("bi,ij,bj->b", spins, K, spins)


def sample(L: int, count: int, seed: int) -> np.ndarray:  # noqa: N803
    """`count` samples (0/1 bits, rows) from CHAINS checkerboard-Metropolis chains."""
    rng = np.random.default_rng(seed)
    K = couplings(L)  # noqa: N806
    n = L * L
    colour = np.array([(i // L + i % L) % 2 for i in range(n)])
    spins = rng.choice([-1.0, 1.0], (CHAINS, n))
    out = []
    sweeps = BURN_IN + THIN * -(-count // CHAINS)
    for sweep in range(sweeps):
        for parity in (0, 1):
            sites = colour == parity
            field = spins @ K  # local field of every site (sites of one colour do not interact)
            delta = 2.0 * spins[:, sites] * field[:, sites]
            accept = rng.random(delta.shape) < np.exp(-np.clip(delta, 0, None) / TEMPERATURE)
            spins[:, sites] = np.where(accept, -spins[:, sites], spins[:, sites])
        if sweep >= BURN_IN and (sweep - BURN_IN) % THIN == 0:
            flip = rng.random(CHAINS) < 0.5
            out.append(np.where(flip[:, None], -spins, spins))
    rows = np.concatenate(out)[:count]
    return ((1 - rows) // 2).astype(np.int8)


def exact_law(L: int) -> np.ndarray:  # noqa: N803
    """The Boltzmann law over all 2^(L^2) states (L <= 4), indexed with bit i of the state for site i."""
    n = L * L
    states = ((np.arange(2**n)[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float64)
    weights = np.exp(-energy(1 - 2 * states, couplings(L)) / TEMPERATURE)
    return weights / weights.sum()


def prepare(L: int) -> None:  # noqa: N803
    DATA.mkdir(parents=True, exist_ok=True)
    rows = sample(L, N_TRAIN + N_TEST, seed=L)
    np.save(DATA / f"ising_L{L}_train.npy", rows[:N_TRAIN])
    np.save(DATA / f"ising_L{L}_test.npy", rows[N_TRAIN:])
    print(f"L = {L}: {len(rows)} samples, mean |magnetization| {np.abs((1 - 2 * rows).mean(1)).mean():.3f}", flush=True)


if __name__ == "__main__":
    for side in map(int, sys.argv[1:]):
        prepare(side)
