"""The five 16-qubit datasets of the Stage-0 pilot, their models, starts and reference laws.

- 2D_ising: Armengol et al.'s 4x4 periodic Ising data at T = 3 (N = 5000), their circuit (local gates up to weight 4,
  in IQPopt's local_gates order) on the spin-symmetric input, bandwidths 0.6 and 1.3, Adam at a constant 1e-3, their
  initialize_from_data (init_scale 0.01, param_noise 0). True law: the exact Boltzmann law of their couplings.
- 8_blobs: their 8-blobs data (N = 5000), gates up to weight 6 on |0...0>, bandwidths 0.6 and 1.3, Adam 1e-3,
  initialize_from_data with init_scale 1e-4 and param_noise 1e-4. No true law: scored against the test set.
- teacher-N5000, teacher-N50000: the precision study's teacher (teacher.py, seed 1: every single-qubit generator, each
  pair with probability 2.5 ln n / n, angles uniform in [-pi/8, pi/8]) sampled exactly; the complete 2-local student
  from N(0, 1/m), the bodyness-2 Gaussian kernel, Adam 1e-3. The N = 5000 set is the first 5000 rows of the 50 000.
- curie_weiss: the conditional paper's C-IQP (TP), trial 55: 136 phases on the twisted-parity encoder (beta_scale
  0.46986, kappa 0.4) at beta 0.1, 0.7, 1.3, 1.95, pools of 1024 per beta (repeat 0), bodyness 2, 5, 7, batches of
  256, their cosine schedule over 2000 steps from N(0, 1) * 0.0758. Exact TVD on their F grid.

Targets are (conditions, rows, 16) binary arrays; laws are over the 2^16 states, little-endian (bit i of state k is
(k >> i) & 1), as iqp_cond.exact.probabilities returns them.

Run once locally (per-op-precision env, after prepare_curie_weiss.py) to write data/2D_ising_law.npy and
data/teacher.npz and check the conventions:
    PYTHONPATH=.:<per-op-precision>/src <per-op-precision>/.venv/bin/python -m experiments.precision_pilot.datasets
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import jax
import numpy as np

import iqp_cond as ciqp
from iqp_cond.exact import probabilities
from iqp_cond.operators import expected_bodyness_sigmas

HERE = Path(__file__).parent
DATA = HERE / "data"
PUBLISHED = HERE.parent / "published_recipes" / "data"
N_QUBITS = 16
TEACHER_SEED = 1
NAMES = ("2D_ising", "8_blobs", "teacher-N5000", "teacher-N50000", "curie_weiss")


@dataclass(frozen=True)
class Dataset:
    """What a pilot run needs about one dataset.

    ``reference`` is the law the exact metrics compare with, ``(conditions, 2^16)``: the true law, or for 8_blobs the
    test set's empirical law (``reference_is_true`` False, no TVD). ``fixed_steps`` marks a published schedule run
    for exactly ``max_steps`` (Curie-Weiss); the others stop by the rule, at most ``max_steps``. For Curie-Weiss,
    ``grid_model`` and ``grid_laws`` hold the encoder on the F grid and the true laws there.
    """

    name: str
    model: ciqp.ConditionalModel
    targets: np.ndarray
    validation: np.ndarray
    sigmas: tuple[float, ...]
    batch_size: int
    learning_rate: float
    final_learning_rate: float
    max_steps: int
    fixed_steps: bool
    initial_params: Callable[[int], np.ndarray]
    reference: np.ndarray
    reference_is_true: bool
    grid_model: ciqp.ConditionalModel | None = None
    grid_laws: np.ndarray | None = None


def local_gates(n: int, max_weight: int) -> list[tuple[int, ...]]:
    """IQPopt's local_gates order: weight 1, 2, ..., each in combinations order."""
    return [support for weight in range(1, max_weight + 1) for support in itertools.combinations(range(n), weight)]


def generators(gates: list[tuple[int, ...]], n: int) -> np.ndarray:
    rows = np.zeros((len(gates), n))
    for j, support in enumerate(gates):
        rows[j, list(support)] = 1.0
    return rows


def initialize_from_data(gates, data, scale, param_noise, seed):
    """IQPopt's initialize_from_data after np.random.seed(seed), as Armengol et al. call it."""
    np.random.seed(seed)
    covariance = np.cov((2 * data - 1).T)
    np.fill_diagonal(covariance, 0.0)
    max_cov = np.max(np.abs(covariance))
    means = np.mean(data, axis=0)
    params = []
    for support in gates:
        if len(support) == 1:
            params.append(np.arcsin(np.sqrt(means[support[0]])))
        elif len(support) == 2:
            params.append(covariance[support[0], support[1]] * scale * np.pi / max_cov)
        else:
            params.append(np.random.normal(0, param_noise))
    return np.array(params, dtype=np.float64)


def states(n: int = N_QUBITS) -> np.ndarray:
    """Every state's bits, little-endian rows."""
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.int8)


def empirical_law(rows: np.ndarray) -> np.ndarray:
    index = rows.astype(np.int64) @ (1 << np.arange(rows.shape[1]))
    return np.bincount(index, minlength=2 ** rows.shape[1]) / len(rows)


def ising_law() -> np.ndarray:
    """The exact law of Armengol et al.'s couplings (data_anchor/ising.py), reindexed little-endian."""
    import networkx as nx

    np.random.seed(666)
    graph = nx.grid_2d_graph(4, 4, periodic=True)
    couplings = nx.adjacency_matrix(graph).toarray() * np.random.rand(N_QUBITS, N_QUBITS) * 2
    spins = 2.0 * states() - 1.0
    energy = -np.einsum("ki,kj,ij->k", spins, spins, couplings) / 2.0
    weights = np.exp(-(energy - energy.min()) / 3.0)
    return weights / weights.sum()


def product_input(conditions: int = 1) -> ciqp.AngleEncoder:
    """|0...0>, the IQP input of the blobs model and the teacher."""
    return ciqp.AngleEncoder(np.zeros((conditions, 1, N_QUBITS)), axes=("Y" * N_QUBITS,))


def twisted_parity(betas, beta_scale: float, kappa: float) -> ciqp.TwistedParityEncoder:
    """Their schedule sin t = tanh(a beta^2), mu = kappa beta cos t (paper_experiments.twisted_parity_encoder)."""
    betas = np.asarray(betas, dtype=np.float64)
    angles = np.arcsin(np.tanh(beta_scale * betas**2))
    return ciqp.TwistedParityEncoder(angles, kappa * betas * np.cos(angles), n_qubits=N_QUBITS)


def _armengol(name: str, max_weight: int, spin_sym: bool, scale: float, noise: float) -> Dataset:
    train = np.load(PUBLISHED / f"{name}_train.npy").astype(np.float64)
    test = np.load(PUBLISHED / f"{name}_test.npy").astype(np.float64)
    gates = local_gates(N_QUBITS, max_weight)
    encoder = ciqp.SpinSymmetricEncoder(N_QUBITS) if spin_sym else product_input()
    reference = np.load(DATA / "2D_ising_law.npy") if name == "2D_ising" else empirical_law(test)
    return Dataset(
        name=name,
        model=ciqp.ConditionalModel(ciqp.Ansatz(generators(gates, N_QUBITS)), encoder),
        targets=train[None],
        validation=test[None],
        sigmas=(0.6, 1.3),
        batch_size=len(train),
        learning_rate=1e-3,
        final_learning_rate=1e-3,
        max_steps=10_000,
        fixed_steps=False,
        initial_params=lambda seed: initialize_from_data(gates, train, scale, noise, seed),
        reference=reference[None],
        reference_is_true=name == "2D_ising",
    )


def _teacher(n_rows: int) -> Dataset:
    with np.load(DATA / "teacher.npz") as saved:
        rows, law = saved["samples"][:n_rows], saved["law"]
    m = N_QUBITS * (N_QUBITS + 1) // 2
    return Dataset(
        name=f"teacher-N{n_rows}",
        model=ciqp.ConditionalModel(ciqp.Ansatz.complete(N_QUBITS), product_input()),
        targets=rows[None],
        validation=rows[None, :2],  # the trainer's validation is unused; two rows are its minimum
        sigmas=expected_bodyness_sigmas(N_QUBITS, (2,)),
        batch_size=n_rows,
        learning_rate=1e-3,
        final_learning_rate=1e-3,
        max_steps=10_000,
        fixed_steps=False,
        initial_params=lambda seed: np.random.default_rng(seed).normal(0.0, 1.0 / np.sqrt(m), m),
        reference=law[None],
        reference_is_true=True,
    )


def _curie_weiss() -> Dataset:
    saved = dict(np.load(DATA / "curie_weiss.npz"))
    scale, kappa = float(saved["beta_scale"]), float(saved["kappa"])
    pools = saved["pools"].astype(np.float64)
    learning_rate = float(saved["learning_rate"])
    return Dataset(
        name="curie_weiss",
        model=ciqp.ConditionalModel(ciqp.Ansatz.complete(N_QUBITS), twisted_parity(saved["train_betas"], scale, kappa)),
        targets=pools,
        validation=pools[:, :2],
        sigmas=expected_bodyness_sigmas(N_QUBITS, tuple(saved["expected_weights"])),
        batch_size=int(saved["batch_size"]),
        learning_rate=learning_rate,
        final_learning_rate=0.1 * learning_rate,
        max_steps=int(saved["steps"]),
        fixed_steps=True,
        initial_params=lambda seed: np.random.default_rng(seed).normal(0.0, 1.0, 136) * float(saved["init_scale"]),
        reference=saved["train_laws"],
        reference_is_true=True,
        grid_model=ciqp.ConditionalModel(
            ciqp.Ansatz.complete(N_QUBITS), twisted_parity(saved["grid_betas"], scale, kappa)
        ),
        grid_laws=saved["grid_laws"],
    )


@cache
def load(name: str) -> Dataset:
    if name == "2D_ising":
        return _armengol("2D_ising", 4, True, 0.01, 0.0)
    if name == "8_blobs":
        return _armengol("8_blobs", 6, False, 1e-4, 1e-4)
    if name.startswith("teacher-N"):
        return _teacher(int(name.removeprefix("teacher-N")))
    if name == "curie_weiss":
        return _curie_weiss()
    raise ValueError(f"unknown dataset {name!r}; expected one of {NAMES}")


def prepare() -> None:
    """Write the Ising law and the teacher's law and samples, and check the conventions."""
    from experiments.precision_study.teacher import teacher, teacher_samples

    DATA.mkdir(exist_ok=True)
    law = ising_law()
    np.save(DATA / "2D_ising_law.npy", law)
    train = np.load(PUBLISHED / "2D_ising_train.npy")
    print(f"2D_ising: TVD(train, law) {0.5 * np.abs(empirical_law(train) - law).sum():.3f}, "
          f"TVD(train, uniform) {0.5 * np.abs(empirical_law(train) - 2.0**-16).sum():.3f}")

    gens, angles = teacher(N_QUBITS, TEACHER_SEED)
    teacher_model = ciqp.ConditionalModel(ciqp.Ansatz(gens), product_input())
    teacher_law = np.asarray(probabilities(teacher_model, angles))[0]
    rows = teacher_samples(gens, angles, 50_000, key=jax.random.PRNGKey(10_000 + TEACHER_SEED))
    np.savez_compressed(DATA / "teacher.npz", generators=gens, angles=angles, law=teacher_law,
                        samples=rows.astype(np.int8))
    print(f"teacher: {len(gens)} generators, largest |angle| {np.abs(angles).max():.3f}, "
          f"TVD(50 000 rows, law) {0.5 * np.abs(empirical_law(rows) - teacher_law).sum():.3f}")

    saved = np.load(DATA / "curie_weiss.npz")
    cw = load("curie_weiss")
    ours = np.asarray(probabilities(cw.model, saved["check_params"]))
    gap = np.abs(ours - saved["check_probabilities"]).max()
    print(f"curie_weiss: largest |p_ours - p_theirs| at random phases {gap:.2e}")

    for name in ("2D_ising",):  # the blobs start is dominated by its weight-3+ noise
        data = load(name)
        q = np.asarray(probabilities(data.model, data.initial_params(0)))[0]
        spins = 2.0 * states() - 1.0
        mean = q @ spins
        model_corr = spins.T @ (q[:, None] * spins) - np.outer(mean, mean)
        data_corr = np.cov((2 * data.targets[0] - 1).T)
        off = ~np.eye(N_QUBITS, dtype=bool)
        agree = np.mean(np.sign(model_corr[off]) == np.sign(data_corr[off]))
        print(f"{name}: sign agreement of model and data pair covariances at the start {agree:.2f}")


if __name__ == "__main__":
    prepare()
