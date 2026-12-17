"""Exact MMD of a 16-qubit batch2.py model (no Monte Carlo), by Walsh-Hadamard transforms over all 2^n strings.

The model's moments <Z_a> for every mask a: phases phi_x = sum_j theta_j (-1)^(g_j . x), amplitudes
<y|psi> = D^-1 sum_x (-1)^(x . y) e^(i phi_x) (IqpSimulator's circuit; with spin_sym the input (|0..0> + |1..1>)/sqrt 2
restricts x to even weight and scales by sqrt 2), probabilities p_y = |<y|psi>|^2, moments q = WHT(p). The data's
t = WHT(empirical histogram). Per bandwidth, with mask weights w_a = p^|a| (1 - p)^(n - |a|), p = (1 - e^(-1/2 sigma^2))/2:
    MMD = sum_a w_a (q_a^2 - 2 q_a t_a + (N t_a^2 - 1)/(N - 1)),
the expectation of mmd_loss_iqp over masks and samples. Checked on the 32 batch2.py runs of Ising and blobs: the test
values agree with reproduce_eval's test_mmd.csv within its Monte Carlo standard error (mean difference about 1e-5).

Per checkpoint (exact_eval.csv in the run folder): the training objective (bandwidths of the run, the whole training
set, averaged as in training) and the test MMD on reproduce_eval's grid (10 bandwidths linspace(0.6, 1.3, 10).round(5),
the mean over np.array_split(test, 20) as there).

Usage, from the repository root: python -m experiments.published_recipes.exact_mmd FOLDER [FOLDER ...]
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).parent
TEST_SIGMAS = np.linspace(0.6, 1.3, 10).round(5)  # reproduce_eval.CONFIG for 2D_ising and 8_blobs
TEST_CHUNKS = 20


def wht(v: np.ndarray) -> np.ndarray:
    """Unnormalised Walsh-Hadamard transform, out[a] = sum_x v[x] (-1)^(a . x); bit i of an index is qubit i."""
    v = v.copy()
    h = 1
    while h < v.size:
        v = v.reshape(-1, 2, h)
        v = np.stack([v[:, 0] + v[:, 1], v[:, 0] - v[:, 1]], axis=1)
        h *= 2
    return v.reshape(-1)


def characteristics(rows: np.ndarray) -> np.ndarray:
    n = rows.shape[1]
    index = rows.astype(np.int64) @ (1 << np.arange(n))
    return wht(np.bincount(index, minlength=1 << n) / len(rows))


def moments(theta: np.ndarray, gates, n: int, spin_sym: bool) -> np.ndarray:
    phases = np.zeros(1 << n)
    phases[[sum(1 << i for i in support) for support in gates]] = theta
    weight = np.array([bin(x).count("1") for x in range(1 << n)])
    state = np.exp(1j * wht(phases))
    if spin_sym:
        state = state * (weight % 2 == 0) * np.sqrt(2.0)
    p = np.abs(wht(state) / (1 << n)) ** 2
    return wht(p)


def weights(sigma: float, n: int) -> np.ndarray:
    p = (1.0 - np.exp(-0.5 / sigma**2)) / 2.0
    weight = np.array([bin(x).count("1") for x in range(1 << n)])
    return p**weight * (1 - p) ** (n - weight)


def mmd(q: np.ndarray, t: np.ndarray, N: int, w: np.ndarray) -> float:
    return float(np.sum(w * (q * q - 2 * q * t + (N * t * t - 1) / (N - 1))))


def evaluate(folder: Path) -> None:
    config = yaml.safe_load((folder / "config.yaml").read_text())
    name, spin_sym = config["dataset"], config["spin_sym"]
    train = np.load(HERE / "data" / f"{name}_train.npy")
    chunks = np.array_split(np.load(HERE / "data" / f"{name}_test.npy"), TEST_CHUNKS)
    n = train.shape[1]
    gates = [s for k in range(1, config["max_weight"] + 1) for s in itertools.combinations(range(n), k)]  # local_gates
    t_train = characteristics(train)
    t_chunks = [characteristics(c) for c in chunks]
    w_train = [weights(s, n) for s in config["sigmas"]]
    w_test = [weights(s, n) for s in TEST_SIGMAS]
    lines = ["step,objective,sigma,mmd"]
    for path in sorted((folder / "checkpoints").glob("step*.npy")):
        step = int(path.stem[4:])
        q = moments(np.load(path), gates, n, spin_sym)
        values = [mmd(q, t_train, len(train), w) for w in w_train]
        lines += [f"{step},train,{s},{v}" for s, v in zip(config["sigmas"], values)]
        lines.append(f"{step},train,mean,{np.mean(values)}")
        for s, w in zip(TEST_SIGMAS, w_test):
            value = np.mean([mmd(q, t, len(c), w) for t, c in zip(t_chunks, chunks)])
            lines.append(f"{step},test,{s},{value}")
    (folder / "exact_eval.csv").write_text("\n".join(lines) + "\n")
    print(f"{folder.name}: exact_eval.csv, {len(lines) - 1} rows", flush=True)


if __name__ == "__main__":
    for target in sys.argv[1:]:
        evaluate(Path(target))
