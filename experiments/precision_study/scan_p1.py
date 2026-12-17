"""Priority 1 of the weekend plan (2026-11-28; precision paper notes, "Weekend plan"): the ansatz scan at 16 qubits
over more problems, kernels, fit seeds, data sizes and the spin-symmetric input. As ansatz_scan_n.py (exact-loss
Adam fit, lr 1e-2, measured at steps 0, 10, 30, 100, 300, 1000, five measurement repeats), with:
- problems: teacher; ising (T = 3), ising-tc (T = 2.27), ising-cold (T = 1.5) on the 4 x 4 periodic lattice with
  Armengol et al.'s coupling recipe; cw-<beta>, the Curie-Weiss law p(s) proportional to exp(beta / (2n) (sum s)^2);
  bas, bars-and-stripes on 4 x 4 (the 30 distinct patterns, uniform); genomic, the first 16 SNP columns of the
  genomic-805 training set (no truth; its rows are the data);
- kernels: g<b>, Gaussian with expected mask weight b (Bernoulli(b/16) masks); k<k>, a uniform mask of weight exactly
  k; wu, weight uniform on 1..4 then a uniform mask of that weight (the paper's weight-uniform kernel); rand, i.i.d.
  Exp(1) weights on every non-identity mask (fixed draw, seed 0), normalized (isotropic in aggregate); and three
  anisotropic kernels (added 2026-11-28): aniso, a product kernel with qubit i in a mask with probability
  (4/16) 8^u_i, u_i ~ U(-1/2, 1/2) (fixed draw, seed 0); local, a uniform site of the open 4 x 4 lattice and each of its
  lattice neighbours with probability 1/2; local-scr, the local kernel on randomly permuted qubit labels (seed 0);
  conv (added 2026-11-28, author's convolutional kernel), a uniform centre pixel of the 4 x 4 grid and each pixel within
  Euclidean distance 1.5 of it with probability exp(-d^2/2), d its distance to the centre (the centre always);
- mnist4 (added 2026-11-28): MNIST training images in 7 x 7 blocks, a block on when at least a quarter of its pixels
  are; N rows drawn from the 50 000, the empirical law of all 50 000 as the truth;
- students (added 2026-11-28 for the ansatz ladder): square2, the open lattice's nearest and diagonal pairs; w3 and
  w4, every generator up to weight 3 or 4;
- the fit's start seed, N, and the spin-symmetric input (|0...0> + |1...1>)/sqrt 2 (spin = 1; ising problems only).
The identity mask always has weight zero. Writes scan_p1/<tag>.npz.

    PYTHONPATH=. python -m experiments.precision_study.scan_p1 PROBLEM STUDENT KERNEL SEED N SPIN
"""

import itertools
import os
import sys
import time
from math import comb
from pathlib import Path

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import optax

from experiments.precision_study import rmix
from experiments.precision_study.ansatz_scan_n import (grid_pairs, heavyhex_pairs, pairs_to_gens, states, teacher,
                                                       wht)
from experiments.precision_study.step_table import table_parts, values

jax.config.update("jax_enable_x64", os.environ.get("PRECISION") != "fp32")  # PRECISION=fp32: training, draws and scoring in fp32, so draws differ from the fp64 run of the same seed
HERE = Path(__file__).parent
ROOT = HERE.parent
n = 16
R0, R_M, Z_COV, Z_GRAD, TABLES, REPEATS, LR = 512, 256, 16384, 32768, 4, 5, 1e-2
CHECKS = (0, 10, 30, 100, 300, 1000)
# With CONVERGE=1 (added 2026-11-28 for the converged ladder): continue at doublings up to 32 000 steps and stop at the
# first doubling from 2000 on where the exact training loss changed by less than TOL relative to the previous one.
LONG, TOL = (2000, 4000, 8000, 16000, 32000), 0.01
FIELDS = ("check", "repeat", "m", "gamma_all", "gamma_off", "S", "A", "sigma1", "B", "se_A", "se_sigma1", "se_B",
          "R_star", "t", "mmd_data", "mmd_truth")
X = states(n)
WEIGHT = X.sum(1).astype(int)
EVEN = (WEIGHT % 2 == 0).astype(np.float64)


def law(theta, gens, spin):
    """Exact output law of H exp(i sum_j theta_j Z_gj) H on |0...0>, or on (|0...0> + |1...1>)/sqrt 2 (spin)."""
    C = 1.0 - 2.0 * jnp.mod(jnp.asarray(X) @ gens.T, 2.0)
    f = jnp.exp(1j * (C @ theta))
    if spin:
        f = f * jnp.asarray(EVEN) * np.sqrt(2.0)
    return jnp.abs(wht(f, n) / 2**n) ** 2


def kernel(spec):
    """(exact weights over the 2^n masks, sampler rng, size -> masks)."""
    if spec.startswith("g"):
        p = int(spec[1:]) / n
        w = p**WEIGHT * (1 - p) ** (n - WEIGHT)
    elif spec.startswith("k"):
        w = (WEIGHT == int(spec[1:])).astype(np.float64)
    elif spec == "wu":
        w = np.where((WEIGHT >= 1) & (WEIGHT <= 4), 1.0 / np.array([comb(n, int(k)) for k in WEIGHT]), 0.0) / 4
    elif spec == "rand":
        w = np.random.default_rng(0).exponential(1.0, 2**n)
    elif spec == "aniso":
        p = 0.25 * 8.0 ** np.random.default_rng(0).uniform(-0.5, 0.5, n)
        w = np.prod(np.where(X > 0, p[None, :], 1.0 - p[None, :]), axis=1)
    elif spec.startswith("rmix"):  # random mixture of anisotropic product laws (rmix.py)
        w = rmix.weights(float(spec[4:]), X)
    elif spec == "conv":
        w = np.zeros(2**n)
        for centre in range(n):
            cr, cc = divmod(centre, 4)
            window = [q for q in range(n) if q != centre and np.hypot(q // 4 - cr, q % 4 - cc) <= 1.5]
            keep = np.array([np.exp(-np.hypot(q // 4 - cr, q % 4 - cc) ** 2 / 2) for q in window])
            for bits in itertools.product((0, 1), repeat=len(window)):
                bits = np.array(bits)
                prob = np.prod(np.where(bits, keep, 1.0 - keep))
                w[(1 << centre) + sum(1 << q for q, b in zip(window, bits) if b)] += prob / n
    elif spec in ("local", "local-scr"):
        graph, _ = grid_pairs(4, 4, periodic=False)
        index = {node: i for i, node in enumerate(sorted(graph.nodes))}
        label = np.random.default_rng(0).permutation(n) if spec == "local-scr" else np.arange(n)
        w = np.zeros(2**n)
        for node, c in index.items():
            neighbours = [index[v] for v in graph.neighbors(node)]
            for k in range(len(neighbours) + 1):
                for chosen in itertools.combinations(neighbours, k):
                    w[sum(1 << int(label[q]) for q in (c, *chosen))] += 0.5 ** len(neighbours) / n
    else:
        raise ValueError(spec)
    w = w.astype(np.float64)
    w[0] = 0.0
    w /= w.sum()

    def sample(rng, size):
        return X[rng.choice(2**n, size=size, p=w)]

    return w, sample


def problem_data(problem, rng, size):
    """(rows, truth law or None, the problem's own generators)."""
    spins = 2.0 * X - 1.0
    if problem == "teacher":
        gens, angles = teacher(n, 1)
        with jax.enable_x64(True):  # the dataset stays the fp64 one under PRECISION=fp32
            truth = np.asarray(law(jnp.asarray(angles), jnp.asarray(gens), False))
        own = gens
    elif problem.startswith("ising"):
        T = {"ising": 3.0, "ising-tc": 2.27, "ising-cold": 1.5}[problem]
        graph, pairs = grid_pairs(4, 4, periodic=True)
        np.random.seed(666)
        couplings = nx.adjacency_matrix(graph, nodelist=sorted(graph.nodes)).toarray() * np.random.rand(n, n) * 2
        energy = -np.einsum("ki,kj,ij->k", spins, spins, couplings) / 2.0
        truth = np.exp(-(energy - energy.min()) / T)
        own = pairs_to_gens(n, pairs)
    elif problem.startswith("cw-"):
        beta = float(problem[3:])
        M = spins.sum(1)
        truth = np.exp(beta / (2 * n) * (M**2 - M.max() ** 2))
        own = pairs_to_gens(n, list(itertools.combinations(range(n), 2)))
    elif problem == "bas":
        grids = set()
        for bits in itertools.product((0, 1), repeat=4):
            grids.add(tuple(np.repeat(np.array(bits)[:, None], 4, 1).ravel()))  # bars (rows)
            grids.add(tuple(np.repeat(np.array(bits)[None, :], 4, 0).ravel()))  # stripes (columns)
        index = [int(np.dot(g, 2 ** np.arange(n))) for g in grids]
        truth = np.zeros(2**n)
        truth[index] = 1.0
        own = pairs_to_gens(n, grid_pairs(4, 4, periodic=False)[1])
    elif problem == "mnist4":
        images = np.load(ROOT / "published_recipes" / "data" / "MNIST_train.npy").reshape(-1, 4, 7, 4, 7).mean((2, 4))
        rows = (images >= 0.25).reshape(-1, n).astype(np.float64)
        truth = np.bincount((rows @ (2 ** np.arange(n))).astype(int), minlength=2**n).astype(np.float64)
        own = pairs_to_gens(n, grid_pairs(4, 4, periodic=False)[1])
    elif problem == "mnist":  # bench.py's central 4 x 4 crop, the same rows at the same data seed
        pool = np.load(ROOT / "published_recipes" / "data" / "MNIST_train.npy").reshape(-1, 28, 28)[:, 12:16, 12:16]
        pool = pool.reshape(-1, n).astype(np.float64)
        truth = np.bincount((pool @ (2 ** np.arange(n))).astype(int), minlength=2**n) / len(pool)
        return pool[rng.choice(len(pool), size, replace=False)], truth, pairs_to_gens(n, grid_pairs(4, 4, periodic=False)[1])
    elif problem == "blobs":  # 2026-12-08, the N sweep: Armengol et al.'s eight blobs, the truth the empirical law of all 15 000 released rows
        data = ROOT / "published_recipes" / "data"
        rows = np.concatenate([np.load(data / f"8_blobs_{part}.npy") for part in ("train", "test")]).astype(np.float64)
        truth = np.bincount((rows @ (2 ** np.arange(n))).astype(int), minlength=2**n).astype(np.float64)
        own = None
    elif problem == "genomic":
        rows = np.load(ROOT / "published_recipes" / "data" / "genomic-805_train.npy")[:, :n].astype(np.float64)
        return rows[:size], None, pairs_to_gens(n, grid_pairs(4, 4, periodic=False)[1])
    else:
        raise ValueError(problem)
    truth = truth / truth.sum()
    return X[rng.choice(2**n, size=size, p=truth)], truth, own


def student(name, own):
    if name == "w2":
        return np.array([[1.0 if i in c else 0.0 for i in range(n)] for k in (1, 2)
                         for c in itertools.combinations(range(n), k)])
    if name == "square":
        return pairs_to_gens(n, grid_pairs(4, 4, periodic=False)[1])
    if name == "heavyhex":
        return pairs_to_gens(n, heavyhex_pairs(n))
    if name == "square2":
        index = {(r, c): r * 4 + c for r in range(4) for c in range(4)}
        pairs = [(index[a], index[b]) for a in index for b in index
                 if index[a] < index[b] and max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1]
        return pairs_to_gens(n, pairs)
    if name in ("w3", "w4"):
        return np.array([[1.0 if i in c else 0.0 for i in range(n)] for k in range(1, int(name[1]) + 1)
                         for c in itertools.combinations(range(n), k)])
    return own.astype(np.float64)


def uniform(rng, size):
    return (rng.random((size, n)) < 0.5).astype(np.float64)


def gamma_both(theta, gens, data, rng, sample, spin):
    a = sample(rng, R_M)
    v, _, _, _ = values(theta, gens, a, uniform(rng, Z_COV), spin)
    cov_model = np.cov(v, rowvar=False)
    J = []
    for _ in range(2):
        _, s, C, F = values(theta, gens, a, uniform(rng, Z_GRAD // 2), spin)
        J.append(s.T @ C / (Z_GRAD // 2) * F)
    gg = (J[0] @ J[1].T + J[1] @ J[0].T) / 2
    Y = 1.0 - 2.0 * np.mod(data @ a.T, 2.0)
    cov_data = Y.T @ Y / len(Y) - np.outer(Y.mean(0), Y.mean(0))
    off = 1.0 - np.eye(len(a))
    return (float((gg * cov_model).sum() / (gg * cov_data).sum()),
            float((gg * cov_model * off).sum() / (gg * cov_data * off).sum()))


def pooled(theta, gens, data, S, rng, sample, spin):
    tables = []
    for _ in range(TABLES):
        a = sample(rng, R0)
        targets = (1.0 - 2.0 * np.mod(data @ a.T, 2.0)).mean(0)
        tables.append(table_parts(theta, gens, a, targets, uniform(rng, 2 * S), spin))
    tables = np.array(tables)
    return tables.mean(0), tables.std(0, ddof=1) / np.sqrt(TABLES)


def data_r0(data, rng, sample):
    a = sample(rng, R0)
    Y = 1.0 - 2.0 * np.mod(data @ a.T, 2.0)
    t = Y.mean(0)
    Sigma = Y.T @ Y / len(Y) - np.outer(t, t)
    return float(np.mean((1 - t**2) ** 2) / np.mean(Sigma[~np.eye(len(t), dtype=bool)] ** 2) - 1)


def main() -> None:
    problem, name, spec, seed, size, spin = (sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]),
                                             bool(int(sys.argv[6])))
    tag = f"{problem}-{name}-{spec}-seed{seed}-N{size}" + ("-spin" if spin else "")
    data, truth, own = problem_data(problem, np.random.default_rng(n), size)
    N = len(data)
    gens = student(name, own)
    m = len(gens)
    w, sample = kernel(spec)
    weights = jnp.asarray(w)
    G = jnp.asarray(gens)
    t = wht(jnp.asarray(np.bincount((data @ (2 ** np.arange(n))).astype(int), minlength=2**n) / N), n)
    t_truth = None if truth is None else wht(jnp.asarray(truth), n)
    mmd = jax.jit(lambda th, target: jnp.sum(weights * (wht(law(th, G, spin), n) - target) ** 2))
    loss = jax.jit(jax.value_and_grad(lambda th: mmd(th, t)))
    rng = np.random.default_rng(20261128 + seed)
    r0 = [data_r0(data, rng, sample) for _ in range(REPEATS)]
    print(f"{tag} (m {m}, N {N}): R_0 {np.median(r0):.4g} ({min(r0):.3g}-{max(r0):.3g})", flush=True)
    theta = jnp.asarray(np.random.default_rng(seed).normal(0.0, 1.0 / np.sqrt(m), m))
    optimizer = optax.adam(LR)
    state = optimizer.init(theta)
    rows, step, previous, converged = [], 0, None, False
    out = HERE / os.environ.get("SCAN_OUT", "scan_p1")
    out.mkdir(exist_ok=True)
    checks = CHECKS + (LONG if os.environ.get("CONVERGE") == "1" else ())
    for check in checks:
        while step < check:
            _, grad = loss(theta)
            updates, state = optimizer.update(grad, state)
            theta = optax.apply_updates(theta, updates)
            step += 1
        to_data = float(mmd(theta, t))
        to_truth = float("nan") if t_truth is None else float(mmd(theta, t_truth))
        th = np.asarray(theta)
        for r in range(REPEATS):
            clock = time.time()
            g_all, g_off = gamma_both(th, gens, data, rng, sample, spin)
            S = int(np.clip(round(g_off * N), 64, N)) if np.isfinite(g_off) else 64
            (A, s1, B), se = pooled(th, gens, data, S, rng, sample, spin)
            R_star = (A * S + B) / s1 if s1 > 0 else np.inf
            rows.append((check, r, m, g_all, g_off, S, A, s1, B, *se, R_star, s1 / se[1], to_data, to_truth))
            print(f"  step {check} r{r}: MMD^2 data {to_data:.4g} truth {to_truth:.4g}; gamma all {g_all:.3f} off "
                  f"{g_off:.3f}, S {S}, R* {R_star:.4g} (t {s1 / se[1]:.1f}), {time.time() - clock:.0f} s", flush=True)
            np.savez(out / f"{tag}.npz", rows=np.array(rows), fields=np.array(FIELDS), r0=np.array(r0),
                     converged=converged)
        if check >= 2000 and previous is not None and abs(previous - to_data) < TOL * previous:
            converged = True
            np.savez(out / f"{tag}.npz", rows=np.array(rows), fields=np.array(FIELDS), r0=np.array(r0),
                     converged=converged)
            print(f"  converged at step {check}", flush=True)
            break
        previous = to_data


if __name__ == "__main__":
    main()
