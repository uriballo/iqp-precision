"""The ansatz scan across qubit counts (2026-11-27, author-approved: shallow ansaetze on the square and heavy-hex
lattices, across problems and sizes). As ansatz_scan.py, with n in {12, 16, 20}, where the exact law (2^n states) and
the exact-loss fit are cheap:
- problems: "teacher", teacher(n, seed 1) of teacher.py sampled exactly (N = 5000, its law as the truth); "ising", the
  recipe of Armengol et al.'s 2D Ising data on an r x c periodic lattice (3x4, 4x4, 4x5): couplings adjacency x
  U(0, 2) after np.random.seed(666), T = 3, sampled exactly (N = 5000, its law as the truth);
- students: "w2" every generator of weight 1 and 2; "square" the open r x c lattice's nearest-neighbour pairs;
  "heavyhex" the first n nodes (breadth-first) of a heavy-hex lattice (hexagonal lattice with every edge subdivided)
  and its edges; "graph" the problem's own pairs (the teacher's, or the periodic lattice's); each with every
  single-qubit generator.
At each checkpoint of CHECKS along one fp64 Adam fit on the exact loss (lr 1e-2, start N(0, 1/m), seed 0): REPEATS
measurements of gamma (all and distinct pairs), the pooled four-table parts at S = gamma_off N and R* with its t,
the exact MMD^2 to the data and to the truth; the data-only R_0 once. Writes ansatz_scan_n/<problem>-n<n>-<student>-b<b>.npz.

    PYTHONPATH=. python -m experiments.precision_study.ansatz_scan_n PROBLEM N_QUBITS STUDENT BODYNESS
"""

import itertools
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import optax

from experiments.precision_study.step_table import table_parts, values

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
N = 5000
R0, R_M, Z_COV, Z_GRAD, TABLES, REPEATS, LR = 512, 256, 16384, 32768, 4, 5, 1e-2
CHECKS = (0, 10, 30, 100, 300, 1000)
SHAPES = {12: (3, 4), 16: (4, 4), 20: (4, 5)}
FIELDS = ("check", "repeat", "m", "gamma_all", "gamma_off", "S", "A", "sigma1", "B", "se_A", "se_sigma1", "se_B",
          "R_star", "t", "mmd_data", "mmd_truth")


def teacher(n, seed, c=2.5, angle=np.pi / 8):
    """teacher.teacher (copied: that module imports the library): every single-qubit generator, each pair with
    probability c ln n / n, angles uniform in [-angle, angle]."""
    rng = np.random.default_rng(seed)
    probability = min(1.0, c * np.log(n) / n)
    rows = [np.eye(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < probability:
                row = np.zeros(n)
                row[[i, j]] = 1.0
                rows.append(row[None])
    generators = np.concatenate(rows)
    return generators, rng.uniform(-angle, angle, size=len(generators))


def wht(x, n):
    shape = x.shape
    x = x.reshape(-1, *([2] * n))
    for axis in range(1, n + 1):
        a, b = jnp.split(x, 2, axis=axis)
        x = jnp.concatenate([a + b, a - b], axis=axis)
    return x.reshape(shape)


def states(n):
    return np.array([[(k >> i) & 1 for i in range(n)] for k in range(2**n)], dtype=np.float64)


def law(theta, gens, X):
    """Exact output law of H exp(i sum_j theta_j Z_gj) H on |0...0> (the convention of step_table.values)."""
    C = 1.0 - 2.0 * jnp.mod(X @ gens.T, 2.0)
    return jnp.abs(wht(jnp.exp(1j * (C @ theta)), X.shape[1]) / X.shape[0]) ** 2


def pairs_to_gens(n, pairs):
    rows = [np.eye(n)[i] + np.eye(n)[j] for i, j in sorted({tuple(sorted(e)) for e in pairs})]
    return np.concatenate([np.eye(n), np.array(rows).reshape(-1, n)])


def grid_pairs(r, c, periodic):
    graph = nx.grid_2d_graph(r, c, periodic=periodic)
    index = {node: i for i, node in enumerate(sorted(graph.nodes))}
    return graph, [(index[a], index[b]) for a, b in graph.edges]


def heavyhex_pairs(n):
    """n nodes of a heavy-hex lattice (hexagonal lattice with every edge subdivided): one full 12-node ring first, then
    breadth-first from it, so the patch has a ring at every size (12: one ring; 20: one ring and part of the next)."""
    hexagon = nx.hexagonal_lattice_graph(4, 4) if n <= 111 else nx.hexagonal_lattice_graph(8, 8)  # 4 x 4 holds 111 nodes
    heavy = nx.Graph()
    for k, (a, b) in enumerate(hexagon.edges):
        heavy.add_edge(a, ("mid", k))
        heavy.add_edge(("mid", k), b)
    # deterministic across processes (minimum_cycle_basis and set order followed
    # PYTHONHASHSEED): the hexagon with the smallest nodes, walked from its smallest node, each edge's mid node between
    hexes = [c for c in nx.simple_cycles(hexagon, length_bound=6) if len(c) == 6]
    hexagon_ring = min(hexes, key=sorted)
    start = hexagon_ring.index(min(hexagon_ring))
    walk = hexagon_ring[start:] + hexagon_ring[:start]
    if walk[1] > walk[-1]:
        walk = [walk[0]] + walk[1:][::-1]
    ring = []
    for a, b in zip(walk, walk[1:] + walk[:1]):
        ring += [a, next(m for m in heavy.neighbors(a) if b in heavy.neighbors(m))]
    order, seen, frontier = list(ring), set(ring), list(ring)
    while len(order) < n:
        nxt = []
        for node in frontier:
            for other in sorted(heavy.neighbors(node), key=str):
                if other not in seen:
                    seen.add(other)
                    order.append(other)
                    nxt.append(other)
        frontier = nxt
    order = order[:n]
    index = {node: i for i, node in enumerate(order)}
    return [(index[a], index[b]) for a, b in heavy.edges if a in index and b in index]  # not subgraph(): set order


def problem_data(problem, n, X, rng):
    """(rows, exact law, the problem's own pairs or generators)."""
    if problem == "teacher":
        gens, angles = teacher(n, 1)
        truth = np.asarray(law(jnp.asarray(angles), jnp.asarray(gens), jnp.asarray(X)))
        own = gens
    else:
        r, c = SHAPES[n]
        graph, pairs = grid_pairs(r, c, periodic=True)
        np.random.seed(666)
        couplings = nx.adjacency_matrix(graph, nodelist=sorted(graph.nodes)).toarray() * np.random.rand(n, n) * 2
        spins = 2.0 * X - 1.0
        energy = -np.einsum("ki,kj,ij->k", spins, spins, couplings) / 2.0
        truth = np.exp(-(energy - energy.min()) / 3.0)
        truth /= truth.sum()
        own = pairs_to_gens(n, pairs)
    rows = X[rng.choice(len(X), size=N, p=truth / truth.sum())]
    return rows, truth, own


def student(name, n, own):
    if name == "w2":
        return np.array([[1.0 if i in c else 0.0 for i in range(n)] for k in (1, 2) for c in itertools.combinations(range(n), k)])
    if name == "square":
        return pairs_to_gens(n, grid_pairs(*SHAPES[n], periodic=False)[1])
    if name == "heavyhex":
        return pairs_to_gens(n, heavyhex_pairs(n))
    return own.astype(np.float64)


def masks(rng, size, n, p):
    a = (rng.random((2 * size, n)) < p).astype(np.float64)
    return a[a.sum(1) > 0][:size]


def gamma_both(theta, gens, data, rng, p):
    n = data.shape[1]
    a = masks(rng, R_M, n, p)
    v, _, _, _ = values(theta, gens, a, (rng.random((Z_COV, n)) < 0.5).astype(np.float64), False)
    cov_model = np.cov(v, rowvar=False)
    J = []
    for _ in range(2):
        _, s, C, F = values(theta, gens, a, (rng.random((Z_GRAD // 2, n)) < 0.5).astype(np.float64), False)
        J.append(s.T @ C / (Z_GRAD // 2) * F)
    gg = (J[0] @ J[1].T + J[1] @ J[0].T) / 2
    Y = 1.0 - 2.0 * np.mod(data @ a.T, 2.0)
    cov_data = Y.T @ Y / len(Y) - np.outer(Y.mean(0), Y.mean(0))
    off = 1.0 - np.eye(len(a))
    return (float((gg * cov_model).sum() / (gg * cov_data).sum()),
            float((gg * cov_model * off).sum() / (gg * cov_data * off).sum()))


def pooled(theta, gens, data, S, rng, p):
    n = data.shape[1]
    tables = []
    for _ in range(TABLES):
        a = masks(rng, R0, n, p)
        targets = (1.0 - 2.0 * np.mod(data @ a.T, 2.0)).mean(0)
        tables.append(table_parts(theta, gens, a, targets, (rng.random((2 * S, n)) < 0.5).astype(np.float64), False))
    tables = np.array(tables)
    return tables.mean(0), tables.std(0, ddof=1) / np.sqrt(TABLES)


def data_r0(data, rng, p):
    a = masks(rng, R0, data.shape[1], p)
    Y = 1.0 - 2.0 * np.mod(data @ a.T, 2.0)
    t = Y.mean(0)
    Sigma = Y.T @ Y / len(Y) - np.outer(t, t)
    return float(np.mean((1 - t**2) ** 2) / np.mean(Sigma[~np.eye(len(t), dtype=bool)] ** 2) - 1)


def main() -> None:
    problem, n, name, bodyness = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    p = bodyness / n
    X = states(n)
    rng = np.random.default_rng(20261128 + 1000 * n + 100 * bodyness)
    data, truth, own = problem_data(problem, n, X, np.random.default_rng(n))
    gens = student(name, n, own)
    m = len(gens)
    w = p ** X.sum(1) * (1 - p) ** (n - X.sum(1))
    w[0] = 0.0
    weights = jnp.asarray(w / w.sum())
    t = wht(jnp.asarray(np.bincount((data @ (2 ** np.arange(n))).astype(int), minlength=2**n) / N), n)
    t_truth = wht(jnp.asarray(truth), n)
    Xj, G = jnp.asarray(X), jnp.asarray(gens)
    mmd = jax.jit(lambda th, target: jnp.sum(weights * (wht(law(th, G, Xj), n) - target) ** 2))
    loss = jax.jit(jax.value_and_grad(lambda th: mmd(th, t)))
    r0 = [data_r0(data, rng, p) for _ in range(REPEATS)]
    print(f"{problem} n {n} {name} (m {m}) bodyness {bodyness}: R_0 {np.median(r0):.4g} ({min(r0):.3g}-{max(r0):.3g})",
          flush=True)
    theta = jnp.asarray(np.random.default_rng(0).normal(0.0, 1.0 / np.sqrt(m), m))
    optimizer = optax.adam(LR)
    state = optimizer.init(theta)
    rows, step = [], 0
    out = HERE / "ansatz_scan_n"
    out.mkdir(exist_ok=True)
    for check in CHECKS:
        while step < check:
            _, grad = loss(theta)
            updates, state = optimizer.update(grad, state)
            theta = optax.apply_updates(theta, updates)
            step += 1
        to_data, to_truth = float(mmd(theta, t)), float(mmd(theta, t_truth))
        th = np.asarray(theta)
        for r in range(REPEATS):
            clock = time.time()
            g_all, g_off = gamma_both(th, gens, data, rng, p)
            S = int(np.clip(round(g_off * N), 64, N)) if np.isfinite(g_off) else 64
            (A, s1, B), se = pooled(th, gens, data, S, rng, p)
            R_star = (A * S + B) / s1 if s1 > 0 else np.inf
            rows.append((check, r, m, g_all, g_off, S, A, s1, B, *se, R_star, s1 / se[1], to_data, to_truth))
            print(f"  step {check} r{r}: MMD^2 data {to_data:.4g} truth {to_truth:.4g}; gamma all {g_all:.3f} off "
                  f"{g_off:.3f}, S {S}, R* {R_star:.4g} (t {s1 / se[1]:.1f}), {time.time() - clock:.0f} s", flush=True)
            np.savez(out / f"{problem}-n{n}-{name}-b{bodyness}.npz", rows=np.array(rows), fields=np.array(FIELDS),
                     r0=np.array(r0))


if __name__ == "__main__":
    main()
