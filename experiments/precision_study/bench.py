"""The benchmark ladder for the guideline (2026-11-30: develop and check every design on one default set of
runs at 16, 20, 32, 64 and 128 qubits, with intermediate measurements that tell whether a run should be pruned).

Problems: "ising", the 2D Ising lattice of Armengol et al.'s coupling recipe at T = 3 on an r x c periodic grid
(SHAPES), sampled exactly for n <= 20 and by Metropolis chains above (independent training and test rows); "teacher"
(n <= 20; teacher(n, 1) of ansatz_scan_n, sampled exactly); "tiled" (2026-11-30, n = 32, 64), n/16 independent copies
of the 16-qubit teacher on consecutive qubits, sampled exactly (with the student "own", its own generators, a model
that fits it exactly above 20 qubits); "bas", bars and stripes on a square grid (n = 16, 64), uniform over the
distinct patterns; "mnist", the central r x c crop of the binarized MNIST images (training rows drawn from the 50 000,
test rows the first of the test set; for n <= 20 the empirical law of all 50 000 crops as the truth); "genomic", the
first n SNP columns of genomic-805; "blobs" (2026-12-02, n = 16), Armengol et al.'s eight blobs, their training rows,
the truth the empirical law of their test rows; "kurkin" (2026-12-02, n = 12, 14, 16), Kurkin et al.'s parity checks
(kurkin.dataset: their 2000 training rows; test rows 2000 fresh draws from the code; the truth uniform on the code);
"lattice" (2026-12-02, n = L^2), the scaled check's periodic L x L
Ising lattices (experiments/precision_scaled/data.py: couplings U[0, 2) scaled to the 16-qubit dataset's mean
correlation, T = 3, checkerboard Metropolis, 5000 training and 5000 test rows); "cw" (2026-12-02, P modes only), the
conditional Curie-Weiss model of the pilot (precision_pilot.datasets, twisted-parity encoder at beta 0.1, 0.7, 1.3,
1.95, 1024 pool rows per beta, the complete pairwise ansatz) with kernel mix2-5-7 meaning one cell per (beta, weight)
and its training configuration: one cell per step, targets on 256 pool rows drawn with replacement, S = 1024 encoder
samples and R = ceil(C) of that cell, Adam at their rate, b1 and b2 with cosine decay to 0.1 of the rate, start
N(0, 1) x their scale; readouts the pilot's exact metrics (exact MMD to the true laws averaged over cells, TVD, F-grid
mean TVD) in columns 4-6; "hamming" (2026-12-05, any n), the boosting paper's Hamming balls (hamming.py: K = 4 centres, bit-flip
probability 0.08; 5000 training and 40 000 test rows; MMD^2 to the closed-form truth in column 4); "chain" (2026-12-05, any n), the random-bond Ising chain of chain.py, rows and column 4 as hamming; "hopfield" (2026-12-05, n <= 20), the boosting paper's Hopfield Boltzmann target of hopfield.py, exact metrics only. Students: "w2" (every pair), "w6" (2026-12-02, every generator on up to six
qubits, Kurkin et al.'s circuit as kurkin.py builds it, 14 892 at n = 16), "square" (the open r x c grid's edges),
"heavyhex" (ansatz_scan_n's patch), "own" (tiled only), each with every single-qubit generator. Kernels (`kernel`):
g<b> Gaussian with expected mask weight b, mix<b1>-<b2> their equal mixture, conv the local convolutional kernel,
aniso<b> a product kernel with per-qubit probabilities 4^u, u ~ U(-1/2, 1/2), and expected weight b; a
bare integer b means g<b>; dmix<l>-<base> (2026-12-02) the data-moment mixture P = (1 - l) P_base + l P_data over the
nonidentity masks, P_data(a) proportional to max(t_a^2 - 1/N, 0) from the training rows' exact moments t_a (n <= 20;
stops if every clipped weight vanishes), masks drawn i.i.d. from P, C exact for P (gram_constant), and the exact-MMD
column (4) under the base kernel, so it compares across l (held-out and train columns use P). Training: Adam at LR
(cosine decay to zero with COSINE=1; COSINE=f, 2026-12-05, holds LR and decays it to zero over the last fraction f of the steps) from N(0, 1/m) (start seed 1000 + seed) for STEPS steps; every step draws R masks and S samples and computes, from that table
(step_noise_jax.table_chunked: masks in chunks so the table never sits in memory at once), the step's gradient and
its noises, in fp32 (2026-11-30: the speed of fp32 without a precision cost; checked against fp64 on the same
draws on the GPU: gradient and noises agree to 1e-7-1e-6 relative; matmuls at HIGHEST so the GPU does not use TF32);
parameters, optimizer, targets and readouts stay fp64. Modes: "J<S>x<R>" (fixed sizes); "all" (2026-11-30, the
infinite-R reference at S = N: every mask at its kernel weight, enumerated, n <= 22; above, J<N>x1048576); "Ph<R1>-<R2>-<k>" (2026-11-30, S = N, R1 observables before step k and R2 after);
"R0" (2026-11-30, S = N, R the power of two at or above R_0, fixed: the data's geometry alone); "P<spec>" (2026-12-01,
S = N, R = ceil(C) fixed, the step through the per-operation library (iqp_cond.Precision, split variant, products
accumulated in fp32 unless gemm_accumulate or backward_accumulate is set) on the same masks and samples as F; <spec>
is "+"-joined key.format items, empty the fp32 reference: gemm_inputs (the parameters entering the forward product),
phases, cosines, statistics, ratios, phase_gradient (the backward product's input), base (gemm_inputs, phases, cosines,
ratios and phase_gradient at once), stored (the parameters kept after each update, and the start, rounded to the format),
sr.<knob or stored> (that rounding stochastic, bits from the seed and the step); e.g. Pphase_gradient.fp4_e2m1,
Pgemm_inputs.fp8_e4m3+sr.gemm_inputs, Pbase.bf16, Pstored.bf16+sr.stored); "F<format>" (2026-12-01, S = N, R = ceil(C) fixed, the step
through gpu_recipe.bandwidth_step in the paper's recipe for format fp64, fp32 (HIGHEST), fp16 or bf16; same masks and
samples per seed across formats, so runs pair); "R0d<k>" (the same
divided by k, below the floor); "C" (2026-11-30, S = N, R = ceil(C) fixed, C + 1 = E[(Var chi_a)^2]/E[Cov^2] the exact
constant of the sampled Gram's relative error C/R, >= R_0); "Ck<k>" (2026-12-01, S = N, R = ceil(k C)); "Rf<R>" (S = N, fixed R);
"Cs<k>" (S = round(k N), R = ceil(C)); with MATCH=1 these run steps x ceil(C) N / (R S) when that is larger (equal
compute with R = C, S = N at the base steps; readouts every EVAL allow cost-matched comparisons the other way).
Env NROWS (training and test rows, default 5000), LR (default 1e-3), INIT=data (the covariance initialisation of iqp-boost, with student "aachen", its heavy-hex patch), problem "isingcold" (T = 1.5);; "Cg" (2026-11-30, S = N, every step the norm test on the
step's own table, C_g = R M / G2 with G2 = |g|^2 - M - Q + M_K (unbiased), next R the power of two at or above
max(C_g, C, 2), doubled instead when C_g > R (the norm test fails at this R, incl. G2 <= 0); once R reaches the number of masks the kernel weights (n <= 22), the run
continues with the analytical kernel; no cap; rule_log rows (step, R, R_next, C_g, G2, M + Q)); "BR" (2026-11-30,
S = N, the measured balance on the R_0 floor: every step R_hat = R M / Q_off from the step's own table, next R the
power of two at or above max(R_hat, R_0, 2), doubled when Q_off <= 0; no averaging, no cap; rule_log rows
(step, R, R_next, R_hat, R M, Q_off)).
PROBE=<k> (2026-11-30): every k steps, the step's noise parts on 4096 fixed probe observables and N fresh samples at
the current parameters, saved as `probes` (step, R M, A = R (M - M_K), R M_K, Q_off, Q, G2, |g|^2), apart from the
training draws; "E2" (S = N, the every-step
mask rule: num = R M and the signed G2 and Q_off as exponential averages at Adam's b2 = 0.999, R the power of two at or
above max(num / (max(e_G2, 0) + e_Q), R_0, 2), R_0 + 1 the effective rank of the data's centred kernel Gram matrix).
Readout every EVAL steps and at steps 100, 250, 500, written to disk each time (so a running job can be read and
pruned): held-out MMD^2 on the test rows and the same estimator on the training rows (fixed masks from the kernel and fixed samples; t^2 unbiased, so 0 at the truth), the RMS error of
the model's pairwise covariances against the test rows' (moments estimated on fixed samples), and for n <= 20 the
exact MMD^2 to the truth and the TVD; the parameters at each readout. Writes bench/<tag>.npz.

    PYTHONPATH=. python -m experiments.precision_study.bench PROBLEM N_QUBITS STUDENT BODYNESS MODE SEED
"""

import hashlib
import json
import itertools
import math
import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import optax

from experiments.precision_study import rmix
from experiments.precision_study.ansatz_scan_n import grid_pairs, heavyhex_pairs, law, pairs_to_gens, states, teacher, wht
from experiments.precision_study.step_noise_jax import gradient_all, table_chunked

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")  # fp32 matmuls in fp32, not TF32, on the GPU
HERE = Path(__file__).parent
SHAPES = {16: (4, 4), 20: (4, 5), 32: (4, 8), 36: (6, 6), 64: (8, 8), 100: (10, 10), 128: (8, 16), 256: (16, 16)}
N_ROWS, SWEEPS, EVAL_COV, LR, B2, EVAL_S, EVAL_R = (int(os.environ.get("NROWS", 5000)), 2000, 16384,
                                                    float(os.environ.get("LR", 1e-3)), 0.999, 16384, 16384)
TEMP = {"ising": 3.0, "isingcold": 1.5}
CW_BETA = float(os.environ.get("CW_BETA", 1.3))  # curieweiss: inverse temperature, in the ordered phase
EARLY = (100, 250, 500)


def ising(n, rng, T=3.0):
    r, c = SHAPES[n]
    graph = nx.grid_2d_graph(r, c, periodic=True)
    np.random.seed(666)
    couplings = nx.adjacency_matrix(graph, nodelist=sorted(graph.nodes)).toarray() * np.random.rand(n, n) * 2
    if n <= 20:
        X = states(n)
        s = 2.0 * X - 1.0
        energy = -np.einsum("ki,kj,ij->k", s, s, couplings) / 2.0
        truth = np.exp(-(energy - energy.min()) / T)
        truth /= truth.sum()
        return X[rng.choice(len(X), N_ROWS, p=truth)], X[rng.choice(len(X), N_ROWS, p=truth)], truth
    J = (couplings + couplings.T) / 2.0

    def chains(size):
        s = rng.choice([-1.0, 1.0], size=(size, n))
        for _ in range(SWEEPS):
            for i in range(n):
                field = s @ J[:, i] - s[:, i] * J[i, i]
                flip = rng.random(size) < np.exp(np.minimum(0.0, -2.0 * s[:, i] * field / T))
                s[flip, i] *= -1.0
        return (s + 1.0) / 2.0

    return chains(N_ROWS), chains(N_ROWS), None


def problem_data(problem, n, rng):
    if problem in TEMP:
        return ising(n, rng, TEMP[problem])
    if problem == "teacher":
        assert n <= 20, "the teacher is sampled exactly"
        X = states(n)
        gens, angles = teacher(n, 1)
        truth = np.array(law(jnp.asarray(angles), jnp.asarray(gens), jnp.asarray(X)))
        truth /= truth.sum()
        return X[rng.choice(len(X), N_ROWS, p=truth)], X[rng.choice(len(X), N_ROWS, p=truth)], truth
    if problem == "tiled":
        blocks = [np.asarray(law(jnp.asarray(teacher(16, 1)[1]), jnp.asarray(teacher(16, 1)[0]), jnp.asarray(states(16))))
                  for _ in range(n // 16)]

        def draw(size):
            return np.concatenate([states(16)[rng.choice(2**16, size, p=b / b.sum())] for b in blocks], axis=1)

        return draw(N_ROWS), draw(N_ROWS), None
    if problem == "bas":
        r, c = SHAPES[n]
        assert r == c, "bars and stripes on square grids only"
        codes = states(r)
        patterns = np.unique(np.concatenate([np.repeat(codes, c, axis=1), np.tile(codes, (1, r))]), axis=0)
        truth = None
        if n <= 20:
            truth = np.zeros(2**n)
            truth[(patterns @ (1 << np.arange(n))).astype(np.int64)] = 1.0 / len(patterns)
        return patterns[rng.integers(len(patterns), size=N_ROWS)], patterns[rng.integers(len(patterns), size=N_ROWS)], truth
    if problem == "kurkin":
        from experiments.precision_study.kurkin import dataset
        code, rows = dataset(n)
        truth = np.zeros(2**n)
        truth[(code @ (1 << np.arange(n))).astype(np.int64)] = 1.0 / len(code)
        return rows, code[rng.integers(len(code), size=len(rows))].astype(np.float64), truth
    if problem == "curieweiss":
        from experiments.precision_study import curie_weiss
        truth = None
        if n <= 20:
            m_ = n - 2.0 * states(n).sum(1)
            truth = np.exp(CW_BETA * m_**2 / (2 * n) - np.max(CW_BETA * m_**2 / (2 * n)))
            truth /= truth.sum()
        return (curie_weiss.sample(n, CW_BETA, N_ROWS, rng), curie_weiss.sample(n, CW_BETA, 8 * N_ROWS, rng), truth)
    if problem == "hamming":
        from experiments.precision_study import hamming
        return hamming.sample(n, N_ROWS, rng), hamming.sample(n, 8 * N_ROWS, rng), hamming.law(n) if n <= 20 else None
    if problem == "hopfield":
        from experiments.precision_study import hopfield
        return hopfield.sample(n, N_ROWS, rng), hopfield.sample(n, 8 * N_ROWS, rng), hopfield.law(n)
    if problem == "chain":
        from experiments.precision_study import chain
        return chain.sample(n, N_ROWS, rng), chain.sample(n, 8 * N_ROWS, rng), chain.law(n) if n <= 20 else None
    if problem == "lattice":
        folder = HERE.parent / "precision_scaled" / "data"
        return (*(np.load(folder / f"ising_L{math.isqrt(n)}_{part}.npy").astype(np.float64) for part in ("train", "test")),
                None)
    data = HERE.parent / "published_recipes" / "data"
    if problem == "blobs":
        assert n == 16, "eight blobs have 16 bits"
        train, test = (np.load(data / f"8_blobs_{part}.npy").astype(np.float64) for part in ("train", "test"))
        return train, test, np.bincount((test @ (1 << np.arange(n))).astype(np.int64), minlength=2**n) / len(test)
    if problem == "mnist":
        r, c = SHAPES[n]
        crop = lambda a: a.reshape(-1, 28, 28)[:, 14 - r // 2:14 - r // 2 + r, 14 - c // 2:14 - c // 2 + c].reshape(-1, n)
        pool, test = crop(np.load(data / "MNIST_train.npy")).astype(np.float64), crop(np.load(data / "MNIST_test.npy"))
        truth = np.bincount((pool @ (1 << np.arange(n))).astype(np.int64), minlength=2**n) / len(pool) if n <= 20 else None
        return pool[rng.choice(len(pool), N_ROWS, replace=False)], test[:N_ROWS].astype(np.float64), truth
    return (np.load(data / "genomic-805_train.npy")[:, :n].astype(np.float64),
            np.load(data / "genomic-805_test.npy")[:, :n].astype(np.float64), None)


def student(name, n):
    if name == "own":
        gens = teacher(16, 1)[0]
        return np.concatenate([np.pad(gens, ((0, 0), (16 * k, n - 16 * k - 16))) for k in range(n // 16)])
    if name == "w2":
        return pairs_to_gens(n, list(itertools.combinations(range(n), 2)))
    if name == "w6":
        return np.array([[float(i in s) for i in range(n)] for w in range(1, 7) for s in itertools.combinations(range(n), w)])
    if name == "square":
        return pairs_to_gens(n, grid_pairs(*SHAPES[n], periodic=False)[1])
    if name == "aachen":  # iqp-boost's aachen_heavy_hex up to 20 qubits: a 16-qubit chain and four pendants
        assert n <= 20, "the Aachen patch is coded up to 20 qubits"
        return pairs_to_gens(n, [(i, i + 1) for i in range(min(n, 16) - 1)] + [(q, 16 + k) for k, q in enumerate((3, 7, 11, 15)) if 16 + k < n])
    return pairs_to_gens(n, heavyhex_pairs(n))


def widths(spec, n):
    """Expected mask weights of a Gaussian or mixture spec; fourier is iqp-boost's sigma heuristic, four weights spaced
    geometrically from 1 to n/2 (compute_sigma_fourier)."""
    if spec == "fourier":
        return np.geomspace(1, n / 2 * (1 - 1e-5), 4)
    if spec.startswith("s"):  # s<sigma1>-<sigma2>-...: Gaussian bandwidths as iqp-boost writes them, p = (1 - e^(-1/2 sigma^2)) / 2
        return n * (1 - np.exp(-0.5 / np.array([float(x) for x in spec[1:].split("-")]) ** 2)) / 2
    return np.array([float(x) for x in spec[3:].split("-")] if spec.startswith("mix") else [float(spec[1:])])


def aniso_probs(spec, n):
    """aniso<b>: qubit i in a mask with probability proportional to 4^u_i, u_i ~ U(-1/2, 1/2) (fixed draw,
    seed 0), rescaled to expected mask weight b (at 16 qubits 0.11 to 0.41, a factor 3.6)."""
    p = 4.0 ** np.random.default_rng(0).uniform(-0.5, 0.5, n)
    return p * float(spec[5:]) / p.sum()


def conv_windows(n):
    """The convolutional kernel's windows on the r x c grid: per centre, the other pixels within distance 1.5 and their
    inclusion probabilities exp(-d^2/2)."""
    r, c = SHAPES[n]
    yx = np.array([divmod(q, c) for q in range(n)], dtype=np.float64)
    d = np.hypot(*(yx[:, None, :] - yx[None, :, :]).transpose(2, 0, 1))
    return d, np.where(d <= 1.5, np.exp(-d**2 / 2), 0.0)


def kernel(spec, n):
    """Mask sampler rng, size -> masks for a kernel spec: g<b>, Gaussian with expected mask weight b (bits on with
    probability b/n); mix<b1>-<b2>, the equal mixture of g<b1> and g<b2>; fourier, the equal mixture over widths(); s<sigma1>-<sigma2>-..., the equal mixture at iqp-boost's bandwidths sigma; conv, a uniform centre pixel of the r x c grid
    and each pixel within distance 1.5 of it with probability exp(-d^2/2) (scan_p1's convolutional kernel on any grid).
    The identity mask is excluded."""
    keep = conv_windows(n)[1] if spec == "conv" else None
    p_aniso = aniso_probs(spec, n) if spec.startswith("aniso") else None
    p_rmix = rmix.probs(float(spec[4:]), n) if spec.startswith("rmix") else None

    def raw(rng, size):
        if spec == "conv":
            return (rng.random((size, n)) < keep[rng.integers(n, size=size)]).astype(np.float64)
        if p_aniso is not None:
            return (rng.random((size, n)) < p_aniso).astype(np.float64)
        if p_rmix is not None:
            return rmix.draw(p_rmix, rng, size)
        b = widths(spec, n)
        p = b[rng.integers(len(b), size=size)] / n
        return (rng.random((size, n)) < p[:, None]).astype(np.float64)

    def sample(rng, size):
        out = np.zeros((0, n))
        while len(out) < size:
            a = raw(rng, 2 * size)
            out = np.concatenate([out, a[a.sum(1) > 0]])
        return out[:size]

    return sample


def kernel_weights(spec, n, sample):
    """P(a) over the 2^n masks (n <= 20), in closed form (conv: summed over centres and window subsets)."""
    X = np.asarray(states(n))
    k = X.sum(1)
    if spec == "conv":
        _, keep = conv_windows(n)
        w = np.zeros(2**n)
        for centre in range(n):
            window = [q for q in range(n) if q != centre and keep[centre, q] > 0]
            for bits in itertools.product((0, 1), repeat=len(window)):
                prob = np.prod([keep[centre, q] if b else 1.0 - keep[centre, q] for q, b in zip(window, bits)])
                w[(1 << centre) + sum(1 << q for q, b in zip(window, bits) if b)] += prob / n
    elif spec.startswith("aniso"):
        p = aniso_probs(spec, n)
        w = np.prod(np.where(X > 0, p[None, :], 1.0 - p[None, :]), axis=1)
    elif spec.startswith("rmix"):
        w = rmix.weights(float(spec[4:]), X)
    else:
        w = sum((x / n) ** k * (1 - x / n) ** (n - k) for x in widths(spec, n))
    w = np.asarray(w, dtype=np.float64)
    w[0] = 0.0
    return w / w.sum()


def data_mixture(rows, base, lam):
    """The mask law (1 - lam) base + lam P_data, P_data(a) proportional to max(t_a^2 - 1/N, 0) for a != 0."""
    if lam == 0:
        return base
    N, n = rows.shape
    hist = np.bincount((rows @ (1 << np.arange(n))).astype(np.int64), minlength=2**n) / N
    data = np.maximum(np.asarray(wht(jnp.asarray(hist), n)) ** 2 - 1.0 / N, 0.0)
    data[0] = 0.0
    assert data.sum() > 0, "every data moment is below the noise floor 1/N: P_data is empty"
    return (1.0 - lam) * base + lam * data / data.sum()


def gram_constant(rows, P):
    """Exact C for the mask law P over the 2^n masks (P[0] = 0): C + 1 = sum_a P(a) Var_a^2 / sum_{a,b} P(a) P(b)
    Cov_ab^2 over the rows (kurkin.gram_constant for any law). The pair sum is the centred Gram matrix of
    K(x, y) = k(x xor y), k = H P, in Walsh-Hadamard form: E K^2 = k^2 . (h * h), row means m = H(P t)."""
    N, n = rows.shape
    H = lambda f: np.asarray(wht(jnp.asarray(f), n))
    h = np.bincount((rows @ (1 << np.arange(n))).astype(np.int64), minlength=2**n) / N
    t = H(h)
    m = H(P * t)
    pairs = H(P) ** 2 @ (H(t**2) / 2**n) - 2.0 * h @ m**2 + (h @ m) ** 2
    return float(P @ (1.0 - t**2) ** 2 / pairs - 1.0)


def heldout(theta, G, rows, masks, z):
    """Unbiased MMD^2 estimate of the model against `rows` on fixed masks and samples (fp32 table, fp64 sums)."""
    C = 1.0 - 2.0 * jnp.mod(z @ G.T, 2.0)
    S, total = z.shape[0], 0.0
    for lo in range(0, len(masks), 1024):
        a = masks[lo:lo + 1024]
        t = sum(jnp.sum(1.0 - 2.0 * jnp.mod(rows[r:r + 2**18] @ a.T, 2.0), axis=0)
                for r in range(0, rows.shape[0], 2**18)) / rows.shape[0]
        v = jnp.cos((C @ (2.0 * jnp.mod(a @ G.T, 2.0) * theta[None, :]).T).astype(jnp.float32)).astype(jnp.float64)
        s1, s2 = v.sum(0), (v * v).sum(0)
        total += float(jnp.sum((s1**2 - s2) / (S * (S - 1)) - 2.0 * t * s1 / S + (rows.shape[0] * t**2 - 1.0) / (rows.shape[0] - 1)))
    return total / len(masks)


def truth_mmd(theta, G, target, masks, z):
    """MMD^2 of the model to a law with exact moments target(masks): the model's moments on fixed masks and samples
    (fp32 table, fp64 sums)."""
    C = 1.0 - 2.0 * jnp.mod(z @ G.T, 2.0)
    S, total = z.shape[0], 0.0
    for lo in range(0, len(masks), 1024):
        a = masks[lo:lo + 1024]
        t = target(a)
        v = jnp.cos((C @ (2.0 * jnp.mod(a @ G.T, 2.0) * theta[None, :]).T).astype(jnp.float32)).astype(jnp.float64)
        s1, s2 = v.sum(0), (v * v).sum(0)
        total += float(jnp.sum((s1**2 - s2) / (S * (S - 1)) - 2.0 * t * s1 / S + t**2))
    return total / len(masks)


def kernel_rank(rows, sample, rng, size=512, exact=False):
    """R_0 + 1 = (E_a Var)^2 / E_{a,b} Cov^2 over independent masks from the kernel (the data's centred kernel Gram
    matrix's effective rank), from `size` drawn masks; R_0 is returned."""
    a = sample(rng, size)
    Y = 1.0 - 2.0 * np.mod(rows @ a.T, 2.0)
    t = Y.mean(0)
    cov = Y.T @ Y / len(Y) - np.outer(t, t)
    off = ~np.eye(size, dtype=bool)
    if exact:
        return float(np.mean((1.0 - t**2) ** 2) / np.mean(cov[off] ** 2) - 1.0)
    return float(np.mean(1.0 - t**2) ** 2 / np.mean(cov[off] ** 2) - 1.0)


def covariance_error(theta, G, test, n):
    """RMS over pairs of (model covariance - test covariance) of the +-1 bits, model moments on EVAL_COV fixed samples."""
    singles = np.eye(n)
    pairs = np.array([np.eye(n)[i] + np.eye(n)[j] for i, j in itertools.combinations(range(n), 2)])
    z = jax.random.bernoulli(jax.random.PRNGKey(31337), 0.5, (EVAL_COV, n)).astype(jnp.float64)
    C = 1.0 - 2.0 * jnp.mod(z @ G.T, 2.0)

    def moments(masks):
        out = []
        for lo in range(0, len(masks), 1024):
            F = jnp.mod(jnp.asarray(masks[lo:lo + 1024]) @ G.T, 2.0)
            out.append(jnp.cos(C @ (2.0 * F * theta[None, :]).T).mean(0))
        return np.asarray(jnp.concatenate(out))

    m1, m2 = moments(singles), moments(pairs)
    i, j = np.array(list(itertools.combinations(range(n), 2))).T
    covariance_error.mean_pair = float(m2.mean())
    model = m2 - m1[i] * m1[j]
    s = 1.0 - 2.0 * test
    mean = s.mean(0)
    data = (s.T @ s / len(s))[i, j] - mean[i] * mean[j]
    return float(np.sqrt(np.mean((model - data) ** 2)))


def main() -> None:
    problem, n, name, spec, mode, seed = (sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5],
                                          int(sys.argv[6]))
    spec = f"g{spec}" if spec.isdigit() else spec
    cosine = float(os.environ.get("COSINE", 0))  # fraction of the steps over which the rate decays to zero
    steps, data_seed = int(os.environ.get("STEPS", 16000)), int(os.environ.get("DATA_SEED", n))
    every = int(os.environ.get("EVAL", 1000))
    data_init = os.environ.get("INIT") == "data"
    probe_every = int(os.environ.get("PROBE", 0))
    lam, base = (float(spec[4:].split("-")[0]), spec.split("-", 1)[1]) if spec.startswith("dmix") else (None, spec)
    base = f"g{base}" if base.isdigit() else base
    sample = kernel(base, n)
    label = f"b{spec[1:]}" if spec[0] == "g" else spec
    ops = mode[:1] == "P" and not mode.startswith("Ph")
    tag = f"{problem}-n{n}-{name}-{label}-{mode}-seed{seed}" + ("" if ops or mode[:1] == "F" and mode[1:] in ("fp64", "fp32", "fp16", "bf16") else "-fp32") + (f"-T{steps}" if steps != 16000 else "") + (
        f"-D{data_seed}" if data_seed != n else "") + ("" if not cosine else "-cos" if cosine == 1 else f"-cos{cosine:g}") + (f"-N{N_ROWS}" if N_ROWS != 5000 else "") + (f"-lr{LR:g}" if LR != 1e-3 else "") + ("-initdata" if data_init else "") + (
        f"-beta{CW_BETA:g}" if problem == "curieweiss" else "")
    clock = time.time()
    cw = None
    if problem == "cw":
        from iqp_cond.encoders.base import _select_condition
        from experiments.precision_pilot.datasets import DATA, load
        from experiments.precision_pilot.evaluate import exact_metrics
        cw, saved = load("curie_weiss"), np.load(DATA / "curie_weiss.npz")
        weights = [int(w) for w in saved["expected_weights"]]
        assert ops and n == 16 and name == "w2" and spec == "mix" + "-".join(map(str, weights)), \
            "Curie-Weiss runs P modes at 16 qubits, student w2, kernel mix2-5-7"
        rows, test, truth, gens = cw.targets, None, None, np.asarray(cw.model.generators)
        cells = [kernel(f"g{w}", n) for w in weights]
        conditions = [_select_condition(cw.model.encoder, c) for c in range(len(rows))]
        R0 = np.nan
        C = np.array([[max(2.0, float(np.median([kernel_rank(r, cell, np.random.default_rng(40000 + seed + 7 * k), exact=True)
                                                  for k in range(3)]))) for cell in cells] for r in rows])
        cell_rng = np.random.default_rng([seed, 11])
    else:
        rows, test, truth = problem_data(problem, n, np.random.default_rng(data_seed))
        gens = student(name, n)
        if lam is not None:
            P = data_mixture(rows, kernel_weights(base, n, sample), lam)
            sample = lambda rng, size, X=states(n): X[rng.choice(2**n, size, p=P)]
        if rank_file := os.environ.get("RANK_FILE"):
            entry = json.loads(Path(rank_file).read_text())[f"{problem}-{n}-{len(rows)}-{spec}"]
            if hashlib.sha256(rows.astype(np.uint8).tobytes()).hexdigest() != entry["rows"]:
                raise ValueError(f"Training sample differs from the one used to estimate C for {tag}")
            C, R0 = entry["rank"], np.nan
        else:
            R0 = max(2.0, float(np.median([kernel_rank(rows, sample, np.random.default_rng(40000 + seed + 7 * k)) for k in range(3)])))
            C = gram_constant(rows, P) if lam is not None else max(2.0, float(np.median(
                [kernel_rank(rows, sample, np.random.default_rng(40000 + seed + 7 * k), exact=True) for k in range(3)])))
    N = rows.shape[-2]
    m = len(gens)
    G, rows_j = jnp.asarray(gens), jnp.asarray(rows)
    test_j = None if test is None else jnp.asarray(test)
    eval_masks = jnp.asarray(sample(np.random.default_rng(424242), EVAL_R))
    eval_z = jax.random.bernoulli(jax.random.PRNGKey(424243), 0.5, (EVAL_S, n)).astype(jnp.float64)
    if mode in ("all", "Cg") and n <= 22:
        w_all = P if lam is not None else kernel_weights(spec, n, sample)
        keep = w_all > 0
        masks_all = jnp.asarray(states(n)[keep], jnp.float32)
        w_all = jnp.asarray(w_all[keep], jnp.float32)
        hist = np.bincount((rows @ (1 << np.arange(n))).astype(np.int64), minlength=2**n) / len(rows)
        t_all = jnp.asarray(np.asarray(wht(jnp.asarray(hist), n))[keep], jnp.float32)
        support = int(keep.sum())
    if mode == "all":
        assert n <= 22, "every mask is enumerated up to 22 qubits; above, use J<N>x1048576"
        S, R = N, support
    elif mode.startswith("J"):
        S, R = (int(x) for x in mode[1:].split("x"))
    elif mode in ("R0", "BR"):
        S, R = N, max(2, int(2 ** np.ceil(np.log2(R0))))
    elif mode == "C":
        S, R = N, int(np.ceil(C))
    elif mode.startswith("Ck"):
        S, R = N, max(2, int(np.ceil(float(mode[2:]) * C)))
    elif mode.startswith("Rf"):
        S, R = N, int(mode[2:])
    elif mode.startswith("Cs"):
        S, R = max(2, int(round(float(mode[2:]) * N))), int(np.ceil(C))
    elif mode == "Cg":
        S, R, exact_from = N, int(2 ** np.ceil(np.log2(C))), None
    elif mode.startswith("F") and mode[1:] in ("fp64", "fp32", "fp16", "bf16"):
        S, R = N, int(np.ceil(C))
        from experiments.published_recipes import gpu_recipe
        weight_g = gens.sum(1)
        first_g = jnp.asarray(np.argmax(gens, 1))
        second_g = jnp.asarray(np.where(weight_g == 2, n - 1 - np.argmax(gens[:, ::-1], 1), -1))
        low = None if mode == "Ffp64" else mode[1:]
    elif ops:
        S, R = N, np.ceil(C).astype(int) if cw else int(np.ceil(C))
        import iqp_cond as ciqp
        from iqp_cond._precision import _ELEMENT_FORMATS, _round
        from iqp_cond.estimator import _generator_supports
        from iqp_cond.loss import _Entries, _mmd_from_entries
        from experiments.published_recipes.gpu_recipe import targets
        group = ("gemm_inputs", "phases", "cosines", "ratios", "phase_gradient")
        knobs = dict.fromkeys((*group, "statistics", "gemm_accumulate", "backward_accumulate"), "fp32")
        stored, sr = None, []
        for item in filter(None, mode[1:].split("+")):
            knob, fmt = item.split(".")
            if knob == "base":
                knobs.update(dict.fromkeys(group, fmt))
            elif knob == "sr":
                sr.append(fmt)
            elif knob == "stored":
                stored = fmt
            else:
                assert knob in knobs, f"unknown operation {knob}"
                knobs[knob] = fmt
        assert knobs["phase_gradient"] != "fp16", "fp16 backward input needs loss scaling: use the F modes"
        rounded = tuple(k for k in sr if k != "stored")
        precision = ciqp.Precision(**knobs, variant="split",
                                   accumulation="hardware", rounding=rounded or "nearest")
        encoder = ciqp.AngleEncoder(np.zeros((1, 1, n)), axes=("Y" * n,))
        supports = _generator_supports(G)  # iqp-cond v0.12.0 signature
        if spec.startswith("mix") and not cw:
            bands = widths(spec, n)
            samplers = [kernel(f"g{x:g}", n) for x in bands]
            mass = 1 - (1 - bands / n)**n
            shares = mass / mass.sum()
            counts = np.ceil(R * shares).astype(int)
            mask_weights = jnp.asarray(np.repeat(shares / counts, counts))[None]
            R = int(counts.sum())
        else:
            mask_weights = None
        def operation_loss(th, masks, z, t, t_sq, key, enc):
            w = mask_weights if mask_weights is not None else jnp.full((1, len(masks)), 1.0 / len(masks))
            entries = _Entries(masks[None], w, z[None, None], t[None], t_sq[None])
            return _mmd_from_entries(th, G, supports, enc, (entries,), precision=precision, rounding_key=key).loss

        ops_grad = jax.jit(jax.grad(operation_loss))
    elif mode.startswith("R0d"):
        S, R = N, max(2, int(2 ** np.ceil(np.log2(R0))) // int(mode[3:]))
    elif mode.startswith("Ph"):
        R_early, R_late, switch = (int(x) for x in mode[2:].split("-"))
        S, R = N, R_early
    else:
        S, R = N, int(2 ** np.ceil(np.log2(R0)))
    if os.environ.get("MATCH") == "1" and mode[:2] in ("Ck", "Rf", "Cs"):  # equal compute with R = ceil(C), S = N
        steps = max(steps, int(round(steps * np.ceil(C) * N / (R * S))))
        tag += "-eq"
    if problem == "curieweiss":
        from experiments.precision_study import curie_weiss
        cw_t, cw_m2 = jnp.asarray(curie_weiss.moments(n, CW_BETA)), curie_weiss.m2(n, CW_BETA)
        target = lambda a: cw_t[a.sum(1).astype(jnp.int32)]  # noqa: E731
    if problem == "hamming":
        from experiments.precision_study import hamming
        hb_c = jnp.asarray(hamming.centres(n))
        target = lambda a: (1 - 2 * hamming.P) ** a.sum(1) * (1 - 2 * jnp.mod(a @ hb_c.T, 2)).mean(1)  # noqa: E731
    if problem == "chain":
        from experiments.precision_study import chain
        chain_t = jnp.asarray(chain.bonds(n))
        target = lambda a: chain.moments(a, chain_t, jnp)  # noqa: E731
    exact = None
    if truth is not None:
        X = jnp.asarray(states(n))
        w = kernel_weights(base, n, kernel(base, n))
        weights, t_truth, truth_j = jnp.asarray(w / w.sum()), wht(jnp.asarray(truth), n), jnp.asarray(truth)
        exact = jax.jit(lambda th: (jnp.sum(weights * (wht(law(th, G, X), n) - t_truth) ** 2),
                                    0.5 * jnp.sum(jnp.abs(law(th, G, X) - truth_j))))
    print(f"{tag}: m {m}, N {N}, R_0 {R0:.1f}, C {np.mean(C):.1f}, start S {S} R {R} (data {time.time() - clock:.0f} s)", flush=True)
    if cw:
        theta = jnp.asarray(cw.initial_params(1000 + seed))
    elif os.environ.get("START") == "teacher":
        assert (problem, name, n) == ("teacher", "own", 16)
        theta = jnp.asarray(teacher(16, 1)[1] + np.random.default_rng(1000 + seed).normal(0, 0.005, m))
        tag = tag.replace("-cos", "-cos-warm")
    elif data_init:  # the boosting paper's covariance initialisation, the same for every seed
        from iqp_cond.initialization import parameters_from_data
        theta = jnp.asarray(parameters_from_data(rows, gens))
    else:
        theta = jnp.asarray(np.random.default_rng(1000 + seed).normal(0.0, 1.0 / np.sqrt(m), m))
    if ops and stored:
        theta = _round(theta, _ELEMENT_FORMATS[stored]).astype(jnp.float64)
    optimizer = (optax.adam(optax.cosine_decay_schedule(float(saved["learning_rate"]), steps, alpha=0.1), b1=float(saved["b1"]),
                            b2=float(saved["b2"]), eps=1e-8) if cw else optax.adam(optax.join_schedules(
        [optax.constant_schedule(LR), optax.cosine_decay_schedule(LR, round(cosine * steps))], [steps - round(cosine * steps)]) if cosine else LR))
    state = optimizer.init(theta)
    key = jax.random.PRNGKey(seed)
    refresh = int(os.environ.get("REFRESH", "1"))
    if refresh != 1:
        assert mode == "Ck0.25" and refresh in (4, 16, 64, steps)
        tag += f"-refresh{refresh}"
    mrng = np.random.default_rng([seed, 7])
    e_num = e_g2 = e_q = 0.0
    curve, log, kept, probes, cost = [], [], [], [], 0
    if probe_every:
        probe_masks = jnp.asarray(sample(np.random.default_rng(515151), 4096), jnp.float32)
        probe_t = jnp.mean(1.0 - 2.0 * jnp.mod(jnp.asarray(rows, jnp.float32) @ probe_masks.T, 2.0), axis=0)
        probe_key = jax.random.PRNGKey(626262)
    out = HERE / "bench"
    out.mkdir(exist_ok=True)
    for step in range(steps + 1):
        if probe_every and step % probe_every == 0:
            probe_key, sub = jax.random.split(probe_key)
            zp = jax.random.bernoulli(sub, 0.5, (N, n)).astype(jnp.float32)
            gp, Mp, Qp, Wp, MKp = (float(x) if np.ndim(x) == 0 else np.asarray(x, np.float64)
                                   for x in table_chunked(theta.astype(jnp.float32), G.astype(jnp.float32), probe_masks, zp, probe_t))
            Rp = probe_masks.shape[0]
            probes.append((step, Rp * Mp, Rp * (Mp - MKp), Rp * MKp, (Rp * Qp - Wp) / (Rp - 1), Qp, float(gp @ gp) - Mp - Qp,
                           float(gp @ gp)))
        if step % every == 0 or step in EARLY or step == steps:
            if cw:
                scores = exact_metrics(cw, np.asarray(theta))
                row = [step, np.nan, np.nan, np.nan, scores["exact_mmd"], scores["tvd"], scores["grid_mean_tvd"]]
            else:
                row = [step, heldout(theta, G, test_j, eval_masks, eval_z), heldout(theta, G, rows_j, eval_masks, eval_z),
                       covariance_error(theta, G, test, n)]
                if problem == "curieweiss":  # columns 4 and 5: MMD^2 to the truth, relative error of <m^2>
                    model_m2 = 1.0 / n + (n - 1.0) / n * covariance_error.mean_pair
                    row += [truth_mmd(theta, G, target, eval_masks, eval_z), model_m2 / cw_m2 - 1.0]
                if problem in ("hamming", "chain"):  # column 4: MMD^2 to the truth (column 5 unused)
                    row += [truth_mmd(theta, G, target, eval_masks, eval_z), np.nan]
            if exact is not None:
                row += [float(x) for x in exact(theta)]
            curve.append(row)
            kept.append(np.asarray(theta))
            np.savez(out / f"{tag}.npz", curve=np.array(curve), rule_log=np.array(log), kept=np.array(kept), probes=np.array(probes), cost=cost,
                     R0=R0, C=C, m=m, N=N, S=S, R=R, seconds=time.time() - clock, done=step == steps)
            print(f"  step {step}: held-out {row[1]:.5g}, train {row[2]:.5g}, cov {row[3]:.4g}"
                  + (f", truth {row[4]:.4g}, col5 {row[5]:.4g}" if len(row) > 4 else "") + f"; S {S} R {R}; "
                  f"{time.time() - clock:.0f} s", flush=True)
        if step == steps:
            break
        if mode == "all" or (mode == "Cg" and exact_from is not None):
            key, sub = jax.random.split(key)
            z = jax.random.bernoulli(sub, 0.5, (S, n)).astype(jnp.float32)
            g = gradient_all(theta.astype(jnp.float32), G.astype(jnp.float32), masks_all, w_all, z, t_all).astype(jnp.float64)
            cost += S * R
            updates, state = optimizer.update(g, state)
            theta = optax.apply_updates(theta, updates)
            continue
        if mode.startswith("Ph"):
            R = R_early if step < switch else R_late
        if mode.startswith("F") and mode[1:] in ("fp64", "fp32", "fp16", "bf16"):
            fmasks = jnp.asarray(sample(mrng, R))
            key, sub = jax.random.split(key)
            fz = jax.random.bernoulli(sub, 0.5, (S, n)).astype(jnp.float64)
            with jax.default_matmul_precision("highest" if low in (None, "fp32") else "default"):  # as format_large.py
                g = gpu_recipe.bandwidth_step(theta, fz, lambda lo, size: fmasks[lo:lo + size], R, rows_j, first_g,
                                              second_g, low)[1]
            cost += S * R
            updates, state = optimizer.update(g, state)
            theta = optax.apply_updates(theta, updates)
            continue
        if cw:  # one (beta, weight) cell per step, its targets on 256 pool rows drawn with replacement
            c, b = cell_rng.integers(len(rows)), cell_rng.integers(len(cells))
            masks = jnp.asarray(cells[b](mrng, R[c, b]))
        elif ops and spec.startswith("mix"):
            masks = jnp.asarray(np.concatenate([draw(mrng, count) for draw, count in zip(samplers, counts, strict=True)]))
        else:
            # Keep each step's candidate draw paired across all refresh intervals.
            candidate = sample(mrng, R)
            if step % refresh == 0:
                masks = jnp.asarray(candidate)
        if ops:  # the draws of the F branch, so P and F runs of a seed pair
            key, sub = jax.random.split(key)
            if cw:
                z = conditions[c].sample(sub, S).reshape(S, n).astype(jnp.float64)
                target_rows, enc = rows_j[c][cell_rng.integers(N, size=256)], conditions[c]
            else:
                z = jax.random.bernoulli(sub, 0.5, (S, n)).astype(jnp.float64)
                target_rows, enc = rows_j, encoder
            g = ops_grad(theta, masks, z, *targets(target_rows, masks), jax.random.fold_in(jax.random.key(20_000 + seed), step),
                         enc)  # stochastic rounding: its own key root
        else:
            chunk = min(4096, 2**27 // N)  # at most 2^27 row-mask entries (1 GB) per piece
            t = jnp.concatenate([jnp.mean(1.0 - 2.0 * jnp.mod(rows_j @ masks[lo:lo + chunk].T, 2.0), axis=0)
                                 for lo in range(0, masks.shape[0], chunk)])
            key, sub = jax.random.split(key)
            z = jax.random.bernoulli(sub, 0.5, (S, n)).astype(jnp.float64)
            g, M, Q, W, M_K = (x.astype(jnp.float64) for x in table_chunked(*(jnp.asarray(x, jnp.float32) for x in (theta, G, masks, z, t))))
        cost += S * len(masks)
        if mode == "Cg":
            G2 = float(g @ g - M - Q + M_K)
            C_g = float(R * M) / G2 if G2 > 0 else np.inf
            R_new = 2 * R if C_g > R else int(2 ** np.ceil(np.log2(max(C_g, C, 2.0))))
            if n <= 22 and R_new >= support:
                exact_from, R_new = step + 1, support
            if R_new != R or step % every == 0:
                log.append((step, R, R_new, C_g, G2, float(M + Q)))
            R = R_new
        if mode == "BR":
            Q_off = float((R * Q - W) / (R - 1))
            R_hat = float(R * M) / Q_off if Q_off > 0 else np.inf
            R_new = 2 * R if not np.isfinite(R_hat) else int(2 ** np.ceil(np.log2(max(R_hat, R0, 2.0))))
            if R_new != R or step % every == 0:
                log.append((step, R, R_new, R_hat, float(R * M), Q_off))
            R = R_new
        if mode == "E2":
            G2 = float(g @ g - M - Q)
            Q_off = float((R * Q - W) / (R - 1))
            e_num = B2 * e_num + (1.0 - B2) * float(R * M)
            e_g2 = B2 * e_g2 + (1.0 - B2) * G2
            e_q = B2 * e_q + (1.0 - B2) * Q_off
            den = max(e_g2, 0.0) + e_q
            if den > 0:
                target = e_num / den
                R_new = int(2 ** np.ceil(np.log2(max(target, R0, 2.0))))
                if R_new != R or step % every == 0:
                    log.append((step, S, R, R_new, target, e_num, e_g2, e_q, float((M - M_K) / M)))
                R = R_new
        updates, state = optimizer.update(g, state)
        theta = optax.apply_updates(theta, updates)
        if ops and stored:
            theta = _round(theta, _ELEMENT_FORMATS[stored],
                           jax.random.fold_in(jax.random.key(10_000 + seed), step) if "stored" in sr else None).astype(jnp.float64)
        if not bool(jnp.all(jnp.isfinite(theta))):
            np.savez(out / f"{tag}.npz", curve=np.array(curve), rule_log=np.array(log), kept=np.array(kept), probes=np.array(probes), cost=cost,
                     R0=R0, C=C, m=m, N=N, seconds=time.time() - clock, done=False, broken=step)
            print(f"stopped {tag}: non-finite parameters at step {step}", flush=True)
            return
    print(f"done {tag}: {time.time() - clock:.0f} s", flush=True)


if __name__ == "__main__":
    main()
