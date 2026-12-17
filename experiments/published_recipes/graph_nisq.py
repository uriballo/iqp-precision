"""The 28-qubit (8-node) graph models of the shallow-IQP paper (arXiv:2511.05267, IQP-NISQ repository) retrained with
the precision paper's guideline, everything else of their final training kept.

The models are the ones the paper reports: per dataset, the run that their sim_analysis_best_runs.csv selected over
every run and rank by sample metrics (highest bipartite % for Bipartite, lowest degree TVD for ER), retrained here with
that run's own configuration (graphs/theirs.py paper_setup and --prepare-paper, their code, random_seed = seed):
- common: the graph's strict upper triangle as 28 bits, one qubit per edge; the Aachen gate set on qubits 0-27 (28
  single-qubit and 28 two-qubit X generators per layer, num_layers of the run); IQPopt's mmd_loss_iqp on the whole
  dataset (no split), n_ops masks and n_samples samples per bandwidth and step, identity masks included; Adam at the
  run's constant learning rate, 1000 steps, fp64 (iqpopt enables x64); initialize_from_data * initialization_multiplier;
  their restart selection took the last-step training loss, ours the mean over the last 1% of steps (every arm);
- the 20260116 runs (ER all, Bipartite Medium rank_8), hpo/hpo.py of the repository: five bandwidths
  median_heuristic(data) * sigma_multiplier * (2e-3, 2e-2, 2e-1, 1, 2), three restarts with 0.01 N(0, 1) init noise,
  n_ops = n_samples = 2000;
- run_20260110_121737 (Bipartite Dense, 3 layers, and Sparse), hpo/hpo.py at IQP-NISQ 76699dd: one bandwidth
  median * sigma_multiplier, one run, no init noise, and (inferred, graphs/README.md) n_ops = n_samples = 200.

Arms (restarts as the run's in every arm; B bandwidths):
  published         their S = n_samples and R = n_ops per bandwidth, IQPopt's estimator (loss.make_loss, identity masks drawn and counted),
                    constant learning rate, 1000 steps, fp64
  published-cos     the same with the learning rate decayed to zero by a cosine over the run
  guideline-cos     the library loss (iqp_cond.loss.mmd, nonidentity masks) per bandwidth with S = N and
                    R = max(2, ceil(C_joint / B)), C_joint the sampling rank of the joint kernel of the bandwidths
                    (their loss is a mixture of bandwidths, so C_joint is a total budget; C for B = 1), cosine decay,
                    1000 steps, the paper's precision recipe (batch2.RECIPE)
  guideline-cos-eq  the same, trained until the cumulative S R (summed over bandwidths and steps) reaches the published
                    arm's nominal 1000 * B * n_samples * n_ops (identity masks counted, Table II's protocol; the
                    nonidentity budgets go to config.yaml), at least 1000 steps; its checkpoints are scored too
Scoring (evaluate): the exact output distribution (2^28 probabilities, one Walsh-Hadamard transform); the exact test and
training MMD^2 under their training kernel (per bandwidth and averaged, unbiased data term); the library's Monte Carlo
test MMD^2 on observables and reference samples shared by every model (fold_in(PRNGKey(EVAL_KEY), bandwidth, draw));
and their graph metrics (analyze_sim_results.analyze_samples: edge probability, bipartite %, degree TVD against
Binomial(7, the dataset's mean density); enrich_nisq_stats: mean spectral bipartivity and their sample MMD^2 against the
training graphs with bandwidths median * (2e-3, ..., 2)) on shots drawn from the exact distribution. Test graphs:
graphs/data/<dataset>-test.npy (theirs.py --test-sets, fresh runs of their generators), shared by every arm.

Usage, from the worktree root (LIB: the guideline-rename library src tree, first on PYTHONPATH):
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.graph_nisq DATASET ARM SEED
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.graph_nisq --sizes
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.graph_nisq --released [DATASET ...]
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.graph_nisq --evaluate FOLDER [FOLDER ...]
DATASET is 8N_{Bipartite,ER}_{Sparse,Medium,Dense}. Env: STEPS caps the steps per restart, RESTARTS the restarts (smoke
tests); EVAL=0 skips the scoring; EVAL_SHOTS (512,10000), EVAL_OBSERVABLES and EVAL_SAMPLES (2048), EVAL_DRAWS (10)
size it. Output: graph_runs/<dataset>-<arm>-seed<seed>/ with restart<r>.npz (initial_params, final_params,
train_losses, seconds), params.npy (the selected restart), checkpoints/, config.yaml, NOTE.md, metrics.yaml and
samples_<shots>.npy. A killed job resumes from resume.pkl (written at every checkpoint) and the finished restarts.
"""

from __future__ import annotations

import math
import os
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import optax
import yaml
from scipy.stats import binom

import iqp_cond as ciqp
from iqp_cond.loss import mmd
from iqp_cond.operators import mmd_operator_probability
from experiments.published_recipes import batch2
from experiments.published_recipes.curie_weiss.joint_rank import variance_terms
from experiments.published_recipes.loss import make_loss

HERE = Path(__file__).parent
DATA = HERE / "graphs" / "data"
RUNS = HERE / "graph_runs"
DATASETS = [f"8N_{t}_{d}" for t in ("Bipartite", "ER") for d in ("Sparse", "Medium", "Dense")]
SEEDS = (666, 1, 2, 3)
ARMS = {  # arm -> (their S and R, cosine decay, cumulative S R of the published arm)
    "published": (True, False, False),
    "published-cos": (True, True, False),
    "guideline-cos": (False, True, False),
    "guideline-cos-eq": (False, True, True),
}
STEPS = int(os.environ.get("STEPS", 10**9))
RESTARTS = int(os.environ.get("RESTARTS", 3))  # capped by the run's own restarts
BLOCK, CHECKPOINTS = 500, 10  # steps per compiled scan; checkpoints per restart
EVAL = os.environ.get("EVAL", "1") == "1"
EVAL_SHOTS = tuple(int(s) for s in os.environ.get("EVAL_SHOTS", "512,10000").split(","))
EVAL_OBSERVABLES = int(os.environ.get("EVAL_OBSERVABLES", 2048))
EVAL_SAMPLES = int(os.environ.get("EVAL_SAMPLES", 2048))
EVAL_DRAWS = int(os.environ.get("EVAL_DRAWS", 10))
EVAL_KEY = 666
THEIR_EVAL_MULTIPLIERS = (2e-3, 2e-2, 2e-1, 1.0, 2.0)  # enrich_nisq_stats: no sigma_multiplier
CHUNK = 2**20  # elements per numpy block in the exact distribution


def load_start(name: str, seed: int) -> dict:
    with np.load(DATA / f"{name}-paper-seed{seed}.npz") as start:
        return {k: start[k] for k in start.files}


def sampling_ranks(data: np.ndarray, sigmas, seed: int = 0) -> tuple[list[float], float]:
    """(C per bandwidth, C_joint of the equal mixture), as joint_rank.joint_rank_exact: the pair terms in closed form
    from the rows' Hamming distances, only E[Var^2] drawn (512 masks). The loss weights bandwidth b's nonidentity
    observables by their mass m_b = 1 - (1 - p_b)^n, so the mixture kernel is sum_b pi_b m_b K_b (K_b the kernel of the
    nonidentity law) and C_joint + 1 = sum_b (w_b^2 / pi_b) E[Var^2]_b N^2 / ||H sum_b w_b K_b H||_F^2 with w = pi m. The
    kernel is (1 - 2p)^d computed directly, since the log form of joint_rank_exact and iqp_cond.gram_constants is NaN
    where p rounds to 1/2 (sigma below about 0.1: there the kernel is the delta kernel)."""
    N, n = data.shape
    distances = (data[:, None, :] != data[None, :, :]).sum(-1)
    num = variance_terms(data[None], sigmas, np.random.default_rng(seed))[0]

    def centred(gram):  # ||H K H||_F^2 with H the centring matrix
        rows = gram.sum(1)
        return np.sum(gram**2) - 2 / N * np.sum(rows**2) + rows.sum() ** 2 / N**2

    grams, mass = [], []
    for sigma in sigmas:
        p = float(mmd_operator_probability(sigma))
        identity = (1 - p) ** n
        grams.append(((1 - 2 * p) ** distances - identity) / (1 - identity))
        mass.append(1 - identity)
    pi = 1 / len(sigmas)
    w = pi * np.array(mass)
    own = np.array([centred(g) for g in grams]) / N**2
    joint = np.sum(w**2 / pi * num) * N**2 / centred(sum(wb * g for wb, g in zip(w, grams))) - 1
    return (num / own - 1).tolist(), float(joint)


def sizes(name: str, arm: str, start: dict) -> dict:
    """Per bandwidth S and R, the sampling ranks, and the steps per restart."""
    data, sigmas = start["data"].astype(np.float64), [float(s) for s in start["sigmas"]]
    theirs, _, equal = ARMS[arm]
    C, C_joint = sampling_ranks(data, sigmas)
    B, published_steps = len(sigmas), int(start["n_iters"])
    if theirs:
        S, R = [int(start["n_samples"])] * B, [int(start["n_ops"])] * B
    else:
        S, R = [len(data)] * B, [max(2, math.ceil(C_joint / B))] * B
    # Nonidentity masks per step: IQPopt's R counts identity masks (expected share (1 - p)^n), the library's does not.
    mass = [1 - (1 - float(mmd_operator_probability(sigma))) ** data.shape[1] for sigma in sigmas]
    nonidentity = sum(s * r * (m if theirs else 1.0) for s, r, m in zip(S, R, mass))
    published_nonidentity = int(start["n_samples"]) * int(start["n_ops"]) * sum(mass)
    steps = published_steps
    if equal:  # the nominal budget, identity masks included, as Table II's protocol
        target = published_steps * B * int(start["n_samples"]) * int(start["n_ops"])
        steps = max(published_steps, -(-target // sum(s * r for s, r in zip(S, R))))
    return dict(S=S, R=R, C=C, C_joint=C_joint, steps=min(steps, STEPS), budget_steps=steps, mass=mass,
                S_R_nonidentity_per_step=float(nonidentity),
                published_S_R_nonidentity_total=float(published_steps * published_nonidentity))


def make_value_and_grad(arm: str, start: dict, S, R):
    """value_and_grad(params, key) of the arm's loss, the masks and samples drawn from the step key."""
    gens, data = start["generators"], start["data"].astype(np.float64)
    sigmas, n = [float(s) for s in start["sigmas"]], gens.shape[1]
    if ARMS[arm][0]:  # IQPopt's estimator in fp64: Bernoulli(p) masks, identity included, uniform samples
        loss = make_loss(gens, data, False, "fp64")
        probabilities = [float(mmd_operator_probability(s)) for s in sigmas]

        def their_loss(params, key):
            draws = jax.random.split(key, 2 * len(sigmas) + 1)
            masks = [jax.random.bernoulli(draws[2 * b], p, (R[b], n)).astype(jnp.float64)
                     for b, p in enumerate(probabilities)]
            samples = [jax.random.bernoulli(draws[2 * b + 1], 0.5, (S[b], n)).astype(jnp.float64)
                       for b in range(len(sigmas))]
            return loss(params, masks, samples, draws[-1])

        return jax.value_and_grad(their_loss)
    states, gens, targets = batch2.encoder(n, False), jnp.asarray(gens, jnp.float64), jnp.asarray(data)[None]

    def guideline_loss(params, key):  # batch2.make_step's loss: one library call per bandwidth, averaged
        keys = jax.random.split(key, len(sigmas))
        return sum(mmd(params, gens, states, targets, keys[b], sigmas=(sigmas[b],), n_observables=R[b],
                       n_samples=S[b], precision=batch2.RECIPE).loss for b in range(len(sigmas))) / len(sigmas)

    return jax.value_and_grad(guideline_loss)


def train_restart(arm: str, start: dict, plan: dict, restart: int, folder: Path) -> dict:
    """One restart: their key chain (each step uses split(key)[0] and carries split(key)[1], as iqpopt's turbo loop),
    at most BLOCK steps per compiled scan, a checkpoint and resume state every 1/CHECKPOINTS of the run."""
    steps, rate = plan["steps"], float(start["learning_rate"])
    value_and_grad = make_value_and_grad(arm, start, plan["S"], plan["R"])
    optimizer = optax.adam(optax.cosine_decay_schedule(rate, steps) if ARMS[arm][1] else rate)

    def step(carry, _):
        theta, opt_state, key = carry
        subkey, key = jax.random.split(key)
        value, grad = value_and_grad(theta, subkey)
        updates, opt_state = optimizer.update(grad, opt_state, theta)
        return (optax.apply_updates(theta, updates), opt_state, key), value

    scans = {}
    theta = jnp.asarray(start["inits"][restart])
    carry, losses, spent = (theta, optimizer.init(theta), jnp.asarray(start["restart_keys"][restart])), [], 0.0
    resume = folder / "resume.pkl"
    if resume.exists():
        saved_restart, carry, losses, spent = pickle.loads(resume.read_bytes())
        assert saved_restart == restart, (saved_restart, restart)
        print(f"  restart {restart}: resumed at step {len(losses)}", flush=True)
    every = -(-steps // CHECKPOINTS)
    (folder / "checkpoints").mkdir(exist_ok=True)
    began = time.time() - spent
    while len(losses) < steps:
        length = min(BLOCK, every - len(losses) % every, steps - len(losses))
        if length not in scans:
            scans[length] = jax.jit(lambda c, length=length: jax.lax.scan(step, c, None, length=length))
        carry, values = scans[length](carry)
        losses.extend(np.asarray(values, np.float64).tolist())
        if not np.all(np.isfinite(values)):
            raise FloatingPointError(f"non-finite loss before step {len(losses)}")
        done = len(losses)
        if done % every == 0 or done == steps:
            np.save(folder / "checkpoints" / f"restart{restart}-step{done:07d}.npy", np.asarray(carry[0]))
            state = jax.device_get((restart, carry, losses, time.time() - began))
            (folder / "resume.tmp").write_bytes(pickle.dumps(state))
            (folder / "resume.tmp").replace(resume)
            print(f"  restart {restart} step {done}: loss {losses[-1]:.6g} ({time.time() - began:.0f} s)", flush=True)
    resume.unlink(missing_ok=True)
    return dict(initial_params=np.asarray(start["inits"][restart], np.float64), final_params=np.asarray(carry[0]),
                train_losses=np.asarray(losses), seconds=time.time() - began)


# Scoring: the exact distribution, exact and Monte Carlo MMD^2, their graph metrics.

def walsh_hadamard(x: np.ndarray) -> np.ndarray:
    """Unnormalised Walsh-Hadamard transform in place, in blocks of CHUNK elements (no full-size temporaries)."""
    n = int(np.log2(x.size))
    for q in range(n):
        half = 2**q
        if 2 * half <= CHUNK:
            pairs = x.reshape(-1, 2, half)
            rows = CHUNK // (2 * half)
            for lo in range(0, len(pairs), rows):
                a, b = pairs[lo:lo + rows, 0], pairs[lo:lo + rows, 1]
                t = a - b
                a += b
                b[...] = t
        else:
            for start in range(0, x.size, 2 * half):
                for lo in range(0, half, CHUNK):
                    a, b = x[start + lo:start + lo + CHUNK], x[start + half + lo:start + half + lo + CHUNK]
                    t = a - b
                    a += b
                    b[...] = t
    return x


def distribution(params: np.ndarray, gens: np.ndarray) -> np.ndarray:
    """The model's exact output distribution, float32, index bit q = qubit q = edge q: the amplitude of x is
    2^-n sum_z (-1)^(x.z) exp(i sum_j theta_j (-1)^(g_j.z)) (IQPopt's circuit, exp(i theta X_g) on |0>)."""
    n = gens.shape[1]
    masks = (gens.astype(np.int64) @ (1 << np.arange(n))).astype(np.uint32)
    state = np.empty(2**n, np.complex64)
    for lo in range(0, 2**n, CHUNK):
        z = np.arange(lo, lo + CHUNK, dtype=np.uint32)
        phase = np.zeros(CHUNK)
        for mask, theta in zip(masks, params):
            phase += theta * (1.0 - 2.0 * (np.bitwise_count(z & mask) & 1))
        state[lo:lo + CHUNK] = np.exp(1j * phase)
    walsh_hadamard(state)
    probs = np.empty(2**n, np.float32)
    for lo in range(0, 2**n, CHUNK):
        probs[lo:lo + CHUNK] = np.abs(state[lo:lo + CHUNK]) ** 2 / 4.0**n
    return probs


def sample(probs: np.ndarray, shots: int, n: int, rng) -> np.ndarray:
    """Shots from the distribution: a block by its mass, then an index within the block."""
    width = min(2**16, probs.size)
    blocks = probs.reshape(-1, width)
    mass = blocks.sum(1, dtype=np.float64)
    index = []
    for block, count in enumerate(rng.multinomial(shots, mass / mass.sum())):
        if count:
            p = blocks[block].astype(np.float64)
            index.append(block * width + rng.choice(width, count, p=p / p.sum()))
    index = rng.permutation(np.concatenate(index))
    return ((index[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)


def exact_mmd(moments: np.ndarray, rows: np.ndarray, sigmas) -> list[float]:
    """Per bandwidth, sum over masks a of w(a) [mu_a^2 - 2 mu_a t_a + (N t_a^2 - 1)/(N - 1)], with the model moments
    mu (the Walsh-Hadamard transform of the distribution) exact: the expectation of their training loss, with the
    rows' unbiased data term. w(a) = p^|a| (1 - p)^(n - |a|); the identity mask adds zero."""
    N, n = rows.shape
    t = np.zeros(2**n, np.float32)
    np.add.at(t, rows.astype(np.int64) @ (1 << np.arange(n)), 1.0 / N)
    walsh_hadamard(t)
    weights = []
    for sigma in sigmas:
        p = float(mmd_operator_probability(sigma))
        weights.append(np.array([p**k * (1 - p) ** (n - k) for k in range(n + 1)]))
    totals = np.zeros(len(sigmas))
    for lo in range(0, 2**n, CHUNK):
        k = np.bitwise_count(np.arange(lo, lo + CHUNK, dtype=np.uint32))
        mu, data = moments[lo:lo + CHUNK].astype(np.float64), t[lo:lo + CHUNK].astype(np.float64)
        terms = mu**2 - 2 * mu * data + (N * data**2 - 1) / (N - 1)
        for b, w in enumerate(weights):
            totals[b] += np.dot(w[k], terms)
    return totals.tolist()


def mc_test_mmd(params, gens, test, sigmas) -> tuple[list[float], list[float]]:
    """The library's estimator (fp64) on the test graphs, EVAL_DRAWS draws of EVAL_OBSERVABLES nonidentity masks and
    EVAL_SAMPLES reference samples per bandwidth, the same draws for every model; mean and standard error."""
    states = batch2.encoder(gens.shape[1], False)
    params, gens, targets = jnp.asarray(params), jnp.asarray(gens, jnp.float64), jnp.asarray(test, jnp.float64)[None]
    estimate = jax.jit(lambda key, sigma: mmd(params, gens, states, targets, key, sigmas=(sigma,),
                                              n_observables=EVAL_OBSERVABLES, n_samples=EVAL_SAMPLES).loss,
                       static_argnums=1)
    means, errors = [], []
    for b, sigma in enumerate(sigmas):
        values = [float(estimate(jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(EVAL_KEY), b), d), sigma))
                  for d in range(EVAL_DRAWS)]
        means.append(float(np.mean(values)))
        errors.append(float(np.std(values, ddof=1) / np.sqrt(EVAL_DRAWS)))
    return means, errors


def kernel_mean(x: np.ndarray, y: np.ndarray, sigmas, block: int = 1024) -> np.ndarray:
    """Mean of exp(-d^2 / (2 sigma^2)) over all pairs (Euclidean d of 0/1 rows, as enrich_nisq_stats), per sigma, from
    the histogram of Hamming distances."""
    counts = np.zeros(x.shape[1] + 1)
    xf, yf = x.astype(np.float32), y.astype(np.float32)
    for lo in range(0, len(x), block):
        a = xf[lo:lo + block]
        d = a.sum(1)[:, None] + yf.sum(1)[None, :] - 2 * a @ yf.T
        counts += np.bincount(np.rint(d).astype(np.int64).ravel(), minlength=len(counts))
    d = np.arange(len(counts))
    return np.array([counts @ np.exp(-d / (2 * s**2)) for s in sigmas]) / counts.sum()


def graph_metrics(samples: np.ndarray, train: np.ndarray, nodes: int = 8) -> dict:
    """analyze_sim_results.analyze_samples (edge probability, bipartite %, degree TVD against Binomial(nodes - 1,
    the dataset's mean density)) and enrich_nisq_stats.compute_metrics (mean spectral bipartivity, their MMD^2)."""
    upper = np.triu_indices(nodes, 1)
    graphs = []
    for row in samples:
        g = nx.Graph()
        g.add_nodes_from(range(nodes))
        g.add_edges_from((int(i), int(j)) for i, j, bit in zip(*upper, row) if bit)
        graphs.append(g)
    degrees = np.bincount([d for g in graphs for _, d in g.degree()], minlength=nodes)[:nodes]
    target = float(train.mean())  # datasets_summary.yml's average_density
    tvd = 0.5 * np.sum(np.abs(degrees / degrees.sum() - binom.pmf(np.arange(nodes), nodes - 1, target)))
    gaps = np.sqrt((train[:, None, :] != train[None, :, :]).sum(-1)[np.triu_indices(len(train), 1)])
    sigmas = [float(np.median(gaps)) * m for m in THEIR_EVAL_MULTIPLIERS]
    their_mmd = kernel_mean(samples, samples, sigmas) - 2 * kernel_mean(samples, train, sigmas) \
        + kernel_mean(train, train, sigmas)
    return dict(num_samples=len(samples), avg_edge_prob=float(samples.mean()), target_p=target,
                bipartite_pct=100.0 * float(np.mean([nx.is_bipartite(g) for g in graphs])), tvd=float(tvd),
                spectral_bipartivity=float(np.nanmean([nx.bipartite.spectral_bipartivity(g) for g in graphs])),
                their_mmd=float(np.mean(their_mmd)))


def splits(train: np.ndarray, test: np.ndarray) -> dict:
    """The scored row sets: the test graphs, the test graphs not in the training set (Bipartite: 1.5-2.5% are), and
    the training graphs."""
    seen = {row.tobytes() for row in train.astype(np.int8)}
    novel = np.array([row for row in test.astype(np.int8) if row.tobytes() not in seen])
    return {"test": test, "test_novel": novel, "train": train}


def exact_scores(probs: np.ndarray, rows: dict, sigmas) -> dict:
    """Exact MMD^2 per bandwidth for every row set; transforms probs in place into the model moments."""
    moments = walsh_hadamard(probs)
    return {name: exact_mmd(moments, r, sigmas) for name, r in rows.items()}


def score_checkpoints(folder: Path) -> None:
    """Exact training and test MMD^2 (bandwidth average) at every checkpoint of the selected restart, so overfitting
    shows over training: checkpoint_mmd.csv (resumes, skipping scored steps)."""
    config = yaml.safe_load((folder / "config.yaml").read_text())
    start = load_start(config["dataset"], config["start_seed"])
    sigmas, train = [float(s) for s in start["sigmas"]], start["data"].astype(np.int8)
    rows = splits(train, np.load(DATA / f"{config['dataset']}-test.npy"))
    out = folder / "checkpoint_mmd.csv"
    if not out.exists():
        out.write_text("step," + ",".join(rows) + "\n")
    done = {int(line.split(",")[0]) for line in out.read_text().splitlines()[1:]}
    for path in sorted((folder / "checkpoints").glob(f"restart{config['selected_restart']}-step*.npy")):
        step = int(path.stem.split("step")[1])
        if step in done:
            continue
        scores = exact_scores(distribution(np.load(path), start["generators"]), rows, sigmas)
        with out.open("a") as handle:
            handle.write(f"{step}," + ",".join(f"{np.mean(v):.8g}" for v in scores.values()) + "\n")
        print(f"{folder.name} checkpoint {step}: " + ", ".join(f"{k} {np.mean(v):.4g}" for k, v in scores.items()),
              flush=True)


def evaluate(folder: Path) -> None:
    """Scores params.npy with the generators, bandwidths and data that config.yaml points to (the reload check)."""
    config = yaml.safe_load((folder / "config.yaml").read_text())
    start = load_start(config["dataset"], config["start_seed"])
    gens = start["generators"]
    params = np.load(folder / "params.npy")
    assert params.shape == (len(gens),), (params.shape, gens.shape)
    sigmas = [float(s) for s in start["sigmas"]]
    train = start["data"].astype(np.int8)
    test = np.load(DATA / f"{config['dataset']}-test.npy")
    clock = time.time()
    metrics = {}
    means, errors = mc_test_mmd(params, gens, test, sigmas)
    metrics["mc_test_mmd"] = dict(mean=float(np.mean(means)), se=float(np.sqrt(np.sum(np.square(errors)))) / len(errors),
                                  per_sigma=means, per_sigma_se=errors, observables=EVAL_OBSERVABLES,
                                  samples=EVAL_SAMPLES, draws=EVAL_DRAWS, key=EVAL_KEY)
    probs = distribution(params, gens)
    rng = np.random.default_rng(EVAL_KEY)
    for shots in EVAL_SHOTS:
        samples = sample(probs, shots, gens.shape[1], rng)
        np.save(folder / f"samples_{shots}.npy", samples)
        metrics[f"shots_{shots}"] = graph_metrics(samples, train)
    for split, per_sigma in exact_scores(probs, splits(train, test), sigmas).items():
        metrics[f"exact_{split}_mmd"] = dict(mean=float(np.mean(per_sigma)), per_sigma=per_sigma)
    metrics["test_rows"], metrics["test_novel_rows"] = len(test), len(splits(train, test)["test_novel"])
    metrics["sigmas"], metrics["seconds"] = sigmas, round(time.time() - clock, 1)
    (folder / "metrics.yaml").write_text(yaml.safe_dump(metrics, sort_keys=False))
    print(f"{folder.name}: exact test MMD^2 {metrics['exact_test_mmd']['mean']:.6g} (novel rows "
          f"{metrics['exact_test_novel_mmd']['mean']:.6g}; MC "
          f"{metrics['mc_test_mmd']['mean']:.6g} +- {metrics['mc_test_mmd']['se']:.2g}), "
          + ", ".join(f"{s} shots: TVD {metrics[f'shots_{s}']['tvd']:.4f}, bipartite "
                      f"{metrics[f'shots_{s}']['bipartite_pct']:.1f}%" for s in EVAL_SHOTS)
          + f" ({metrics['seconds']:.0f} s)", flush=True)


def run(name: str, arm: str, seed: int) -> None:
    folder = RUNS / f"{name}-{arm}-seed{seed}"
    if (folder / "params.npy").exists():
        print(f"{folder.name}: trained", flush=True)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        start = load_start(name, seed)
        plan = sizes(name, arm, start)
        print(f"{folder.name}: S {plan['S']}, R {plan['R']}, C {np.round(plan['C'], 1).tolist()}, C_joint "
              f"{plan['C_joint']:.1f}, {plan['steps']} steps x {min(RESTARTS, len(start['inits']))} restarts; {jax.devices()}, iqp_cond from "
              f"{ciqp.__file__}", flush=True)
        restarts = min(RESTARTS, len(start["inits"]))
        for r in range(restarts):
            if not (folder / f"restart{r}.npz").exists():
                savez_atomic(folder / f"restart{r}.npz", **train_restart(arm, start, plan, r, folder))
        restarts = [dict(np.load(folder / f"restart{r}.npz")) for r in range(restarts)]
        best = int(np.argmin([selection_loss(r["train_losses"]) for r in restarts]))
        np.save(folder / "params.tmp.npy", restarts[best]["final_params"])
        os.replace(folder / "params.tmp.npy", folder / "params.npy")
        save(folder, name, arm, seed, start, plan, restarts, best)
    if EVAL and not (folder / "metrics.yaml").exists():
        evaluate(folder)
    if EVAL and ARMS[arm][2]:
        score_checkpoints(folder)


def selection_loss(losses: np.ndarray) -> float:
    """The restart's selection score: the mean logged training loss over the last 1% of its steps (at least one)."""
    return float(np.mean(losses[-max(1, len(losses) // 100):]))


def savez_atomic(path: Path, **arrays) -> None:
    partial = path.with_name(path.stem + ".partial.npz")
    np.savez(partial, **arrays)
    os.replace(partial, path)


def save(folder: Path, name: str, arm: str, seed: int, start: dict, plan: dict, restarts, best: int) -> None:
    theirs, cosine, equal = ARMS[arm]
    precision = "fp64" if theirs else {k: getattr(batch2.RECIPE, k) for k in batch2.RECIPE.__dataclass_fields__}
    sr = int(sum(s * r for s, r in zip(plan["S"], plan["R"])))
    B, layers, m = len(plan["S"]), int(start["num_layers"]), len(start["generators"])
    config = dict(dataset=name, arm=arm, seed=seed, start_seed=seed,
                  start=str((DATA / f"{name}-paper-seed{seed}.npz").relative_to(HERE)),
                  test=str((DATA / f"{name}-test.npy").relative_to(HERE)), source=str(start["source"]),
                  protocol=str(start["protocol"]), num_layers=layers, generators=m,
                  sigma_multiplier=float(start["sigma_multiplier"]),
                  initialization_multiplier=float(start["initialization_multiplier"]),
                  N=len(start["data"]), sigmas=[float(s) for s in start["sigmas"]], S=plan["S"], R=plan["R"],
                  C=[float(c) for c in plan["C"]], C_joint=plan["C_joint"], nonidentity_mass=plan["mass"],
                  S_R_per_step=sr, S_R_nonidentity_per_step=plan["S_R_nonidentity_per_step"],
                  S_R_total=sr * plan["steps"], S_R_nonidentity_total=plan["S_R_nonidentity_per_step"] * plan["steps"],
                  published_S_R_nonidentity_total=plan["published_S_R_nonidentity_total"],
                  budget="nominal cumulative S R, identity masks included (Table II protocol)" if equal else "their steps",
                  steps=plan["steps"], budget_steps=plan["budget_steps"], restarts=len(restarts), selected_restart=best,
                  selection="lowest mean logged training loss over the last 1% of steps (at least one)",
                  restart_selection_losses=[selection_loss(r["train_losses"]) for r in restarts],
                  restart_last_losses=[float(r["train_losses"][-1]) for r in restarts],
                  learning_rate=float(start["learning_rate"]), schedule="cosine decay to zero" if cosine else "constant",
                  loss="IQPopt's estimator (loss.make_loss), identity masks counted in R" if theirs
                  else "iqp_cond.loss.mmd per bandwidth, nonidentity masks", precision=precision,
                  seconds=[round(float(r["seconds"]), 1) for r in restarts], library=ciqp.__file__)
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    rule = (f"their S = {plan['S'][0]} and R = {plan['R'][0]} per bandwidth (IQPopt's estimator, fp64)" if theirs else
            f"S = N = {config['N']} and R = max(2, ceil(C_joint / {B})) = {plan['R'][0]} per bandwidth (C_joint "
            f"{plan['C_joint']:.1f}), the paper's precision recipe")
    budget = ("until the cumulative S R reaches the published arm's (at least their 1000 steps)" if equal else
              "their 1000 steps")
    (folder / "NOTE.md").write_text(
        f"# {folder.name}\n\nThe {name} IQP model of the shallow-IQP paper (arXiv:2511.05267; 28 qubits, one per edge "
        f"of an 8-node graph; the Aachen gate set, {layers} layer(s), {m} generators), the run the paper reports "
        f"(IQP-NISQ {config['source']}, selected by their sim_analysis_best_runs.csv on sample metrics), retrained with "
        f"that run's configuration ({config['protocol']}; graphs/README.md lists what is inferred) except: {rule}; learning rate {config['schedule']} from their "
        f"{config['learning_rate']:.6g}; {budget}: {plan['steps']} steps per restart (S R per step {sr} nominal, "
        f"{plan['S_R_nonidentity_per_step']:.4g} nonidentity; cumulative {sr * plan['steps']:.4g} nominal, "
        f"{plan['S_R_nonidentity_per_step'] * plan['steps']:.4g} nonidentity, against the published arm's "
        f"{plan['published_S_R_nonidentity_total']:.4g} nonidentity). Question: does "
        f"the precision paper's guideline match or beat their published recipe, at equal steps and at equal cumulative "
        f"S R.\n\n"
        f"Settings: bandwidths {np.round(config['sigmas'], 5).tolist()} (sigma_multiplier "
        f"{config['sigma_multiplier']:.6g}), sampling ranks C {np.round(config['C'], 1).tolist()}; {len(restarts)} "
        f"restart(s) from their initializations (initialization_multiplier {config['initialization_multiplier']:.6g}) "
        f"for random_seed {seed} ({config['start']}, written by graphs/theirs.py --prepare-paper), restart {best} kept "
        f"(lowest mean training loss over the last 1% of steps; theirs used the last step). Data: their {name}.pkl, N = {config['N']}, no split; test graphs "
        f"{config['test']}.\n\n"
        f"Outcome: last-step training losses {', '.join(f'{x:.4g}' for x in config['restart_last_losses'])}; scores "
        f"in metrics.yaml (exact and Monte Carlo test MMD^2, exact test MMD^2 without the test graphs that are also "
        f"training graphs, exact training MMD^2, their graph metrics; checkpoint_mmd.csv for the eq arm), pending if "
        f"absent: `python -m experiments.published_recipes.graph_nisq --evaluate {folder.relative_to(HERE.parents[1])}`."
        f"\n\nLoad: `np.load('params.npy')` (restart<r>.npz for every restart, checkpoints/), the parameters of the "
        f"generators `np.load('{config['start']}')['generators']` in their gate order; IQPopt's "
        f"`IqpSimulator(28, efficient_connectivity_gates(aachen_connectivity(), 28, {layers}))` takes them unchanged.\n")


def released(names) -> None:
    """Scores the released parameters of the run the paper reports (the start's published_params), the published
    reference: graph_runs/<dataset>-released-paper/."""
    for name in names:
        start = load_start(name, SEEDS[0])
        folder = RUNS / f"{name}-released-paper"
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "params.npy", start["published_params"])
        config = dict(dataset=name, arm="released-paper", start_seed=SEEDS[0],
                      start=str((DATA / f"{name}-paper-seed{SEEDS[0]}.npz").relative_to(HERE)),
                      source=str(start["source"]), protocol=str(start["protocol"]),
                      num_layers=int(start["num_layers"]), learning_rate=float(start["learning_rate"]),
                      sigma_multiplier=float(start["sigma_multiplier"]),
                      initialization_multiplier=float(start["initialization_multiplier"]))
        (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        (folder / "NOTE.md").write_text(
            f"# {folder.name}\n\nTheir released {name} parameters, IQP-NISQ {config['source']}: the run the paper "
            f"reports, selected by their sim_analysis_best_runs.csv on sample metrics ({config['num_layers']} layer(s) "
            f"of the Aachen gate set). Scored as the retrained runs, with that run's bandwidths: metrics.yaml. The "
            f"published reference of graph_nisq.py.\n\nLoad: `np.load('params.npy')` with the generators of "
            f"{config['start']}.\n")
        evaluate(folder)


def print_sizes() -> None:
    print("dataset | source | layers | m | lr | N | C per bandwidth | C_joint | R | S R/step published (nominal, "
          "nonidentity) | guideline | eq steps")
    for name in DATASETS:
        start = load_start(name, SEEDS[0])
        published, plan = sizes(name, "published", start), sizes(name, "guideline-cos-eq", start)
        print(f"{name} | {start['source']} | {int(start['num_layers'])} | {len(start['generators'])} | "
              f"{float(start['learning_rate']):.3g} | {len(start['data'])} | {np.round(plan['C'], 1).tolist()} | "
              f"{plan['C_joint']:.1f} | {plan['R'][0]} | {sum(s * r for s, r in zip(published['S'], published['R']))}, "
              f"{published['S_R_nonidentity_per_step']:.4g} | {sum(s * r for s, r in zip(plan['S'], plan['R']))} | "
              f"{plan['budget_steps']}", flush=True)


def main() -> None:
    if sys.argv[1] == "--sizes":
        return print_sizes()
    if sys.argv[1] == "--released":
        return released(sys.argv[2:] or DATASETS)
    if sys.argv[1] == "--evaluate":
        for folder in sys.argv[2:]:
            evaluate(Path(folder))
        return
    name, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    assert name in DATASETS and arm in ARMS, (name, arm)
    run(name, arm, seed)


if __name__ == "__main__":
    main()
