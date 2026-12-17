"""The Monte Carlo count guideline on spectral Born machines: the clock-model experiment of arXiv:2607.06675 (Sec. V A),
trained with PennyLane's tcdq (pennylane2.labs.tcdq at PennyLane b51d11a), from the local copy tcdq_mixed: stock tcdq
plus an optional precision argument (patch/tcdq-precision.diff), which the fp32 and bf16 arms leave unset.

Their setting: 36 qudits of d = 16, data from potts_data.py (6 x 6 clock model, T = 0.7, N = 10^4 train and test);
every one- and two-qudit gate with powers g in {15, 0, 1} (degree 1, 2592 parameters) or {14, ..., 2} (degree 2,
10224); tcdq's build_mmd_loss_hw, the unbiased MMD^2 with the complete-graph heat kernel, t set so the mean drawn
weight is 3; data moments exact over all training rows; tcdq's Adam (jaxopt.OptaxSolver(optax.adam(stepsize))) at
1e-3 for 10^4 iterations with n_ops = n_samples = 1000.

Arms (only the counts and the schedule change):
  theirs       S = R = 1000, constant learning rate 1e-3
  theirs-cos   S = R = 1000, learning rate 1e-3 cosine-decayed to zero (an optax schedule as tcdq's stepsize)
  guideline    S = N, R = ceil(C_re), the same cosine decay
  theirs-cos-eq  their S = R at the guideline's S R per step, sqrt(N ceil(C_re)) each, the same cosine decay: the
               guideline's compute in their shape, which separates the counts from the compute
  guideline-perturbed  the guideline (fp32, same draws) with its initial parameters scaled by 1 + 1e-6 N(0, 1): its
               paired difference to the guideline is the trajectory-divergence floor for judging PRECISION=mixed
S is tcdq's n_samples (latent strings), R its n_ops (characters per step). C_re is the sampling rank of the real part
of the kernel's Gram matrix on the training rows (DERIVATION.md), computed here: the loss estimates Re K, and for
binary data C_re = C, the paper's constant.

Choices tcdq or the paper leave open (the same for every arm):
- Start. The paper starts single-qudit parameters "such that the initial distribution is uniform", which degree-1
  gates cannot do. Here tcdq's phase_fn option carries a fixed phase pi sum(z^2) / d (Zadoff-Chu, reduced mod 2 pi in
  integers), whose output law is exactly uniform; phase_fn_params is a dummy that is not trained. Single-qudit parameters start at zero,
  two-qudit parameters at N(0, 0.001^2) as in the paper.
- Stopping. tcdq.train stops when the loss stalls; the paper reports 10^4 iterations, so the runs use
  training_iterator (tcdq's loop without the stopping rule).
- Matrix products at HIGHEST (jax_default_matmul_precision), so GPUs do not use TF32.

PRECISION=bf16 (GPU only): the training step runs under jax.default_matmul_precision("BF16_BF16_F32"), so every
matrix product in tcdq's step (the 2^w generator-by-latent products per gate weight, their transposes in the backward
pass, and the exact data-moment product) takes bf16 inputs with fp32 accumulation. Elementwise work (cos/sin, phases,
exp, reductions) stays fp32, and evaluation stays at HIGHEST. The backward input cannot be quantized separately from
outside tcdq. Same seed, same draws as the fp32 run, so --compare pairs them. Folder suffix -bf16.

PRECISION=mixed (any device): our recipe (batch2.RECIPE) through tcdq_mixed's precision argument, with iqp-cond
v0.11.0's own rounding (mixed_recipe): bf16 inputs with fp32 accumulation in the generator-by-latent products, bf16
phases (Zadoff-Chu start included) and cosines, the phase cotangent in NVFP4 (blocks of 16 along the latents) before
the backward products, fp32 statistics. The backward is emulated: its other operand, the latent factors, stays fp32
(in IQP it is the exact +-1 characters, so there the emulation equals hardware). Parameters and Adam are fp32 in tcdq
(fp64 in iqp-cond). Products run in fp32, so it is not faster. Needs iqp-cond 0.11.0 installed without dependencies.
Paired with fp32 like bf16. Folder suffix -mixed. check_mixed.py checks it.

Scores: test MMD^2 at the mean weights EVAL_WEIGHTS (their Fig. 6) with tcdq's loss on the test rows, from
EVAL_CHUNKS calls of EVAL_CHUNK characters and EVAL_SAMPLES latents each, keyed by EVAL_KEY and the chunk, so every
run sees the same characters and latents; the standard error is over chunks. Also the training rows at weight 3, and
test MMD^2 at weight 3 every EVAL_EVERY steps. The model cannot be sampled, so the physical scores come from its
moments: energy per site and the root-mean-square magnetization sqrt(E|m|^2) are linear in the weight-2 characters
e_i - e_j (k_i = 1, k_j = 15) of all 630 site pairs, estimated by tcdq with MOMENT_CALLS keyed calls of EVAL_SAMPLES
latents (the same for every run), against the same quantities on the test rows. Compute: summed S R over the steps.
--compare prints each score per arm (physical scores first) and its difference to `theirs`: paired for theirs-cos,
which draws the same characters and latents at each seed, unpaired (difference of means +- standard error) for the
arms of other shapes, which share only the initial parameters. The step-0 scores are the uniform law's.

Usage, from the repository root, in env-tcdq (jax 0.7.1, jaxopt, optax, pyyaml; iqp-cond for mixed):
    python -m experiments.spectral.potts ARM SEED [DEGREE]     train one run (DEGREE 1 by default)
    python -m experiments.spectral.potts --rank                C on the training rows, spread over draw seeds
    python -m experiments.spectral.potts --evaluate FOLDER     reload a run and re-score it
    python -m experiments.spectral.potts --estimate            run list, summed S R and GPU hours
    python -m experiments.spectral.potts --compare [DEGREE] [LR]   scores per arm and learning rate, differences to
                                                                   theirs at 1e-3; LR keeps only that rate (and theirs)
Env: LR (default the paper's 1e-3; any other value adds -lr<LR> to the run folder), PRECISION (fp32 default, bf16 or
mixed, folder suffix -<PRECISION>). Smoke tests only: STEPS, N_ROWS (first rows of train and test), EVAL_CHUNKS, EVAL_SAMPLES.
Output: experiments/spectral/runs/potts-deg<degree>-<arm>-seed<seed>[-lr<LR>][-smoke]/ with run.npz, config.yaml,
NOTE.md.
"""

import itertools
import math
import os
import sys
import time
from pathlib import Path

import jax
import numpy as np
import yaml

# Stock tcdq runs with float64 enabled, because importing pennylane2 turns it on; tcdq_mixed does not import pennylane2.
jax.config.update("jax_enable_x64", True)

D, SITES, MEAN_WEIGHT = 16, 36, 3.0
PAPER_LR, N_ITERS, THEIRS, INIT_STD = 1e-3, 10_000, 1000, 1e-3
ARMS = {"theirs": (THEIRS, THEIRS, False), "theirs-cos": (THEIRS, THEIRS, True), "guideline": (None, None, True),
        "theirs-cos-eq": ("eq", "eq", True), "guideline-perturbed": (None, None, True)}
PERTURB = 1e-6  # guideline-perturbed: the guideline with its initial parameters scaled by 1 + PERTURB N(0, 1)
START_PHASE = "integer-zc"  # chu_phase: pi ((sum z^2) mod 32) / 16
SEEDS, DEGREES = (0, 1, 2, 3, 4), (1, 2, 3)
EVAL_WEIGHTS, EVAL_EVERY, EVAL_KEY, EVAL_CHUNK, UNROLL = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0), 1000, 2607, 1000, 100
RANK_DRAWS, RANK_SEED, MOMENT_CALLS = 4096, 0, 10
HERE = Path(__file__).parent
DATA, RUNS = HERE / "data", HERE / "runs"
NAME = "clock_d16_L6_T0.7"
STEPS = int(os.environ.get("STEPS", N_ITERS))
PRECISION = os.environ.get("PRECISION") or "fp32"  # bf16 or mixed (see the docstring); folder suffix -<PRECISION>
TRAIN_MATMUL = {"fp32": "highest", "bf16": "BF16_BF16_F32", "mixed": "highest"}
IQP_COND = "0.11.0"  # iqp-cond commit aa77209, whose rounding PRECISION=mixed uses
RECIPE = dict(gemm_inputs="bf16", gemm_accumulate="fp32", phases="bf16", cosines="bf16", ratios="none in tcdq",
              statistics="fp32", phase_gradient="nvfp4 (blocks of 16 along the latents)", backward_accumulate="fp32",
              variant="split", rounding="nearest",
              backward_emulated="only the phase cotangent is rounded (NVFP4); the backward product's other operand, "
                                "the latent factors, stays fp32 (in IQP it is the exact +-1 characters)",
              params_and_adam="fp32 in tcdq (fp64 in iqp-cond)")
LR = float(os.environ.get("LR") or PAPER_LR)  # the learning-rate probe; other values add "-lr<LR>" to the run folder
N_ROWS = int(os.environ.get("N_ROWS", 0)) or None
EVAL_CHUNKS = int(os.environ.get("EVAL_CHUNKS", 100))  # 10^5 characters per weight
EVAL_SAMPLES = int(os.environ.get("EVAL_SAMPLES", 10_000))


def load_rows(split):
    return np.load(DATA / f"{NAME}_{split}.npy")[:N_ROWS].astype(np.int32)


def site_law(weight, n=SITES, d=D):
    """Per-site character law of the complete-graph heat kernel with mean drawn weight `weight` (tcdq's
    _complete_marginal_probs): P(0) = pi0 = 1 - weight / n, the other d - 1 values equally likely. Returns the law
    and tcdq's bandwidth t, from pi0 = 1 / (1 + (d - 1) exp(-t d))."""
    pi0 = 1 - weight / n
    return np.array([pi0] + [(1 - pi0) / (d - 1)] * (d - 1)), float(np.log((d - 1) * pi0 / (1 - pi0)) / d)


def gate_dict(n, degree, d=D):
    """tcdq's gate format {parameter: [{qudit: power}]}: every one-qudit gate, then every pair in combinations order,
    with powers 1..degree and d-degree..d-1."""
    powers = list(range(1, degree + 1)) + list(range(d - degree, d))
    gates = [{q: p} for q in range(n) for p in powers]
    gates += [{i: p, j: s} for i, j in itertools.combinations(range(n), 2) for p in powers for s in powers]
    return {k: [g] for k, g in enumerate(gates)}


def gram_rank(rows, weight=MEAN_WEIGHT, seed=RANK_SEED, n_draws=RANK_DRAWS, block=2000, d=D):
    """(C, C_re) of the complete-graph heat kernel on the rows (DERIVATION.md). Pair term closed form:
    ||HKH||_F^2 / N^2 with K = r^Hamming, r = kappa(u != 0) of the per-site kernel. Single term from n_draws
    characters of tcdq's law (identity included): E[(1 - |t_k|^2)^2] for C, and
    E[((1 - |t_k|^2)^2 + |t_2k - t_k^2|^2) / 2] for C_re, the constant of the real Gram matrix the loss uses."""
    N, n = rows.shape
    law, _ = site_law(weight, n, d)
    r = law[0] - (1 - law[0]) / (d - 1)
    onehot = np.zeros((N, n * d))
    onehot[np.arange(N)[:, None], np.arange(n) * d + rows] = 1.0
    sums, squares = np.zeros(N), 0.0
    for lo in range(0, N, block):
        gram = r ** (n - onehot[lo:lo + block] @ onehot.T)
        sums[lo:lo + block] = gram.sum(1)
        squares += np.sum(gram**2)
    pair = (squares - 2 / N * np.sum(sums**2) + sums.sum() ** 2 / N**2) / N**2
    chars = np.random.default_rng(seed).choice(d, (n_draws, n), p=law)
    moment = lambda k: np.exp(2j * np.pi * ((k @ rows.T) % d) / d).mean(1)
    t, t2 = moment(chars), moment(2 * chars)
    var2 = (1 - np.abs(t) ** 2) ** 2
    return float(var2.mean() / pair - 1), float(((var2 + np.abs(t2 - t**2) ** 2) / 2).mean() / pair - 1)


def counts(arm, N, C_re):
    """(S, R, cosine). theirs-cos-eq: S = R with S R the guideline's N ceil(C_re)."""
    S, R, cosine = ARMS[arm]
    if S == "eq":
        S = R = round(math.sqrt(N * math.ceil(C_re)))
    return S or N, R or math.ceil(C_re), cosine


PAIRS = list(itertools.combinations(range(SITES), 2))
EDGES = {tuple(sorted((r * 6 + c, ((r + dr) % 6) * 6 + (c + dc) % 6))) for r in range(6) for c in range(6)
         for dr, dc in ((0, 1), (1, 0))}  # the 72 bonds of the 6 x 6 periodic lattice


def physics(pair_cos):
    """(energy per site, sqrt(E|m|^2)) from E[cos(2 pi (x_i - x_j) / d)] over PAIRS (J = 1)."""
    energy = -sum(c for p, c in zip(PAIRS, pair_cos) if p in EDGES) / SITES
    return float(energy), float(np.sqrt((SITES + 2 * np.sum(pair_cos)) / SITES**2))


def data_physics(rows):
    i, j = np.array(PAIRS).T
    return physics(np.cos(2 * np.pi * (rows[:, i] - rows[:, j]) / D).mean(0))


def physics_scorer(degree):
    """physics(theta): model energy per site and sqrt(E|m|^2) from tcdq's moments of the 630 characters e_i - e_j, mean
    and standard error over MOMENT_CALLS keyed calls."""
    import jax
    import jax.numpy as jnp
    expval, dummy = model(degree, EVAL_SAMPLES)
    chars = np.zeros((len(PAIRS), SITES), np.int32)
    chars[np.arange(len(PAIRS)), [i for i, _ in PAIRS]] = 1
    chars[np.arange(len(PAIRS)), [j for _, j in PAIRS]] = D - 1
    obs = (jnp.asarray(chars), jnp.zeros_like(jnp.asarray(chars)))
    keys = [jax.random.fold_in(jax.random.PRNGKey(EVAL_KEY + 1), c) for c in range(MOMENT_CALLS)]

    def score(theta):
        values = np.array([physics(np.real(np.asarray(expval(theta, dummy, key=k, observables=obs)[0])))
                           for k in keys])
        return [[float(m), float(se)] for m, se in zip(values.mean(0), values.std(0, ddof=1) / np.sqrt(len(values)))]

    return score


def chu_phase(_, z):
    """The Zadoff-Chu start pi sum(z^2) / d, reduced in integers: exp(i pi k / 16) has period 32 in k for d = 16, so
    the phase lies in [0, 2 pi) and its rounding, like any trained phase's, stays small."""
    import jax.numpy as jnp
    return jnp.pi * (jnp.sum(z.astype(jnp.int32) ** 2) % (2 * D)).astype(jnp.float32) / D


def model(degree, S, precision=None):
    """tcdq's estimator for the degree's gate set with S latent samples, and the dummy phase_fn_params."""
    import jax
    import jax.numpy as jnp
    from .tcdq_mixed import QuditCircuitConfig, build_qudit_expval_func

    config = QuditCircuitConfig(dims=D, n_qudits=SITES, gates=gate_dict(SITES, degree), n_samples=S,
                                key=jax.random.PRNGKey(0), phase_fn=chu_phase, precision=precision)
    return build_qudit_expval_func(config), jnp.zeros(1)


def loss(expval, weight, R):
    from .tcdq_mixed import QuditMMDConfig, build_mmd_loss_hw
    return build_mmd_loss_hw(expval, D, SITES, QuditMMDConfig(bandwidth=site_law(weight)[1], n_ops=R,
                                                               graph_type="complete"))


def scorer(degree):
    """score(theta, rows, weight): tcdq's MMD^2 over EVAL_CHUNKS fixed (characters, latents) chunks, mean and standard
    error over chunks. Its own estimator with EVAL_SAMPLES latents (tcdq's loss cannot override n_samples)."""
    import jax
    expval, dummy = model(degree, EVAL_SAMPLES)
    losses = {w: loss(expval, w, EVAL_CHUNK) for w in EVAL_WEIGHTS}
    keys = [jax.random.fold_in(jax.random.PRNGKey(EVAL_KEY), c) for c in range(EVAL_CHUNKS)]

    def score(theta, rows, weight):
        values = np.array([float(losses[weight](theta, rows, key=k, phase_fn_params=dummy)) for k in keys])
        return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))

    return score


def mixed_recipe():
    """batch2.RECIPE as tcdq_mixed's QuditPrecision, with iqp-cond v0.11.0's own rounding: bf16 product inputs (a cast
    behind an optimization barrier, which XLA's GPU compiler would otherwise drop), bf16 phases and cosines with the
    split variant's straight-through gradient, and the phase cotangent (R x S) in NVFP4, blocks of 16 along the
    latents. iqp-cond's _precision.py (jax only) is loaded alone, without the package and its dependencies."""
    import importlib.metadata
    import importlib.util
    from .tcdq_mixed import QuditPrecision

    version = importlib.metadata.version("iqp-cond")
    assert version == IQP_COND, f"iqp-cond {version} installed, the recipe is pinned to {IQP_COND}"
    path = importlib.metadata.distribution("iqp-cond").locate_file("iqp_cond/_precision.py")
    spec = importlib.util.spec_from_file_location("iqp_cond_precision", path)
    lib = sys.modules.setdefault(spec.name, importlib.util.module_from_spec(spec))
    if not hasattr(lib, "quantize"):
        spec.loader.exec_module(lib)
    bf16 = lib._rounder("bf16", "split", native=True)
    return QuditPrecision(gemm_inputs=lambda x: lib._cast(x, "bf16"), phases=bf16, cosines=bf16,
                          phase_gradient=lambda g: lib.quantize(g, "nvfp4"))


def train(arm, seed, degree):
    import jax
    import jax.numpy as jnp
    import optax
    from .tcdq_mixed import TrainingOptions, training_iterator

    jax.config.update("jax_default_matmul_precision", "highest")
    if PRECISION == "bf16" and jax.default_backend() != "gpu":
        raise SystemExit(f"PRECISION={PRECISION} needs a GPU: XLA's CPU backend cannot run {TRAIN_MATMUL[PRECISION]}")
    train_rows, test_rows = jnp.asarray(load_rows("train")), jnp.asarray(load_rows("test"))
    N = len(train_rows)
    C, C_re = gram_rank(np.asarray(train_rows))
    S, R, cosine = counts(arm, N, C_re)
    expval, dummy = model(degree, S, mixed_recipe() if PRECISION == "mixed" else None)  # before scoring: fails early
    n_params, singles = len(gate_dict(SITES, degree)), SITES * 2 * degree
    theta = jnp.zeros(n_params, jnp.float32).at[singles:].set(
        INIT_STD * jax.random.normal(jax.random.PRNGKey(seed), (n_params - singles,), jnp.float32))
    if arm == "guideline-perturbed":  # same draws as the guideline: the floor of trajectory divergence
        theta = theta * (1 + PERTURB * jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(seed), 1), theta.shape,
                                                         jnp.float32))
    score = scorer(degree)
    iterator = training_iterator(
        "Adam", loss(expval, MEAN_WEIGHT, R), optax.cosine_decay_schedule(LR, STEPS) if cosine else LR,
        dict(params=theta, target_data=train_rows, phase_fn_params=dummy),
        TrainingOptions(unroll_steps=min(UNROLL, STEPS), random_state=seed))
    print(f"{arm} seed {seed} degree {degree}: {n_params} parameters, N {N}, S {S}, R {R} (C {C:.1f}, C_re "
          f"{C_re:.1f}), cosine {cosine}, {STEPS} steps; {jax.devices()}", flush=True)
    start = {w: score(theta, test_rows, w) for w in EVAL_WEIGHTS}  # the start is the uniform law (up to 1e-3 pairs)
    losses, curve, began, step = [], [], time.time(), 0
    while True:
        if step % EVAL_EVERY == 0 or step >= STEPS:
            curve.append((step, *score(theta, test_rows, MEAN_WEIGHT), time.time() - began))
            print(f"step {step}: test MMD^2 {curve[-1][1]:.5f} +- {curve[-1][2]:.5f} ({curve[-1][3]:.0f} s)", flush=True)
        if step >= STEPS:
            break
        with jax.default_matmul_precision(TRAIN_MATMUL[PRECISION]):  # part of the jit cache key: every call
            batch = next(iterator)
        theta, step = batch.params, step + len(batch.losses)
        losses.extend(np.asarray(batch.losses).tolist())  # tcdq's state.value, the loss before each update
        if not np.isfinite(losses[-1]):
            raise FloatingPointError(f"non-finite loss by step {step}")
    seconds = time.time() - began
    return dict(theta=np.asarray(theta), losses=np.array(losses[:STEPS]), curve=np.array(curve),
                final={w: score(theta, test_rows, w) for w in EVAL_WEIGHTS}, start=start,
                final_train=score(theta, train_rows, MEAN_WEIGHT), physics=physics_scorer(degree)(theta),
                test_physics=data_physics(np.asarray(test_rows)), S=S, R=R, C=C, C_re=C_re,
                t=site_law(MEAN_WEIGHT)[1], cosine=cosine, N=N, seconds=seconds, n_params=n_params, steps=step)


def tcdq_hash():
    """sha256 of tcdq_mixed's source files, in name order: which copy of tcdq trained the run."""
    import hashlib
    digest = hashlib.sha256()
    for path in sorted((HERE / "tcdq_mixed").glob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def iqp_cond_commit():
    import importlib.metadata
    import json
    return json.loads(importlib.metadata.distribution("iqp-cond").read_text("direct_url.json"))["vcs_info"]["commit_id"]


def save(folder, arm, seed, degree, out):
    import importlib.metadata
    import jax
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "run.npz", final_params=out["theta"], train_losses=out["losses"], test_curve=out["curve"])
    config = dict(arm=arm, seed=seed, degree=degree, n_params=out["n_params"], d=D, sites=SITES, data=NAME,
                  N=out["N"], n_rows_cap=N_ROWS, S=out["S"], R=out["R"], C=out["C"], C_re=out["C_re"],
                  mean_weight=MEAN_WEIGHT, bandwidth_t=out["t"], graph="complete", learning_rate=LR,
                  schedule="cosine decay to zero" if out["cosine"] else "constant",
                  optimizer="tcdq Adam (jaxopt.OptaxSolver, optax.adam)", steps=out["steps"],
                  init="phase_fn pi (sum z^2 mod 32)/16 (fixed), singles 0, pairs N(0, 1e-3^2)",
                  summed_SR=out["steps"] * out["S"] * out["R"], rank_seed=RANK_SEED, rank_draws=RANK_DRAWS,
                  eval_key=EVAL_KEY, eval_chunks=EVAL_CHUNKS,
                  eval_chunk=EVAL_CHUNK, eval_samples=EVAL_SAMPLES,
                  test_mmd2={float(w): list(v) for w, v in out["final"].items()},
                  test_mmd2_start={float(w): list(v) for w, v in out["start"].items()},
                  train_mmd2_weight3=list(out["final_train"]),
                  energy_per_site=out["physics"][0], m_rms=out["physics"][1], moment_calls=MOMENT_CALLS,
                  test_energy_per_site=out["test_physics"][0], test_m_rms=out["test_physics"][1],
                  seconds=round(out["seconds"]),
                  precision=PRECISION, train_matmul=TRAIN_MATMUL[PRECISION], eval_matmul="highest",
                  recipe=RECIPE if PRECISION == "mixed" else None,
                  jax=jax.__version__, tcdq="tcdq_mixed: pennylane2 b51d11a + patch/tcdq-precision.diff",
                  iqp_cond=importlib.metadata.version("iqp-cond") if PRECISION == "mixed" else None,
                  iqp_cond_commit=iqp_cond_commit() if PRECISION == "mixed" else None,
                  x64=bool(jax.config.jax_enable_x64), start_phase=START_PHASE, tcdq_copy=tcdq_hash(),
                  perturbation=PERTURB if arm == "guideline-perturbed" else None)
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    m, se = out["final"][MEAN_WEIGHT]
    rule = {"theirs": "S = R = 1000, constant learning rate (their settings)",
            "theirs-cos": "S = R = 1000, learning rate cosine-decayed to zero",
            "guideline": "S = N, R = ceil(C_re), learning rate cosine-decayed to zero",
            "theirs-cos-eq": "S = R at the guideline's S R per step, learning rate cosine-decayed to zero",
            "guideline-perturbed": f"the guideline's counts, schedule and draws, initial parameters perturbed by "
                                   f"{PERTURB:g} relative (the trajectory-divergence floor)"}[arm]
    (folder / "NOTE.md").write_text(
        f"# {folder.name}\n\nSpectral Born machine of arXiv:2607.06675 on the d = 16 clock model (36 qudits, degree "
        f"{degree}, {out['n_params']} parameters), trained with PennyLane's tcdq and {rule}. Question: does the Monte "
        f"Carlo guideline, S = N and R = C_re, reach the test MMD^2 of their counts, and at what summed S R.\n\n"
        f"Settings: S {out['S']} (n_samples), R {out['R']} (n_ops; C {out['C']:.1f}, C_re {out['C_re']:.1f}), "
        f"N {out['N']}, complete-graph heat kernel with mean weight {MEAN_WEIGHT} (t = {out['t']:.4f}), Adam {LR}, "
        f"{out['steps']} steps, seed {seed} (initial pair parameters and tcdq's random_state). Data: "
        f"data/{NAME}_{{train,test}}.npy.\n\n"
        f"Outcome: test MMD^2 at weight 3 {m:.5f} +- {se:.5f}, training rows {out['final_train'][0]:.5f}; summed S R "
        f"{config['summed_SR']:.3g}; {out['seconds'] / 60:.1f} min. Energy per site {out['physics'][0][0]:.4f} and "
        f"sqrt(E|m|^2) {out['physics'][1][0]:.4f} from the model's moments (test rows {out['test_physics'][0]:.4f}, "
        f"{out['test_physics'][1]:.4f}). Other weights in config.yaml (test_mmd2).\n\n"
        f"Load and evaluate: `python -m experiments.spectral.potts --evaluate {folder.relative_to(HERE.parents[1])}`; "
        f"the parameters are `np.load('run.npz')['final_params']`, ordered as `potts.gate_dict(36, {degree})`, for "
        f"tcdq's build_qudit_expval_func with `potts.model`'s phase_fn.\n")


def evaluate(folder):
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_default_matmul_precision", "highest")
    folder = Path(folder)
    config = yaml.safe_load((folder / "config.yaml").read_text())
    theta = jnp.asarray(np.load(folder / "run.npz")["final_params"])
    score = scorer(config["degree"])
    test = jnp.asarray(load_rows("test"))
    for w in EVAL_WEIGHTS:
        m, se = score(theta, test, w)
        print(f"weight {w}: test MMD^2 {m:.5f} +- {se:.5f} (saved {config['test_mmd2'][w][0]:.5f})")
    (energy, _), (m_rms, _) = physics_scorer(config["degree"])(theta)
    print(f"energy per site {energy:.4f}, sqrt(E|m|^2) {m_rms:.4f} (saved {config['energy_per_site'][0]:.4f}, "
          f"{config['m_rms'][0]:.4f}; test rows {config['test_energy_per_site']:.4f}, {config['test_m_rms']:.4f})")


def compare(degree=1, lr=None):
    """Each score per (arm, learning rate), mean +- standard deviation over seeds, and its difference to `theirs` at the
    paper's 1e-3. theirs-cos draws the same characters and latents as theirs at each seed (same counts and key chain),
    so its difference is paired (mean +- standard error over seeds). The other arms share only the initial parameters,
    so their differences are unpaired: difference of means +- the combined standard error. bf16 and mixed rows also
    show their paired difference to fp32 at the same arm, rate and seed (same draws), and guideline-perturbed its
    paired difference to the guideline, the floor those are judged against. Refuses runs whose init, start phase,
    tcdq copy or float64 setting differ. lr: show only that rate."""
    runs, setups = {}, set()
    for path in sorted(RUNS.glob(f"potts-deg{degree}-*-seed*/config.yaml")):
        c = yaml.safe_load(path.read_text())
        rate = float(c["learning_rate"])
        wanted = lr is None or rate == lr or (c["arm"], rate) == ("theirs", PAPER_LR)
        if path.parent.name.endswith("-smoke") or not wanted:
            continue
        setups.add((c["init"], c.get("start_phase"), c.get("tcdq_copy"), c.get("x64")))
        runs[c["arm"], c.get("precision", "fp32"), rate, c["seed"]] = {
            "|energy - test|": abs(c["energy_per_site"][0] - c["test_energy_per_site"]),
            "|m_rms - test|": abs(c["m_rms"][0] - c["test_m_rms"]),
            **{f"test MMD^2 w{w:g}": c["test_mmd2"][w][0] for w in EVAL_WEIGHTS}, "summed S R": c["summed_SR"]}
        start = c["test_mmd2_start"]
    if len(setups) > 1:  # init, start phase, tcdq copy or float64 differ: no pairing, no comparison
        raise SystemExit(f"runs of different setups (init, start_phase, tcdq_copy, x64): {sorted(setups, key=str)}")
    print("start (the uniform law), test MMD^2: " + ", ".join(f"w{w:g} {start[w][0]:.5f}" for w in EVAL_WEIGHTS))
    groups = sorted({k[:3] for k in runs}, key=lambda g: (list(ARMS).index(g[0]), g[1], g[2]))
    ref = {k[3]: v for k, v in runs.items() if k[:3] == ("theirs", "fp32", PAPER_LR)}
    for score in next(iter(runs.values())):
        print(score)
        base = np.array([v[score] for v in ref.values()])
        for arm, prec, rate in groups:
            seeds = sorted(k[3] for k in runs if k[:3] == (arm, prec, rate))
            v = np.array([runs[arm, prec, rate, s][score] for s in seeds])
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            line = f"  {arm:19s} {prec:5s} lr {rate:<6g} {v.mean():.5g} +- {sd:.2g} ({len(v)} seeds)"
            fp32 = [s for s in seeds if (arm, "fp32", rate, s) in runs]
            if prec != "fp32" and fp32:  # same arm, seed and draws in fp32
                diff = np.array([runs[arm, prec, rate, s][score] - runs[arm, "fp32", rate, s][score] for s in fp32])
                se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else 0.0
                line += f"; minus fp32, paired {diff.mean():+.3g} +- {se:.2g}"
            elif (arm, prec, rate) == ("theirs", "fp32", PAPER_LR):
                pass
            elif arm == "guideline-perturbed" and all(("guideline", prec, rate, s) in runs for s in seeds):
                diff = np.array([v[i] - runs["guideline", prec, rate, s][score] for i, s in enumerate(seeds)])
                se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else 0.0
                line += f"; minus guideline, paired (divergence floor) {diff.mean():+.3g} +- {se:.2g}"
            elif arm in ("theirs", "theirs-cos") and len(seeds) > 1 and all(s in ref for s in seeds):
                diff = np.array([runs[arm, prec, rate, s][score] - ref[s][score] for s in seeds])
                line += f"; minus theirs, paired {diff.mean():+.3g} +- {diff.std(ddof=1) / np.sqrt(len(diff)):.2g}"
            elif len(base):
                se = np.sqrt((sd**2 / len(v) if len(v) > 1 else 0)
                             + (base.var(ddof=1) / len(base) if len(base) > 1 else 0))
                line += f"; minus theirs, unpaired {v.mean() - base.mean():+.3g} +- {se:.2g}"
            print(line)


def rank():
    rows = load_rows("train")
    values = np.array([gram_rank(rows, seed=s) for s in range(5)])
    spread = values[:, 0].std(ddof=1) / (values[:, 0].mean() + 1)
    print(f"N {len(rows)}: C {values[:, 0].mean():.2f}, C_re {values[:, 1].mean():.2f} (mean of 5 draw seeds of "
          f"{RANK_DRAWS} characters; relative spread of C + 1 {spread:.2%})")


# GPU estimate. tcdq's step flops: per weight-w group of G gates 2^w products of (R, G) by (G, S), 2 R G S flops each;
# the backward pass about twice the forward. Assumed: 20 TF/s effective fp32 at HIGHEST on one GPU (the iqp-cond fp32
# step ran at 16-29 TF/s) and 2 ms per step.
RATE, OVERHEAD, MIXED_COST = 20e12, 2e-3, 1.5  # MIXED_COST: CPU-measured 1.1-1.42x, rounded up


def step_flops(S, R, degree):
    gates = gate_dict(SITES, degree)
    by_weight = {w: sum(len(g[0]) == w for g in gates.values()) for w in (1, 2)}
    return 3 * sum(2 ** (w + 1) * R * G * S for w, G in by_weight.items())


def estimate():
    """The paper DAG's runs: every arm in fp32 plus the guideline in mixed (MIXED_COST times its fp32 step)."""
    rows = load_rows("train")
    C, C_re = gram_rank(rows)
    print(f"C {C:.1f}, C_re {C_re:.1f}; per run {N_ITERS} steps; assumed {RATE / 1e12:.0f} TF/s and {OVERHEAD * 1e3:.0f} ms per step")
    print(f"degree, arm, precision, S, R, summed S R, s/step, GPU-h per run, GPU-h for {len(SEEDS)} seeds")
    total = 0.0
    for degree in DEGREES:
        subtotal = 0.0
        for arm, precision in [(arm, "fp32") for arm in ARMS] + [("guideline", "mixed")]:
            S, R, _ = counts(arm, len(rows), C_re)
            per_step = (step_flops(S, R, degree) / RATE + OVERHEAD) * (MIXED_COST if precision == "mixed" else 1)
            hours = per_step * N_ITERS / 3600
            subtotal += len(SEEDS) * hours
            print(f"{degree}, {arm}, {precision}, {S}, {R}, {N_ITERS * S * R:.3g}, {per_step * 1e3:.1f} ms, {hours:.3f}, "
                  f"{len(SEEDS) * hours:.2f}")
        print(f"degree {degree}: {subtotal:.2f} GPU-h")
        total += subtotal
    print(f"all runs: {total:.2f} GPU-h")


def main():
    if sys.argv[1] == "--rank":
        return rank()
    if sys.argv[1] == "--evaluate":
        return evaluate(sys.argv[2])
    if sys.argv[1] == "--estimate":
        return estimate()
    if sys.argv[1] == "--compare":
        return compare(int(sys.argv[2]) if len(sys.argv) > 2 else 1, float(sys.argv[3]) if len(sys.argv) > 3 else None)
    arm, seed = sys.argv[1], int(sys.argv[2])
    degree = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    assert arm in ARMS and degree in DEGREES, (arm, degree)
    smoke = any(v in os.environ for v in ("STEPS", "N_ROWS", "EVAL_CHUNKS", "EVAL_SAMPLES"))
    folder = RUNS / (f"potts-deg{degree}-{arm}-seed{seed}" + (f"-lr{LR:g}" if LR != PAPER_LR else "")
                     + (f"-{PRECISION}" if PRECISION != "fp32" else "")
                     + ("-smoke" if smoke else ""))
    if (folder / "run.npz").exists() and not smoke:
        print(f"skip {folder.name}: done", flush=True)
        return
    out = train(arm, seed, degree)
    save(folder, arm, seed, degree, out)
    print(f"{folder.name}: test MMD^2 at weight 3 {out['final'][MEAN_WEIGHT][0]:.5f}, {out['seconds']:.0f} s")


if __name__ == "__main__":
    main()
