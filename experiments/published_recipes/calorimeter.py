"""The 64-qubit calorimeter IQP Born machine of Slim et al. (arXiv:2605.27735, jamalslim/ciqp-moiqp 972b9d2) against
the precision paper's guideline, on their split, their gate graphs and their initialization.

Their model (src/psck_mmd/train_moiqp.py, harness.py, run_seed_sweep.py; checked against their code on 2026-12-06): a
uniform mixture of L = 8 IQP circuits on 64 qubits (8 depth bins x 8 quantile bits, MSB first, edges fitted on the
training split), every circuit on the same gates, the 64 single-qubit gates and an Erdos-Renyi pair layer of average
degree 6 drawn with graph seed = seed + 1 (so a different graph per seed; graph.json of every released run). Loss PSCK:
diag(heat, mean of tau^|a| over tau in 0.1 ... 0.9) + 5 J*^T J* on all 2080 observables of weight <= 2, enumerated
every step, as an unbiased two-batch U-statistic; each batch draws M = 4096 antithetic latents per circuit. Adam
(lr 0.02, gradient clipped to norm 10 per circuit), cosine restarts every 100 epochs with the Adam moments reset, 1500
steps, params_l ~ N(0, 0.1) from default_rng(seed + 1000 l), and the released parameters are the best-training-loss
checkpoint (epochs 1481 to 1494). Seeds 42 to 46.

The mixture in the library: one IQP circuit on 67 qubits whose last 3 qubits are marginalized ancillas, with generators
g | s for every gate g and every subset s of the ancillas (8 |G| rows), and parameters phi_s = (1/8) sum_l (-1)^{s.l}
theta_l (their own cIQP compilation, src/psck_mmd/ciqp.py). The ancilla bits of a reference sample pick the circuit l,
so the estimator is their mixture estimator sample by sample, with the circuit drawn uniformly per sample instead of
M per circuit. Adam acts on their theta (8, |G|); phi is a linear map inside the loss.

Arms (ARMS): guideline, the Gaussian kernel whose mask law has mean weight 2 (p = 2/64 per qubit; the drawn
non-identity observables average 2/0.869 = 2.3), S = N (38146 training rows), R = ceil(C) (ciqp.guideline), Adam at
their 0.02 with a cosine decay to zero over the run, the paper's mixed precision (batch2.RECIPE), from their
initialization on their graph, no clipping, no restarts, the final parameters; fp64, the same in fp64, which separates
the precision from the counts. Budgets: 1500 steps (main) and STEPS=12000 (equal sample-observable pairs, secondary).

Scores, for the released models and ours on the same latents (their evaluation seeds, so the released scores reproduce
their eval_metrics.json): their metrics (scripts/run_evaluation.py: z MAE and rho MAE, Pearson r against the raw-data
correlation matrix on train and test, at M = 10^5 latents per circuit; per-feature W1 in levels from the Walsh-Hadamard
inversion of the 255 intra-feature moments, M = 5 * 10^4; heat-kernel MMD^2 on test) and the test MMD^2 under our kernel
(unbiased, MMD_R masks of our kernel and two independent halves of MMD_M latents per circuit, shared by every model;
the mean over non-identity observables, so the 0.869 non-identity mass is left out and it is not on the training-loss
scale). scores.csv also carries the rho MAE encoding floor (rho_floor_train, rho_floor_test).

Usage, from the repository root (LIB: optional library src tree first on PYTHONPATH, as for batch2.py):
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.calorimeter --check           released scores vs theirs
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.calorimeter --constants       C, compute per step, steps
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.calorimeter SEED [ARM]        train an arm (guideline)
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.calorimeter --score           score every model
Env: STEPS (step budget, default 1500), S and R (override the guideline's sizes, smoke tests only), RUNS (output root);
each override set appears in the folder name.
Output: RUNS/<arm>-seed<seed>[-steps<t>][-s<S>][-r<R>]/ with config.yaml, run.npz (final_params (8, |G|) in their
layout, params_l = final_params[l]; train_losses), checkpoints/step<t>.npy, NOTE.md; --score writes RUNS/scores.csv.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

import iqp_cond as ciqp
from experiments.published_recipes import batch2
from iqp_cond.estimator import estimate_pauli_z
from iqp_cond.guidelines import _drawn_rank
from iqp_cond.loss import mmd
from iqp_cond.operators import sample_nonidentity_masks_jax

HERE = Path(__file__).parent
DATA = HERE / "data" / "calorimeter"
RUNS = Path(os.environ.get("RUNS", HERE / "calorimeter_runs"))
D, B, L, N_ANC = 8, 8, 8, 3  # depth bins, bits per bin, circuits, ancillas (2^3 = L)
N = D * B
SEEDS = (42, 43, 44, 45, 46)
LEARNING_RATE, STEPS, SAVE_EVERY = 0.02, 1500, 250
THEIR_M, THEIR_K, TAUS = 4096, 2080, (0.1, 0.3, 0.5, 0.7, 0.9)
P_MASK = 2 / N  # mean observable weight 2
SIGMA = float(np.sqrt(-1 / (2 * np.log1p(-2 * P_MASK))))
EVAL_M, MARG_M, BLOCK = 100_000, 50_000, 4096  # their run_evaluation.py budgets; latents per estimator call
MMD_R, MMD_M, MMD_SEED = 2048, 2**14, 2026
ARMS = {"guideline": batch2.RECIPE, "fp64": "fp64"}  # arm -> precision; S, R, steps and schedule shared


def split():
    """Their load_calorimeter_split: quantile edges on the training rows, levels binary-encoded MSB first."""
    raw = np.load(DATA / "cal_shower_img_8q.npy").astype(np.float64)
    with np.load(DATA / "split_indices.npz") as s:
        train_raw, test_raw = raw[s["train_idx"]], raw[s["test_idx"]]
    edges = np.percentile(train_raw, np.linspace(100 / 2**B, 100 - 100 / 2**B, 2**B - 1), axis=0)
    levels = [np.stack([np.digitize(r[:, f], edges[:, f]) for f in range(D)], 1) for r in (train_raw, test_raw)]
    bits = [((lv[:, :, None] >> np.arange(B - 1, -1, -1)) & 1).reshape(len(lv), N).astype(np.float64) for lv in levels]
    return dict(train_raw=train_raw, test_raw=test_raw, train_levels=levels[0], test_levels=levels[1],
                train=bits[0], test=bits[1])


def gates(seed: int) -> np.ndarray:
    """The (|G|, 64) generator rows of the released run's graph.json (their build_er_graph(64, 6, seed + 1))."""
    rows = json.loads((DATA / "released" / f"seed{seed}" / "graph.json").read_text())["gates"]
    out = np.zeros((len(rows), N))
    for j, g in enumerate(rows):
        out[j, g] = 1.0
    return out


def released(seed: int) -> np.ndarray:
    return np.stack([np.load(DATA / "released" / f"seed{seed}" / f"params_{l}.npy") for l in range(L)])


def initial(seed: int, n_gates: int) -> np.ndarray:
    """Their initialization (train_moiqp.py): params_l = default_rng(seed + 1000 l).normal(0, 0.1, |G|)."""
    return np.stack([np.random.default_rng(seed + 1000 * l).normal(0, 0.1, n_gates) for l in range(L)])


HADAMARD = np.array([[(-1) ** bin(s & l).count("1") for s in range(L)] for l in range(L)], np.float64)
ANCILLAS = np.array([[(s >> b) & 1 for b in range(N_ANC)] for s in range(L)], np.float64)


def compiled(rows: np.ndarray) -> np.ndarray:
    """The mixture's (8 |G|, 67) generators g | s, ancilla subset s major."""
    return np.concatenate([np.concatenate([rows, np.repeat(ANCILLAS[s][None], len(rows), 0)], 1) for s in range(L)])


def to_phi(theta):
    """theta (8, |G|), circuit l = ancilla bits sum_b x_b 2^b, to the compiled parameters phi (8 |G|)."""
    return (jnp.asarray(HADAMARD.T) @ theta / L).reshape(-1)


def encoder(n: int):
    return ciqp.AngleEncoder(np.zeros((1, 1, n)), axes=("Y" * n,))


def low_order_masks() -> np.ndarray:
    """Their 2080 observables (enumerate_feature_observables, max_weight 2): weight 1, then pairs, lexicographic."""
    first, second = np.triu_indices(N, 1)
    pairs = np.zeros((len(first), N))
    pairs[np.arange(len(first)), first] = pairs[np.arange(len(first)), second] = 1.0
    return np.concatenate([np.eye(N), pairs])


def intra_masks() -> np.ndarray:
    """(8, 256, 64): for feature f and pattern m, the mask on qubits f B + k with bit k of m set (m = 0: identity)."""
    out = np.zeros((D, 2**B, N))
    for f in range(D):
        out[f, :, f * B:(f + 1) * B] = (np.arange(2**B)[:, None] >> np.arange(B)) & 1
    return out


def latents(rng: np.random.Generator, m: int) -> list[np.ndarray]:
    """Their sample_latents(64, m, rng, antithetic=True), once per circuit, in order."""
    out = []
    for _ in range(L):
        x = (rng.random((m // 2, N)) < 0.5).astype(np.float64)
        out.append(np.concatenate([x, 1 - x]))
    return out


def moments(theta: np.ndarray, rows: np.ndarray, masks: np.ndarray, draws: list[np.ndarray]) -> np.ndarray:
    """Mixture moments <Z_a> = mean_l of circuit l's estimate on draws[l] (their evaluate_z_marginals)."""
    states, total = encoder(N), 0.0
    for th, x in zip(theta, draws, strict=True):
        for lo in range(0, len(x), BLOCK):
            block = x[lo:lo + BLOCK]
            total = total + len(block) * estimate_pauli_z(th, rows, states, masks, samples=block[None]).values[0]
    return np.asarray(total) / sum(len(x) for x in draws)


def parity_means(data: np.ndarray, masks: np.ndarray) -> np.ndarray:
    return (1 - 2 * np.mod(data @ masks.T, 2)).mean(0)


def pearson(z: np.ndarray) -> np.ndarray:
    """Their pearson_value_and_jacobian (value only): rho of the levels sum_k 2^(B-1-k) b_fk from the 2080 moments."""
    z1, pairs = z[:N], z[N:]
    first, second = np.triu_indices(N, 1)
    mean = (1 - z1) / 2
    cov = np.diag(mean * (1 - mean))
    cov[first, second] = cov[second, first] = (1 - z1[first] - z1[second] + pairs) / 4 - mean[first] * mean[second]
    weights = np.kron(np.eye(D), (2.0 ** np.arange(B - 1, -1, -1))[:, None])  # (64, 8)
    levels = weights.T @ cov @ weights
    sd = np.sqrt(levels.diagonal())
    return levels / np.outer(sd, sd)


def encoding_floor(data: dict) -> dict:
    """Their compute_encoding_fidelity_with_encoding: rho MAE between the raw data and its quantile levels."""
    iu = np.triu_indices(D, 1)
    return {f"rho_floor_{part}": float(np.mean(np.abs(np.corrcoef(data[f"{part}_raw"].T)[iu]
                                                      - np.corrcoef(data[f"{part}_levels"].T)[iu])))
            for part in ("train", "test")}


def heat_weights(masks: np.ndarray) -> np.ndarray:
    """Their heat_kernel_coeffs: mean over tau of tau^|a|."""
    return np.mean(np.asarray(TAUS)[None, :] ** masks.sum(1)[:, None], 1)


def marginals(moments_by_pattern: np.ndarray) -> np.ndarray:
    """Their recover_feature_distributions(clip=True): (8, 256) level probabilities from (8, 256) intra moments."""
    patterns = np.arange(2**B)
    walsh = (-1.0) ** np.array([[bin(m & x).count("1") for x in patterns] for m in patterns])
    # qubit f B + k is level bit B - 1 - k
    level = ((patterns[:, None] >> np.arange(B)) & 1) @ (2 ** np.arange(B - 1, -1, -1))
    out = np.zeros((D, 2**B))
    out[:, level] = np.clip(moments_by_pattern @ walsh / 2**B, 0, None)
    return out / out.sum(1, keepdims=True)


def mmd_draws():
    """Masks of our kernel and two independent latent halves per circuit, shared by every scored model."""
    masks = np.asarray(sample_nonidentity_masks_jax(jax.random.PRNGKey(MMD_SEED), MMD_R, N, SIGMA)[0], np.float64)
    rng = np.random.default_rng(MMD_SEED)
    return masks, [[(rng.random((MMD_M, N)) < 0.5).astype(np.float64) for _ in range(L)] for _ in range(2)]


def score(theta: np.ndarray, rows: np.ndarray, seed: int, data: dict, ours) -> dict:
    """Their run_evaluation.py metrics on their latents for this seed, and the test MMD^2 under our kernel."""
    masks = low_order_masks()
    z = moments(theta, rows, masks, latents(np.random.default_rng(seed + 77_777), EVAL_M))
    rho, iu = pearson(z), np.triu_indices(D, 1)
    out = {}
    for part in ("train", "test"):
        target = np.corrcoef(data[f"{part}_raw"].T)[iu]
        out[f"z_mae_{part}"] = float(np.mean(np.abs(z - parity_means(data[part], masks))))
        out[f"rho_mae_{part}"] = float(np.mean(np.abs(rho[iu] - target)))
        out[f"rho_r_{part}"] = float(np.corrcoef(rho[iu], target)[0, 1])
    out["gap"] = out["rho_mae_test"] - out["rho_mae_train"]
    out["heat_test"] = float(heat_weights(masks) @ (z - parity_means(data["test"], masks)) ** 2)
    intra = intra_masks()
    flat = moments(theta, rows, intra[:, 1:].reshape(-1, N), latents(np.random.default_rng(seed + 88_888), MARG_M))
    model = marginals(np.concatenate([np.ones((D, 1)), flat.reshape(D, 2**B - 1)], 1))
    empirical = np.stack([np.bincount(data["test_levels"][:, f], minlength=2**B) for f in range(D)]) / len(data["test"])
    w1 = np.abs(np.cumsum(model, 1) - np.cumsum(empirical, 1)).sum(1)
    out.update(w1_test_min=float(w1.min()), w1_test_max=float(w1.max()), w1_test_mean=float(w1.mean()))
    mmd_masks, halves = ours
    a, b = (moments(theta, rows, mmd_masks, h) for h in halves)
    t, n_test = parity_means(data["test"], mmd_masks), len(data["test"])
    out["mmd2_ours_test"] = float(np.mean(a * b - (a + b) * t + (n_test * t**2 - 1) / (n_test - 1)))
    return out


def our_constant(train: np.ndarray) -> float:
    """ciqp.gram_constants for our kernel (the same 512 drawn masks and key), with a smaller Gram block for memory."""
    key = jax.random.split(jax.random.PRNGKey(0), (1, 1))[0, 0]
    masks = sample_nonidentity_masks_jax(key, 512, N, SIGMA)[0]
    return _drawn_rank(train, SIGMA, np.asarray(masks), block=512)


def heat_constant(train: np.ndarray) -> float:
    """C for the law a ~ heat weight over their 2080 observables (the diagonal of PSCK), enumerated exactly."""
    masks = low_order_masks()
    w = heat_weights(masks) / heat_weights(masks).sum()
    second, t = np.zeros((len(masks),) * 2), parity_means(train, masks)
    for lo in range(0, len(train), 4096):
        chars = 1 - 2 * np.mod(train[lo:lo + 4096] @ masks.T, 2)
        second += chars.T @ chars
    cov = second / len(train) - np.outer(t, t)
    return float(w @ (1 - t**2) ** 2 / (w @ cov**2 @ w) - 1)


def sizes(train: np.ndarray) -> tuple[int, int, float]:
    """S = N and R = max(2, ceil(C)) (ciqp.guideline), unless the env sets S or R (smoke tests)."""
    c = our_constant(train)
    return int(os.environ.get("S", len(train))), int(os.environ.get("R", max(2, math.ceil(c)))), c


THEIR_PAIRS = 2 * L * THEIR_M * THEIR_K  # sample-observable pairs per step: two batches x L circuits x M x 2080


def gpu_seconds(S: int, R: int, m: int, n_train: int) -> float:
    """batch2.step_seconds's GPU model for one bandwidth: forward and recomputation 4 S R m in bf16, backward
    2 S R m in fp32, the parity products, the data's parities 2 N R n in fp64, and the overhead."""
    n = N + N_ANC
    s, r = batch2.chunk(S, m) or S, batch2.chunk(R, m) or R
    parity = 2 * 2 * n * m * (S * math.ceil(R / r) + R * math.ceil(S / s))
    return (4 * S * R * m / batch2.RATE["bf16"] + 2 * S * R * m / batch2.RATE["fp32"] + parity / batch2.RATE["tf32"]
            + 2 * n_train * R * N / batch2.RATE["fp64"] + batch2.OVERHEAD)


def make_step(S: int, R: int, m: int, precision):
    states = encoder(N + N_ANC)
    sample_chunk, observable_chunk = batch2.chunk(S, m), batch2.chunk(R, m)

    def loss(theta, gens, data, key):
        return mmd(to_phi(theta), gens, states, data[None], key, sigmas=(SIGMA,), n_observables=R, n_samples=S,
                   precision=precision, sample_chunk=sample_chunk, observable_chunk=observable_chunk).loss

    return jax.jit(jax.value_and_grad(loss))


def train(seed: int, arm: str, folder: Path) -> dict:
    data = split()["train"]
    rows = gates(seed)
    S, R, C = sizes(data)
    steps = int(os.environ.get("STEPS", STEPS))
    gens, targets = jnp.asarray(compiled(rows)), jnp.asarray(data)
    step = make_step(S, R, len(gens), ARMS[arm])
    optimizer = optax.adam(optax.cosine_decay_schedule(LEARNING_RATE, steps))
    theta = jnp.asarray(initial(seed, len(rows)))
    opt_state = optimizer.init(theta)
    key = jax.random.PRNGKey(seed)
    (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
    print(f"{arm} seed {seed}: S {S}, R {R}, C {C:.1f}, |G| {len(rows)}, m {len(gens)}, {steps} steps", flush=True)
    losses, began = [], time.time()
    for i in range(steps):
        key, subkey = jax.random.split(key)
        value, grad = step(theta, gens, targets, subkey)
        updates, opt_state = optimizer.update(grad, opt_state, theta)
        theta = optax.apply_updates(theta, updates)
        losses.append(float(value))
        if i < 3 or (i + 1) % 100 == 0:
            print(f"step {i + 1}: loss {losses[-1]:.6g} ({time.time() - began:.1f} s)", flush=True)
        if not np.isfinite(losses[-1]):
            raise FloatingPointError(f"non-finite loss at step {i + 1}")
        if (i + 1) % SAVE_EVERY == 0 or i + 1 == steps:
            np.save(folder / "checkpoints" / f"step{i + 1:05d}.npy", np.asarray(theta))
    return dict(final_params=np.asarray(theta), train_losses=np.asarray(losses), S=S, R=R, C=C, steps=steps,
                n_gates=len(rows), seconds=time.time() - began)


def save(folder: Path, seed: int, arm: str, result: dict) -> None:
    np.savez(folder / "run.npz", final_params=result["final_params"], train_losses=result["train_losses"])
    precision = ARMS[arm]
    if not isinstance(precision, str):
        precision = {k: getattr(precision, k) for k in precision.__dataclass_fields__}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    config = dict(arm=arm, seed=seed, sigma=SIGMA, mask_probability=P_MASK, S=result["S"], R=result["R"],
                  C=result["C"], steps=result["steps"], learning_rate=LEARNING_RATE, schedule="cosine decay to zero",
                  init="their N(0, 0.1), default_rng(seed + 1000 l)", graph=f"data/calorimeter/released/seed{seed}",
                  circuits=L, ancillas=N_ANC, n_gates=result["n_gates"], precision=precision,
                  seconds=round(result["seconds"]), library=ciqp.__file__,
                  library_version=importlib.metadata.version("iqp-cond"), repository_commit=commit)
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    losses = result["train_losses"]
    (folder / "NOTE.md").write_text(
        f"# {folder.name}\n\nSlim et al.'s calorimeter mixture of {L} IQP circuits (arXiv:2605.27735; 64 qubits, "
        f"their graph for seed {seed}, {result['n_gates']} gates per circuit) trained with the precision paper's "
        f"guideline instead of PSCK ({arm} arm): Gaussian kernel of mean observable weight 2 (sigma {SIGMA:.4f}), S = "
        f"{result['S']}, R = {result['R']} (C {result['C']:.1f}), Adam {LEARNING_RATE} with a cosine decay to zero "
        f"over {result['steps']} steps, {'batch2.RECIPE mixed precision' if arm == 'guideline' else 'fp64'}, their "
        f"initialization; seed {seed} (init and "
        f"graph as theirs, PRNGKey({seed}) for the Monte Carlo). Question: does the guideline match or beat their "
        f"released model on their metrics and on the test MMD under our kernel, and at what compute per step.\n\n"
        f"Data: data/calorimeter (their split, N = 38146). Outcome: final training loss {losses[-1]:.4g}, "
        f"{result['seconds'] / 3600:.2f} h. Scores pending: `python -m experiments.published_recipes.calorimeter "
        f"--score`.\n\nLoad: `np.load('run.npz')['final_params']`, shape ({L}, {result['n_gates']}), row l the "
        f"angles of circuit l on graph.json's gates, their params_l.npy layout; `calorimeter.score(theta, "
        f"calorimeter.gates({seed}), {seed}, calorimeter.split(), calorimeter.mmd_draws())` evaluates it.\n")


def run_name(arm: str, seed: int) -> str:
    """<arm>-seed<seed>, with every env override (STEPS, S, R) in the name, so a smoke run never takes a real folder."""
    overrides = "".join(f"-{k.lower()}{os.environ[k]}" for k in ("STEPS", "S", "R") if k in os.environ)
    return f"{arm}-seed{seed}{overrides}"


def our_runs():
    for folder in sorted(RUNS.glob("*-seed*")):
        if (folder / "run.npz").exists():
            seed = yaml.safe_load((folder / "config.yaml").read_text())["seed"]
            yield folder.name, seed, np.load(folder / "run.npz")["final_params"]


def check() -> None:
    """Released models scored here against their eval_metrics.json (same latents, so equal up to rounding)."""
    data, ours = split(), mmd_draws()
    print(", ".join(f"{k} {v:.4f}" for k, v in encoding_floor(data).items()), "(theirs 0.0515, 0.0548)", flush=True)
    for seed in SEEDS:
        theirs = json.loads((DATA / "released" / f"seed{seed}" / "eval_metrics.json").read_text())
        w1 = theirs["per_feature_test"]["wasserstein1_per_feature_levels"]
        reference = dict(theirs["lowZ"], heat_test=theirs["mmd"]["heat_test"], w1_test_min=min(w1), w1_test_max=max(w1))
        got = score(released(seed), gates(seed), seed, data, ours)
        pairs = ", ".join(f"{k} {got[k]:.4f} (theirs {reference[k]:.4f})" for k in got if k in reference)
        print(f"seed {seed}: {pairs}, mmd2_ours_test {got['mmd2_ours_test']:.4g}", flush=True)


def score_all() -> None:
    data, ours = split(), mmd_draws()
    floor = encoding_floor(data)
    models = [(f"released-seed{s}", s, released(s)) for s in SEEDS] + list(our_runs())
    lines = []
    for name, seed, theta in models:
        got = score(theta, gates(seed), seed, data, ours) | floor
        if not lines:
            lines.append("model,seed," + ",".join(got))
        lines.append(f"{name},{seed}," + ",".join(f"{v:.6g}" for v in got.values()))
        print(lines[-1], flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "scores.csv").write_text("\n".join(lines) + "\n")


def constants() -> None:
    data = split()["train"]
    S, R, C = sizes(data)
    print(f"N {len(data)}, sigma {SIGMA:.4f} (p {P_MASK:.4f}); C ours {C:.1f} -> R {R}; "
          f"C heat (PSCK diagonal, 2080 observables) {heat_constant(data):.1f}")
    print(f"sample-observable pairs per step: theirs {THEIR_PAIRS:.3g}, ours S R = {S * R:.3g} "
          f"({THEIR_PAIRS / (S * R):.1f}x fewer); steps at equal pairs {STEPS * THEIR_PAIRS / (S * R):.0f}")
    print("seed, |G|, GPU s/step (model), GPU s per 1500 steps")
    for seed in SEEDS:
        m = L * len(gates(seed))
        per_step = gpu_seconds(S, R, m, len(data))
        print(f"{seed}, {m // L}, {per_step:.3g}, {per_step * STEPS:.0f}")


def main() -> None:
    if sys.argv[1] == "--check":
        return check()
    if sys.argv[1] == "--constants":
        return constants()
    if sys.argv[1] == "--score":
        return score_all()
    seed, arm = int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "guideline"
    assert arm in ARMS, arm
    folder = RUNS / run_name(arm, seed)
    if (folder / "run.npz").exists():
        print(f"skip {folder.name}: done", flush=True)
        return
    print(jax.devices(), "iqp_cond from", ciqp.__file__, flush=True)
    result = train(seed, arm, folder)
    save(folder, seed, arm, result)
    print(f"{folder.name}: {result['steps']} steps, {result['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
