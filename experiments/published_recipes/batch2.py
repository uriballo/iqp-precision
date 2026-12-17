"""The six released IQP models of Armengol, Ahmed & Bowles (arXiv:2503.02934, XanaduAI/scaling-gqml) retrained
with the precision paper's Monte Carlo guideline, everything else of their training configuration kept.

Their configuration (best_hyperparameters.yaml, IqpSimulator rows; train_iqp_hpc.py at scaling-gqml 8e5620c; iqpopt
b8a294c; checked against their code on 2026-12-02): gates local_gates(n, max_weight); initialize_from_data(gates, X_train, init_scale, param_noise)
after np.random.seed(seed); spin_sym on 2D Ising; mmd_loss_iqp averaged over their bandwidths on the whole training set
(unbiased in both terms), masks and samples redrawn every step and every bandwidth; Adam (optax defaults) at a constant
1e-3 through jaxopt.OptaxSolver; the key chain of iqpopt.Trainer.train from random_state = np.random.randint(0, 99999);
their stopping rule on the logged training loss (the loss before each update); n_iters steps at most. The 2D Ising
convergence interval is 200, the value of their hyperparameter search's best setting
(hyperparam_opt/results/IqpSimulator_2D_ising_GridSearchCV-best-hyperparameters.csv:2), not the yaml's 500.

Arms (only these change):
  guideline    per bandwidth S = N and R = max(2, ceil(C)) (ciqp.guideline), the paper's recipe (RECIPE)
  s-only       S = N, R = 1000, fp32           } ablations, the four cheaper models only; fp32 throughout,
  r-only       S = 1000, R = ceil(C), fp32      } matrix products at HIGHEST (no TF32)
  format-only  S = R = 1000, RECIPE             }
The loss is the library's (iqp_cond.loss.mmd), one call per bandwidth with that bandwidth's
S and R, averaged as theirs is. ciqp.train cannot express their configuration (it samples one bandwidth per update,
uses minibatches with replacement, a cosine schedule, validation checkpoint selection and no stopping rule), so this
module runs their loop around the library's loss.

Usage, from the repository root (LIB: library main from 2f77788, put first on PYTHONPATH; the paper's runs used the
guideline-s-n-r-c tree at 3df3413, before sampling_ranks and the gathered parities):
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.batch2 DATASET ARM SEED
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.batch2 --estimate
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.batch2 --spectrum TARGET   (MNIST: run folder or "published")
Env: STEPS caps the step budget (smoke tests), HOURS stops with a resumable checkpoint and exit 85 (for a batch system to requeue).
Output: experiments/published_recipes/batch2_runs/<dataset>-<arm>-seed<seed>/ with config.yaml, run.npz
(final_params, train_losses), checkpoints/step<t>.npy every SAVE_EVERY steps, NOTE.md. Test MMD and KGEL come from the
existing evaluators, unchanged: reproduce_eval.py run FOLDER (16 qubits, .iqpopt-env), gpu_recipe.py --evaluate FOLDER
and extra_evals.py FOLDER (large models, GPU).
"""

from __future__ import annotations

import itertools
import math
import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

import iqp_cond as ciqp
from iqp_cond.estimator import estimate_pauli_z
from iqp_cond.loss import mmd

HERE = Path(__file__).parent
DATA = HERE / "data"
RUNS = HERE / "batch2_runs"
# best_hyperparameters.yaml, IqpSimulator rows: max_weight, spin_sym, sigmas, init_scale, param_noise, n_iters,
# convergence_interval (the same table as recipe.DATASETS, apart from the Ising interval, see above).
DATASETS = {
    "2D_ising": (4, True, (0.6, 1.3), 0.01, 0.0, 10000, 200),
    "8_blobs": (6, False, (0.6, 1.3), 0.0001, 0.0001, 10000, 500),
    "dwave": (2, False, (7.76208735, 6.1514226, 3.92810387), 0.001, 0.0, 2500, 2500),
    "genomic-805": (2, False, (10.0187221, 7.70050841, 4.26859077), 0.001, 0.0, 1000, 1000),
    "MNIST": (2, False, (9.88685997, 7.39053449, 3.38969025), 0.001, 0.0, 3000, 3000),
    "scale_free": (2, False, (11.16914648, 8.3480109, 3.82475343), 0.01, 0.0, 2000, 500),
}
CHEAP = ("2D_ising", "8_blobs", "dwave", "genomic-805")
SEEDS = (666, 1, 2, 3)
THEIRS = 1000  # their n_samples = n_ops
LEARNING_RATE, SAVE_EVERY, REQUEUE = 1e-3, 250, 85
# The paper's recipe: bf16 forward products accumulated in fp32, phases and cosines stored in bf16, per-sample values
# and sums in fp32; the backward contraction takes the phase gradient in NVFP4 (blocks of 16 along the samples) and
# accumulates in fp32 (on the GPU, which has no fp4 product, it multiplies the rounded values in fp32). Parameters
# and Adam stay fp64. "fp32" is the library preset: every format fp32, the phase contraction at HIGHEST.
RECIPE = ciqp.Precision(gemm_inputs="bf16", gemm_accumulate="fp32", phases="bf16", cosines="bf16", ratios="bf16",
                        statistics="fp32", phase_gradient="nvfp4", backward_accumulate="fp32", variant="split",
                        accumulation="hardware", rounding="nearest", arithmetic="native")
ARMS = {  # arm -> (S rule, R rule, precision); None = the guideline's value
    "guideline": (None, None, RECIPE),
    "s-only": (None, THEIRS, "fp32"),
    "r-only": (THEIRS, None, "fp32"),
    "format-only": (THEIRS, THEIRS, RECIPE),
    # 2026-12-05: S = N and one R = max(2, ceil(C_joint)) at every bandwidth, C_joint the sampling rank of the joint
    # kernel over the bandwidths (curie_weiss/joint_rank.py with one condition; the loss averages bandwidths equally)
    "joint": (None, "joint", RECIPE),
    # 2026-12-06: the same rank as a total budget, R = max(2, ceil(C_joint / B)) per bandwidth (the proportional split of
    # ceil(C_joint) draws; C_joint with the closed-form pair term, joint_rank_exact)
    "joint-total": (None, "joint-total", RECIPE),
    # 2026-12-06: joint_rank.py now weights each bandwidth by its non-identity mass m_b. The runs above drew R from the
    # unweighted C_joint (R per bandwidth 32 / 245 / 105 / 40 on dwave / genomic-805 / MNIST / scale_free, in their
    # config.yaml); a rerun computes R from the weighted value, about 4-7% higher.
}
# Elements of one (rows, generators) block, the unit of sample_chunk and observable_chunk: 2^30 in fp32 is 4 GiB per
# characters or flips block, so the live blocks, their bf16 copies and the backward's stay within the GPU's 48 GB.
BLOCK_ELEMENTS = 2**29  # halved after the scale-free OOM at 2048 rows (20.5 GiB on the GPU): 1024 rows at m = 500 500
# BLOCK_ELEMENTS=<k> (2026-12-05, MNIST): the earlier 2**30 budget, 2048 rows at m = 307 720; the constant-rate MNIST runs
# fit in it at 10-12 s per step, against 15.5 s at 1024 rows.
BLOCK_ELEMENTS = int(os.environ.get("BLOCK_ELEMENTS", BLOCK_ELEMENTS))


def local_gates(n: int, max_weight: int):
    """IQPopt's local_gates order: weight 1, 2, ..., each in itertools.combinations order."""
    return [s for w in range(1, max_weight + 1) for s in itertools.combinations(range(n), w)]


def generators(n: int, max_weight: int) -> np.ndarray:
    """The (m, n) binary generator rows of local_gates(n, max_weight), in its order."""
    if max_weight == 2:  # vectorised: np.triu_indices is combinations order
        first, second = np.triu_indices(n, 1)
        pairs = np.zeros((len(first), n), np.float32)
        pairs[np.arange(len(first)), first] = pairs[np.arange(len(first)), second] = 1.0
        return np.concatenate([np.eye(n, dtype=np.float32), pairs])
    gates = local_gates(n, max_weight)
    rows = np.zeros((len(gates), n), np.float32)
    for j, support in enumerate(gates):
        rows[j, list(support)] = 1.0
    return rows


def initialize_from_data(gates, data, scale, param_noise):
    """IQPopt's initialize_from_data (utils.py:189-225 at b8a294c), including its np.random.normal draw per gate of
    weight above two."""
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


def start(name: str, seed: int):
    """Their start (train_iqp_hpc.py): np.random.seed(seed), the initialization, then random_state."""
    max_weight, _, _, scale, noise, _, _ = DATASETS[name]
    data = np.load(DATA / f"{name}_train.npy").astype(np.float64)
    np.random.seed(seed)
    params = initialize_from_data(local_gates(data.shape[1], max_weight), data, scale, noise)
    return params, int(np.random.randint(0, 99999)), data


def converged(losses, interval: int) -> bool:
    """iqpopt.Trainer.train's rule (training.py:194-211), checked after step i (0-based) once i > 2 interval."""
    if len(losses) - 1 <= 2 * interval:
        return False
    last, before = np.asarray(losses[-interval:]), np.asarray(losses[-2 * interval:-interval])
    return bool(abs(before.mean() - last.mean()) <= last.std() / np.sqrt(interval) / 2 or last.mean() > before.mean())


def encoder(n: int, spin_sym: bool):
    """Their input state: |0...0> (plain IqpSimulator) or the spin-symmetric (|0...0> + |1...1>)/sqrt(2)."""
    if spin_sym:
        return ciqp.SpinSymmetricEncoder(n)
    return ciqp.AngleEncoder(np.zeros((1, 1, n)), axes=("Y" * n,))


def chunk(rows: int, m: int) -> int | None:
    """The largest power of two whose (chunk, m) block fits BLOCK_ELEMENTS, or None when all rows fit."""
    size = 2 ** int(math.floor(math.log2(max(BLOCK_ELEMENTS // m, 1))))
    return None if size >= rows else size


def sizes(name: str, arm: str, data: np.ndarray):
    """Per bandwidth: S, R (ciqp.guideline, with the arm's fixed values) and the Gram constants C."""
    sigmas = DATASETS[name][2]
    fixed_s, fixed_r, _ = ARMS[arm]
    joint = fixed_r in ("joint", "joint-total")
    config = ciqp.TrainingConfig(sigmas=sigmas, n_reference_samples=fixed_s, n_observables=None if joint else fixed_r)
    S, R = ciqp.guideline(data[None], config)
    C = ciqp.sampling_ranks(data[None], sigmas)[0]
    if joint:
        from experiments.published_recipes.curie_weiss.joint_rank import joint_rank
        if fixed_r == "joint":
            R = [[max(2, int(np.ceil(joint_rank(np.asarray(data)[None], sigmas, 0)[1])))] * len(sigmas)]
        else:
            from experiments.published_recipes.curie_weiss.joint_rank import joint_rank_exact
            c_joint = joint_rank_exact(np.asarray(data)[None], sigmas, 0)[1]
            R = [[max(2, int(np.ceil(c_joint / len(sigmas))))] * len(sigmas)]
    return [int(s) for s in S[0]], [int(r) for r in R[0]], [float(c) for c in C]


def make_step(name: str, arm: str, S, R, gens_np: np.ndarray, n: int):
    """The jitted loss and gradient of (params, data, key). The generators are closed over, not traced, so library main
    builds the parities by gathering single-qubit signs (bit-identical to the dense products of 3df3413, 2-10x faster)."""
    _, spin_sym, sigmas, *_ = DATASETS[name]
    precision = ARMS[arm][2]
    states = encoder(n, spin_sym)
    m = len(gens_np)
    sample_chunks = [chunk(s, m) for s in S]
    observable_chunks = [chunk(r, m) for r in R]

    def loss(params, gens, data, key):
        keys = jax.random.split(key, len(sigmas))
        values = [mmd(params, gens, states, data[None], keys[b], sigmas=(sigmas[b],), n_observables=R[b],
                      n_samples=S[b], precision=precision, sample_chunk=sample_chunks[b],
                      observable_chunk=observable_chunks[b]).loss for b in range(len(sigmas))]
        return sum(values) / len(values)  # mmd_loss_iqp's sum(losses)/len(losses)

    gens = jnp.asarray(gens_np, jnp.float64)
    step = jax.jit(jax.value_and_grad(lambda params, data, key: loss(params, gens, data, key)))
    return step, sample_chunks, observable_chunks


def train(name: str, arm: str, seed: int, folder: Path, seconds_left: float) -> dict | None:
    """Their loop around the library's loss; None when the time ran out (state saved for the requeued job)."""
    _, _, sigmas, _, _, n_iters, interval = DATASETS[name]
    n_iters = min(n_iters, int(os.environ.get("STEPS", n_iters)))
    params, random_state, data_np = start(name, seed)
    n = data_np.shape[1]
    gens_np = generators(n, DATASETS[name][0])
    S, R, C = sizes(name, arm, data_np)
    step, sample_chunks, observable_chunks = make_step(name, arm, S, R, gens_np, n)
    data = jnp.asarray(data_np)
    del gens_np
    optimizer = optax.adam(LEARNING_RATE)  # jaxopt.OptaxSolver(loss, optax.adam(stepsize)) in iqpopt.Trainer
    theta = jnp.asarray(params)
    opt_state = optimizer.init(theta)
    key = jax.random.split(jax.random.PRNGKey(random_state), 2)[0]  # Trainer.train: key1 of PRNGKey(random_state)
    losses, seconds, stopped = [], 0.0, False
    state_file = folder / "state.npz"
    if state_file.exists():
        with np.load(state_file) as saved:
            theta, key = jnp.asarray(saved["params"]), jnp.asarray(saved["key"])
            opt_state = jax.tree.unflatten(jax.tree.structure(opt_state),
                                           [jnp.asarray(saved[f"opt{i}"]) for i in range(len(jax.tree.leaves(opt_state)))])
            losses, seconds = list(saved["losses"]), float(saved["seconds"])
        print(f"resumed at step {len(losses)}", flush=True)
    (folder / "checkpoints").mkdir(exist_ok=True)
    began = time.time()
    print(f"{name} {arm} seed {seed}: S {S}, R {R}, C {np.round(C, 1).tolist()}, m {len(theta)}, "
          f"sample_chunk {sample_chunks}, observable_chunk {observable_chunks}", flush=True)
    for i in range(len(losses), n_iters):
        key, subkey = jax.random.split(key)
        value, grad = step(theta, data, subkey)
        updates, opt_state = optimizer.update(grad, opt_state, theta)
        theta = optax.apply_updates(theta, updates)
        losses.append(float(value))  # the loss at the parameters before the update, as jaxopt's state.value
        if i < 3 or (i + 1) % 100 == 0:
            print(f"step {i + 1}: loss {losses[-1]:.6g} ({seconds + time.time() - began:.0f} s)", flush=True)
        if not np.isfinite(losses[-1]):
            raise FloatingPointError(f"non-finite loss at step {i + 1}")
        stopped = converged(losses, interval)
        if (i + 1) % SAVE_EVERY == 0 or stopped or i + 1 == n_iters:
            np.save(folder / "checkpoints" / f"step{i + 1:05d}.npy", np.asarray(theta))
        if stopped:
            print(f"converged after {i} steps (their count)", flush=True)
            break
        out_of_time = time.time() - began > seconds_left - 900
        if (i + 1) % SAVE_EVERY == 0 or out_of_time:  # the resume state, also for preemption
            partial = state_file.with_name("state-partial.npz")  # replaced in one step, so a kill leaves the old state
            np.savez(partial, params=np.asarray(theta), key=np.asarray(key), losses=np.asarray(losses),
                     seconds=seconds + time.time() - began,
                     **{f"opt{j}": np.asarray(x) for j, x in enumerate(jax.tree.leaves(opt_state))})
            os.replace(partial, state_file)
        if out_of_time:
            return None
    state_file.unlink(missing_ok=True)
    return dict(final_params=np.asarray(theta), train_losses=np.asarray(losses), converged=stopped, S=S, R=R, C=C,
                sample_chunk=sample_chunks, observable_chunk=observable_chunks, random_state=random_state,
                seconds=seconds + time.time() - began, steps_cap=n_iters)


def save(folder: Path, name: str, arm: str, seed: int, result: dict) -> None:
    max_weight, spin_sym, sigmas, scale, noise, n_iters, interval = DATASETS[name]
    np.savez(folder / "run.npz", final_params=result["final_params"], train_losses=result["train_losses"])
    precision = ARMS[arm][2]
    config = dict(dataset=name, arm=arm, seed=seed, random_state=result["random_state"], max_weight=max_weight,
                  spin_sym=spin_sym, sigmas=list(sigmas), init_scale=scale, param_noise=noise, n_iters=n_iters,
                  steps_cap=result["steps_cap"], convergence_interval=interval, learning_rate=LEARNING_RATE,
                  S=result["S"], R=result["R"], C=result["C"], sample_chunk=result["sample_chunk"],
                  observable_chunk=result["observable_chunk"],
                  precision=precision if isinstance(precision, str) else {
                      k: getattr(precision, k) for k in precision.__dataclass_fields__},
                  steps_run=len(result["train_losses"]), converged=result["converged"],
                  seconds=round(result["seconds"]), library=ciqp.__file__)
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    rule = {"guideline": "S = N and R = ceil(C) per bandwidth in the paper's recipe (bf16 products, fp32 "
                         "accumulation and statistics, NVFP4 backward input)",
            "s-only": "S = N per bandwidth, R = 1000, fp32", "r-only": "S = 1000, R = ceil(C) per bandwidth, fp32",
            "format-only": "S = R = 1000 in the paper's recipe",
            "joint": "S = N and R = ceil(C_joint) at every bandwidth in the paper's recipe",
            "joint-total": "S = N and R = ceil(C_joint / B) at each of the B bandwidths in the paper's recipe"}[arm]
    if spin_sym:
        rule += (". The input is the library's spin-symmetric state, whose estimator samples even-weight strings "
                 "only; its per-sample variance is about half of IQPopt's spin_sym estimator, so S = N here is worth "
                 "about 2N IQPopt samples")
    losses = result["train_losses"]
    (folder / "NOTE.md").write_text(
        f"# {folder.name}\n\nArmengol et al.'s IQP model of {name} (arXiv:2503.02934; local_gates up to weight "
        f"{max_weight}, {len(result['final_params'])} parameters, spin_sym {spin_sym}) retrained with their "
        f"configuration except the Monte Carlo sizes and format: {rule}. Question: does the guideline (or this one "
        f"change of it) match or beat their released model, and at what cost.\n\n"
        f"Settings: S {result['S']}, R {result['R']} (C {np.round(result['C'], 1).tolist()}), bandwidths "
        f"{list(sigmas)}, Adam 1e-3, init_scale {scale}, param_noise {noise}, at most {result['steps_cap']} steps "
        f"with their stopping rule (interval {interval}); seed {seed} as theirs (np.random.seed, then random_state "
        f"{result['random_state']}). Data: data/{name}_train.npy (N = {len(_rows(name))}).\n\n"
        f"Outcome: {len(losses)} steps, converged {result['converged']}, final training loss {losses[-1]:.4g}, "
        f"{result['seconds'] / 3600:.2f} h. Test MMD and KGEL pending (reproduce_eval.py run FOLDER for 16 qubits; "
        f"gpu_recipe.py --evaluate FOLDER and extra_evals.py FOLDER on GPU).\n\n"
        f"Load: `np.load('run.npz')['final_params']` (checkpoints/step<t>.npy every {SAVE_EVERY} steps), the "
        f"parameters of `batch2.generators(n, {max_weight})` in IQPopt's local_gates order; IQPopt's "
        f"`IqpSimulator(n, local_gates(n, {max_weight}), spin_sym={spin_sym})` takes them unchanged.\n")


def _rows(name: str) -> np.ndarray:
    return np.load(DATA / f"{name}_train.npy", mmap_mode="r")


# GPU-hour estimate: step flops of the library's chunked step, at assumed effective rates.
C_GIVEN = {"2D_ising": (61.7, 16.6), "8_blobs": (36.1, 15.0), "dwave": (34.3, 79.4, 776.7),
           "genomic-805": (208.4, 717.9, 3334.4), "scale_free": (23.9, 109.9, 19909.2), "MNIST": (116.5, 152.1, 2458.4)}
# Assumed effective rates: bf16 tensor cores, the parity products (0/1 inputs, default precision, so TF32), fp32 at
# HIGHEST (gemm_timing measured 29 TF/s, gpu_recipe's whole fp32 step 16), fp64 for the data's parities.
RATE = {"bf16": 100e12, "tf32": 50e12, "fp32": 25e12, "fp64": 1.2e12}
OVERHEAD = 5e-3  # seconds per bandwidth and step (dispatch, mask draws, small kernels)


def step_seconds(name: str, arm: str) -> float:
    """Phase contraction: forward and its recomputation 4 S R m (bf16 in the recipe), backward 2 S R m (fp32: the
    GPU has no fp4 product); the parity products of every (sample, observable) block twice (forward and
    recomputation); the data's parities 2 N R n in fp64; and OVERHEAD."""
    n, N = _rows(name).shape[1], len(_rows(name))
    m = len(local_gates(n, DATASETS[name][0])) if n <= 16 else n + n * (n - 1) // 2
    fixed_s, fixed_r, precision = ARMS[arm]
    forward = RATE["fp32" if precision == "fp32" else "bf16"]
    total = 0.0
    for c in C_GIVEN[name]:
        S, R = fixed_s or N, fixed_r or max(2, math.ceil(c))
        s, r = chunk(S, m) or S, chunk(R, m) or R
        parity = 2 * 2 * n * m * (S * math.ceil(R / r) + R * math.ceil(S / s))
        total += 4 * S * R * m / forward + 2 * S * R * m / RATE["fp32"] + parity / RATE["tf32"]
        total += 2 * N * R * n / RATE["fp64"] + OVERHEAD
    return total


def estimate() -> None:
    print("dataset, arm, steps (max), s/step, GPU-h per run, GPU-h for 4 seeds")
    for name in DATASETS:
        for arm in [a for a in ARMS if not a.startswith("joint")] if name in CHEAP else ("guideline",):
            per_step = step_seconds(name, arm)
            hours = per_step * DATASETS[name][5] / 3600
            print(f"{name}, {arm}, {DATASETS[name][5]}, {per_step:.3g}, {hours:.2f}, {4 * hours:.1f}")


def spectrum(target: str, n_masks: int = 1000, n_samples: int = 2**14, block: int = 1024) -> None:
    """MNIST moments by observable weight w: for n_masks uniform masks of each weight, the unbiased mean squared
    moments <Z_a>^2 of the model (product of two independent sample halves) and of the test data
    ((N t^2 - 1)/(N - 1)), the cross term <Z_a> t_a, and the mean |<Z_a>| of each. Writes spectrum.csv."""
    name = "MNIST"
    if target == "published":
        theta = np.load(HERE / "external" / f"{name}.npy", allow_pickle=False)
        out = HERE / "equivalence" / f"published_{name}_spectrum.csv"
    else:
        with np.load(Path(target) / "run.npz") as arrays:
            theta = arrays["final_params"]
        out = Path(target) / "spectrum.csv"
    test = np.load(DATA / f"{name}_test.npy").astype(np.float64)
    N, n = test.shape
    gens = jnp.asarray(generators(n, 2), jnp.float64)
    states = encoder(n, False)
    rng = np.random.default_rng(666)
    rows = ["weight,model_square,data_square,cross,model_abs,data_abs"]
    for w in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        masks = np.zeros((n_masks, n))
        for a in masks:
            a[rng.choice(n, w, replace=False)] = 1.0
        halves = []
        for h in range(2):
            total = 0.0
            for b in range(n_samples // 2 // block):
                key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(w), h), b)
                total = total + estimate_pauli_z(theta, gens, states, masks, key=key, n_samples=block).values[0]
            halves.append(np.asarray(total) / (n_samples // 2 // block))
        t = (1.0 - 2.0 * np.mod(test @ masks.T, 2.0)).mean(0)
        model = (halves[0] + halves[1]) / 2
        rows.append(f"{w},{np.mean(halves[0] * halves[1])},{np.mean((N * t**2 - 1) / (N - 1))},"
                    f"{np.mean(model * t)},{np.mean(np.abs(model))},{np.mean(np.abs(t))}")
        print(rows[-1], flush=True)
    out.write_text("\n".join(rows) + "\n")
    print(f"wrote {out}", flush=True)


def main() -> None:
    if sys.argv[1] == "--estimate":
        return estimate()
    if sys.argv[1] == "--spectrum":
        return spectrum(sys.argv[2])
    name, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    assert name in DATASETS and arm in ARMS and (arm == "guideline" or name in CHEAP), (name, arm)
    folder = RUNS / f"{name}-{arm}-seed{seed}"
    if (folder / "run.npz").exists():
        print(f"skip {folder.name}: done", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    print(jax.devices(), "iqp_cond from", ciqp.__file__, flush=True)
    result = train(name, arm, seed, folder, float(os.environ.get("HOURS", "inf")) * 3600)
    if result is None:
        raise SystemExit(REQUEUE)
    save(folder, name, arm, seed, result)
    print(f"{folder.name}: {len(result['train_losses'])} steps, {result['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
