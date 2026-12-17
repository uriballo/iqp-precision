"""Data-anchor check on the Ising dataset: does training stop improving once the
model samples per step S pass about 0.45 N, N the dataset size?

The training follows Recio-Armengol et al. (XanaduAI/scaling-gqml, IQPopt) for
the 2D Ising dataset: all X-type generators of weight 1 to 4 (2516
parameters), the spin-flip-symmetric initial state, their data-based
initialisation, Adam at 1e-3, and per step the mean over the bandwidths
{0.6, 1.3} of their unbiased MMD estimate with R masks drawn per bandwidth, S
uniform reference samples shared by those masks, and the full dataset.
Everything is fp64.  Every ``eval_every`` steps the model's exact output law
(state vector over 2^16 states) gives the exact MMD to the true Ising law
(``mmd_truth``) and to the training data (``mmd_data``).

A plan is a YAML file with ``name``, ``defaults`` and ``grid`` (RunConfig
fields).  Usage, from the repository root::

    python -m experiments.data_anchor.run PLAN --list
    python -m experiments.data_anchor.run PLAN --index I
    python -m experiments.data_anchor.run PLAN --all
    python -m experiments.data_anchor.run --check     # estimator vs exact law

Runs go to ``runs/<plan>/<name>/`` (config.yaml, run.npz, NOTE.md) and are
skipped if present; ``load`` reads one back.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

from . import ising

jax.config.update("jax_enable_x64", True)

RUNS = Path(__file__).parent / "runs"
N = ising.N_BITS


@dataclass(frozen=True)
class RunConfig:
    n_train: int
    mc_samples: int
    init_seed: int
    seed: int
    n_ops: int = 1000
    sigmas: tuple = (0.6, 1.3)
    max_weight: int = 4
    steps: int = 2000
    learning_rate: float = 1e-3
    # None: constant (their setting); else exponential decay to this value at the last step.
    final_learning_rate: float | None = None
    # "adam" (their setting) or "sgd" (plain SGD at learning_rate).
    optimizer: str = "adam"
    # Warm start: a run folder under runs/ whose final parameters start this run.
    init_from: str | None = None
    init_scale: float = 0.01
    spin_sym: bool = True
    eval_every: int = 100
    # "ising" only in this repository.
    dataset: str = "ising"
    # Teacher data: seed of the 50 000-row draw; smaller N are its leading rows (nested sets).
    data_draw: int = 1
    # Train on the exact moments of the true law instead of the data (no data noise).
    exact_target: bool = False
    # Mask law: 0 for the Gaussian kernel of each bandwidth in sigmas (product law); K > 0 for the weight-uniform law,
    # a weight k uniform in 1..K, then a uniform mask of that weight (not a product law; sigmas then unused).
    max_weight_uniform: int = 0
    # Number formats of the step: a recipe of the precision study (RECIPES); "fp64" is the plain float64 loss.
    precision: str = "fp64"


# The precision study's recipes (experiments/precision_study/plans), uniform variant: the backward pass rounds too.
RECIPES = {
    "fp64": {},
    "bf16": {"base": "bf16"},
    "gemm_inputs_fp8_e4m3": {"gemm_inputs": "fp8_e4m3"},
    "gemm_inputs_fp8_e4m3_stochastic": {"gemm_inputs": "fp8_e4m3", "rounding": "stochastic"},
}


def generators(max_weight: int) -> np.ndarray:
    rows = []
    for weight in range(1, max_weight + 1):
        for support in combinations(range(N), weight):
            row = np.zeros(N, dtype=np.int8)
            row[list(support)] = 1
            rows.append(row)
    return np.array(rows)


def truth_law(dataset: str) -> np.ndarray:
    return ising.exact_law()


def training_data(n_train: int, dataset: str = "ising", draw: int = 1) -> np.ndarray:
    """Ising: the published 5000 rows; a seeded subsample below; fresh exact draws above."""
    published = ising.dataset("train")
    if n_train == len(published):
        return published
    if n_train < len(published):
        return published[np.random.default_rng(0).permutation(len(published))[:n_train]]
    return ising.draw(ising.exact_law(), n_train, seed=1)


def initial_params(gens: np.ndarray, data: np.ndarray, scale: float) -> np.ndarray:
    """IQPopt's initialize_from_data with param_noise = 0."""
    covariance = np.cov((2.0 * data - 1.0).T)
    np.fill_diagonal(covariance, 0.0)
    max_cov = np.abs(covariance).max()
    means = data.mean(0)
    params = np.zeros(len(gens))
    for j, row in enumerate(gens):
        support = np.flatnonzero(row)
        if len(support) == 1:
            params[j] = np.arcsin(np.sqrt(means[support[0]]))
        elif len(support) == 2:
            params[j] = covariance[support[0], support[1]] * scale * np.pi / max_cov
    return params


def mask_probability(sigma: float) -> float:
    return (1.0 - np.exp(-0.5 / sigma**2)) / 2.0


def sample_values(params, gens, masks, samples, spin_sym):
    """Per-sample values (S, R) of IQPopt's estimator of <Z_a>."""
    chars = 1.0 - 2.0 * jnp.mod(samples @ gens.T, 2.0)
    flips = 2.0 * jnp.mod(masks @ gens.T, 2.0) * params[None, :]
    values = jnp.cos(chars @ flips.T)
    if spin_sym:
        # IQPopt's factor for the initial state (|0..0> + |1..1>)/sqrt(2).
        values = values * (
            2.0 - jnp.mod(masks.sum(1), 2.0)[None, :] - 2.0 * jnp.mod(samples.sum(1), 2.0)[:, None]
        )
    return values


def make_loss(config: RunConfig, gens: np.ndarray, data: np.ndarray):
    gens = jnp.asarray(gens, jnp.float64)
    data = jnp.asarray(data, jnp.float64)
    count = data.shape[0]
    truth = jnp.asarray(ising.moments(truth_law(config.dataset))) if config.exact_target else None
    bits = jnp.asarray(2 ** np.arange(N)[::-1], jnp.float64)
    probabilities = [mask_probability(s) for s in config.sigmas] if not config.max_weight_uniform else [None]
    S = config.mc_samples

    def draw_masks(mask_key, p):
        if p is not None:
            return jax.random.bernoulli(mask_key, p, (config.n_ops, N)).astype(jnp.float64)
        weight_key, order_key = jax.random.split(mask_key)
        k = jax.random.randint(weight_key, (config.n_ops, 1), 1, config.max_weight_uniform + 1)
        ranks = jnp.argsort(jnp.argsort(jax.random.uniform(order_key, (config.n_ops, N)), axis=1), axis=1)
        return (ranks < k).astype(jnp.float64)

    def targets(masks):
        if config.exact_target:
            target = truth[(masks @ bits).astype(jnp.int32)]
            return target, target**2
        target = (1.0 - 2.0 * jnp.mod(data @ masks.T, 2.0)).mean(0)
        return target, (target**2 * count - 1.0) / (count - 1)

    if config.precision != "fp64":
        return make_rounded_loss(config, gens, probabilities, draw_masks, targets)

    def loss(params, key):
        terms = []
        for p in probabilities:
            key, mask_key, sample_key = jax.random.split(key, 3)
            masks = draw_masks(mask_key, p)
            samples = jax.random.bernoulli(sample_key, 0.5, (S, N)).astype(jnp.float64)
            values = sample_values(params, gens, masks, samples, config.spin_sym)
            model = values.mean(0)
            correction = (values**2).mean(0) / S
            target, constant = targets(masks)
            terms.append(jnp.mean((model**2 - correction) * S / (S - 1) - 2.0 * model * target + constant))
        return jnp.mean(jnp.stack(terms))

    return loss


def make_rounded_loss(config: RunConfig, gens, probabilities, draw_masks, targets):
    """The loss of make_loss computed in the formats of a precision-study recipe, through the library's own rounding
    sites: the phase contraction and phases (estimator._phase_differences), the cosines, amplitude ratios and
    per-sample values (estimator._sample_values), and the sums and loss assembly of loss._mmd_from_entries. Same
    masks and samples as the fp64 loss for the same key; stochastic rounding takes its bits from the step's key."""
    import iqp_cond as ciqp
    from iqp_cond._precision import _Arithmetic, _rounding_key
    from iqp_cond.estimator import _phase_differences, _sample_values

    precision = ciqp.precision(**({"base": "fp64"} | RECIPES[config.precision]))
    S = config.mc_samples

    def loss(params, key):
        arithmetic = _Arithmetic(precision, _rounding_key(key))
        terms = []
        for p in probabilities:
            key, mask_key, sample_key = jax.random.split(key, 3)
            masks = draw_masks(mask_key, p)
            samples = jax.random.bernoulli(sample_key, 0.5, (S, N)).astype(jnp.float64)
            phases = _phase_differences(params, gens, masks, samples, arithmetic)
            ratios = jnp.ones_like(phases, dtype=jnp.float64)
            if config.spin_sym:
                ratios = ratios * (2.0 - jnp.mod(masks.sum(1), 2.0)[None, :] - 2.0 * jnp.mod(samples.sum(1), 2.0)[:, None])
            values = _sample_values(ratios, phases, arithmetic)
            sums = arithmetic.sum(values, axis=0)
            square_sums = arithmetic.sum(arithmetic.round(values**2, "statistics"), axis=0)
            target, constant = targets(masks)
            model_squares = arithmetic.round((sums**2 - square_sums) / (S * (S - 1)), "statistics")
            model_means = arithmetic.round(sums / S, "statistics")
            per_mask = arithmetic.round(
                model_squares - 2.0 * model_means * arithmetic.round(target, "statistics")
                + arithmetic.round(constant, "statistics"),
                "statistics",
            )
            dtype = arithmetic.dtype("statistics")
            terms.append(arithmetic.sum(per_mask * jnp.asarray(1.0 / config.n_ops, dtype), axis=0))
        return jnp.mean(jnp.stack(terms))

    return loss


class Exact:
    """Exact output law of the model and exact MMDs, over all 2^16 states."""

    def __init__(self, config: RunConfig, gens: np.ndarray, data: np.ndarray):
        y = ising.states().astype(np.float64)
        self.chars = (1.0 - 2.0 * np.mod(y @ gens.T.astype(np.float64), 2.0)).astype(np.int8)
        start = np.ones(2**N) / np.sqrt(2**N)
        if config.spin_sym:  # H^n (|0..0> + |1..1>)/sqrt(2)
            start = start * (1.0 + (-1.0) ** y.sum(1)) / np.sqrt(2.0)
        self.start = start
        weight = y.sum(1)
        if config.max_weight_uniform:
            from math import comb
            K = config.max_weight_uniform
            self.kernel = np.array([1.0 / (K * comb(N, int(w))) if 1 <= w <= K else 0.0 for w in weight])
        else:
            self.kernel = np.mean([mask_probability(s) ** weight * (1 - mask_probability(s)) ** (N - weight) for s in config.sigmas], axis=0)
        self.kernel[0] = 0.0
        self.truth = ising.moments(truth_law(config.dataset))
        index = (data.astype(np.int64) << np.arange(N)[::-1]).sum(1)
        self.data = ising.moments(np.bincount(index, minlength=2**N) / len(data))

    def law(self, params: np.ndarray) -> np.ndarray:
        phase = np.concatenate([c.astype(np.float64) @ params for c in np.array_split(self.chars, 16)])
        amplitudes = ising.walsh_hadamard(self.start * np.exp(1j * phase)) / np.sqrt(2**N)
        return np.abs(amplitudes) ** 2

    def mmd(self, moments: np.ndarray, reference: np.ndarray) -> float:
        return float((self.kernel * (moments - reference) ** 2).sum())

    def metrics(self, params: np.ndarray) -> dict:
        model = ising.moments(self.law(params))
        return {"mmd_truth": self.mmd(model, self.truth), "mmd_data": self.mmd(model, self.data)}


def train(config: RunConfig) -> dict:
    gens = generators(config.max_weight)
    data = training_data(config.n_train, config.dataset, config.data_draw)
    exact = Exact(config, gens, data)
    loss = make_loss(config, gens, data)
    rate = config.learning_rate
    if config.final_learning_rate is not None:
        rate = optax.exponential_decay(
            config.learning_rate, config.steps, config.final_learning_rate / config.learning_rate
        )
    optimizer = optax.sgd(rate) if config.optimizer == "sgd" else optax.adam(rate)

    @jax.jit
    def step(params, state, key):
        value, grad = jax.value_and_grad(loss)(params, key)
        updates, state = optimizer.update(grad, state, params)
        return optax.apply_updates(params, updates), state, value

    if config.init_from is not None:
        params = jnp.asarray(load(RUNS / config.init_from)[1]["checkpoint_params"][-1])
    else:
        params = jnp.asarray(initial_params(gens, data, config.init_scale))
    state = optimizer.init(params)
    keys = jax.random.split(jax.random.key(config.seed), config.steps)
    losses, checkpoints, evaluated, metrics = [], [], [], []

    def evaluate(t):
        evaluated.append(t)
        checkpoints.append(np.asarray(params))
        metrics.append(exact.metrics(np.asarray(params)))

    evaluate(0)
    for t in range(config.steps):
        params, state, value = step(params, state, keys[t])
        losses.append(float(value))
        if (t + 1) % config.eval_every == 0:
            evaluate(t + 1)
            print(f"  step {t + 1}: mmd_truth {metrics[-1]['mmd_truth']:.3e}", flush=True)
    return {
        "train_losses": np.array(losses),
        "eval_steps": np.array(evaluated),
        "checkpoint_params": np.array(checkpoints),
        "mmd_truth": np.array([m["mmd_truth"] for m in metrics]),
        "mmd_data": np.array([m["mmd_data"] for m in metrics]),
        "data_vs_truth": np.array(exact.mmd(exact.data, exact.truth)),
    }


def runs(plan: dict) -> list[tuple[str, RunConfig]]:
    grid = plan["grid"]
    out = []
    # Optional explicit cells (dicts of fields), each crossed with the grid.
    for extra, values in itertools.product(plan.get("cells", [{}]), itertools.product(*grid.values())):
        settings = plan.get("defaults", {}) | extra | dict(zip(grid, values))
        settings.setdefault("seed", settings["init_seed"])
        if "{" in str(settings.get("init_from")):
            settings["init_from"] = settings["init_from"].format(**settings)
        if "sigmas" in settings:
            settings["sigmas"] = tuple(settings["sigmas"])
        config = RunConfig(**settings)
        decay = "" if config.final_learning_rate is None else f"-decay{config.final_learning_rate:g}"
        decay += "" if config.optimizer == "adam" else f"-{config.optimizer}"
        decay += "" if config.init_from is None else "-warm"
        masks = "" if config.n_ops == 1000 else f"-R{config.n_ops}"
        rate = "" if config.learning_rate == 1e-3 else f"-lr{config.learning_rate:g}"
        prefix = "" if config.dataset == "ising" else f"{config.dataset}-"
        size = "exact" if config.exact_target else f"N{config.n_train}"
        draw = "" if config.data_draw == 1 else f"-draw{config.data_draw}"
        kernel = "" if config.sigmas == (0.6, 1.3) else "-sigma" + "_".join(f"{s:g}" for s in config.sigmas)
        if config.max_weight_uniform:
            kernel = f"-wu{config.max_weight_uniform}"
        kernel += "" if config.precision == "fp64" else f"-{config.precision}"
        out.append((f"{prefix}{size}-S{config.mc_samples}{masks}{rate}{decay}{kernel}{draw}-key{config.seed}", config))
    if len({name for name, _ in out}) != len(out):
        raise ValueError("plan expands to duplicate run names")
    return out


def save(folder: Path, config: RunConfig, result: dict, seconds: float) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    record = dataclasses.asdict(config) | {"sigmas": list(config.sigmas), "seconds": round(seconds)}
    (folder / "config.yaml").write_text(yaml.safe_dump(record, sort_keys=False))
    np.savez(folder / "run.npz", **result)
    floor = float(result["data_vs_truth"])
    schedule = f"{config.learning_rate}" + (
        "" if config.final_learning_rate is None else f" decaying to {config.final_learning_rate}"
    )
    (folder / "NOTE.md").write_text(
        f"# {folder.name}\n\n"
        f"IQP circuit, X generators of weight <= {config.max_weight} on 16 qubits, "
        f"{'spin-symmetric' if config.spin_sym else '|0...0>'} start, trained in fp64 on "
        + (f"the exact moments of the {config.dataset} law (no data noise; init from its first {config.n_train} rows)"
           if config.exact_target else
           f"{config.n_train} {'Ising data points (4x4 periodic, T = 3)' if config.dataset == 'ising' else f'rows drawn from the 16-qubit main teacher law (draw {config.data_draw})'}")
        + f" with "
        f"S = {config.mc_samples} model samples and R = {config.n_ops} masks per bandwidth "
        f"{list(config.sigmas)}, {'SGD' if config.optimizer == 'sgd' else 'Adam'} {schedule}, {config.steps} steps, "
        + (f"warm start from runs/{config.init_from}" if config.init_from else
           "deterministic data-based init (IQPopt's initialize_from_data, no noise)")
        + f", sampling seed {config.seed}.\n\n"
        + ("" if config.dataset != "ising" else "Question: does the exact MMD to the true Ising law stop improving near the balance R* "
           "of masks against samples and data (masks data anchor)?\n\n" if config.n_ops != 1000 else
           "Question: does the exact MMD to the true Ising law stop improving once S passes about "
           "0.45 N (data anchor)?\n\n")
        + f"Final exact MMD to the truth {result['mmd_truth'][-1]:.3e}, to the data "
        f"{result['mmd_data'][-1]:.3e}; data to truth {floor:.3e}. Trained in {seconds:.0f} s.\n\n"
        "Load with `experiments.data_anchor.run.load(folder)`; `Exact(config, generators(config.max_weight), "
        "training_data(config.n_train, config.dataset, config.data_draw)).metrics(params)` re-evaluates a checkpoint.\n"
    )


def load(folder: Path) -> tuple[RunConfig, dict]:
    record = yaml.safe_load((folder / "config.yaml").read_text())
    record.pop("seconds")
    record["sigmas"] = tuple(record["sigmas"])
    with np.load(folder / "run.npz") as arrays:
        return RunConfig(**record), dict(arrays)


def check() -> None:
    """The estimator's mean against the exact law's moments, and a reload."""
    config = RunConfig(n_train=5000, mc_samples=2**20, init_seed=1, seed=1)
    gens = generators(4)
    data = training_data(5000)
    params = initial_params(gens, data, 0.01) + np.random.default_rng(3).normal(0, 0.2, len(gens))
    exact = Exact(config, gens, data)
    moments = ising.moments(exact.law(params))
    rng = np.random.default_rng(4)
    masks = (rng.random((64, N)) < 0.3).astype(np.float64)
    samples = rng.integers(0, 2, (2**18, N)).astype(np.float64)
    values = np.asarray(sample_values(jnp.asarray(params), jnp.asarray(gens, jnp.float64), jnp.asarray(masks), jnp.asarray(samples), True))
    index = (masks.astype(np.int64) << np.arange(N)[::-1]).sum(1)
    z = (values.mean(0) - moments[index]) / (values.std(0) / np.sqrt(len(samples)) + 1e-12)
    print(f"estimator vs exact: z rms {np.sqrt((z**2).mean()):.2f}, max {np.abs(z).max():.2f} over 64 masks")
    print(f"exact law sums to {exact.law(params).sum():.12f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("plan", type=Path, nargs="?")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--index", type=int, nargs="*")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
        return
    plan = yaml.safe_load(args.plan.read_text())
    selected = runs(plan)
    if args.list:
        for index, (name, _) in enumerate(selected):
            print(index, name)
        return
    if args.index is not None:
        selected = [selected[i] for i in args.index]
    for name, config in selected:
        folder = RUNS / plan["name"] / name
        if (folder / "run.npz").exists():
            print(f"skip {name}: done", flush=True)
            continue
        start = time.time()
        result = train(config)
        save(folder, config, result, time.time() - start)
        print(f"{name}: {time.time() - start:.0f} s, mmd_truth {result['mmd_truth'][-1]:.3e}", flush=True)


if __name__ == "__main__":
    main()
