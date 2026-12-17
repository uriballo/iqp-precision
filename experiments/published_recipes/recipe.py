"""Armengol et al.'s training configuration with S, R and the number format set by the paper's guidelines.

Everything but S, R and the format is theirs (paper/training/best_hyperparameters.yaml and train_iqp.py of
XanaduAI/scaling-gqml; iqpopt at b8a294c): the gates (local_gates), initialize_from_data with their init_scale and
param_noise (and its np.random draws), spin_sym, the loss mmd_loss_iqp averaged over their bandwidths on the whole
training set, Adam at a constant 1e-3, fresh masks and samples every step and bandwidth, and their stopping rule
(iqpopt.Trainer: stop when the last two convergence intervals of the training loss differ by less than
std / sqrt(interval) / 2, or the loss rose). The seed is used as theirs is: np.random.seed(seed), the initialization,
then random_state = np.random.randint(0, 99999) and the per-step key chain of iqpopt.Trainer.

Arms: every 100 steps, per bandwidth, at the current parameters,
- S = gamma N, gamma the matching ratio (gamma_survey.gamma);
- the one-step estimate of A, sigma_1^2, B (step_table.table_parts at S and S/2 on R0 masks, 1.5 v(S) - 0.5 v(S/2));
- balance: R = R* = (A S + B) / sigma_1^2; cost-optimal: R = A S / sigma_1^2.
The one-step estimate is noisy (sigma_1^2 varies severalfold between replicates at 512 masks); an estimate with
sigma_1^2 <= 0 (or A <= 0 for cost-optimal) keeps the previous R, and R is capped at R_MAX (memory); both are flagged
in the measurements. The measurement runs in fp64. The training step runs in fp64 or in the library's bf16 preset
(loss.make_loss); the logged loss, which their stopping rule reads, is the fp64 loss on the same masks and samples. Their own arm runs IQPopt itself (train_theirs.py).

Usage, from the repository root:
    PYTHONPATH=.:src python -m experiments.published_recipes.recipe --list
    PYTHONPATH=.:src python -m experiments.published_recipes.recipe --index I [I ...]
Runs go to experiments/published_recipes/runs/<dataset>-<arm>-seed<seed>/ (config.yaml, run.npz, NOTE.md).
"""

from __future__ import annotations

import argparse
import itertools
import time
import zlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

jax.config.update("jax_enable_x64", True)

from experiments.precision_study.step_table import table_parts  # noqa: E402
from experiments.published_recipes.loss import data_terms, make_loss  # noqa: E402

from experiments.published_recipes.gamma_survey import gamma  # noqa: E402

HERE = Path(__file__).parent
RUNS = HERE / "runs"
DATA = HERE / "data"
# best_hyperparameters.yaml, IqpSimulator rows: max_weight, spin_sym, sigmas, init_scale, param_noise, n_iters,
# convergence_interval.
DATASETS = {
    "2D_ising": (4, True, (0.6, 1.3), 0.01, 0.0, 10000, 500),
    "8_blobs": (6, False, (0.6, 1.3), 0.0001, 0.0001, 10000, 500),
    "dwave": (2, False, (7.76208735, 6.1514226, 3.92810387), 0.001, 0.0, 2500, 2500),
    "MNIST": (2, False, (9.88685997, 7.39053449, 3.38969025), 0.001, 0.0, 3000, 3000),
    "genomic-805": (2, False, (10.0187221, 7.70050841, 4.26859077), 0.001, 0.0, 1000, 1000),
    "scale_free": (2, False, (11.16914648, 8.3480109, 3.82475343), 0.01, 0.0, 2000, 500),
}
# target (added 2026-11-18, after the pilot): the cheapest (one R, S per bandwidth) at the balance arms' step noise.
ARMS = ("balance", "balance-bf16", "costopt", "costopt-bf16", "target")
SEEDS = (666, 1, 2, 3)
# Added 2026-11-21, appended so earlier indices keep their runs: one balance
# R for the step from the one-step parts summed over the bandwidths, the rule of the large models,
# R* = sum_b (A_b + B_b / S_b) / sum_b (sigma_b^2 / S_b), with S_b = gamma_b N.
STEP_ARMS = ("balance-step", "balance-step-bf16", "fixed-step-bf16")
# Ablations (2026-11-23): the published S = R = 1000 per bandwidth in
# fp64 and in bf16 (the format alone), and the noise-matched settings measured once at step 0 and held (adaptivity).
PUBLISHED_ARMS = ("published", "published-bf16")
ABLATION_ARMS = (*PUBLISHED_ARMS, "fixed-step-bf16")
LEARNING_RATE, EVERY, R0, R_MAX = 1e-3, 100, 512, 16384


def local_gates(n: int, max_weight: int) -> list[tuple[int, ...]]:
    """IQPopt's local_gates order: weight 1, 2, ..., each in combinations order."""
    return [support for weight in range(1, max_weight + 1) for support in itertools.combinations(range(n), weight)]


def generators(n: int, max_weight: int) -> np.ndarray:
    gens = np.zeros((sum(1 for _ in local_gates(n, max_weight)), n))
    for j, support in enumerate(local_gates(n, max_weight)):
        gens[j, list(support)] = 1.0
    return gens


def initialize_from_data(gates, data, scale, param_noise):
    """IQPopt's initialize_from_data, including its np.random.normal draw for every gate of weight above two."""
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
    """Their start: the parameters and the random_state passed to iqpopt.Trainer.train, for seed."""
    max_weight, _, _, scale, noise, _, _ = DATASETS[name]
    data = np.load(DATA / f"{name}_train.npy").astype(np.float64)
    np.random.seed(seed)
    params = initialize_from_data(local_gates(data.shape[1], max_weight), data, scale, noise)
    return params, int(np.random.randint(0, 99999)), data


def mask_probability(sigma: float) -> float:
    return (1.0 - np.exp(-0.5 / sigma**2)) / 2.0


def converged(losses: list[float], interval: int) -> bool:
    """iqpopt.Trainer's stopping rule on the training losses so far (checked after each step i > 2 interval)."""
    if len(losses) - 1 <= 2 * interval:
        return False
    last, before = np.asarray(losses[-interval:]), np.asarray(losses[-2 * interval:-interval])
    return bool(abs(before.mean() - last.mean()) <= last.std() / np.sqrt(interval) / 2 or last.mean() > before.mean())


def measure(params, gens, data, sigma, spin_sym, rng):
    """gamma, S = gamma N, and the one-step parts A, sigma_1^2, B at S for one bandwidth (fp64)."""
    n, N = gens.shape[1], len(data)
    p = mask_probability(sigma)
    g = gamma(params, gens, (rng.random((256, n)) < p).astype(np.float64), data, spin_sym, rng)
    S = max(int(round(g * N)), 4)
    parts = {}
    for size in (S, S // 2):
        masks = (rng.random((R0, n)) < p).astype(np.float64)
        targets = np.asarray(data_terms(jnp.asarray(data), jnp.asarray(masks))[0])
        z = (rng.random((size, n)) < 0.5).astype(np.float64)
        parts[size] = table_parts(params, gens, masks, targets, z, spin_sym)
    A, sigma1, B = 1.5 * parts[S] - 0.5 * parts[S // 2]
    return g, S, (A, sigma1, B)


def target_allocation(measured) -> tuple[list[tuple[int, int]] | None, int]:
    """The cheapest (S_b, R) with one R for the step at the balance arms' step noise sum_b 2 sigma_b^2 / S_b
    (S_b = gamma_b N; each balanced bandwidth's mask part equals its sample part): minimise R sum_b S_b subject to
    sum_b (A_b / R + sigma_b^2 / S_b + B_b / (R S_b)) = that noise. Flag 0 solved, 1 R capped, 2 invalid (sigma_b^2 <= 0
    at some bandwidth, or A_b + B_b / S_b <= 0)."""
    from scipy.optimize import minimize

    S0 = np.array([S for _, S, _ in measured], dtype=float)
    A, s1, B = np.array([parts for _, _, parts in measured]).T
    if not ((s1 > 0).all() and ((A + B / S0) > 0).all()):
        return None, 2
    target = np.sum(2.0 * s1 / S0)
    R0 = np.sum(A + B / S0) / np.sum(s1 / S0)  # the step-level balance, as the start

    def log_noise(x):
        R, S = np.exp(x[0]), np.exp(x[1:])
        return np.log(np.sum(A / R + s1 / S + B / (R * S)))

    result = minimize(lambda x: x[0] + np.log(np.exp(x[1:]).sum()), np.log(np.r_[R0, S0]), method="SLSQP",
                      constraints=[{"type": "eq", "fun": lambda x: log_noise(x) - np.log(target)}],
                      options={"maxiter": 500, "ftol": 1e-12})
    R, S = np.exp(result.x[0]), np.exp(result.x[1:])
    flag = 1 if R >= R_MAX else 0
    return [(max(int(round(s)), 4), min(max(int(round(R)), 2), R_MAX)) for s in S], flag


def choose_r(arm: str, S: int, parts, previous: int | None) -> tuple[int | None, int]:
    """R for the arm and a flag: 0 as estimated, 1 capped at R_MAX, 2 invalid estimate (R kept from before)."""
    A, sigma1, B = parts
    wanted = (A * S + B) / sigma1 if arm.startswith("balance") else A * S / sigma1
    if not (sigma1 > 0 and wanted > 0):
        return previous, 2
    if wanted >= R_MAX:
        return R_MAX, 1
    return max(int(round(wanted)), 2), 0


def choose_step_r(measured, previous: int | None) -> tuple[int | None, int]:
    """One R for the step and a flag (0 as estimated, 1 capped at R_MAX, 2 invalid: R kept from before)."""
    S = np.array([S for _, S, _ in measured], dtype=float)
    A, s1, B = np.array([parts for _, _, parts in measured]).T
    shared, mask = np.sum(s1 / S), np.sum(A + B / S)
    if not (shared > 0 and mask > 0):
        return previous, 2
    wanted = mask / shared
    return (R_MAX, 1) if wanted >= R_MAX else (max(int(round(wanted)), 2), 0)


def train(name: str, arm: str, seed: int) -> dict:
    max_weight, spin_sym, sigmas, _, _, n_iters, interval = DATASETS[name]
    params, random_state, data = start(name, seed)
    gens = generators(data.shape[1], max_weight)
    n = gens.shape[1]
    loss = make_loss(gens, data, spin_sym, "bf16" if arm.endswith("bf16") else "fp64")
    value_and_grad = jax.jit(jax.value_and_grad(loss))
    fp64_loss = jax.jit(make_loss(gens, data, spin_sym, "fp64")) if arm.endswith("bf16") else None
    optimizer = optax.adam(LEARNING_RATE)
    state = optimizer.init(jnp.asarray(params))
    params = jnp.asarray(params)
    key = jax.random.split(jax.random.PRNGKey(random_state), 2)[0]  # Trainer.train: key1 of split(PRNGKey(rs))
    rng = np.random.default_rng(zlib.crc32(f"run12-{name}-{arm}-{seed}".encode()))
    losses, step_losses, schedule, records = [], [], [], []
    sizes = [(1000, 1000)] * len(sigmas) if arm in PUBLISHED_ARMS else [None] * len(sigmas)
    measure_seconds, started = 0.0, time.time()
    for step in range(n_iters):
        measuring = step % EVERY == 0 and arm not in PUBLISHED_ARMS and not (arm == "fixed-step-bf16" and step > 0)
        if measuring:
            clock = time.time()
            current = np.asarray(params, np.float64)
            for attempt in range(3 if arm == "target" else 0):
                measured = [measure(current, gens, data, sigma, spin_sym, rng) for sigma in sigmas]
                allocation, flag = target_allocation(measured)
                allocation = allocation or (sizes if sizes[0] else None)  # invalid: keep the previous sizes
                records.extend((step, sigma, g, S, *parts, -1 if allocation is None else allocation[0][1], flag)
                               for sigma, (g, S, parts) in zip(sigmas, measured))
                if allocation is not None:
                    sizes = allocation
                    break
            else:
                if arm == "target":
                    raise RuntimeError(f"no valid allocation in 3 measurements at step {step}")
            R = None
            while arm in STEP_ARMS and R is None:  # at step 0 there is no previous R: measure again
                measured = [measure(current, gens, data, sigma, spin_sym, rng) for sigma in sigmas]
                R, flag = choose_step_r(measured, sizes[0][1] if sizes[0] else None)
                records.extend((step, sigma, g, S, *parts, -1 if R is None else R, flag)
                               for sigma, (g, S, parts) in zip(sigmas, measured))
                if R is not None:
                    sizes = [(S, R) for _, S, _ in measured]
            for b, sigma in enumerate(sigmas if arm not in ("target", *STEP_ARMS) else ()):
                R = None
                while R is None:  # at step 0 there is no previous R: measure again
                    g, S, parts = measure(current, gens, data, sigma, spin_sym, rng)
                    R, flag = choose_r(arm, S, parts, sizes[b][1] if sizes[b] else None)
                    records.append((step, sigma, g, S, *parts, -1 if R is None else R, flag))
                sizes[b] = (S, R)
            measure_seconds += time.time() - clock
            print(f"  step {step}: (S, R) per bandwidth {sizes}", flush=True)
        key, subkey = jax.random.split(key, 2)
        draws = jax.random.split(subkey, 2 * len(sigmas) + 1)
        masks = [jax.random.bernoulli(draws[2 * b], mask_probability(s), (R, n)).astype(jnp.float64)
                 for b, (s, (S, R)) in enumerate(zip(sigmas, sizes))]
        samples = [jax.random.bernoulli(draws[2 * b + 1], 0.5, (S, n)).astype(jnp.float64)
                   for b, (S, R) in enumerate(sizes)]
        value, grad = value_and_grad(params, masks, samples, draws[-1])
        step_losses.append(float(value))
        if fp64_loss is not None:
            value = fp64_loss(params, masks, samples, draws[-1])
        updates, state = optimizer.update(grad, state, params)
        params = optax.apply_updates(params, updates)
        losses.append(float(value))
        schedule.append([size for pair in sizes for size in pair])
        if converged(losses, interval):
            print(f"  converged after {step} steps", flush=True)
            break
    return {"final_params": np.asarray(params, np.float64), "train_losses": np.array(losses),
            "step_losses": np.array(step_losses),
            "schedule": np.array(schedule), "measurements": np.array(records, dtype=np.float64),
            "seconds": time.time() - started, "measure_seconds": measure_seconds}


def runs() -> list[tuple[str, str, str, int]]:
    first = list(itertools.product(("2D_ising", "8_blobs"), ARMS, SEEDS))
    extra = list(itertools.product(("2D_ising", "8_blobs"), ("balance-step", "balance-step-bf16"), SEEDS))
    ablations = list(itertools.product(("2D_ising", "8_blobs"), ABLATION_ARMS, SEEDS))
    return [(f"{name}-{arm}-seed{seed}", name, arm, seed) for name, arm, seed in first + extra + ablations]


def save(folder: Path, name: str, arm: str, seed: int, result: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    max_weight, spin_sym, sigmas, scale, noise, n_iters, interval = DATASETS[name]
    config = {"dataset": name, "arm": arm, "seed": seed, "max_weight": max_weight, "spin_sym": spin_sym,
              "sigmas": list(sigmas), "init_scale": scale, "param_noise": noise, "n_iters": n_iters,
              "convergence_interval": interval, "learning_rate": LEARNING_RATE, "every": EVERY, "r0": R0,
              "r_max": R_MAX, "seconds": round(result["seconds"]), "measure_seconds": round(result["measure_seconds"])}
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    np.savez(folder / "run.partial.npz", **{k: v for k, v in result.items() if isinstance(v, np.ndarray)})
    (folder / "run.partial.npz").replace(folder / "run.npz")
    steps = len(result["train_losses"])
    flags = result["measurements"][:, -1] if result["measurements"].ndim == 2 else np.zeros(0)
    (folder / "NOTE.md").write_text(
        f"# {folder.name}\n\n"
        f"The {name} IQP model of Armengol et al. trained with their "
        f"configuration except S, R and the number format. Arm {arm}: "
        + ("their S = R = 1000 per bandwidth, fixed, no measurement; "
           if arm in PUBLISHED_ARMS else
           "S = gamma N per bandwidth and one R* for the step, measured once at step 0 and then held, "
           if arm == "fixed-step-bf16" else
           "the cheapest S per bandwidth and one R at the balance arms' step noise sum_b 2 sigma_b^2 / (gamma_b N), "
           if arm == "target" else
           "S = gamma N per bandwidth and one R* = sum_b (A_b + B_b / S_b) / sum_b (sigma_b^2 / S_b) for the step, "
           if arm in STEP_ARMS else
           f"S = gamma N and R = {'R* = (A S + B) / sigma_1^2' if arm.startswith('balance') else 'A S / sigma_1^2'} per bandwidth, ")
        + ("" if arm in ABLATION_ARMS else f"from the one-step estimate every {EVERY} steps, ")
        + f"training in {'bf16' if arm.endswith('bf16') else 'fp64'}; seed {seed} "
        f"used as theirs (np.random.seed, initialize_from_data, randint random_state).\n\n"
        f"Stopped after {steps} steps (their rule, interval {interval}, at most {n_iters}); final training loss "
        f"{result['train_losses'][-1]:.4e} (fp64); {int((flags == 1).sum())} measurements capped at R = {R_MAX}, "
        f"{int((flags == 2).sum())} invalid (R kept). Trained in "
        f"{result['seconds']:.0f} s, of which {result['measure_seconds']:.0f} s measuring.\n\n"
        "Test MMD: test_mmd.csv (reproduce_eval.py, their protocol). `train_losses` is the fp64 loss the stopping rule "
        "read, `step_losses` the loss in the training format; `schedule` holds (S, R) per bandwidth per step; "
        "`measurements` rows (step, sigma, gamma, S, A, sigma_1^2, B, R, flag: 0 estimated, 1 capped, 2 invalid). "
        "Load with "
        "`experiments.published_recipes.recipe.load(folder)`.\n")


def load(folder: Path) -> tuple[dict, dict]:
    config = yaml.safe_load((folder / "config.yaml").read_text())
    with np.load(folder / "run.npz") as arrays:
        return config, dict(arrays)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--index", type=int, nargs="*", default=[])
    args = parser.parse_args()
    selected = runs()
    if args.list:
        for i, (folder, *_) in enumerate(selected):
            print(i, folder)
        return
    for i in args.index:
        folder, name, arm, seed = selected[i]
        if (RUNS / folder / "run.npz").exists():
            print(f"skip {folder}: done", flush=True)
            continue
        print(folder, flush=True)
        result = train(name, arm, seed)
        save(RUNS / folder, name, arm, seed, result)
        print(f"{folder}: {len(result['train_losses'])} steps, {result['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
