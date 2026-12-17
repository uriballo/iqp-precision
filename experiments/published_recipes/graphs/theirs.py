"""The 28-qubit graph models of the shallow-IQP paper (IQP-NISQ repository, PRA 113, 042617), their side: their own
code, run in their environment (the IQP-NISQ .venv, jax 0.5.3, with the vendored iqpopt v2024.7.0 at be562f8).

Everything comes from hpo/hpo.py, imported: load_dataset (the pickle, permuted by the training key), create_circuit
(efficient_connectivity_gates on aachen_connectivity, 28 qubits, one layer: 56 gates), the bandwidths
median_heuristic(ds) * sigma_multiplier * [2e-3, 2e-2, 2e-1, 1, 2], and run_training (iqpopt.Trainer, jaxopt
OptaxSolver with optax.adam(lr), mmd_loss_iqp at n_ops = n_samples = 2000, 1000 steps, turbo 50). The restart loop of
train_final_model is repeated here one restart at a time: train_key = split(fold_in(PRNGKey(42), connectivity))[1],
restart keys split(train_key, 3), init initialize_from_data(gates, ds) * init_mult + 0.01 N(0, 1) from the restart
key, the same key passed to the trainer, and the final model is the restart with the lowest last-step training loss.
The hyperparameters are the published rank_0 ones (main() of hpo.py trains ranks 0-2 with train_key itself;
recover_models.py, which made ranks 3-9, folds the rank into the key).

Usage, from the repository root, with $IQP_NISQ a checkout of IQP-NISQ:
    $IQP_NISQ/.venv/bin/python -m experiments.published_recipes.graphs.theirs --prepare       # starts for our arms
    $IQP_NISQ/.venv/bin/python -m experiments.published_recipes.graphs.theirs --prepare-paper # graph_nisq.py's starts
    $IQP_NISQ/.venv/bin/python -m experiments.published_recipes.graphs.theirs --test-sets     # fresh test graphs
    $IQP_NISQ/.venv/bin/python -m experiments.published_recipes.graphs.theirs --list
    $IQP_NISQ/.venv/bin/python -m experiments.published_recipes.graphs.theirs --index I [I ...]  # their arm
    $IQP_NISQ/.venv/bin/python -m experiments.published_recipes.graphs.theirs --reproduce      # against rank_0
    $IQP_NISQ/.venv/bin/python -m experiments.published_recipes.graphs.theirs --reference MODEL
    $IQP_NISQ/.venv/bin/python -m experiments.published_recipes.graphs.theirs --evaluate FOLDER [FOLDER ...]
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

IQP_NISQ = Path(os.environ["IQP_NISQ"])
sys.path[:0] = [str(IQP_NISQ / "iqpopt" / "src"), str(IQP_NISQ)]

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import iqpopt as iqp  # noqa: E402
from iqpopt.gen_qml.utils import median_heuristic  # noqa: E402
from iqpopt.utils import initialize_from_data  # noqa: E402

from hpo import hpo  # noqa: E402
from src.analysis_scripts.analyze_sim_results import analyze_samples, get_target_density, load_datasets_summary  # noqa: E402

HERE = Path(__file__).parent
RUNS, DATA, EQUIVALENCE = HERE / "runs", HERE / "data", HERE / "equivalence"
TYPES, DENSITIES = ("ER", "Bipartite"), ("Sparse", "Medium", "Dense")
RUN_IDS = {"ER": "20260116_1609", "Bipartite": "20260116_1608"}  # the current-config runs, rank_0
MODELS = [f"8N_{t}_{d}" for t in TYPES for d in DENSITIES]
SEEDS = (42,)  # their random_seed
PAPER_SEEDS = (666, 1, 2, 3)  # graph_nisq.py's seeds, their random_seed replaced
TEST_SEED, TEST_DRAWS = 2026, 2  # fresh graphs: independent runs of their generator, each with target N
RESTARTS = 3
SHOTS = (512, 10000)
MMD_KEYS = 10  # training-set MMD: mean over this many independent draws of mmd_loss_iqp


def published(model: str) -> Path:
    _, graph_type, density = model.split("_")
    return IQP_NISQ / "results" / "trained_params_iqp" / f"8N_{graph_type}" / RUN_IDS[graph_type] / density / "rank_0"


def setup(model: str, seed: int, run: Path | None = None) -> dict:
    """Their final-training start for a model: config, hyperparameters (of run, by default the published rank_0),
    dataset, circuit, bandwidths, restart keys."""
    _, graph_type, density = model.split("_")
    cfg = hpo.load_config(str(IQP_NISQ / "hpo" / "configs" / f"8N_{graph_type}.yml"))
    cfg["dataset_dir"] = IQP_NISQ / cfg["dataset_dir"]
    cfg["random_seed"] = seed
    hp = {**cfg.get("fixed_params", {}),
          **yaml.safe_load(((run or published(model)) / "hyperparams.yml").read_text())["hyperparameters"]}
    iter_key = jax.random.fold_in(jax.random.PRNGKey(seed), cfg["connectivities"].index(density))
    _, train_key = jax.random.split(iter_key)
    ds = hpo.load_dataset(cfg, density, train_key)
    circuit = hpo.create_circuit(ds.shape[1], hp["num_layers"])
    median = median_heuristic(ds)
    sigmas = [median * hp["sigma_multiplier"] * m for m in hpo.DEFAULT_SIGMA_MULTIPLIERS]
    restart_keys = jax.random.split(train_key, max(RESTARTS, cfg.get("hpo_restarts", 1)))
    inits = [initialize_from_data(circuit.gates, ds) * hp["initialization_multiplier"]
             + jax.random.normal(k, (len(circuit.gates),)) * 0.01 for k in restart_keys]
    return {"cfg": cfg, "hp": hp, "ds": ds, "circuit": circuit, "median": float(median), "sigmas": sigmas,
            "restart_keys": restart_keys, "inits": inits}


def generators(circuit) -> np.ndarray:
    """The circuit's gates (one generator each) as a 0/1 matrix (gates x qubits)."""
    gens = np.zeros((len(circuit.gates), circuit.n_qubits))
    for j, gate in enumerate(circuit.gates):
        (generator,) = gate
        gens[j, list(generator)] = 1.0
    return gens


def prepare() -> None:
    """For every model and seed, the start our arms need, written to data/<model>-seed<seed>.npz."""
    DATA.mkdir(exist_ok=True)
    for model, seed in itertools.product(MODELS, SEEDS):
        start = setup(model, seed)
        hp, cfg = start["hp"], start["cfg"]
        np.savez(DATA / f"{model}-seed{seed}.npz", data=np.asarray(start["ds"], np.int8),
                 generators=generators(start["circuit"]), sigmas=np.array(start["sigmas"]), median=start["median"],
                 inits=np.stack([np.asarray(p, np.float64) for p in start["inits"]]),
                 restart_keys=np.asarray(start["restart_keys"]),
                 learning_rate=hp["learning_rate"], n_iters=cfg["final_train_iterations"], n_ops=cfg["n_ops"],
                 n_samples=cfg["n_samples"], published_params=np.load(published(model) / "params.npy"))
        print(f"{model} seed {seed}: N {len(start['ds'])}, sigmas {np.round(start['sigmas'], 5).tolist()}", flush=True)


def paper_run(model: str) -> Path:
    """The run the paper reports for a model: the one results/analysis/simulations/sim_analysis_best_runs.csv selected
    over every run and rank by sample metrics (highest bipartite % for Bipartite, lowest degree TVD for ER)."""
    import csv

    with open(IQP_NISQ / "results" / "analysis" / "simulations" / "sim_analysis_best_runs.csv") as handle:
        rows = {f"{r['dataset']}_{r['density']}": Path(r["file_path"]).parent for r in csv.DictReader(handle)}
    return IQP_NISQ / Path(*["trained_params_iqp" if p == "simulation_results_iqp" else p for p in rows[model].parts])


def paper_setup(model: str, seed: int) -> dict:
    """The final-training start of the paper's run for a model, with random_seed = seed. Two code versions made them:
    - the 20260116 runs (hyperparams.yml with final_loss): hpo/hpo.py as in the repository, five bandwidths
      median * sigma_multiplier * DEFAULT_SIGMA_MULTIPLIERS, three restarts with 0.01 N(0, 1) init noise (setup);
    - run_20260110_121737 (final_training_loss, run_id): hpo/hpo.py at IQP-NISQ 76699dd, one bandwidth
      median * sigma_multiplier, one run, no init noise, data_key, train_key = split(split(fold_in(PRNGKey(seed),
      connectivity))[1]); the dataset permuted by data_key, the trainer keyed by train_key. Inferred, as the run's config
      was not committed (the 76699dd configs cannot be it: they force 2 layers and cap the learning rate at 1e-3):
      n_ops = n_samples = 200, the value whose mmd_loss_iqp spread at the released parameters (100 keys) best explains
      the recorded final_training_loss of the run's three models (2000 puts Dense 5.7 sd away); 1000 steps assumed.
    Their selection over ranks does not change the training keys here: every model starts from train_key."""
    run = paper_run(model)
    meta = yaml.safe_load((run / "hyperparams.yml").read_text())
    if "final_loss" in meta:
        start = setup(model, seed, run)
        start["protocol"] = "hpo.py (repository): five bandwidths, three restarts"
    else:
        _, graph_type, density = model.split("_")
        cfg = hpo.load_config(str(IQP_NISQ / "hpo" / "configs" / f"8N_{graph_type}.yml"))
        cfg["dataset_dir"] = IQP_NISQ / cfg["dataset_dir"]
        hp = meta["hyperparameters"]
        _, final_key = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed),
                                                           ["Sparse", "Medium", "Dense"].index(density)))
        data_key, train_key = jax.random.split(final_key)
        ds = hpo.load_dataset(cfg, density, data_key)
        circuit = hpo.create_circuit(ds.shape[1], hp["num_layers"])
        median = median_heuristic(ds)
        start = {"cfg": {**cfg, "final_train_iterations": 1000, "n_ops": 200, "n_samples": 200}, "hp": hp, "ds": ds,
                 "circuit": circuit, "median": float(median), "sigmas": [median * hp["sigma_multiplier"]],
                 "restart_keys": train_key[None], "inits": [initialize_from_data(circuit.gates, ds)
                                                            * hp["initialization_multiplier"]],
                 "protocol": "hpo.py at 76699dd, inferred: one bandwidth, one run, no init noise, "
                             "n_ops = n_samples = 200 (fitted to the recorded losses), 1000 steps (assumed)"}
    start["run"] = run
    return start


def prepare_paper() -> None:
    """The starts of graph_nisq.py: data/<model>-paper-seed<seed>.npz for the paper's run of every model."""
    for model, seed in itertools.product(MODELS, PAPER_SEEDS):
        path = DATA / f"{model}-paper-seed{seed}.npz"
        if path.exists():
            continue
        start = paper_setup(model, seed)
        hp, cfg = start["hp"], start["cfg"]
        np.savez(path, data=np.asarray(start["ds"], np.int8), generators=generators(start["circuit"]),
                 sigmas=np.array(start["sigmas"]), median=start["median"],
                 inits=np.stack([np.asarray(p, np.float64) for p in start["inits"]]),
                 restart_keys=np.asarray(start["restart_keys"]), learning_rate=hp["learning_rate"],
                 n_iters=cfg["final_train_iterations"], n_ops=cfg["n_ops"], n_samples=cfg["n_samples"],
                 num_layers=hp["num_layers"], sigma_multiplier=hp["sigma_multiplier"],
                 initialization_multiplier=hp["initialization_multiplier"], protocol=start["protocol"],
                 source=str(start["run"].relative_to(IQP_NISQ)), published_params=np.load(start["run"] / "params.npy"))
        print(f"{model} seed {seed}: {start['run'].relative_to(IQP_NISQ)}, {start['protocol']}, N {len(start['ds'])}, "
              f"sigmas {np.round(start['sigmas'], 5).tolist()}", flush=True)


def test_sets() -> None:
    """Fresh graphs for every model, written once to data/<model>-test.npy: TEST_DRAWS independent runs of their
    generator (src/datasets, the pickle's p range and settings, target_total_samples = N; their dataset was not split,
    the final models train on all of it). networkx draws from Python's random module, so it is seeded with numpy."""
    import pickle
    import random

    from src.datasets.bipartites import BipartiteGraphDataset
    from src.datasets.er import ErdosRenyiGraphDataset

    for model in MODELS:
        path = DATA / f"{model}-test.npy"
        if path.exists():
            continue
        saved = pickle.loads((IQP_NISQ / "data" / "raw_data" / f"{model}.pkl").read_bytes())
        train = np.asarray(saved["vectors"], np.int8)
        draws = []
        for k in range(TEST_DRAWS):
            if "Bipartite" in model:
                generator = BipartiteGraphDataset(8, (saved["p_min"], saved["p_max"]), saved["extra_permutations"],
                                                  verbose=False,
                                                  small_partition_threshold=saved["small_partition_threshold"])
            else:
                generator = ErdosRenyiGraphDataset(8, (saved["p_min"], saved["p_max"]), saved["extra_permutations"],
                                                   verbose=False,
                                                   filter_by_actual_density=saved["filter_by_actual_density"])
            random.seed(TEST_SEED + k)
            generator.generate_dataset(len(train), seed=TEST_SEED + k)
            draws.append(np.asarray(generator.vectors, np.int8))
        test = np.concatenate(draws)
        np.save(path, test)
        in_train = np.mean([(train == row).all(1).any() for row in test])
        print(f"{model}: {len(test)} test graphs (N {len(train)}), density {test.mean():.4f} (train {train.mean():.4f}), "
              f"{in_train:.1%} equal to a training graph", flush=True)


def train_restart(model: str, seed: int, restart: int) -> dict:
    """One restart of their final training, exactly as train_final_model runs it."""
    start = setup(model, seed)
    hp, cfg = start["hp"], start["cfg"]
    key = start["restart_keys"][restart]
    loss_kwargs = {"params": start["inits"][restart], "iqp_circuit": start["circuit"], "ground_truth": start["ds"],
                   "sigma": start["sigmas"], "n_ops": cfg["n_ops"], "n_samples": cfg["n_samples"], "key": key}
    trainer = iqp.Trainer(cfg["optimizer"], iqp.gen_qml.mmd_loss_iqp, stepsize=hp["learning_rate"])
    clock = time.time()
    trainer.train(n_iters=cfg["final_train_iterations"], loss_kwargs=loss_kwargs, turbo=50)
    return {"initial_params": np.asarray(start["inits"][restart], np.float64),
            "final_params": np.asarray(trainer.final_params, np.float64),
            "train_losses": np.asarray(trainer.losses, np.float64), "seconds": time.time() - clock}


def jobs() -> list[tuple[str, int, int]]:
    return list(itertools.product(MODELS, SEEDS, range(RESTARTS)))


def run_job(model: str, seed: int, restart: int) -> None:
    folder = RUNS / f"{model}-theirs-seed{seed}"
    path = folder / f"restart{restart}.npz"
    if path.exists():
        print(f"skip {path}: done", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    result = train_restart(model, seed, restart)
    np.savez(folder / f"restart{restart}.partial.npz", **result)
    (folder / f"restart{restart}.partial.npz").replace(path)
    print(f"{folder.name} restart {restart}: last loss {result['train_losses'][-1]:.6e}, {result['seconds']:.0f} s",
          flush=True)
    finalize(folder, model, seed)


def finalize(folder: Path, model: str, seed: int) -> None:
    """Once every restart is done: params.npy of the restart with the lowest last-step loss, config and note."""
    paths = [folder / f"restart{r}.npz" for r in range(RESTARTS)]
    if not all(p.exists() for p in paths):
        return
    restarts = [dict(np.load(p)) for p in paths]
    best = int(np.argmin([r["train_losses"][-1] for r in restarts]))
    np.save(folder / "params.npy", restarts[best]["final_params"])
    start = setup(model, seed)
    hp, cfg = start["hp"], start["cfg"]
    config = {"model": model, "arm": "theirs", "seed": seed, "selected_restart": best,
              "restart_last_losses": [float(r["train_losses"][-1]) for r in restarts],
              "hyperparameters": hp, "sigmas": [float(s) for s in start["sigmas"]], "median_heuristic": start["median"],
              "n_iters": cfg["final_train_iterations"], "n_ops": cfg["n_ops"], "n_samples": cfg["n_samples"],
              "format": "fp64", "seconds": [round(float(r["seconds"]), 1) for r in restarts],
              "published": str(published(model)),
              "max_abs_diff_published": float(np.abs(restarts[best]["final_params"]
                                                     - np.load(published(model) / "params.npy")).max())}
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (folder / "NOTE.md").write_text(
        f"# {folder.name}\n\n"
        f"The {model} IQP model of the shallow-IQP paper (28 qubits, the Aachen gate set of 56 gates), trained by "
        f"their own code (theirs.py: hpo.py's load_dataset, create_circuit and run_training; vendored iqpopt "
        f"v2024.7.0) "
        f"with the published rank_0 hyperparameters (learning rate {hp['learning_rate']:.6g}, sigma multiplier "
        f"{hp['sigma_multiplier']:.6g}, init multiplier {hp['initialization_multiplier']:.6g}): S = R = 2000, fp64, "
        f"{cfg['final_train_iterations']} steps, {RESTARTS} restarts, random_seed {seed}.\n\n"
        "Question: their arm of the S, R and number-format comparison (the reference for the balance arms).\n\n"
        f"Restart last-step losses {', '.join(f'{x:.4e}' for x in config['restart_last_losses'])}; restart {best} "
        f"selected (params.npy). Per restart: restart<r>.npz (initial_params, final_params, train_losses, seconds).\n\n"
        "Metrics: metrics.yaml (theirs.py --evaluate: degree TVD, bipartite %, edge probability at 512 and 10000 "
        "shots, training-set MMD). Load: `np.load('params.npy')` with the circuit of "
        "`theirs.setup(model, seed)['circuit']`.\n")
    print(f"{folder.name}: restart {best} selected", flush=True)


def reproduce(model: str = "8N_ER_Medium", seed: int = 42) -> None:
    """Retrain a model's restarts in-process and compare the selected parameters with the published rank_0."""
    reference = np.load(published(model) / "params.npy")
    stored_loss = yaml.safe_load((published(model) / "hyperparams.yml").read_text())["final_loss"]
    results = [train_restart(model, seed, r) for r in range(RESTARTS)]
    for r, result in enumerate(results):
        diff = np.abs(result["final_params"] - reference).max()
        print(f"restart {r}: last loss {result['train_losses'][-1]:.17g}, max |params - published| {diff:.3e}, "
              f"{result['seconds']:.0f} s", flush=True)
    best = int(np.argmin([r["train_losses"][-1] for r in results]))
    print(f"selected restart {best}; published final_loss {stored_loss:.17g}", flush=True)
    folder = RUNS / f"{model}-theirs-seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    for r, result in enumerate(results):
        if not (folder / f"restart{r}.npz").exists():
            np.savez(folder / f"restart{r}.npz", **result)
    finalize(folder, model, seed)


def record(params, circuit, data, sigmas, n_ops, n_samples, key) -> dict:
    """mmd_loss_iqp's loss and gradient at params, with the masks and samples it drew (recorded by wrapping
    jax.random.binomial and jax.random.randint while the loss runs unjitted)."""
    drawn = {"binomial": [], "randint": []}
    originals = jax.random.binomial, jax.random.randint

    def recording(name, function):
        def wrapped(*args, **kwargs):
            out = function(*args, **kwargs)
            drawn[name].append(np.asarray(out))
            return out
        return wrapped

    jax.random.binomial, jax.random.randint = recording("binomial", originals[0]), recording("randint", originals[1])
    try:
        loss, grad = jax.value_and_grad(lambda p: iqp.gen_qml.mmd_loss_iqp(
            p, circuit, data, sigmas, n_ops, n_samples, key, jit=False))(params)
    finally:
        jax.random.binomial, jax.random.randint = originals
    return {"params": np.asarray(params, np.float64), "generators": generators(circuit),
            "data": np.asarray(data, np.int8), "sigmas": np.array(sigmas),
            "masks": np.stack(drawn["binomial"]).astype(np.int8), "samples": np.stack(drawn["randint"]).astype(np.int8),
            "loss": float(loss), "grad": np.asarray(grad, np.float64)}


def reference(model: str, seed: int = 42) -> None:
    """Their first training step of restart 0: the loss, gradient, masks and samples, and the parameters after the
    Trainer's first step (jaxopt OptaxSolver, optax.adam(lr)), for the equivalence check of our loss and step."""
    start = setup(model, seed)
    hp, cfg = start["hp"], start["cfg"]
    restart_key = start["restart_keys"][0]
    step_key = jax.random.split(restart_key, 2)[0]  # Trainer.train: the first update uses split(key)[0]
    out = record(start["inits"][0], start["circuit"], start["ds"], start["sigmas"], cfg["n_ops"], cfg["n_samples"],
                 step_key)
    trainer = iqp.Trainer(cfg["optimizer"], iqp.gen_qml.mmd_loss_iqp, stepsize=hp["learning_rate"])
    trainer.train(n_iters=1, loss_kwargs={"params": start["inits"][0], "iqp_circuit": start["circuit"],
                                          "ground_truth": start["ds"], "sigma": start["sigmas"],
                                          "n_ops": cfg["n_ops"], "n_samples": cfg["n_samples"], "key": restart_key},
                  turbo=1)  # the turbo path, as in their training (the plain loop would use split(key)[1])
    EQUIVALENCE.mkdir(exist_ok=True)
    np.savez(EQUIVALENCE / f"{model}-seed{seed}.npz", **out, learning_rate=hp["learning_rate"],
             step_params=np.asarray(trainer.final_params, np.float64), step_loss=float(trainer.losses[0]))
    print(f"{model}: loss {out['loss']:.15g} (Trainer step {float(trainer.losses[0]):.15g}), "
          f"|grad| {np.linalg.norm(out['grad']):.4e}", flush=True)


def probabilities(params, circuit) -> np.ndarray:
    """The probabilities of all 2^28 bitstrings from their circuit in PennyLane (IqpSimulator.probs, lightning.qubit,
    wire 0 the most significant bit). Their sim.py samples the same distribution with IqpSimulator.sample, unseeded;
    here the shots are drawn from these probabilities with a seeded rng."""
    probs = np.asarray(circuit.probs(params), np.float64)
    return probs / probs.sum()


def sample(probs: np.ndarray, n: int, shots: int, rng) -> np.ndarray:
    index = rng.choice(probs.size, size=shots, p=probs)
    return ((index[:, None] >> np.arange(n - 1, -1, -1)[None, :]) & 1).astype(np.int8)


def evaluate(folder: Path) -> None:
    """Their metrics (analyze_sim_results.analyze_samples) at 512 and 10000 shots and the training-set MMD."""
    config = yaml.safe_load((folder / "config.yaml").read_text())
    model, seed = config["model"], config["seed"]
    _, graph_type, density = model.split("_")
    start = setup(model, seed)
    circuit, ds, sigmas, cfg = start["circuit"], start["ds"], start["sigmas"], start["cfg"]
    params = jnp.asarray(np.load(folder / "params.npy"))
    summary = load_datasets_summary(str(IQP_NISQ / "data" / "datasets_summary.yml"))
    target = get_target_density(8, graph_type, density, summary)
    metrics = {"target_p": target}
    rng = np.random.default_rng(seed)
    probs = probabilities(params, circuit)
    for shots in SHOTS:
        path = folder / f"samples_{shots}.npy"
        np.save(path, sample(probs, circuit.n_qubits, shots, rng))
        metrics[f"shots_{shots}"] = {k: float(v) for k, v in analyze_samples(path, 8, target).items()}
    del probs
    keys = jax.random.split(jax.random.PRNGKey(1234), MMD_KEYS)
    per_sigma = np.array([[float(iqp.gen_qml.mmd_loss_iqp(params, circuit, ds, sigma, cfg["n_ops"], cfg["n_samples"],
                                                           k)) for sigma in sigmas] for k in keys])
    means = per_sigma.mean(1)
    metrics["train_mmd"] = {"mean": float(means.mean()), "se": float(means.std(ddof=1) / np.sqrt(MMD_KEYS)),
                            "per_sigma_mean": per_sigma.mean(0).tolist(),
                            "per_sigma_se": (per_sigma.std(0, ddof=1) / np.sqrt(MMD_KEYS)).tolist(),
                            "n_ops": cfg["n_ops"], "n_samples": cfg["n_samples"], "draws": MMD_KEYS}
    (folder / "metrics.yaml").write_text(yaml.safe_dump(metrics, sort_keys=False))
    print(f"{folder.name}: {metrics}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--prepare-paper", action="store_true")
    parser.add_argument("--test-sets", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--index", type=int, nargs="*", default=[])
    parser.add_argument("--reproduce", action="store_true")
    parser.add_argument("--reference")
    parser.add_argument("--evaluate", nargs="*", default=[])
    args = parser.parse_args()
    if args.prepare:
        prepare()
    if args.prepare_paper:
        prepare_paper()
    if args.test_sets:
        test_sets()
    if args.list:
        for i, job in enumerate(jobs()):
            print(i, *job)
    for i in args.index:
        run_job(*jobs()[i])
    if args.reproduce:
        reproduce()
    if args.reference:
        reference(args.reference)
    for folder in args.evaluate:
        evaluate(Path(folder))


if __name__ == "__main__":
    main()
