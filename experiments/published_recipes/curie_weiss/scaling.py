"""The iqp-cond paper's Curie-Weiss scaling benchmark (64 to 2048 qubits) retrained on ciqp.train, in two arms.

theirs:    their final fits (candidate S1-005, stage final) as published: S = 1024 and R = 512 grown by (n/64)^0.5,
           fp32 products.
guideline: S_c = N_c = 10 000 (the pool of condition c) and R = max(2, ceil(C)) per (condition, bandwidth) cell,
           from the library's guideline, in the paper's mixed precision (bf16 products, fp32 accumulation and
           statistics, NVFP4 backward input).

Kept from their fits (paper_experiments/scaling_hpo.py and scaling_hpo_protocol.json in the iqp-cond repo): the open
rectangular lattice with all one- and two-body generators (ANSATZ=complete for all pairs), the parity encoder at the S1
schedule angles, training betas 0.6, 0.8, 1.2, 1.4 with 10 000 exact Curie-Weiss draws each (their pools, redrawn here
from their seeds), expected weights 2 and 4, minibatches of 450, one condition and one bandwidth per step, Adam at
their rate, b1 and b2 (eps 1e-8) with cosine decay over 5000 steps to their final ratio, their initial parameters,
seeds 100-102, checkpoints every 250 steps. The parameters and Adam's state stay float64. ciqp.train has no b1/b2
setting, so the driver binds them to optax.adam for the duration of the call. ciqp.train always records a validation
MMD; it is set to 2 observables and 2 reference samples on the training pools and plays no part in selection.

Dev selection and held-out evaluation are theirs and need their pinned library, so they run afterwards in the iqp-cond
environment: scaling_evaluate.py.

Usage, from the repository root, with LIB the iqp-cond v0.12.0 src tree:
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.curie_weiss.scaling N SEED
ARM=theirs|guideline (default guideline), ANSATZ=lattice|complete (default lattice). Output:
curie_weiss/runs/scaling/<arm>[-complete]/n<N>-s<SEED>.npz (parameters at every checkpoint, the last at step 5000),
.json (settings) and .md (note). STEPS=<k> shortens the run for smoke tests and writes to runs-smoke/ instead.
"""

import contextlib
import functools
import json
import os
import sys
import time
import warnings
from math import lgamma
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import optax

import iqp_cond as ciqp
from iqp_cond.operators import expected_mean_weight_sigmas

HERE = Path(__file__).resolve().parent
ARM = os.environ.get("ARM", "guideline")
ANSATZ = os.environ.get("ANSATZ", "lattice")
# 2026-12-04 diagnostic: PREC=fp32|mixed crosses the arm's counts with the other arm's precision (folder <arm>-<prec>).
PREC = os.environ.get("PREC", "fp32" if ARM == "theirs" else "mixed")
assert PREC in ("fp32", "mixed"), PREC
MIXED = PREC == "mixed"
# 2026-12-04 diagnostic: BETAS=1.2,1.4 trains on a subset of the training betas (their pools, subset), folder -b<betas>.
ALL_BETAS = (0.6, 0.8, 1.2, 1.4)
TRAIN = tuple(float(b) for b in os.environ["BETAS"].split(",")) if "BETAS" in os.environ else ALL_BETAS
assert set(TRAIN) <= set(ALL_BETAS), TRAIN
# 2026-12-04 conditional rules: RULE=max gives every cell S = N and one R = max over cells of ceil(C) (folder -rmax);
# RULE=prop keeps the per-cell guideline and draws each step's (condition, bandwidth) cell in proportion to its R
# instead of uniformly (folder -rprop); RULE=mix draws it with probability (1/K + R / sum R) / 2 over the K cells, the
# defensive mixture of uniform and R-proportional draws (folder -rmix). RULE=all (2026-12-04) evaluates every cell in
# every step, each with its own S = N and R = max(2, ceil(C)), the step's loss their mean (no draw of a cell); its step
# count matches rule A's compute, STEPS * max R / sum R (folder -rall). RULE=jointall (2026-12-05) evaluates every cell in
# every step like RULE=all, with S = N and R = max(2, ceil(C_joint pi)) per cell, C_joint the sampling rank of the joint
# kernel over cells and pi = 1/8 their law (joint_rank.py), for the full STEPS (folder -rjointall). RULE=joint draws one
# cell per step as ciqp.train does, with S = N and one R = ceil(C_joint) for every cell: the same expected count per
# cell and step, C_joint pi (folder -rjoint). RULE=neyman (2026-12-05) keeps the uniform cell draws and gives cell s
# R_s = max(2, ceil(K C_joint q_s)), q_s = sqrt(E_a[t_a^2]) / sum over cells (the data-only Neyman proxy, joint_rank.py):
# C_joint observables per step on average, split towards the cells with large data moments (folder -rneyman).
RULE = os.environ.get("RULE", "cell")
assert RULE in ("cell", "max", "prop", "mix", "all", "joint", "jointall", "neyman") and (RULE == "cell" or ARM == "guideline"), RULE
STEPS = int(os.environ.get("STEPS", 5000))  # a smaller value for smoke tests only
# 2026-12-04: BUDGET=<f> (RULE=all only) runs a fraction f of rule A's compute, the cosine schedule over the shorter
# run (folder -rall-f<f>).
BUDGET = float(os.environ.get("BUDGET", 1.0))
assert 0 < BUDGET <= 1 and (BUDGET == 1 or RULE == "all"), BUDGET
# 2026-12-05: SCALE=<k> (RULE=joint only) gives every cell R = ceil(k C_joint), to tell budget from split (folder -x<k>).
SCALE = float(os.environ.get("SCALE", 1.0))
assert SCALE == 1 or RULE == "joint", SCALE
OUT = (HERE / ("runs" if STEPS == 5000 else "runs-smoke") / "scaling"
       / (ARM + ("" if ANSATZ == "lattice" else "-complete") + ("" if MIXED == (ARM == "guideline") else f"-{PREC}")
          + ("" if TRAIN == ALL_BETAS else "-b" + "-".join(f"{b:g}" for b in TRAIN)) + ("" if RULE == "cell" else f"-r{RULE}") + ("" if BUDGET == 1 else f"-f{BUDGET:g}") + ("" if SCALE == 1 else f"-x{SCALE:g}")))
POOL, BATCH, INTERVAL = 10_000, 450, 250
SEEDS = dict(targets=20261016, streams=20261018)
PRECISION = dict(gemm_inputs="bf16", phases="bf16", cosines="bf16", ratios="bf16", statistics="fp32",
                 gemm_accumulate="fp32", backward_accumulate="fp32", phase_gradient="nvfp4", variant="split",
                 accumulation="hardware", rounding="nearest", arithmetic="native")  # as guideline.py
# Candidate S1-005, read from data/scaling/physics/fits/n64-s100.json of the iqp-cond repo.
HP = dict(learning_rate=0.04090441670975077, init_scale=0.08178631291169823, b1=0.9001566173146538,
          b2=0.9567945212955847, final_ratio=0.08803903533860938, n_ops=512, mc_samples=1024, alpha=0.5,
          tmax=1.5934248739010022, k=2.5642661795229156, b0=1.2135062404121004, gamma=0.040495024914032396)


def grown(value, n):
    """Their count growth: value (n/64)^alpha rounded to a multiple of 64."""
    return int(max(64, 64 * round(value * (n / 64) ** HP["alpha"] / 64)))


def angles(betas, n):
    """Their S1 schedule t = tmax [s(k_n (beta - b0)) - s(-k_n b0)] / [1 - s(-k_n b0)], k_n = k (n/64)^gamma."""
    s = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    k = HP["k"] * (n / 64) ** HP["gamma"]
    return HP["tmax"] * (s(k * (np.asarray(betas) - HP["b0"])) - s(-k * HP["b0"])) / (1 - s(-k * HP["b0"]))


def pools(n, seed):
    """Their training pools, the same draws as SizeContext(n, seed=seed).training (target.py's shell sampler)."""
    rng = np.random.default_rng([SEEDS["targets"], n, seed])
    rows = []
    for beta in ALL_BETAS:  # all four in order, so a subset gets the same draws
        log_mass = np.array([lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) + beta * (2 * k - n) ** 2 / (2.0 * n)
                             for k in range(n + 1)])
        shell = np.exp(log_mass - log_mass.max())
        weights = rng.choice(n + 1, size=POOL, p=shell / shell.sum())
        x = np.zeros((POOL, n))
        for row, weight in enumerate(weights):
            if weight:
                x[row, rng.choice(n, size=int(weight), replace=False)] = 1
        rows.append(x)
    return np.stack([rows[ALL_BETAS.index(b)] for b in TRAIN])


def ansatz(n):
    """Their open rectangular lattice (closest-factor rectangle, row-major, sorted edges) or all pairs."""
    if ANSATZ == "complete":
        return ciqp.Ansatz.complete(n)
    height = max(d for d in range(1, int(np.sqrt(n)) + 1) if n % d == 0)
    width = n // height
    edges = sorted([(r * width + c, r * width + c + 1) for r in range(height) for c in range(width - 1)]
                   + [(r * width + c, (r + 1) * width + c) for r in range(height - 1) for c in range(width)])
    rows = np.zeros((n + len(edges), n))
    rows[np.arange(n), np.arange(n)] = 1
    for i, edge in enumerate(edges, start=n):
        rows[i, list(edge)] = 1
    return ciqp.Ansatz(rows, name=f"lattice_{height}x{width}")


def cell_draws(observables, stream, mix=False):
    """Replace ciqp.train's uniform condition and bandwidth draws by joint draws of the cell with probability R / sum R,
    or with (1/K + R / sum R) / 2 over the K cells when mix is set.

    ciqp.train draws them as default_rng(seed + offset).integers(0, k, size=steps); those two generators are swapped
    for ones that return the joint draws, and every other generator is left alone.
    """
    from iqp_cond import training

    p = np.asarray(observables, dtype=float).ravel()
    p = p / p.sum()
    if mix:
        p = (p + 1 / p.size) / 2
    cells = np.random.default_rng([stream, 2]).choice(p.size, size=STEPS, p=p)
    condition, bandwidth = np.unravel_index(cells, np.shape(observables))
    preset = {stream + training._CONDITION_SEED_OFFSET: condition, stream + training._BANDWIDTH_SEED_OFFSET: bandwidth}
    real = np.random.default_rng

    class Preset:
        def __init__(self, values):
            self.values = values

        def integers(self, low, high, size):
            assert (low, size) == (0, STEPS) and high > self.values.max()
            return self.values

    def default_rng(seed=None):
        return Preset(preset[seed]) if isinstance(seed, int) and seed in preset else real(seed)

    return mock.patch.object(np.random, "default_rng", default_rng)


def train_all(model, targets, config, sizes, initial, stream):
    """RULE=all: Adam on the mean loss over every (condition, bandwidth) cell, cell c, b with its own S and R.

    Per cell the loss is ciqp.train's (iqp_cond.loss.mmd on a 450-row minibatch of the condition's pool, shared
    reference samples, the config's precision and chunks); each cell gets its own key from the step's. Returns the
    checkpoint steps, the parameters at each and the per-step losses.
    """
    from iqp_cond.encoders.base import select_condition
    from iqp_cond.loss import mmd

    S, R = sizes
    cells = [(c, b) for c in range(S.shape[0]) for b in range(S.shape[1])]
    steps = STEPS if RULE == "jointall" else max(1, int(round(BUDGET * STEPS * R.max() / R.sum())))
    key, pool = jax.random.PRNGKey(stream), jnp.asarray(targets)
    batches = np.random.default_rng(stream).integers(0, targets.shape[1], size=(steps, len(targets), BATCH))
    schedule = optax.cosine_decay_schedule(config.learning_rate, steps, config.final_learning_rate / config.learning_rate)
    optimizer = optax.adam(schedule, b1=HP["b1"], b2=HP["b2"], eps=1e-8)

    def cell_loss(params, pool, k, c, b, batch, step):
        return mmd(params, model.generators, select_condition(model.encoder, c), pool[c, batch][None],
                   jax.random.fold_in(jax.random.fold_in(key, step), k), sigmas=(config.sigmas[b],),
                   n_observables=int(R[c, b]), n_samples=int(S[c, b]), shared_samples=True,
                   precision=config.precision, sample_chunk=config.sample_chunk,
                   observable_chunk=config.observable_chunk).loss

    @jax.jit
    def update(params, state, pool, step, batch):  # the pool as an argument, so XLA does not fold it in
        loss, gradient = 0.0, jnp.zeros_like(params)
        for k, (c, b) in enumerate(cells):
            value, grad = jax.value_and_grad(cell_loss)(params, pool, k, c, b, batch[c], step)
            loss, gradient = loss + value / len(cells), gradient + grad / len(cells)
        updates, state = optimizer.update(gradient, state, params)
        return optax.apply_updates(params, updates), state, loss

    params = jnp.asarray(initial)
    state, saved, kept, losses = optimizer.init(params), [0], [params], []
    for step in range(steps):
        params, state, loss = update(params, state, pool, step, jnp.asarray(batches[step]))
        losses.append(loss)
        if (step + 1) % INTERVAL == 0 or step + 1 == steps:
            saved.append(step + 1)
            kept.append(params)
    return np.array(saved), np.asarray(jnp.stack(kept)), np.asarray(jnp.stack(losses))


def library_sha():
    """The GIT_SHA file the cluster sync writes beside the library's src, or "unknown"."""
    path = Path(ciqp.__file__).parents[2] / "GIT_SHA"
    return path.read_text().strip() if path.exists() else "unknown"


def main(n, seed):
    stream = SEEDS["streams"] + n + 100_000 * (seed + 1)
    targets = pools(n, seed)
    circuit = ansatz(n)
    model = ciqp.ConditionalModel(circuit, ciqp.ParityEncoder(angles(TRAIN, n), n_qubits=n))
    lr = HP["learning_rate"]
    counts = (grown(HP["mc_samples"], n), grown(HP["n_ops"], n)) if ARM == "theirs" else (None, None)
    if RULE == "max":
        counts = (POOL, max(2, int(np.ceil(ciqp.sampling_ranks(targets, expected_mean_weight_sigmas(n, (2.0, 4.0))).max()))))
    c_joint = None
    if RULE in ("joint", "jointall", "neyman"):
        from .joint_rank import joint_rank

        _, c_joint, t2 = joint_rank(targets, expected_mean_weight_sigmas(n, (2.0, 4.0)), n)
        if RULE == "joint":
            counts = (POOL, max(2, int(np.ceil(SCALE * c_joint))))
    config = ciqp.TrainingConfig(
        steps=STEPS, batch_size=BATCH, learning_rate=lr, final_learning_rate=lr * HP["final_ratio"],
        validation_interval=min(INTERVAL, STEPS), sigmas=expected_mean_weight_sigmas(n, (2.0, 4.0)),
        n_reference_samples=counts[0], n_observables=counts[1],
        validation_n_observables=2, validation_n_reference_samples=2,
        precision=ciqp.Precision(**PRECISION) if MIXED else "fp32", sample_chunk=256)
    with warnings.catch_warnings():  # ciqp.train repeats the guideline's warnings
        warnings.simplefilter("ignore")
        sizes = ciqp.guideline(targets, config)
    ranks = ciqp.sampling_ranks(targets, config.sigmas)
    if RULE == "jointall":
        sizes = (np.full_like(sizes[0], POOL), np.full_like(sizes[1], max(2, int(np.ceil(c_joint / sizes[1].size)))))
    if RULE == "neyman":
        q = np.sqrt(t2) / np.sqrt(t2).sum()
        sizes = (np.full_like(sizes[0], POOL), np.maximum(2, np.ceil(q.size * c_joint * q)).astype(sizes[1].dtype))
    initial = np.random.default_rng([stream, 1]).normal(0, 1, circuit.n_parameters) * HP["init_scale"]
    adam = functools.partial(optax.adam, b1=HP["b1"], b2=HP["b2"], eps=1e-8)
    draws = (cell_draws(sizes[1], stream, RULE == "mix") if RULE in ("prop", "mix")
             else mock.patch("iqp_cond.training.guideline", lambda *_: sizes) if RULE == "neyman" else contextlib.nullcontext())
    tick = time.perf_counter()
    if RULE in ("all", "jointall"):
        steps_saved, params_saved, losses = train_all(model, targets, config, sizes, initial, stream)
    else:
        with mock.patch.object(optax, "adam", adam), draws:
            result = ciqp.train(model, targets, targets, seed=stream, config=config, initial_params=initial)
        steps_saved, params_saved, losses = result.validation_steps, result.checkpoint_params, result.train_losses
    seconds = time.perf_counter() - tick
    assert np.isfinite(params_saved).all(), "non-finite checkpoint"
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"n{n}-s{seed}"
    np.savez(OUT / f"{name}.npz", steps=steps_saved, params=params_saved, initial_params=initial,
             train_losses=losses, seconds=seconds)
    settings = dict(arm=ARM, rule=RULE, budget=BUDGET, ansatz=circuit.name, size=n, seed=seed, stream=stream, steps=int(steps_saved[-1]), batch_size=BATCH,
                    training_betas=TRAIN, angles=angles(TRAIN, n).tolist(), hyperparameters=HP,
                    sigmas=list(config.sigmas), precision=PRECISION if MIXED else "fp32",
                    sampling_ranks=ranks.tolist(), joint_rank=c_joint, scale=SCALE, reference_samples=sizes[0].tolist(),
                    observables=sizes[1].tolist(), seconds=seconds, library=library_sha())
    (OUT / f"{name}.json").write_text(json.dumps(settings, indent=2) + "\n")
    sizes_text = ((f"their S = {counts[0]} and R = {counts[1]}" if ARM == "theirs" else
                   f"S = N = 10 000 and one R = max over cells of ceil(C) = {counts[1]}" if RULE == "max" else
                   "S = N = 10 000 and R = max(2, ceil(C)) per cell, each step's cell drawn with probability R / sum R"
                   if RULE == "prop" else
                   "S = N = 10 000 and R = max(2, ceil(C)) per cell, each step's cell drawn with probability "
                   "(1/K + R / sum R) / 2 over the K cells" if RULE == "mix" else
                   f"S = N = 10 000 and R = max(2, ceil(C)) per cell, every cell in every step for {steps_saved[-1]} "
                   f"steps ({BUDGET:g} of rule A's compute)" if RULE == "all" else
                   f"S = N = 10 000 and R = max(2, ceil(C_joint / 8)) = {int(sizes[1].max())} per cell (C_joint = "
                   f"{c_joint:.1f}), every cell in every step for {steps_saved[-1]} steps" if RULE == "jointall" else
                   f"S = N = 10 000 and one R = ceil({SCALE:g} C_joint) = {int(sizes[1].max())} for every cell, one cell per step"
                   if RULE == "joint" else
                   f"S = N = 10 000 and R_s = max(2, ceil({sizes[1].size} C_joint q_s)) per cell, q_s the data-only Neyman proxy (C_joint = "
                   f"{c_joint:.1f}), one uniformly drawn cell per step" if RULE == "neyman" else
                   "S = N = 10 000 and R = max(2, ceil(C)) per (condition, bandwidth) cell")
                  + (" in mixed precision" if MIXED else " in fp32"))
    (OUT / f"{name}.md").write_text(
        f"# {ARM}, {circuit.name}, n = {n}, seed {seed}\n\n"
        f"The iqp-cond paper's Curie-Weiss scaling fit (candidate S1-005, stage final) at {n} qubits retrained on "
        f"{'a loop over every cell' if RULE in ('all', 'jointall') else 'ciqp.train'} with {sizes_text}, everything else theirs. Question: what held-out MMD and <m^2> error does "
        f"this arm reach, and at what compute, against their published fit?\n\n"
        f"Settings: parity encoder at angles {np.round(angles(TRAIN, n), 4).tolist()} for beta {list(TRAIN)}, their "
        f"10 000-draw pools (seed {seed}), sigmas {np.round(config.sigmas, 4).tolist()}, minibatch {BATCH}, Adam lr "
        f"{lr:.4g} (b1 {HP['b1']:.4f}, b2 {HP['b2']:.4f}) with cosine decay over {steps_saved[-1]} steps to "
        f"{HP['final_ratio']:.4f} lr, their initial parameters (stream {stream}). R per cell (rows beta, columns "
        f"weight 2, 4) {sizes[1].tolist()}; C {np.round(ranks, 1).tolist()}. Training took {seconds:.0f} s (" + ("the loop "
        "over cells, with compilation; the rank computation ran before it" if RULE in ("all", "jointall") else "all of ciqp.train: "
        "compilation and validation; C_joint ran before it" if RULE in ("joint", "neyman") else "all of ciqp.train: "
        "compilation, validation and, in the guideline arm, its rank computation") + f"). Full "
        f"settings in {name}.json.\n\n"
        f"Outcome: pending evaluation. Run scaling_evaluate.py in the iqp-cond pinned environment.\n\n"
        f"Load: `z = np.load('{name}.npz')`; `z['params'][i]` are the {circuit.n_parameters} phases (order of "
        f"`scaling.ansatz({n})`) at step `z['steps'][i]`. Rebuild the model with `scaling.ansatz` and "
        f"`ciqp.ParityEncoder(scaling.angles(betas, {n}), n_qubits={n})`.\n")
    print(f"{ARM} {circuit.name} n {n} seed {seed}: {seconds:.0f} s, final loss {losses[-1]:.3g}",
          flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
