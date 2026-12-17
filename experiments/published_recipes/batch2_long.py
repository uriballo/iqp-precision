"""Convergence check: batch2.py's runs at a long budget with the stopping rule off.

Everything is batch2.py's (data, initialization and random_state from their seed, gates, the library loss per bandwidth
with the arm's S and R from batch2.ARMS, Adam 1e-3, the key chain), except two settings. Every arm runs in the paper's
recipe (batch2.RECIPE, the guideline's precision; batch2.py ran s-only and r-only in fp32), so the 2x2 of S and R is at
one precision. And the budget: every arm runs at
least STEPS updates and, until its cumulative S R (summed over bandwidths and steps) reaches format-only's at STEPS
(S = R = 1000 per bandwidth); r-only is capped at STEPS. Their convergence rule is not evaluated (its tolerance scales
with the loss noise and would stop the arms with few observables earlier). Checkpoints every 500 steps up to STEPS, then
every 2000, and at the end, so runs can be compared at equal steps and at equal cumulative S R. After training,
exact_mmd.evaluate writes the exact training objective and test MMD at every checkpoint (exact_eval.csv).

COSINE=1 on D-Wave and genomic-805: exactly batch2.py's step budget (batch2.DATASETS: 2500 and 1000), checkpoints every
250 steps, and instead of exact_mmd the GPU test MMD of batch2.py (gpu_recipe.test_mmd, the same grid, draws and key) on
every checkpoint at a multiple of EVAL_EVERY and on the final parameters (checkpoint_test_mmd.csv, test_mmd.csv); the
evaluation resumes when a requeued job finds run.npz. Training resumes too (2026-12-05): every checkpoint also writes
resume.pkl (parameters, optimizer state, key, losses, elapsed time), and a requeued job continues from it bit for bit.

Usage, from the repository root (LIB: the guideline-s-n-r-c library src tree, first on PYTHONPATH):
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.batch2_long DATASET ARM SEED
Output: batch2_runs/<dataset>-<arm>-seed<seed>-long/ with config.yaml (S, R, C, S_R_per_step = sum over bandwidths
of S R, steps), run.npz (final_params, train_losses), checkpoints/step<t>.npy, exact_eval.csv, NOTE.md.
"""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

import iqp_cond as ciqp
from experiments.published_recipes import batch2
from experiments.published_recipes.exact_mmd import evaluate

import os
import pickle

STEPS = 16000
# COSINE=1: Adam at batch2.LEARNING_RATE with a cosine decay to zero over the run, every arm exactly STEPS steps.
COSINE = os.environ.get("COSINE") == "1"
# EQUAL=1 with COSINE=1 (2D Ising): the equal-compute budgets of the constant-rate runs, the decay over each run.
EQUAL = COSINE and os.environ.get("EQUAL") == "1"
# FEWER=1 with EQUAL=1 (large models, 2026-12-06): exactly format-only's cumulative S R over the published steps, so an
# arm with more S R per step runs fewer steps than published (the guideline at equal compute, not above it).
FEWER = EQUAL and os.environ.get("FEWER") == "1"
# SCHEDULE_FREE=1 (2D Ising): schedule-free Adam (Defazio et al. 2024, optax.contrib) at the constant batch2.LEARNING_RATE,
# no decay and no step count; checkpoints and the final parameters are its averaged (evaluation) parameters; the
# equal-compute budgets of EQUAL.
SCHEDULE_FREE = os.environ.get("SCHEDULE_FREE") == "1"
SUFFIX = "long-sf" if SCHEDULE_FREE else (("long-cos-eq-fewer" if FEWER else "long-cos-eq") if EQUAL else "long-cos") if COSINE else "long"
CAPPED = ("r-only",)  # not central; stops at STEPS
LARGE = ("dwave", "genomic-805", "MNIST", "scale_free")  # COSINE only (MNIST added 2026-12-05, scale_free 2026-12-06): batch2.py's step budget, checkpoints every 250, GPU test MMD
EVAL_EVERY = 500  # large models: checkpoints scored with gpu_recipe.test_mmd (and the final parameters)


def budget(name: str, arm: str, S, R) -> int:
    """Steps: at least STEPS, and (but for CAPPED) until the cumulative S R reaches format-only's at STEPS."""
    if COSINE and name in LARGE:
        published = batch2.DATASETS[name][5]
        # EQUAL (2026-12-06): until the cumulative S R reaches format-only's over the published steps
        target = len(batch2.DATASETS[name][2]) * batch2.THEIRS**2 * published
        equal = -(-target // sum(s * r for s, r in zip(S, R)))
        return (equal if FEWER else max(published, equal)) if EQUAL else published
    if arm in CAPPED or (COSINE and not EQUAL):
        return STEPS
    target = len(batch2.DATASETS[name][2]) * batch2.THEIRS**2 * STEPS
    return max(STEPS, -(-target // sum(s * r for s, r in zip(S, R))))


def saved(name: str, step: int, steps: int) -> bool:
    if name in LARGE:
        return step == steps or step % 250 == 0
    return step == steps or (step % 500 == 0 if step <= STEPS else step % 2000 == 0)


def proportional_counts(name, n, rank):
    from experiments.published_recipes.curie_weiss.joint_rank import nonidentity_mass

    mass = nonidentity_mass(n, batch2.DATASETS[name][2])
    return np.ceil(np.ceil(rank) * mass / mass.sum()).astype(int).tolist()


def train(name: str, arm: str, seed: int, folder, *, joint_rank=None) -> dict:
    params, random_state, data_np = batch2.start(name, seed)
    n = data_np.shape[1]
    gens_np = batch2.generators(n, batch2.DATASETS[name][0])
    if joint_rank is None:
        S, R, C = batch2.sizes(name, arm, data_np)
    else:
        bands = len(batch2.DATASETS[name][2])
        S, R, C = [len(data_np)] * bands, proportional_counts(name, n, joint_rank), joint_rank
    steps = budget(name, arm, S, R)
    # make_step takes only the precision from its arm argument (S and R are passed): "guideline" gives batch2.RECIPE.
    step, sample_chunks, observable_chunks = batch2.make_step(name, "guideline", S, R, gens_np, n)
    data = jnp.asarray(data_np)
    rate = optax.cosine_decay_schedule(batch2.LEARNING_RATE, steps) if COSINE else batch2.LEARNING_RATE
    optimizer = optax.contrib.schedule_free_adamw(batch2.LEARNING_RATE) if SCHEDULE_FREE else optax.adam(rate)
    report = (lambda th: optax.contrib.schedule_free_eval_params(opt_state, th)) if SCHEDULE_FREE else (lambda th: th)
    theta = jnp.asarray(params)
    opt_state = optimizer.init(theta)
    key = jax.random.split(jax.random.PRNGKey(random_state), 2)[0]
    (folder / "checkpoints").mkdir(exist_ok=True)
    resume, losses, first, spent = folder / "resume.pkl", [], 0, 0.0
    if resume.exists():  # a requeued job (2026-12-05): continue from the last checkpoint's full training state
        theta, opt_state, key, losses, spent = pickle.loads(resume.read_bytes())
        theta = jnp.asarray(theta)
        first = len(losses)
    print(f"{name} {arm} seed {seed}: S {S}, R {R}, C {np.round(C, 1).tolist()}, m {len(theta)}, {steps} steps, "
          f"no stopping rule" + (f", resumed at step {first}" if first else ""), flush=True)
    began = time.time() - spent
    for i in range(first, steps):
        key, subkey = jax.random.split(key)
        value, grad = step(theta, data, subkey)
        updates, opt_state = optimizer.update(grad, opt_state, theta)
        theta = optax.apply_updates(theta, updates)
        losses.append(float(value))
        if i < 3 or (i + 1) % 1000 == 0 or (joint_rank is not None and (i + 1) % 25 == 0):
            print(f"step {i + 1}: loss {losses[-1]:.6g} ({time.time() - began:.0f} s)", flush=True)
        if not np.isfinite(losses[-1]):
            raise FloatingPointError(f"non-finite loss at step {i + 1}")
        if saved(name, i + 1, steps) or (joint_rank is not None and name in LARGE and (i + 1) % 25 == 0):
            np.save(folder / "checkpoints" / f"step{i + 1:05d}.npy", np.asarray(report(theta)))
            state = jax.device_get((theta, opt_state, key, losses, time.time() - began))
            (folder / "resume.tmp").write_bytes(pickle.dumps(state))
            (folder / "resume.tmp").replace(resume)
    return dict(final_params=np.asarray(report(theta)), train_losses=np.asarray(losses), S=S, R=R, C=C,
                random_state=random_state, seconds=time.time() - began)


def evaluate_large(folder, name: str) -> None:
    """gpu_recipe.test_mmd (batch2.py's GPU evaluation) on the checkpoints at multiples of EVAL_EVERY and the final
    parameters; steps already in checkpoint_test_mmd.csv are skipped."""
    from experiments.published_recipes import gpu_recipe

    out = folder / "checkpoint_test_mmd.csv"
    if not out.exists():
        out.write_text("step,sigma,loss,se\n")
    done = {int(line.split(",")[0]) for line in out.read_text().splitlines()[1:]}
    paths = sorted((folder / "checkpoints").glob("step*.npy"))
    final = int(paths[-1].stem[4:])
    for path in paths:
        step = int(path.stem[4:])
        if step in done or (step % EVAL_EVERY and step != final):
            continue
        print(f"{folder.name}: test MMD at step {step}", flush=True)
        rows = gpu_recipe.test_mmd(name, np.load(path))
        with out.open("a") as handle:
            handle.writelines(f"{step},{sigma},{loss},{se}\n" for sigma, loss, se in rows)
        if step == final:
            gpu_recipe.write_test_mmd(folder / "test_mmd.csv", rows)


def main() -> None:
    name, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    assert name in batch2.DATASETS and arm in batch2.ARMS, (name, arm)
    folder = batch2.RUNS / f"{name}-{arm}-seed{seed}-{SUFFIX}"
    if COSINE and name in LARGE and (folder / "run.npz").exists():
        evaluate_large(folder, name)  # a requeued job: training done, finish the evaluation
        return
    if (folder / "run.npz").exists():
        print(f"skip {folder.name}: done", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    print(jax.devices(), "iqp_cond from", ciqp.__file__, flush=True)
    result = train(name, arm, seed, folder)
    np.savez(folder / "run.npz", final_params=result["final_params"], train_losses=result["train_losses"])
    (folder / "resume.pkl").unlink(missing_ok=True)
    max_weight, spin_sym, sigmas, scale, noise, _, _ = batch2.DATASETS[name]
    config = dict(dataset=name, arm=arm, seed=seed, random_state=result["random_state"], max_weight=max_weight,
                  spin_sym=spin_sym, sigmas=list(sigmas), init_scale=scale, param_noise=noise,
                  steps=len(result["train_losses"]), stopping_rule=False,
                  checkpoints="every 250 steps" if name in LARGE else f"every 500 steps to {STEPS}, then every 2000, and the last", learning_rate=batch2.LEARNING_RATE, schedule="schedule-free Adam (averaged parameters saved)" if SCHEDULE_FREE else "cosine decay to zero" if COSINE else "constant", S=result["S"],
                  R=result["R"], C=result["C"], S_R_per_step=int(sum(s * r for s, r in zip(result["S"], result["R"]))),
                  precision={k: getattr(batch2.RECIPE, k) for k in batch2.RECIPE.__dataclass_fields__},
                  precision_note="batch2.RECIPE for every arm (batch2.py ran s-only and r-only in fp32)",
                  seconds=round(result["seconds"]), library=ciqp.__file__)
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    if COSINE:
        plan = ((("exactly format-only's cumulative S R over the published steps (fewer steps)" if FEWER else "the published steps, longer until the cumulative S R reaches format-only's") if EQUAL else "batch2.py's step budget")
                if name in LARGE else (f"at least {STEPS}, and to format-only's cumulative S R at {STEPS} steps unless capped" if EQUAL else f"exactly {STEPS}"))
    else:
        plan = f"at least {STEPS}, and to format-only's cumulative S R at {STEPS} steps unless capped"
    outcome = (f"checkpoint_test_mmd.csv and test_mmd.csv (gpu_recipe.test_mmd at multiples of {EVAL_EVERY} steps "
               f"and the final parameters)" if name in LARGE else
               "exact_eval.csv (exact training objective and test MMD per checkpoint, exact_mmd.py)")
    (folder / "NOTE.md").write_text(
        f"# {folder.name}\n\nConvergence check: batch2.py's {arm} arm on {name} (S {result['S']}, R "
        f"{result['R']}, C {np.round(result['C'], 1).tolist()}, precision: the paper's recipe, batch2.RECIPE, as every arm here; batch2.py ran s-only and r-only in fp32), "
        f"seed {seed}, trained for {len(result['train_losses'])} steps ({plan}) with the stopping rule off, learning "
        f"rate {config['schedule']} from {batch2.LEARNING_RATE}, checkpoints {config['checkpoints']}. Question: does "
        f"the arm's test MMD still change after the batch2.py stopping point, and how does it compare with the other "
        f"arms at equal steps and at equal S R. Outcome: {outcome}; final logged loss {result['train_losses'][-1]:.4g}, "
        f"{result['seconds']:.0f} s.\n\nLoad: `np.load('run.npz')['final_params']` or checkpoints/step<t>.npy, the "
        f"parameters of IQPopt's `IqpSimulator(n, local_gates(n, {max_weight}), spin_sym={spin_sym})`.\n")
    if name in LARGE:
        evaluate_large(folder, name)
    else:
        evaluate(folder)
    print(f"{folder.name}: {len(result['train_losses'])} steps, {result['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
