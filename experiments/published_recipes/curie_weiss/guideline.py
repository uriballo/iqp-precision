"""Guideline arm of the conditional-IQP paper's 16-qubit Curie-Weiss fit (C-IQP (TP), trial 55, stage final).

Their published fit configuration (job.json of each final repeat and paper_experiments/cw_followup_*.py in the iqp-cond
repo) with three changes:
  1. reference samples S_c = N_c, the rows of condition c passed to ciqp.train (the pool of 1024 draws per beta);
  2. observables R = max(2, ceil(C)) per (condition, bandwidth) cell, C the Gram constant of that pool and bandwidth;
  3. the paper's recipe: bf16 matrix products, phases, cosines and ratios, fp32 accumulation and statistics, and the
     backward input (phase gradient) in NVFP4.
Both sizes come from the library's own guideline (TrainingConfig with n_reference_samples = n_observables = None).

Kept from their fit: the twisted parity encoder at their beta_scale and kappa, the complete one- and two-body ansatz
(136 phases), the anchors beta = 0.1, 0.7, 1.3, 1.95 and their 1024-draw pools (read from the published pool files),
expected weights 2, 5, 7, minibatches of 256 pool rows with replacement, one condition and one bandwidth per step,
Adam at their learning rate, b1 and b2 with eps 1e-8, cosine decay over 2000 steps to 0.1 of the rate, their initial
parameters per start (read from the published restart archives), three starts, checkpoints every 100 steps.
The parameters and Adam's state stay float64. ciqp.train has no b1/b2 setting, so the driver binds them to optax.adam
for the duration of the call. ciqp.train always records a validation MMD; it is set to 2 observables and 2 reference
samples on the training pools (their run disabled it) and plays no part in selection.

Selection (J on grid A, then P) and evaluation (TVD on the F grid) are theirs and need their pinned library, so they run
afterwards in the iqp-cond environment: evaluate.py.

Usage, from the repository root, with LIB a library src tree on the guideline-s-n-r-c branch:
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.curie_weiss.guideline REPEAT [START ...]
Default starts 0 1 2. Output: curie_weiss/runs/guideline/repeat<r>/ with start-<s>.npz (parameters at every
checkpoint, the last one at step 2000), config.json and NOTE.md. STEPS=<k> shortens the run for smoke tests and
writes to runs-smoke/ instead.
ARM=format-only (2026-12-03): their S = 1024 and R = 2048 per cell (train.py's theirs arm), everything else this
driver's, the paired arm as in batch2.py. COSINE=1 (2026-12-03): Adam's rate decays by a cosine from their rate to zero
over the run (as batch2_long.py), not to 0.1 of it; output in runs/<arm>-cos/.
RULE=max (2026-12-04, guideline arm): rule A, one shared R = max(2, ceil(max C)) over all (condition, bandwidth) cells,
as the precision paper states for conditional models; output in runs/guideline-rmax[-cos]/.
"""

import functools
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import optax

import iqp_cond as ciqp
from iqp_cond.operators import expected_mean_weight_sigmas

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from published import PUBLISHED, published_fit  # noqa: E402

ARM = os.environ.get("ARM", "guideline")
SIZES = {"guideline": (None, None), "format-only": (1024, 2048)}[ARM]  # (S, R) per cell; None = the guideline's
COSINE = os.environ.get("COSINE") == "1"
# RULE=max: one R = max ceil(C) for every cell (rule A). RULE=joint (2026-12-05): one R = ceil(C_joint) for every cell,
# C_joint the sampling rank of the joint kernel over (condition, bandwidth) cells (joint_rank.py). RULE=joint-total
# (2026-12-06): the same rank as a total budget, R = max(2, ceil(C_joint / cells)) per cell (closed-form pair term).
# 2026-12-06: joint_rank.py now weights each bandwidth by its non-identity mass. The finished joint-total runs used the
# unweighted C_joint (R in their config.json); the weighted value is about 2.5% higher and changes R in one of ten repeats.
RULE = os.environ.get("RULE", "cell")
RULE_A = RULE == "max"
assert RULE in ("cell", "max", "joint", "joint-total") and (RULE == "cell" or ARM == "guideline")
STEPS = int(os.environ.get("STEPS", 2000))  # a smaller value for smoke tests only
OUT = HERE / ("runs" if STEPS == 2000 else "runs-smoke") / (ARM + ("" if RULE == "cell" else f"-r{RULE}") + ("-cos" if COSINE else ""))
ANCHORS = (0.1, 0.7, 1.3, 1.95)
PRECISION = dict(gemm_inputs="bf16", phases="bf16", cosines="bf16", ratios="bf16", statistics="fp32",
                 gemm_accumulate="fp32", backward_accumulate="fp32", phase_gradient="nvfp4", variant="split",
                 accumulation="hardware", rounding="nearest", arithmetic="native")


def encoder(beta_scale, kappa):
    """Their twisted parity encoder at the anchors: sin t = tanh(a beta^2), mu = kappa beta cos t."""
    betas = np.asarray(ANCHORS)
    angles = np.arcsin(np.tanh(beta_scale * betas**2))
    return ciqp.TwistedParityEncoder(angles, kappa * betas * np.cos(angles), n_qubits=16)


def pools(metrics):
    """The published 1024-draw pool of each anchor, checked against its recorded hash."""
    rows = []
    for record in metrics["target_pools"]:
        with np.load(PUBLISHED / "pools" / f"{record['stream']['sha256']}.npz") as archive:
            draws = archive["targets"]
        assert hashlib.sha256(draws.tobytes()).hexdigest() == record["sha256"]
        rows.append(draws)
    assert [r["beta"] for r in metrics["target_pools"]] == list(ANCHORS)
    return np.stack(rows).astype(np.float64)


def main(repeat, starts):
    fit = published_fit(repeat)
    job = json.loads((fit / "job.json").read_text())
    metrics = json.loads((fit / "metrics.json").read_text())
    candidate = job["candidate"]
    targets = pools(metrics)
    model = ciqp.ConditionalModel(ciqp.Ansatz.complete(16), encoder(candidate["beta_scale"], candidate["kappa"]))
    lr = candidate["learning_rate"]
    final = 0.0 if COSINE else 0.1 * lr
    sigmas = expected_mean_weight_sigmas(16, candidate["expected_weights"])
    constants = ciqp.sampling_ranks(targets, sigmas)
    c_joint = None
    if RULE == "joint":
        from .joint_rank import joint_rank

        c_joint = joint_rank(np.asarray(targets), sigmas, 16)[1]
    if RULE == "joint-total":
        from .joint_rank import joint_rank_exact

        c_joint = joint_rank_exact(np.asarray(targets), sigmas, 16)[1]
    observables = (max(2, int(np.ceil(constants.max()))) if RULE_A else max(2, int(np.ceil(c_joint))) if RULE == "joint"
                   else max(2, int(np.ceil(c_joint / constants.size))) if RULE == "joint-total" else SIZES[1])
    config = ciqp.TrainingConfig(
        steps=STEPS, batch_size=256, learning_rate=lr, final_learning_rate=0.1 * lr,
        validation_interval=min(100, STEPS),
        sigmas=sigmas,
        n_reference_samples=SIZES[0], n_observables=observables,
        validation_n_observables=2, validation_n_reference_samples=2,
        precision=ciqp.Precision(**PRECISION), mask_refresh="step")
    with warnings.catch_warnings():  # ciqp.train repeats the guideline's warnings
        warnings.simplefilter("ignore")
        sizes = ciqp.guideline(targets, config)
    folder = OUT / f"repeat{repeat}"
    folder.mkdir(parents=True, exist_ok=True)
    settings = dict(
        arm=ARM, rule=RULE, joint_rank=c_joint, repeat=repeat, published_fit=str(fit), trial_id=job["trial_id"], stage=job["stage"],
        candidate=candidate, anchors=ANCHORS, steps=STEPS, batch_size=256, learning_rate=lr,
        final_learning_rate=final, b1=candidate["b1"], b2=candidate["b2"], eps=1e-8,
        validation_interval=config.validation_interval, sigmas=list(config.sigmas), precision=PRECISION,
        gram_constants=constants.tolist(), reference_samples=sizes[0].tolist(), observables=sizes[1].tolist(),
        library=ciqp.__file__)
    (folder / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    adam = functools.partial(optax.adam, b1=candidate["b1"], b2=candidate["b2"], eps=1e-8)
    if COSINE:  # TrainingConfig needs a positive final rate, so the schedule ciqp.train passes is replaced
        adam = functools.partial(lambda _, base: base(optax.cosine_decay_schedule(lr, STEPS)), base=adam)
    for start in starts:
        with np.load(fit / f"restart-{start}.npz") as archive:
            initial = archive["initial_params"]
        seed = metrics["streams"][start]["reference"]["seed"]
        tick = time.perf_counter()
        with mock.patch.object(optax, "adam", adam):
            result = ciqp.train(model, targets, targets, seed=seed, config=config, initial_params=initial)
        seconds = time.perf_counter() - tick
        np.savez(folder / f"start-{start}.npz", initial_params=initial, checkpoint_params=result.checkpoint_params,
                 checkpoint_steps=result.validation_steps, final_params=result.final_params,
                 train_losses=result.train_losses, validation_losses=result.validation_losses,
                 seed=seed, seconds=seconds)
        print(f"repeat {repeat} start {start}: {seconds:.0f} s, final loss {result.train_losses[-1]:.3g}", flush=True)
    sizes_text = ("S = N per condition and one R = max ceil(C) shared by every (condition, bandwidth) cell (rule A)" if RULE_A
                  else f"S = N per condition and one R = ceil(C_joint) = {observables} for every cell (C_joint = {c_joint:.1f})"
                  if RULE == "joint"
                  else f"S = N per condition and R = ceil(C_joint / cells) = {observables} per cell (C_joint = {c_joint:.1f})"
                  if RULE == "joint-total"
                  else "S = N and R = ceil(C) per (condition, bandwidth) cell") if ARM == "guideline" \
        else "their S = 1024 and R = 2048 per (condition, bandwidth) cell"
    schedule_text = " with the rate decayed to zero" if COSINE else ""
    (folder / "NOTE.md").write_text(
        f"# {ARM}{'' if RULE == 'cell' else ' rule ' + RULE}, repeat {repeat}\n\n"
        f"The iqp-cond paper's 16-qubit Curie-Weiss C-IQP (TP) fit (trial 55, stage final, repeat {repeat}, published "
        f"at {fit}) retrained on ciqp.train with {sizes_text} "
        f"and the paper's recipe (bf16 products, fp32 accumulation and statistics, NVFP4 backward input). "
        f"Question: does the {ARM} arm{schedule_text} match the published mean TVD on the F grid, J and P?\n\n"
        f"Settings: their twisted parity encoder (beta_scale {candidate['beta_scale']:.4f}, kappa "
        f"{candidate['kappa']}), anchors {ANCHORS}, their 1024-draw pools, expected weights "
        f"{candidate['expected_weights']}, minibatch 256, Adam lr {lr:.4g} (b1 {candidate['b1']:.4f}, b2 "
        f"{candidate['b2']:.5f}) with cosine decay over {STEPS} steps to {final / lr:g} lr, their initial parameters, "
        f"starts {list(starts)}, seeds = their per-start reference stream seeds. S per cell {sizes[0][:, 0].tolist()} (one "
        f"value per condition); R per cell (rows beta, columns weight 2, 5, 7) {sizes[1].tolist()}; C "
        f"{np.round(constants, 1).tolist()}. Full settings in config.json.\n\n"
        f"Outcome: pending evaluation. Run evaluate.py in the iqp-cond pinned environment; it writes metrics.json "
        f"and evaluation.npz here.\n\n"
        f"Load: `z = np.load('start-<s>.npz')`; `z['checkpoint_params'][i]` are the 136 phases (order of "
        f"`Ansatz.complete(16)`, the same in both libraries) at step `z['checkpoint_steps'][i]`; the last is step "
        f"{STEPS}. Rebuild the model with `guideline.encoder(beta_scale, kappa)` and `ciqp.Ansatz.complete(16)`.\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), [int(s) for s in sys.argv[2:]] or [0, 1, 2])
