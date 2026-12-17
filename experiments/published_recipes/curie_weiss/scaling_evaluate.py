"""Their dev selection and held-out evaluation for a scaling.py fit, in the iqp-cond repo's pinned environment.

For every checkpoint of runs/scaling/<arm>/n<N>-s<SEED>.npz this computes their dev objective (r_gamma of the dev-grid
MMD on SizeContext's dev pools and estimator keys, as run_size does), keeps the lowest, writes a receipt in their final
fit format to <arm>/fits/, and runs their evaluate_fit on it (held-out MMD trajectory on fresh banks and dense <m^2>),
which writes <arm>/evaluations/n<N>-s<SEED>.json.

Usage, from this repository's root, with IQPCOND the iqp-cond repo (its paper_experiments and pinned iqp-cond library):
    PYTHONPATH=$IQPCOND:$IQPCOND/iqp-cond/src:. python -m experiments.published_recipes.curie_weiss.scaling_evaluate \
        ARM_FOLDER N SEED
SMOKE=1 uses their smoke budgets (a plumbing check, not an evaluation).
"""

import json
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from paper_experiments.config import RunConfig
from paper_experiments.parity_encoder import ParityEncoder
from paper_experiments.scaling_hpo import DEV, PROTOCOL, SEEDS, SizeContext, evaluate_fit, r_gamma, schedule

import iqp_cond as ciqp

SMOKE = os.environ.get("SMOKE") == "1"  # their smoke budgets, for a quick check of the plumbing only


def main(folder, n, seed):
    name = f"n{n}-s{seed}"
    settings = json.loads((folder / f"{name}.json").read_text())
    hp = settings["hyperparameters"]
    kind = "complete" if settings["ansatz"] == "complete" else "lattice"
    with np.load(folder / f"{name}.npz") as run:
        steps, params = run["steps"], run["params"]
    ctx = SizeContext(n, SMOKE, seed, kind)
    stream = SEEDS["streams"] + n + 100_000 * (seed + 1)
    assert stream == settings["stream"]
    sigmas = RunConfig(study="scaling_hpo", encoder="parity", n_visible=n,
                       bodyness_targets=tuple(PROTOCOL["bodyness_targets"])).training_config().sigmas
    assert np.allclose(sigmas, settings["sigmas"], rtol=1e-12)
    dev = ciqp.ConditionalModel(ctx.ansatz, ParityEncoder.from_betas(schedule("S1", hp, DEV, n), n, scale=1.0))
    ev = ctx.eval
    keys = jnp.stack([jax.random.PRNGKey(stream + 7 + b) for b in range(ev["banks"])])
    targets = jnp.asarray(ctx.dev_targets)

    @jax.jit
    def mmd_dev(theta, targets, keys):  # data as arguments, so XLA does not fold them into the program
        def one(key):
            return dev.mmd(theta, targets, key, sigmas=sigmas, n_ops=ev["n_ops"], n_samples=ev["n_samples"],
                           shared_samples=True, gemm_dtype=jnp.float32, sample_chunk=256).per_condition
        return jax.vmap(one)(keys).mean(0)

    objective = np.array([r_gamma(np.asarray(mmd_dev(jnp.asarray(theta), targets, keys)), DEV) for theta in params])
    assert np.isfinite(params).all() and np.isfinite(objective).all(), "non-finite checkpoint or dev objective"
    best = int(np.argmin(objective))
    fits, evaluations = folder / "fits", folder / "evaluations"
    fits.mkdir(exist_ok=True)
    evaluations.mkdir(exist_ok=True)
    np.savez_compressed(fits / f"{name}-r0.npz", steps=steps, params=params, objective=objective)
    receipt = dict(size=n, seed=seed, ansatz=kind, family="S1", hyperparameters=hp, steps=int(steps[-1]),
                   arm=settings["arm"], selected_restart=0, selected_step=int(steps[best]),
                   selected_objective=float(objective[best]), params=params[best].tolist(), status="ok")
    (fits / f"{name}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    evaluate_fit(fits / f"{name}.json", evaluations, SMOKE)
    print(f"{folder.name} {name}: selected step {steps[best]}, dev objective {objective[best]:.4g}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
