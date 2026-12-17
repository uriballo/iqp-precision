"""Run one joint-rank comparison using batch2_long's original cosine schedules."""

import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml
from experiments.published_recipes import batch2, batch2_long, exact_mmd, rescore_pooled


def main(name, seed, rank):
    assert batch2_long.COSINE
    budget = "equal-compute" if batch2_long.EQUAL else "published-steps"
    folder = (
        Path("experiments")
        / "released-proportional-decay"
        / f"{name}-{budget}-seed{seed}"
    )
    folder.mkdir(parents=True, exist_ok=True)
    data = batch2.DATA / f"{name}_train.npy"
    n_samples, n = np.load(data, mmap_mode="r").shape
    counts = batch2_long.proportional_counts(name, n, rank)
    weight, spin, sigmas, scale, noise, *_ = batch2.DATASETS[name]
    steps = batch2_long.budget(name, "joint", [n_samples] * len(sigmas), counts)
    config = dict(
        dataset=name,
        seed=seed,
        max_weight=weight,
        spin_sym=spin,
        sigmas=list(sigmas),
        init_scale=scale,
        param_noise=noise,
        S=n_samples,
        R=counts,
        C_joint=rank,
        steps=steps,
        optimizer="Adam",
        learning_rate=batch2.LEARNING_RATE,
        schedule="cosine decay to zero",
        precision=asdict(batch2.RECIPE),
        library="2f77788",
    )
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    note = folder / "NOTE.md"
    note.write_text(f"""# {name}, {budget}, seed {seed}

How does the current joint sampling rank affect the released IQP model?
Train from {data.name} with the published initialization, S={n_samples}, R={counts}
in bandwidth order, split in proportion to nonidentity mass.
Mixed precision, Adam, cosine decay from 0.001 over {steps} steps.
See config.yaml for gates and bandwidths. Load np.load('run.npz')['final_params']
with batch2.generators and evaluate on {name}_test.npy with the pooled test MMD.
Evaluation pending.
""")
    path = folder / "run.npz"
    if not path.exists():
        result = batch2_long.train(name, "joint", seed, folder, joint_rank=rank)
        np.savez(path, **result)
    with np.load(path) as saved:
        theta = saved["final_params"]
        assert len(saved["train_losses"]) == steps and np.isfinite(theta).all()
    if name == "2D_ising":
        test = np.load(batch2.DATA / "2D_ising_test.npy")
        t = exact_mmd.characteristics(test)
        q = exact_mmd.moments(theta, batch2.local_gates(16, weight), 16, spin)
        scores = [
            (
                float(s),
                float(exact_mmd.mmd(q, t, len(test), exact_mmd.weights(s, 16))),
                0.0,
            )
            for s in exact_mmd.TEST_SIGMAS
        ]
    else:
        scores = rescore_pooled.test_mmd_pooled(name, theta)
    rescore_pooled.write_test_mmd(folder / "test_mmd_pooled.csv", scores)
    value = np.mean([row[1] for row in scores])
    note.write_text(
        note.read_text().replace("Evaluation pending.", f"Mean test MMD²: {value:.8g}.")
    )
    print(folder, value, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))
