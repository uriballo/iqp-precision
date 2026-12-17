"""Split the joint rank proportionally for the two 20-qubit targets."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.precision_study import bench, hamming, hopfield
from experiments.precision_study.step_noise_jax import _weighted


def exact_score(theta, gens, weights, truth):
    n = gens.shape[1]
    indices = (gens @ (1 << np.arange(n))).astype(int)
    phase = bench.wht(jnp.zeros(2**n).at[indices].set(theta), n)
    law = abs(bench.wht(jnp.exp(1j * phase), n) / 2**n) ** 2
    diff = bench.wht(law - truth, n)
    return float(weights @ diff**2)


def score(path):
    with np.load(path) as saved:
        return exact_score(
            saved["theta"], saved["gens"], saved["weights"], saved["truth"]
        )


def main(problem):
    source = (
        Path(__file__).resolve().parents[2] / "results" / "tolotti" / f"{problem}.npz"
    )
    with np.load(source) as saved:
        spec, lr = str(saved["spec"]), float(saved["lr"])
        initial, expected = saved["initial"], float(saved["initial_mmd2"])
    data = {"hopfield": hopfield, "hamming": hamming}[problem]
    rows = data.sample(20, 1000, np.random.default_rng(20))
    truth = data.law(20)
    gens = bench.student("w2", 20)
    weights = bench.kernel_weights(spec, 20, bench.kernel(spec, 20))
    rank = bench.gram_constant(rows, weights)
    probs = bench.widths(spec, 20) / 20
    masses = 1 - (1 - probs) ** 20
    shares = masses / masses.sum()
    counts = np.ceil(shares * np.ceil(rank)).astype(int)
    w = jnp.asarray(np.repeat(shares / counts, counts), jnp.float32)
    generators = jnp.asarray(gens, jnp.float32)
    train = jnp.asarray(rows, jnp.float32)
    opt = optax.adam(
        optax.join_schedules(
            [optax.constant_schedule(lr), optax.cosine_decay_schedule(lr, 1280)], [3840]
        )
    )

    @jax.jit
    def step(theta, state, key, masks):
        z = jax.random.bernoulli(key, 0.5, (1000, 20)).astype(jnp.float32)
        t = (1 - 2 * jnp.mod(train @ masks.T, 2)).mean(0)
        g = _weighted(theta.astype(jnp.float32), generators, masks, w, z, t)
        updates, state = opt.update(g.astype(jnp.float64), state, theta)
        return optax.apply_updates(theta, updates), state

    out = Path("experiments") / f"{problem}-20-qubits-proportional-decay"
    out.mkdir(exist_ok=True)
    config = dict(
        rows=rows,
        truth=truth,
        gens=gens,
        weights=weights,
        C=rank,
        R=counts,
        S=1000,
        lr=lr,
        spec=spec,
        data_seed=20,
        initial=initial,
    )
    np.savez(out / "initial.npz", theta=initial, **config)
    np.testing.assert_allclose(score(out / "initial.npz"), expected, rtol=1e-6)
    print(problem, rank, counts, expected, flush=True)
    note = out / "README.md"
    note.write_text(f"""# {problem}, 20 qubits

Does splitting the joint sampling rank proportionally preserve the fit?
Complete 2-local IQP, fp32 products, fp64 parameters, 1000 rows (data seed 20),
1000 reference samples, {counts.tolist()} observables in bandwidth order ({spec}).
Adam, {lr} for 3840 steps then cosine to zero over 1280 steps.
Run seeds 0 through 4. Initial parameters from results/tolotti/{source.name}.
Each NPZ contains theta, generators, rows, exact target law and kernel weights.
Use experiments.precision_study.tolotti.score(path) for exact squared MMD.
Final scores appear below as runs complete. Missing seeds are pending.

""")
    for seed in range(5):
        theta = jnp.asarray(initial)
        state = opt.init(theta)
        key = jax.random.PRNGKey(seed)
        rng = np.random.default_rng([seed, 7])
        for i in range(5120):
            masks = []
            for p, count in zip(probs, counts, strict=True):
                draws = rng.random((count, 20)) < p
                while (empty := ~draws.any(axis=1)).any():
                    draws[empty] = rng.random((empty.sum(), 20)) < p
                masks.append(draws)
            key, sub = jax.random.split(key)
            theta, state = step(
                theta, state, sub, jnp.asarray(np.vstack(masks), jnp.float32)
            )
            if i in (0, 999, 3999):
                print(seed, i + 1, float(jnp.linalg.norm(theta)), flush=True)
        path = out / f"seed-{seed}.npz"
        np.savez(path, theta=theta, seed=seed, steps=5120, **config)
        result = score(path)
        print(path, result, flush=True)
        with note.open("a") as f:
            f.write(f"- Seed {seed} scored {result:.8g}\n")


if __name__ == "__main__":
    main(sys.argv[1])
