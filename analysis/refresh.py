"""Verify the paired training and population scores in Appendix A.2."""
from pathlib import Path

import numpy as np
from experiments.precision_study import bench as b

fits = Path(__file__).resolve().parents[1] / "results/observables/refresh"
x = b.states(16)
characters = b.jnp.asarray(1 - 2 * ((x @ b.student("w2", 16).T) % 2))
weights = b.kernel_weights("g4", 16, b.kernel("g4", 16))


@b.jax.jit
def scores(theta, targets):
    amplitudes = b.wht(b.jnp.exp(1j * (theta @ characters.T)), 16) / len(x)
    moments = b.wht(b.jnp.abs(amplitudes) ** 2, 16)
    return (moments[:, None, :] - targets[None, :, :]) ** 2 @ weights


records = []
for dataset in ("ising", "teacher"):
    rows, _, truth = b.problem_data(dataset, 16, np.random.default_rng(16))
    empirical = np.bincount((rows @ (1 << np.arange(16))).astype(int), minlength=len(x)) / len(rows)
    targets = b.wht(b.jnp.asarray([empirical, truth]), 16)
    for seed in range(5):
        name = f"{dataset}-n16-w2-b4-Ck0.25-seed{seed}-fp32-cos-lr0.01"
        for interval in (1, 4, 16, 64, 16000):
            suffix = "" if interval == 1 else f"-refresh{interval}"
            with np.load(fits / f"{name}{suffix}.npz") as fit:
                np.testing.assert_array_equal(fit["curve"][-3:, 0], [14000, 15000, 16000])
                assert int(fit["S"]) == 5000 and int(fit["R"]) == (11 if dataset == "ising" else 51)
                values = np.asarray(scores(fit["kept"][-3:], targets))
                np.testing.assert_allclose(values[:, 1], fit["curve"][-3:, -2], rtol=1e-8)
                means = values.mean(axis=0)
                if interval == 1:
                    reference = means
                records.append((dataset, seed, interval, *means, *(100 * (means / reference - 1))))

saved = np.genfromtxt(fits / "scores.csv", names=True, delimiter=",", dtype=None, encoding="utf-8")
for record, row in zip(records, saved, strict=True):
    assert record[:3] == tuple(row)[:3]
    np.testing.assert_allclose(record[3:], tuple(row)[3:], rtol=1e-7, atol=1e-10)

print(len(records), "of 50 fits checked, including the 10 every-step baselines")
for dataset in ("ising", "teacher"):
    for interval in (4, 16, 64, 16000):
        pairs = [r[-2:] for r in records if r[0] == dataset and r[2] == interval]
        print(dataset, interval, "median change [%], training and population", np.median(pairs, axis=0).round(2))
