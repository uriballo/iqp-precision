"""Rescore the archived positive-phase conditional runs without retraining.

Only even masks containing the root have imaginary amplitude ratios. Negating
the phase negates those estimates, leaving their distinct-pair squares intact.
"""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.precision_study import cond_cw_scaling as cw

ROOT = Path(__file__).resolve().parents[1]
FITS = ROOT / "experiments/condcw_scaling_recovered"
OUT = ROOT / "results/condcw_scaling_corrected"


def corrected_means(theta, generators, masks, angle, seed):
    """Mean parity for each saved model and affected mask on the original draws."""
    encoder = cw.ParityEncoder(jnp.asarray([angle]), generators.shape[1])
    z = encoder.sample(jax.random.PRNGKey(seed), 4096)
    ratios = np.asarray(encoder.amplitude_ratios(z, jnp.asarray(masks))[0].imag)
    samples = np.asarray(z[0], dtype=np.float32)
    means = []
    for mask, ratio in zip(masks, ratios.T):
        # Only generators intersecting this mask an odd number of times contribute.
        active = np.flatnonzero(generators[:, mask.astype(bool)].sum(1) % 2)
        signs = np.stack([1 - 2 * (samples[:, generators[i]].sum(1) % 2) for i in active], axis=1)
        phases = signs @ (-2 * theta[:, active].T)
        means.append((-ratio[:, None] * np.sin(phases)).mean(0))
    return np.stack(means, axis=1)


def rescore(n):
    paths = sorted(FITS.glob(f"condcw-n{n}-*.npz"))
    rows = [json.loads((ROOT / "results/condcw_scaling" / (p.stem + ".json")).read_text()) for p in paths]
    theta = np.stack([np.load(p)["final_params"] for p in paths]).astype(np.float32)
    generators = cw.rectangular_lattice_gens(n).astype(bool)
    dev = np.array([row["mmd_dev"] for row in rows])
    m2 = np.array([row["m2_est"] for row in rows])

    rng = np.random.default_rng(424242 + n)
    banks = [cw.sample_masks_cpu(rng, 4096, n, b) for b in cw.BODY_TARGETS]
    masks = np.concatenate(banks)
    affected = masks[(masks[:, -1] == 1) & (masks.sum(1) % 2 == 0)]
    weights = affected.sum(1).astype(int)
    for i, angle in enumerate(cw.schedule_s1(cw.DEV_BETAS, n)):
        target = cw.curie_weiss.moments(n, cw.DEV_BETAS[i], max_weight=int(weights.max()))
        means = corrected_means(theta, generators, affected, angle, 900_000 + n + i)
        dev[:, i] -= 4 * (means @ target[weights]) / len(masks)

    rng = np.random.default_rng(777_000 + n)
    for bank in range(5):
        pairs = np.array([rng.choice(n, 2, replace=False) for _ in range(256)])
        pairs = pairs[(pairs == n - 1).any(1)]
        if not len(pairs):
            continue
        masks = np.zeros((len(pairs), n), dtype=np.float32)
        np.put_along_axis(masks, pairs, 1, axis=1)
        for i, angle in enumerate(cw.schedule_s1(cw.DENSE_BETAS, n)):
            means = corrected_means(theta, generators, masks, angle, 800_000 + 100 * i + bank)
            m2[:, i] += 2 * (n - 1) / n * means.sum(1) / (5 * 256)

    if n == 64:
        G = jnp.asarray(generators, dtype=jnp.float32)
        full = cw.eval_truth_mmd(theta[0], G, cw.DEV_BETAS, n, banks)
        dense, _ = cw.eval_m2_dense(theta[0], G, n)
        print("Full evaluation max differences", abs(full - dev[0]).max(), abs(dense - m2[0]).max())
        np.testing.assert_allclose(full, dev[0], atol=1e-7)
        np.testing.assert_allclose(dense, m2[0], atol=1e-7)

    away = (cw.DENSE_BETAS <= 0.5) | (cw.DENSE_BETAS >= 1.5)
    for row, scores, est in zip(rows, dev, m2):
        error = abs(est - row["m2_exact"])
        row.update(mmd_dev=scores.tolist(), mmd_dev_mean=float(scores.mean()),
                   objective=cw.r_gamma(scores, cw.DEV_BETAS), m2_est=est.tolist(),
                   m2_away_max=float(error[away].max()), m2_all_max=float(error.max()),
                   m2_crit_err=float(error[cw.DENSE_BETAS == 1].item()))
        (OUT / (row["tag"] + ".json")).write_text(json.dumps(row, indent=2) + "\n")
    print(n, len(paths), "models rescored")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for size in cw.RECT_SHAPES:
        rescore(size)
