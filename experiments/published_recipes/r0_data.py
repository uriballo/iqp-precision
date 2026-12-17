"""The data-only number of masks (2026-11-27, the guideline's start and fallback; derivation in the
paper, Sec. 4): per bandwidth,
    R_0 = E_P[(1 - t_a^2)^2] / E_{a != a'}[(t_{a xor a'} - t_a t_a')^2] - 1,
R* at the fit of an unconstrained model, from the training rows alone. K masks from the bandwidth's mask law (all-zero
masks dropped), the N x K parity matrix X exact over the rows, t its column means, Sigma = X^T X / N - t t^T; the
numerator the mean of (1 - t_k^2)^2, the denominator the mean of Sigma_kl^2 over k != l. Also the sum over
bandwidths (numerators and denominators summed, as one R for the step). REPEATS independent mask draws.

    PYTHONPATH=.:src python -m experiments.published_recipes.r0_data [NAME ...]
"""

import sys

import numpy as np

from experiments.published_recipes.recipe import DATA, DATASETS, mask_probability

K, REPEATS = 512, 5
PILOT = DATA.parent.parent / "precision_pilot" / "data"


def parts(rows, p, rng):
    """(numerator, denominator) of R_0 on K masks of bit probability p."""
    masks = (rng.random((2 * K, rows.shape[1])) < p).astype(np.float32)
    masks = masks[masks.sum(1) > 0][:K]
    X = 1.0 - 2.0 * np.mod(rows @ masks.T, 2.0)
    t = X.mean(0)
    Sigma = X.T @ X / len(rows) - np.outer(t, t)
    off = ~np.eye(len(t), dtype=bool)
    return float(np.mean((1.0 - t**2) ** 2)), float(np.mean(Sigma[off] ** 2))


def report(name, rows, sigmas, seed):
    rng = np.random.default_rng(seed)
    total = []
    for r in range(REPEATS):
        per = [parts(rows, mask_probability(s), rng) for s in sigmas]
        total.append([n / d - 1 for n, d in per] + [sum(n for n, _ in per) / sum(d for _, d in per) - 1])
    total = np.array(total)
    cells = ", ".join(f"sigma {s:.3g}: {np.median(total[:, b]):.4g} ({total[:, b].min():.3g}-{total[:, b].max():.3g})"
                      for b, s in enumerate(sigmas))
    print(f"{name} (N {len(rows)}): step {np.median(total[:, -1]):.4g} ({total[:, -1].min():.3g}-{total[:, -1].max():.3g}); "
          f"{cells}", flush=True)


def main() -> None:
    names = sys.argv[1:] or ["2D_ising", "8_blobs", "dwave", "MNIST", "genomic-805", "scale_free", "curie_weiss"]
    for i, name in enumerate(names):
        if name == "curie_weiss":
            saved = np.load(PILOT / "curie_weiss.npz")
            from iqp_cond.operators import expected_bodyness_sigmas
            sigmas = expected_bodyness_sigmas(16, tuple(saved["expected_weights"]))
            for c, beta in enumerate(saved["train_betas"]):
                report(f"curie_weiss beta {float(beta):.2f}", saved["pools"][c].astype(np.float32), sigmas, 100 + c)
            continue
        rows = np.load(DATA / f"{name}_train.npy").astype(np.float32)
        report(name, rows, DATASETS[name][2], i)


if __name__ == "__main__":
    main()
