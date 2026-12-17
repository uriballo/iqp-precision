"""Re-score the eight retrained 16-qubit circuits on the entire test set.

Optionally pass the original released .pkl from XanaduAI/scaling-gqml at
8e5620c. Read its numeric buffer without executing the pickle.
"""

import hashlib
import itertools
import pickletools
import sys
from pathlib import Path

import numpy as np
from analysis.released_models import RUNS, SEEDS, folder
from experiments.published_recipes import exact_mmd as exact


def verify(theta, path):
    q = exact.moments(theta, gates, 16, True)
    values = [exact.mmd(q, target, len(test), w) for w in weights]
    stored = np.genfromtxt(path, delimiter=",", names=True)
    np.testing.assert_allclose(stored["sigma"], exact.TEST_SIGMAS)
    np.testing.assert_allclose(stored["loss"], values, rtol=1e-8)
    print(path.parent.name, np.mean(values))


test = np.load(exact.HERE / "data/2D_ising_test.npy")
target = exact.characteristics(test)
weights = [exact.weights(s, 16) for s in exact.TEST_SIGMAS]
gates = [g for k in range(1, 5) for g in itertools.combinations(range(16), k)]
with np.load(RUNS.parent / "ising_fits.npz") as fits:
    for seed in SEEDS:
        baseline = folder("2D_ising", "format-only", seed)
        guideline = RUNS.parent / "proportional" / f"2D_ising-equal-compute-seed{seed}"
        for run in (baseline, guideline):
            verify(fits[run.name], run / "test_mmd_pooled.csv")

if len(sys.argv) > 1:
    raw = Path(sys.argv[1]).read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "3e163925d1299b35085d193e94bac1e3295ae9c68a952b561abc1866828f1767"
    ):
        raise ValueError("Expected the released Ising parameters at revision 8e5620c")
    (buffer,) = [v for op, v, _ in pickletools.genops(raw) if op.name == "BINBYTES"]
    verify(
        np.frombuffer(buffer, "<f8"),
        RUNS.parent / "released_parameters/published_2D_ising_exact_pooled.csv",
    )
