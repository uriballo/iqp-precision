"""Score the warm number-format N sweep against each dataset's own optimum. With one dataset per N the excess
to the truth carries a cross term 2 e'H delta with the dataset's fit error e, whose sign is set by the dataset; against
the dataset's own optimum it vanishes.

Per (N, dataset) the exact minimiser theta_fit of the empirical objective L_N(theta) = sum_a w_a (mu_a - t_a)^2 (full
kernel, exact moments, the training rows' targets), by Newton from the fp32 runs' mean. Per run: the excess
L_N(theta) - L_N(theta_fit) of the final parameters (the unrounded stored copy, as training keeps them), and the arm's
paired difference to the fp32 run of the same seed and dataset; relative to the data floor L_truth(theta_fit).
Decomposition to the truth (secondary): delta'H delta and 2 e'H delta, H the truth loss's Hessian at the teacher.

    python -m experiments.precision_study.nsweep_score [FOLDER ...]   (default results/formats_datasize/fits)
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.precision_study import bench
from experiments.precision_study.ansatz_scan_n import law, states, teacher, wht

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
n = 16
NAME = re.compile(r"teacher-n16-own-b4-P(?P<arm>[^-]*)-seed(?P<seed>\d+)-(?:D(?P<data>\d+)-)?cos-warm(?:-N(?P<N>\d+))?\.npz")


def main(folders):
    gens, angles = teacher(n, 1)
    G, X = jnp.asarray(gens), jnp.asarray(states(n))
    truth = np.array(law(jnp.asarray(angles), G, X))
    truth /= truth.sum()
    w = bench.kernel_weights("g4", n, bench.kernel("g4", n))
    weights = jnp.asarray(w / w.sum())
    loss = jax.jit(lambda th, t: jnp.sum(weights * (wht(law(th, G, X), n) - t) ** 2))
    grad, hess = jax.jit(jax.grad(loss)), jax.jit(jax.hessian(loss))
    t_truth = wht(jnp.asarray(truth), n)
    H = np.asarray(hess(jnp.asarray(angles), t_truth)) / 2

    runs = defaultdict(dict)  # (N, data) -> {(arm, seed): theta}
    for folder in folders:
        for f in sorted(Path(folder).glob("*.npz")):
            m = NAME.fullmatch(f.name)
            if m:
                d = np.load(f)
                assert bool(d["done"]), f
                key = (int(m["N"] or 5000), int(m["data"] or n))
                runs[key][(m["arm"], int(m["seed"]))] = d["kept"][-1]

    print("arm, N, dataset: paired excess over fp32 against the dataset's optimum (relative to the floor), and to the truth "
          "split into delta'H delta + cross")
    for (N, data), group in sorted(runs.items()):
        bench.N_ROWS = N
        rows = bench.problem_data("teacher", n, np.random.default_rng(data))[0]
        t = wht(jnp.asarray(np.bincount((rows @ (1 << np.arange(n))).astype(np.int64), minlength=2**n) / N), n)
        fit = np.mean([th for (arm, _), th in group.items() if arm == ""], 0)
        for _ in range(8):
            fit = fit - np.linalg.solve(np.asarray(hess(jnp.asarray(fit), t)), np.asarray(grad(jnp.asarray(fit), t)))
        floor, base = float(loss(jnp.asarray(fit), t_truth)), float(loss(jnp.asarray(fit), t))
        excess = {k: float(loss(jnp.asarray(th), t)) - base for k, th in group.items()}
        print(f"N {N:>7}, dataset {data}: floor {floor:.3e}, fp32 excess over the optimum "
              f"{np.mean([v for (arm, _), v in excess.items() if arm == '']):.1e}")
        for arm in sorted({a for a, _ in group} - {""}):
            seeds = [s for a, s in group if a == arm and ("", s) in group]
            diff = np.array([excess[(arm, s)] - excess[("", s)] for s in seeds])
            delta = [group[(arm, s)] - group[("", s)] for s in seeds]
            e = [group[("", s)] - angles for s in seeds]
            quad = np.mean([d @ H @ d for d in delta])
            cross = np.mean([2 * a @ H @ d for a, d in zip(e, delta)])
            se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
            print(f"  {arm:32s} {diff.mean():+.2e} +- {se:.1e} ({100 * diff.mean() / floor:+6.2f}% of the floor), "
                  f"truth: quad {quad:.2e} cross {cross:+.2e}  [{len(diff)} seeds]")


if __name__ == "__main__":
    main([HERE / f for f in (sys.argv[1:] or ["../../results/formats_datasize/fits"])])
