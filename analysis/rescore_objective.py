"""R = C against the analytical kernel on the exact training objective L_N (final kept parameters), paired by seed."""
import jax.numpy as jnp
import numpy as np

from analysis import observables as o
from experiments.precision_study import bench
from experiments.precision_study.ansatz_scan_n import law, states, wht


def objective(setting):
    problem, n, name, label = setting.split("-", 3)
    n = int(n[1:])
    spec = "g" + label[1:] if label[0] == "b" and label[1:].isdigit() else label
    rows = bench.problem_data(problem, n, np.random.default_rng(n))[0]
    G, X = jnp.asarray(bench.student(name, n)), jnp.asarray(states(n))
    w = jnp.asarray(bench.kernel_weights(spec, n, bench.kernel(spec, n)))
    t = wht(jnp.asarray(np.bincount((rows @ (1 << np.arange(n))).astype(np.int64), minlength=2**n) / len(rows)), n)
    return lambda th: float(jnp.sum(w * (wht(law(jnp.asarray(th), G, X), n) - t) ** 2))


out = []
for s in sorted(o.settings(r"(.+-n(?:16|20)-.+?)-C-seed\d-fp32\.npz$")):
    if s.split("-", 3)[3].startswith("dmix"):  # dmix kernels are not scored here
        continue
    L = objective(s)
    g = []
    for k in range(5):
        a, b = o.load(f"{s}-C-seed{k}-fp32"), o.load(f"{s}-all-seed{k}-fp32")
        if a is not None and b is not None:
            g.append(L(a["kept"][-1]) / L(b["kept"][-1]) - 1)
    if g:
        out.append((s, np.mean(g)))
        print(f"{s}: {100 * np.mean(g):+.2f}% ({len(g)} seeds)", flush=True)
v = np.array([x for _, x in out])
print(f"SUMMARY {len(v)} settings: median {100 * np.median(v):+.2f}%, 90th pct {100 * np.percentile(v, 90):+.2f}%, "
      f"max {100 * v.max():+.2f}%, >1%: {(v > 0.01).sum()}, >5%: {(v > 0.05).sum()}")
