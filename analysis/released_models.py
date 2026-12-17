"""Earlier allocation experiments. Use python -m analysis.proportional for the paper.

Table V and the numbers of Sec. 5.5: the released models of Armengol et al. retrained with the step decayed to zero,
and the conditional Curie-Weiss model. released_table() prints the change columns of Table V from the pooled scores
(test_mmd_pooled.csv); the self-distance column comes from experiments/published_recipes/rescore_pooled.py.

Test MMD: the mean over the evaluation's bandwidth grid (their calc_mmd_loss.py grid), from test_mmd.csv for the large
models and from the exact evaluation (exact_eval.csv, objective "test", last checkpoint) for the 16-qubit models. The
released column is our evaluation of the released parameters on the same grid (results/released/released_parameters).
Arms: format-only is S = R = 1000 per bandwidth, s-only S = N with R = 1000, guideline S = N with R = ceil(C). Every arm
runs in mixed precision.

    uv run python analysis/released_models.py
"""

import csv
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1] / "results"
RUNS = ROOT / "released" / "runs"
RELEASED = {"2D_ising": "reproduce_2D_ising.csv", "8_blobs": "reproduce_8_blobs.csv", "dwave": "published_dwave_gpu.csv",
            "genomic-805": "published_genomic-805_gpu.csv"}
ARMS = ("format-only", "s-only", "guideline")
SEEDS = (666, 1, 2, 3)


def grid_mean(path):
    return float(np.genfromtxt(path, delimiter=",", names=True)["loss"].mean())


def exact_test(path, step=None):
    rows = [r for r in csv.DictReader(path.open()) if r["objective"] == "test"]
    step = step or max(int(r["step"]) for r in rows)
    return float(np.mean([float(r["mmd"]) for r in rows if int(r["step"]) == step]))


def folder(name, arm, seed):
    return RUNS / f"{name}-{arm}-seed{seed}-long-cos{'-eq' if name in ('2D_ising', '8_blobs') else ''}"


def score(name, arm, seed):
    f = folder(name, arm, seed)
    return exact_test(f / "exact_eval.csv") if (f / "exact_eval.csv").exists() else grid_mean(f / "test_mmd.csv")


def compute(name, arm, seed):
    c = yaml.safe_load((folder(name, arm, seed) / "config.yaml").read_text())
    steps = c.get("steps") or c.get("steps_run")
    return c["S_R_per_step"] * steps, c


def released_table():
    """Table V: decay (S = R = 1000 decayed, against the released parameters) and the guideline (S = N, R = C_joint)
    against S = R = 1000 at the published steps and at equal compute, mean over paired seeds with its standard error.
    The 16-qubit Ising model is scored exactly (exact_eval.csv), the large models on the pooled test set."""
    def pm(x):
        return f"{x.mean():+.1f} +- {x.std(ddof=1) / np.sqrt(len(x)):.1f}%"
    f = np.array([score("2D_ising", "format-only", s) for s in SEEDS])
    g = np.array([score("2D_ising", "guideline", s) for s in SEEDS])
    released = grid_mean(ROOT / "released" / "released_parameters" / RELEASED["2D_ising"])
    print(f"  2D_ising: decay {100 * (f.mean() / released - 1):+.1f}%, guideline at equal compute {pm(100 * (g / f - 1))}")
    for name in ("dwave", "genomic-805", "MNIST", "scale_free"):
        def pooled(arm, suffix):
            return np.array([grid_mean(RUNS / f"{name}-{arm}-seed{s}-{suffix}" / "test_mmd_pooled.csv") for s in SEEDS])
        released = grid_mean(ROOT / "released" / "released_parameters" / f"published_{name}_gpu_pooled.csv")
        f, j = pooled("format-only", "long-cos"), pooled("joint", "long-cos")
        e = pooled("joint", "long-cos-eq-fewer") if name != "dwave" else j
        print(f"  {name}: decay {100 * (f.mean() / released - 1):+.1f}%, guideline at published steps "
              f"{pm(100 * (j / f - 1))}, at equal compute {pm(100 * (e / f - 1))}")


def table():
    print("model        released    " + "  ".join(f"{a:>12}" for a in ARMS) + "   compute s-only, guideline   C")
    for name, ref in RELEASED.items():
        released = grid_mean(ROOT / "released" / "released_parameters" / ref)
        changes, costs = [], {}
        for arm in ARMS:
            vals = [score(name, arm, s) for s in SEEDS]
            changes.append(100 * (np.mean(vals) / released - 1))
            costs[arm] = np.mean([compute(name, arm, s)[0] for s in SEEDS])
        C = [round(c) for c in compute(name, "guideline", 666)[1]["C"]]
        print(f"{name:12} {released:.3e}  " + "  ".join(f"{c:+11.1f}%" for c in changes)
              + f"   {costs['s-only'] / costs['format-only']:.1f}x, {costs['guideline'] / costs['format-only']:.1f}x   {C}")


def comparisons():
    for name in RELEASED:
        g = np.array([score(name, "guideline", s) for s in SEEDS])
        f = np.array([score(name, "format-only", s) for s in SEEDS])
        s_ = np.array([score(name, "s-only", s) for s in SEEDS])
        print(f"  {name}: guideline against S = R = 1000 per seed {np.round(100 * (g / f - 1), 1)}%; "
              f"S = N, R = 1000 against guideline {100 * (s_.mean() / g.mean() - 1):+.1f}%")
    # 16-qubit Ising: compute at which S = N, R = 1000 first reaches the guideline's final test MMD (seed means)
    def curve(arm):
        per = compute("2D_ising", arm, 666)[1]["S_R_per_step"]
        steps = sorted({int(r["step"]) for r in csv.DictReader((folder("2D_ising", arm, 666) / "exact_eval.csv").open())
                        if r["objective"] == "test"})
        y = np.mean([[exact_test(folder("2D_ising", arm, s) / "exact_eval.csv", t) for t in steps] for s in SEEDS], 0)
        return np.array(steps) * per, y
    xg, yg = curve("guideline")
    xs, ys = curve("s-only")
    reach = xs[np.argmax(ys <= yg[-1])] if (ys <= yg[-1]).any() else np.nan
    print(f"  2D_ising: S = N, R = 1000 reaches the guideline's final test MMD at {reach / xg[-1]:.1f}x its compute")


def guideline_counts():
    """S = 1000 against N, and R = 1000 against C per bandwidth, over the released models with a guideline config."""
    for f in sorted((ROOT / "released" / "guideline_configs").glob("*.yaml")):
        c = yaml.safe_load(f.read_text())
        print(f"  {f.stem}: S = N = {c['S'][0]}, 1000 / N = {1000 / c['S'][0]:.2f}; C = {[round(x) for x in c['C']]}, "
              f"1000 / C from {1000 / max(c['C']):.2f} to {1000 / min(c['C']):.0f}")


def equal_compute():
    """Joint arm (R = ceil(C_joint) at every bandwidth) against S = R = 1000 with the same decay, paired by seed: at the
    published steps (-long-cos) and at equal cumulative S R with fewer steps (-long-cos-eq-fewer)."""
    for name, suffixes in (("dwave", ("long-cos",)), ("genomic-805", ("long-cos", "long-cos-eq-fewer")),
                           ("MNIST", ("long-cos", "long-cos-eq-fewer")), ("scale_free", ("long-cos", "long-cos-eq-fewer"))):
        f = np.array([grid_mean(RUNS / f"{name}-format-only-seed{s}-long-cos" / "test_mmd.csv") for s in SEEDS])
        for suffix in suffixes:
            g = np.array([grid_mean(RUNS / f"{name}-joint-seed{s}-{suffix}" / "test_mmd.csv") for s in SEEDS])
            r = 100 * (g / f - 1)
            print(f"  {name} joint -{suffix}: {r.mean():+.2f} +- {r.std(ddof=1) / np.sqrt(len(r)):.2f}% (paired mean, SE)")


if __name__ == "__main__":
    print("Table V:")
    released_table()
    table()
    comparisons()
    print("Guideline counts:")
    guideline_counts()
    print("Equal compute:")
    equal_compute()
