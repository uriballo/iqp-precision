"""Table I, using the full test set for every arm."""

import numpy as np
import yaml
from analysis.released_models import RUNS, SEEDS, folder, grid_mean
from experiments.published_recipes.cost_model import GATHER_FORMATS, analytic_gather


def resolution(name, sigmas):
    """Average over the same bandwidths used for the reported test score."""
    with np.load(RUNS.parent / f"{name}_distances.npz") as hist:
        train = hist["train"]
        n = int(np.sqrt(train.sum()))
        kernel = np.exp(-np.arange(len(train)) / (2 * sigmas[:, None] ** 2))
        within = (kernel @ train - n) / (n * (n - 1))
        scale = (1 - within.mean()) / n
        if name == "MNIST":
            test = hist["test"]
            m = int(np.sqrt(test.sum()))
            diff = within + (kernel @ test - m) / (m * (m - 1))
            diff -= 2 * (kernel @ hist["cross"]) / (m * n)
            empirical = kernel @ (train / n**2 + test / m**2 - 2 * hist["cross"] / (m * n))
            print("MNIST U-statistic / resolution", diff.mean() / scale)
            print("MNIST empirical MMD² / resolution", empirical.mean() / scale)
        return scale


for name in ("2D_ising", "dwave", "genomic-805", "MNIST", "scale_free"):
    method = "exact" if name == "2D_ising" else "gpu"
    original = np.genfromtxt(
        RUNS.parent / "released_parameters" / f"published_{name}_{method}_pooled.csv",
        delimiter=",",
        names=True,
    )
    reference = [
        grid_mean(folder(name, "format-only", seed) / "test_mmd_pooled.csv")
        for seed in SEEDS
    ]
    released = original["loss"].mean()
    print(
        name,
        "released / resolution",
        released / resolution(name, original["sigma"]),
        "retrained [%]",
        100 * (np.mean(reference) / released - 1),
    )
    for budget in ("equal-compute", "published-steps"):
        paths = [
            RUNS.parent / "proportional" / f"{name}-{budget}-seed{seed}"
            for seed in SEEDS
        ]
        configs = [yaml.safe_load((p / "config.yaml").read_text()) for p in paths]
        (steps,) = {c["steps"] for c in configs}
        counts = configs[0]["R"]
        if budget == "equal-compute":
            baseline = yaml.safe_load(
                (folder(name, "format-only", SEEDS[0]) / "config.yaml").read_text()
            )
            ratio = configs[0]["S"] * sum(counts) / baseline["S_R_per_step"]
            print(
                "steps at published counts",
                baseline["steps"],
                "pairs per step ratio",
                ratio,
            )
            if name != "2D_ising":
                for setting, fmt in (
                    ("published", "fp32"),
                    ("published", "mixed"),
                    ("guideline", "mixed"),
                ):
                    cost = analytic_gather(
                        name,
                        setting,
                        GATHER_FORMATS[fmt],
                        counts=counts if setting == "guideline" else None,
                    )
                    print(
                        setting,
                        fmt,
                        "ops, bit operations, bytes",
                        cost["flops"],
                        cost["bops"],
                        cost["bytes"],
                    )
        scores = [grid_mean(p / "test_mmd_pooled.csv") for p in paths]
        change = 100 * (np.array(scores) / reference - 1)
        print(
            budget,
            steps,
            "mean change [%]",
            change.mean(),
            "SD",
            change.std(ddof=1),
        )
