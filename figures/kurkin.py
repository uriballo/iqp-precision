"""Fig. 6: training on Kurkin et al.'s parity-check data, exact TVD over training, their S = R = 1000 against S = N,
R = C in mixed precision, with a constant step and with the step decayed to zero; squares mark the final TVD of the
published counts with the decay trained to the guideline's compute (the -cos-eq runs).

Reads results/kurkin/kurkin-n{n}-{arm}-seed{1..5}/run.npz (experiments/precision_study/kurkin.py; the -cos arms ran
with COSINE=1). Lines are means over the 5 seeds, bands one standard deviation.

    uv run python figures/kurkin.py [OUT_DIR]
"""

import re
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

import numpy as np

MM = 1 / 25.4
BLUE = "#0072B2"
RUNS = Path(__file__).resolve().parents[1] / "results" / "kurkin"
ARMS = (
    ("theirs", "published counts, constant step size", "0.55", ":"),
    ("theirs-cos", "published counts, decaying step size", "0.35", "-"),
    ("recipe", "guideline, constant step size", BLUE, ":"),
    ("recipe-cos", "guideline, decaying step size", BLUE, "-"),
)
mpl.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "lines.linewidth": 1.3, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.minor.visible": True, "ytick.minor.visible": True, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300,
})


def main(out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(178 * MM, 58 * MM), layout="constrained")
    for ax, n in zip(axes, (12, 14, 16)):
        for arm, label, color, style in ARMS:
            base = arm.split("-")[0]
            files = [f for f in sorted(RUNS.glob(f"kurkin-n{n}-{base}-seed*/run.npz"))
                     if re.fullmatch(rf"kurkin-n{n}-{base}-seed\d+{arm[len(base):]}", f.parent.name)]
            curves = np.array([np.load(f)["curve"] for f in files])
            steps, tvd = curves[0, :, 0], curves[:, :, 1]
            mean, sd = tvd.mean(0), tvd.std(0, ddof=1)
            ax.fill_between(steps, mean - sd, mean + sd, color=color, alpha=0.2, lw=0)
            ax.plot(steps, mean, color=color, ls=style, label=label)
        # equal-compute endpoint of the published counts with the decay (-cos-eq runs, 14k to 36k steps), final step
        ends = [np.load(f)["curve"][-1, 1] for f in sorted(RUNS.glob(f"kurkin-n{n}-theirs-seed*-cos-eq/run.npz"))]
        ax.errorbar(10_400, np.mean(ends), yerr=np.std(ends, ddof=1), fmt="s", ms=3.5, color="0.35", clip_on=False,
                    label="published counts, decaying step size, equal compute (final)")
        ax.set(title=f"{n} qubits", xlabel="step", xlim=(0, 10_000))
        ax.set_xticks([0, 5000, 10_000])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("TVD")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"kurkin.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "figures/out"))
