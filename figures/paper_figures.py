"""Build the manuscript figures from the saved runs.

Use python figures/paper_figures.py [OUT_DIR] from the study root.
"""

from __future__ import annotations

import csv
import sys
import subprocess
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle

# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------
MM = 1 / 25.4
COL = 81.8 * MM
TEXT = 170.6 * MM

BLUE_DARK = "#08519c"
GREEN = "#009E73"
ORANGE = "#E69F00"

for fname in ("lmsans10-regular.otf", "lmsans10-oblique.otf", "lmsans10-bold.otf", "lmsans8-regular.otf",
              "lmroman10-italic.otf"):
    try:
        p = subprocess.run(["kpsewhich", fname], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        break
    if p:
        font_manager.fontManager.addfont(p)

mpl.rcParams.update({
    "font.family": "Latin Modern Sans",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Latin Modern Sans",
    "mathtext.it": "Latin Modern Roman:style=italic",
    "mathtext.bf": "Latin Modern Sans:bold",
    "mathtext.fallback": "stixsans",
    "axes.formatter.use_mathtext": True,
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "axes.titlepad": 3,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "errorbar.capsize": 1.5,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "observables"
DECAY = ROOT / "results" / "cosine"
sys.path.insert(0, str(ROOT))
from analysis.decay_formats import MIXED, VALIDATION_PANELS, comparisons, runs  # noqa: E402
OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures" / "out"


def _save(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Observable multiples of C shared by the counts figure
# ---------------------------------------------------------------------------
MULTS = [("Ck0.125", 0.125), ("Ck0.25", 0.25), ("Ck0.5", 0.5), ("C", 1.0), ("Ck2", 2.0), ("Ck4", 4.0), ("Ck8", 8.0)]


# ---------------------------------------------------------------------------
# Per-operation format verdicts (Fig. 6)
# ---------------------------------------------------------------------------
def make_formats_results() -> None:
    """Worst paired verdict over the datasets and sizes in each panel. The 16-bit columns of the four jointly rounded
    operations are one test each, drawn as one merged cell."""
    ops1 = comparisons("fig4_t", "fig4_r", "fig6_t")
    panels = [
        ("(a) Gaussian", ["ising-n16-w2-b4", "ising-n16-w2-b4-N50000",
                          "teacher-n16-w2-b4", "teacher-n16-w2-b4-T32000-N50000"]),
        ("(b) Random", ["ising-n16-w2-rmix3", "teacher-n16-w2-rmix3"]),
        ("(c) Convolutional", ["ising-n16-w2-conv", "teacher-n16-w2-conv"]),
    ]
    rank = {"pass": 0, "unresolved": 1, "fail": 2}
    inv_rank = {0: "pass", 1: "unresolved", 2: "fail"}
    joint = [["Pbase.bf16", "Fbf16"], ["Ffp16"]]  # forward input, phase differences, cosines and backward input together
    rows = [  # the first four rows share the joint 16-bit tests
        ("forward input", ["Pgemm_inputs.nvfp4"], ["Pgemm_inputs.fp6_e2m3"], ["Pgemm_inputs.fp8_e4m3"]),
        ("phase differences", ["Pphases.fp4_e2m1"], ["Pphases.fp6_e2m3"], ["Pphases.fp8_e4m3"]),
        ("cosines", ["Pcosines.fp4_e2m1"], ["Pcosines.fp6_e2m3"], ["Pcosines.fp8_e4m3"]),
        ("backward input", ["Pphase_gradient.nvfp4"], ["Pphase_gradient.fp6_e2m3"],
         ["Pphase_gradient.fp8_e4m3", "Pphase_gradient.fp8_e5m2"]),
        ("statistics", ["Pstatistics.fp4_e2m1"], ["Pstatistics.fp6_e2m3"], ["Pstatistics.fp8_e4m3"],
         ["Pstatistics.bf16"], ["Pstatistics.fp16"]),
        ("stored parameters", [], [], [], ["Pstored.bf16"], ["Pstored.fp16"]),
    ]
    cols = ["NVFP4", "fp6", "fp8", "bf16", "fp16"]
    plain_fp4 = {"phase differences", "cosines", "statistics"}  # NVFP4 applies only to matrix-product inputs
    cell_style = {  # colour-blind-safe: blue pass, vermilion fail, grey unresolved
        "pass": ("#d4e6f5", "#08519c", "pass"),
        "unresolved": ("#e6e6e6", "0.25", "?"),
        "fail": ("#f8cfbd", "#a63603", "fail"),
        "na": ("#f6f6f6", "0.45", "–"),
    }
    nrows, ncols = len(rows), len(cols)
    fig, axes = plt.subplots(1, 3, figsize=(TEXT, 52 * MM), layout="constrained")
    for k, (ax, (title, cases)) in enumerate(zip(axes, panels)):
        def worst(arms):
            found = [rank[ops1[c][a][2]] for c in cases for a in arms if a in ops1.get(c, {})]
            return inv_rank[max(found)] if found else "na"

        def cell(c, y, height, arms, dagger=False, joint_cell=False):
            bg, fg, sym = cell_style[worst(arms)]
            ax.add_patch(Rectangle((c, y), 1, height, facecolor=bg, edgecolor="white", lw=1.2))
            label = f"{sym}\n(joint)" if joint_cell else sym + ("$^\\dagger$" if dagger else "")
            ax.text(c + 0.5, y + height / 2, label, ha="center", va="center",
                    color=fg, fontsize=8.5 if sym == "?" else 8.0, linespacing=1.15)

        for r, (rlabel, *col_arms) in enumerate(rows):
            for c, arms in enumerate(col_arms):
                cell(c, nrows - 1 - r, 1, arms, c == 0 and rlabel in plain_fp4)
        for c, arms in zip((3, 4), joint):
            cell(c, nrows - 4, 4, arms, joint_cell=True)
        ax.set_xlim(0, ncols)
        ax.set_ylim(0, nrows)
        ax.set_xticks(np.arange(ncols) + 0.5)
        ax.set_xticklabels(cols, fontsize=8.2)
        ax.set_yticks(np.arange(nrows) + 0.5)
        ax.set_yticklabels([r[0] for r in reversed(rows)] if k == 0 else [], fontsize=8.2)
        ax.tick_params(length=0)
        ax.set_title(title)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.supxlabel(r"? unresolved        – not tested        $\dagger$ fp4 (E2M1) instead of NVFP4", fontsize=8, color="black")
    _save(fig, "formats_results")


# ---------------------------------------------------------------------------
# Mixed precision on every benchmark and through training
# ---------------------------------------------------------------------------
FP8 = "Pgemm_inputs.fp8_e4m3"
FP16 = "Pbase.fp16+ratios.bf16+phase_gradient.nvfp4"
FP16_PANELS = ("fig6_g", "fig6_t", "fig6_v", "fp16_g", "fp16_t", "fp16L_t", "fp16L_v")
SKY = "#56B4E9"


def _pairs(mode, cells):
    """{tag: (fp32 final MMD^2, mode's final MMD^2)} over the paired initializations."""
    out = {}
    for tag, modes in cells.items():
        if mode in modes and "P" in modes:
            seeds = sorted(set(modes[mode]) & set(modes["P"]))
            out[tag] = np.array([modes["P"][k] for k in seeds]), np.array([modes[mode][k] for k in seeds])
    return out


def make_formats_validation() -> None:
    """Final MMD^2 of mixed precision against its paired fp32 run, every pair of every validation setting."""
    mixed, fp16 = _pairs(MIXED, runs(*VALIDATION_PANELS)), _pairs(FP16, runs(*FP16_PANELS))
    qubits = lambda tag: int(tag.split("-")[1][1:])
    sizes = sorted({qubits(tag) for tag in mixed})
    colours = {n: plt.get_cmap("cividis")(0.9 * k / (len(sizes) - 1)) for k, n in enumerate(sizes)}
    lo, hi = 4e-6, 1e-1
    fig, ax = plt.subplots(figsize=(COL, COL), layout="constrained")
    xx = np.array([lo, hi])
    ax.fill_between(xx, 0.95 * xx, 1.05 * xx, color="0.8", lw=0, zorder=1)
    ax.plot(xx, xx, color="0.45", lw=0.5, zorder=2)
    for tag in sorted(mixed, key=qubits, reverse=True):
        ax.plot(*mixed[tag], "o", ms=2.7, mew=0.25, mec="white", color=colours[qubits(tag)], alpha=0.9, zorder=3)
    for x, y in fp16.values():
        ax.plot(x, y, "s", ms=5.0, mfc="none", mec="k", mew=0.6, zorder=4)
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
    ax.set_xlabel("Final MMD$^2$ in fp32")
    ax.set_ylabel("Final MMD$^2$ in mixed precision")
    ax.text(0.04, 0.95, "above the line:\nworse than fp32", transform=ax.transAxes, va="top", fontsize=6.5,
            color="0.35", linespacing=1.15)
    marker = lambda **m: plt.Line2D([], [], lw=0, **m)
    legend = ax.legend([marker(marker="o", ms=3.2, mew=0, color=c) for c in colours.values()], sizes,
                       title="Qubits", title_fontsize=6.5, fontsize=6.3, handletextpad=0.2, labelspacing=0.25,
                       borderaxespad=0.4, loc="lower right")
    ax.add_artist(legend)
    ax.legend([marker(marker="o", ms=3.2, mew=0, color="0.5"), marker(marker="s", ms=5.0, mfc="none", mec="k", mew=0.6)],
              ["bf16 forward", "fp16 forward"], loc="lower right", bbox_to_anchor=(0.74, 0.0), fontsize=6.3,
              handletextpad=0.2, borderaxespad=0.4)
    _save(fig, "formats_validation")


CURVES = [  # title, folder per arm, file pattern
    ("(a) Teacher, 16 qubits", {"P": "fig6_t", FP8: "fig6_t", MIXED: "fig6_t", FP16: "fp16_t"},
     "teacher-n16-w2-b4-{mode}-seed{seed}-cos.npz"),
    ("(b) Ising lattice, 64 qubits", {"P": "fig6_t", FP8: "fig6_t", MIXED: "fig6_t"},
     "lattice-n64-w2-b4-{mode}-seed{seed}-cos.npz"),
    ("(c) Curie–Weiss, 256 qubits", {"P": "fig6_g", FP8: "fig6_g", MIXED: "fig6_g", FP16: "fp16_g"},
     "curieweiss-n256-w2-b4-{mode}-seed{seed}-cos-beta1.3.npz"),
]
CURVE_STYLES = {  # mode: (legend label, line style)
    "P": ("fp32", dict(color=SKY, lw=3.2, zorder=2, solid_capstyle="round")),
    FP8: ("fp8 forward input alone", dict(color="0.45", lw=1.1, zorder=3)),
    MIXED: ("mixed precision, bf16 forward", dict(color=ORANGE, lw=1.1, ls=(0, (4, 2)), zorder=4)),
    FP16: ("mixed precision, fp16 forward", dict(color="k", lw=0.9, zorder=5)),
}


def make_formats_curves() -> None:
    """MMD^2 against training step for four settings: median over five initializations, band from the lowest to the
    highest for fp32 and fp8. The exact (or to-the-truth) MMD^2 where the run has it, else the held-out one."""
    fig, axes = plt.subplots(1, 3, figsize=(TEXT, 0.33 * TEXT), layout="constrained")
    for ax, (title, folders, pattern) in zip(axes, CURVES):
        for mode, folder in folders.items():
            curves = [np.load(DECAY / folder / pattern.format(mode=mode, seed=seed))["curve"] for seed in range(5)]
            steps = curves[0][:, 0]
            values = np.array([c[:, 4 if c.shape[1] > 4 else 1] for c in curves])
            style = CURVE_STYLES[mode][1]
            if mode in ("P", FP8):
                ax.fill_between(steps, values.min(0), values.max(0), color=style["color"], alpha=0.22, lw=0, zorder=1)
            ax.plot(steps, np.median(values, 0), **style)
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlim(0, 16000)
        ax.set_xticks([0, 8000, 16000], ["0", "8,000", "16,000"])
        ax.set_title(title, fontsize=7.4)
        ax.set_xlabel("Training step")
        ax.tick_params(axis="y", labelsize=6.5)
    axes[0].set_ylabel("MMD$^2$")
    handles = [plt.Line2D([], [], **{k: v for k, v in style.items() if k != "zorder"})
               for _, style in CURVE_STYLES.values()]
    fig.legend(handles, [label for label, _ in CURVE_STYLES.values()], loc="outside lower center", ncols=4,
               fontsize=6.8, handlelength=2.2, columnspacing=1.6)
    _save(fig, "formats_curves")


TIMING = ROOT / "results" / "gpu_time_to_loss"


def _time_runs(gpu: str, size: str = "ising1024", min_final_step: int = 4000,
               seeds: tuple[int, ...] | None = None) -> dict[str, dict[str, np.ndarray]]:
    """Median cosine-schedule trajectory across complete seeds (optionally only `seeds`) on one GPU and size."""
    by_p: dict[str, dict[int, list[tuple[int, float, float, float]]]] = {}
    with open(TIMING / f"results_{gpu}_{size}.csv") as f:
        for r in csv.DictReader(f):
            if r["schedule"] != "cosine" or r["backend"].startswith("emulated"):
                continue
            if seeds is not None and int(r["seed"]) not in seeds:
                continue
            by_p.setdefault(r["precision"], {}).setdefault(int(r["seed"]), []).append(
                (int(r["step"]), float(r["elapsed_train_s"]), float(r["test_mmd2"]), float(r["step_ms_median"]))
            )
    out = {}
    for prec, runs in by_p.items():
        complete = [sorted(v) for v in runs.values() if max(x[0] for x in v) >= min_final_step]
        if not complete:
            continue
        arr = np.array(complete)
        steps = arr[0, :, 0]
        keep = steps > 0
        out[prec] = {
            "step": steps[keep],
            "time": np.median(arr[:, keep, 1], axis=0),
            "loss": np.median(arr[:, keep, 2], axis=0),
            "ms": float(np.median(arr[:, -1, 3])),
        }
    return out


def make_time_to_loss() -> None:
    """Fig. 7: (a) 1024-qubit time-to-loss on B300, (b) step time of fp32 and the recipe per GPU and size."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT, 0.39 * TEXT), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.0, 1.12]})
    fig.get_layout_engine().set(wspace=0.04)
    grey = "0.35"

    # B300 has one complete fp32 cosine run (seed 0), so (a) shows that paired seed for both formats.
    d = _time_runs("gb300", "ising1024", 4000, seeds=(0,))
    for key, st in [("fp32", dict(color=grey, ls="--", lw=1.5)), ("fp16_nvfp4", dict(color=GREEN, lw=1.7))]:
        t, y = d[key]["time"] / 60, d[key]["loss"] * 1e3
        ax_a.plot(t, y, zorder=4, **st)
        ax_a.plot(t[-1], y[-1], "o", ms=3.8, color=st["color"], zorder=5)
        ax_a.annotate(f"{t[-1]:.0f} min", (t[-1], y[-1]), xytext=(0, -5), textcoords="offset points",
                      ha="center", va="top", fontsize=8.2, color=st["color"])
    speedup = d["fp32"]["time"][-1] / d["fp16_nvfp4"]["time"][-1]
    ax_a.text(0.55, 0.66, f"{speedup:.1f}× faster", transform=ax_a.transAxes,
              ha="center", va="center", fontsize=11, fontweight="bold", color=GREEN)
    ax_a.set_yscale("log")
    ax_a.set_xlim(0, 47.5)
    ax_a.set_ylim(0.95, 9)
    ax_a.set_yticks([1.5, 2, 3, 5, 8], ["1.5", "2", "3", "5", "8"])
    ax_a.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_a.tick_params(labelsize=8)
    ax_a.set_xlabel("Training wall-clock time [min]")
    ax_a.set_ylabel(r"Held-out test $\mathrm{MMD}^2$ [$10^{-3}$]")
    ax_a.set_title("(a) 1024-qubit Ising on NVIDIA B300", pad=6)
    ax_a.grid(axis="y", color="0.90", lw=0.5, zorder=0)

    gpus = [("h100", "NVIDIA H100"), ("rtxpro6000", "NVIDIA\nRTX PRO 6000"), ("gb200", "NVIDIA B200"), ("gb300", "NVIDIA B300")]
    sizes = [("ising256", 16000, "256 qubits"), ("ising1024", 4000, "1024 qubits")]
    centres = {}
    for row, (g, _) in enumerate(gpus[::-1]):
        recipe, marker = ("fp16_fp8", "D") if g == "h100" else ("fp16_nvfp4", "o")  # H100 has no native NVFP4
        for size, steps, _ in sizes:
            runs = _time_runs(g, size, steps)
            fp32, rec = runs["fp32"]["ms"], runs[recipe]["ms"]
            mid = np.sqrt(fp32 * rec)
            centres.setdefault(size, []).append(mid)
            ax_b.plot([rec, fp32], [row, row], color="0.75", lw=1.0, zorder=1)
            ax_b.plot(fp32, row, "o", ms=4.6, color=grey, zorder=3)
            ax_b.plot(rec, row, marker, ms=4.6 if marker == "o" else 4.0, color=GREEN, zorder=3)
            big = size == "ising1024"
            ax_b.text(mid, row + 0.14, f"{fp32 / rec:.1f}×", ha="center", va="bottom", fontsize=8,
                      fontweight="bold" if big else "normal", color=GREEN if big else "0.3")
            if g == "gb300":
                ax_b.text(rec, row - 0.18, f"{rec:.0f} ms" if big else f"{rec:.1f} ms", ha="center", va="top",
                          fontsize=8, color=GREEN)
    for size, _, label in sizes:
        ax_b.text(np.exp(np.mean(np.log(centres[size]))), len(gpus) - 0.52, label, ha="center", va="bottom",
                  fontsize=8, color="black")
    ax_b.set_xscale("log")
    ax_b.axvline(50, color="0.75", ls="--", lw=0.7, zorder=0)
    ax_b.set_xlim(7.0, 1350)
    ax_b.set_xticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1000"])
    ax_b.set_yticks(range(len(gpus)), [name for _, name in gpus[::-1]])
    ax_b.set_ylim(-0.68, len(gpus) - 0.08)
    ax_b.tick_params(axis="x", labelsize=8)
    ax_b.tick_params(axis="y", length=0, labelsize=8)
    ax_b.spines["left"].set_visible(False)
    ax_b.set_xlabel("Time per training step [ms]")
    ax_b.set_title("(b) Training step time across GPUs", pad=6)
    ax_b.grid(axis="x", color="0.90", lw=0.5, zorder=0)

    handles = [plt.Line2D([], [], color=grey, ls="--", lw=1.5, marker="o", ms=4, label="fp32"),
               plt.Line2D([], [], color=GREEN, lw=1.7, marker="o", ms=4, label="fp16 forward, NVFP4 backward"),
               plt.Line2D([], [], marker="D", ls="none", ms=4.0, color=GREEN, label="fp16 forward, fp8 backward (NVIDIA H100)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8, handlelength=2.4, columnspacing=1.8)
    _save(fig, "time_to_loss")


# ---------------------------------------------------------------------------
# Reference samples (Fig. 5): gap of L_N to exact training against S at N = 5000 (whole kernel)
# ---------------------------------------------------------------------------
EXACT_REF = ROOT / "results" / "exact_reference"


# ---------------------------------------------------------------------------
def _count_final(tag: str, mode: str, suffix: str, step: int | None = None) -> dict[int, float]:
    """Mean of the last three exact-MMD^2 readouts per seed, seeds 0-4; the exact MMD^2 is the second-to-last column
    (column 4 of the six-column files, column 6 of Curie-Weiss's eight, whose tag ends in -beta1.3)."""
    folder = RUNS
    if suffix == "fp32-cos-lr0.01":
        panel = "fig3_cw" if tag.startswith("curieweiss") else "fig3_random" if "rmix3" in tag else "fig3"
        folder = DECAY / panel
    suffix += "-beta1.3" if tag.startswith("curieweiss") else ""
    out = {}
    for s in range(5):
        f = folder / f"{tag}-{mode}-seed{s}-{suffix}.npz"
        if f.exists():
            curve = np.load(f)["curve"]
            if step is not None:
                curve = curve[curve[:, 0] <= step]
                assert curve[-1, 0] == step
            out[s] = float(curve[-3:, -2].mean())
    return out


# Data tags for the sample and observable sweeps, followed by the dataset label.
COUNT_SETTINGS = [
    ("ising-w2-g4", "ising-n16-w2-b4", "Ising"),
    ("teacher-w2-g4", "teacher-n16-w2-b4", "Teacher"),
    ("mnist-w2-g4", "mnist-n16-w2-b4", "MNIST crop"),
    ("cw-1.3-w2-g4", "curieweiss-n16-w2-b4", "Curie–Weiss"),
    ("bas-w2-g4", "bas-n16-w2-b4", "Bars and stripes"),
    ("ising-square-g4", "ising-n16-square-b4", "Ising, square grid"),
    ("ising-heavyhex-g4", "ising-n16-heavyhex-b4", "Ising, heavy hex"),
    ("ising-w2-g2", "ising-n16-w2-b2", "Ising, weight 2"),
    ("ising-w2-conv", "ising-n16-w2-conv", "Ising, convolutional"),
    ("ising-w2-rmix3", "ising-n16-w2-rmix3", "Ising, random"),
]
COUNT_S = [64, 256, 1024, 4096, 5000, 8192]


def paired_gaps(step):
    """Gaps in percent by setting, count and paired initialization."""
    samples, observables = [], []
    for tag_a, tag_b, _ in COUNT_SETTINGS:
        scores = []
        for mode in ["exact", *(f"S{s}" for s in COUNT_S)]:
            row = []
            for seed in range(4):
                path = EXACT_REF / f"{tag_a}-{mode}-seed{seed}-cos-lr0.01-fp32.npz"
                curve = np.load(path)["curve"]
                curve = curve[curve[:, 0] <= step]
                assert curve[-1, 0] == step
                row.append(curve[-3:, 1].mean())
            scores.append(row)
        samples.append(100 * (np.array(scores[1:]) / scores[0] - 1))
        ref = _count_final(tag_b, "all", "fp32-cos-lr0.01", step)
        runs = [_count_final(tag_b, mode, "fp32-cos-lr0.01", step) for mode, _ in MULTS]
        observables.append([[100 * (run[s] / ref[s] - 1) for s in range(5)] for run in runs])
    return np.array(samples), np.array(observables)


# Fig. 5 grid: counts as multiples of the guideline (S = N = 5000, R = C).
GRID = [(0.125, "1/8"), (0.25, "1/4"), (0.5, "1/2"), (1.0, "1"), (2.0, "2"), (4.0, "4")]
GRID_R = {0.125: "Ck0.125", 0.25: "Ck0.25", 0.5: "Ck0.5", 1.0: "C", 2.0: "Ck2", 4.0: "Ck4"}


def gap_trajectories():
    """Median absolute gap (%) at each readout for each multiple in GRID, as {multiple: (steps, median)} per panel; a
    multiple whose runs are not all present is left out. As in paired_gaps, each score averages the readout and the
    two before it, so the values at steps 4000 and 16000 match paired_gaps. The step-0 readout (zero gap from the
    shared initialization) is dropped."""
    def window(c):
        return (c[..., 2:] + c[..., 1:-1] + c[..., :-2]) / 3

    def runs(paths, col):
        curves = [np.load(path)["curve"][1:] for path in paths]
        return curves[0][2:, 0], window(np.array([c[:, col] for c in curves]))

    def s_paths(tag, mode):
        return [EXACT_REF / f"{tag}-{mode}-seed{k}-cos-lr0.01-fp32.npz" for k in range(4)]

    def r_paths(tag, mode):
        cw = tag.startswith("curieweiss")
        folder = DECAY / ("fig3_cw" if cw else "fig3_random" if "rmix3" in tag else "fig3")
        suffix = "fp32-cos-lr0.01" + ("-beta1.3" if cw else "")
        return [folder / f"{tag}-{mode}-seed{k}-{suffix}.npz" for k in range(5)]

    panels = []
    for paths, ref_mode, mode_of, col, which in ((s_paths, "exact", lambda x: f"S{round(5000 * x)}", 1, 0),
                                                 (r_paths, "all", lambda x: GRID_R[x], -2, 1)):
        out = {}
        for x, _ in GRID:
            if not all(p.exists() for row in COUNT_SETTINGS for p in paths(row[which], mode_of(x))):
                continue
            gaps = []
            for row in COUNT_SETTINGS:
                steps, ref = runs(paths(row[which], ref_mode), col)
                gaps.append(100 * (runs(paths(row[which], mode_of(x)), col)[1] / ref - 1))
            out[x] = steps, np.median(np.abs(np.array(gaps)), axis=(0, 1))
        panels.append(out)
    return panels


# Line styles from the smallest count (fine dots) to the largest (solid); black for the guideline.
GRID_STYLE = {0.125: (0, (1, 1.8)), 0.25: (0, (3, 1.5)), 0.5: (0, (4, 1.2, 1, 1.2)), 2.0: (0, (5, 1.5)), 4.0: "-"}


def make_counts():
    """Fig. 5 follows the gap through training for each count."""
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(TEXT, 0.34 * TEXT), layout="constrained")
    fig.get_layout_engine().set(wspace=0.06)
    colours = {0.125: "#08306b", 0.25: "#2171b5", 0.5: "#56B4E9", 2.0: "#c54b00", 4.0: "#e58316"}
    titles = [
        r"(a) Reference samples $S$ (training MMD$^2$)",
        r"(b) Observables $R$ (population MMD$^2$)",
    ]
    for i, (ax, panel) in enumerate(zip(axes, gap_trajectories())):
        ax.set_title(titles[i])
        for x, (steps, med) in panel.items():
            style = dict(color="k", lw=2.0, zorder=3) if x == 1 else dict(color=colours[x], lw=1.15, ls=GRID_STYLE[x])
            ax.plot(steps, med, **style)
        if len(panel) < len(GRID):
            ax.text(0.5, 0.92, "[placeholder: runs pending]", transform=ax.transAxes, ha="center", fontsize=7,
                    color="0.5")
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
        ax.set_ylim(0.008, 150)
        ax.axhspan(0.008, 1.0, color="0.94", lw=0, zorder=0)
        ax.axhline(1.0, color="0.45", ls="--", lw=0.75, zorder=1)
        if i == 0:
            ax.text(450, 0.016, "gap < 1%", fontsize=7.8, color="0.3", ha="left", va="bottom")
        ax.set_xlim(0, 16000)
        ax.set_xticks([0, 4000, 8000, 12000, 16000], ["0", "4k", "8k", "12k", "16k"])
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="0.9", lw=0.5)
        ax.set_xlabel("Training step")
    axes[0].set_ylabel("Median absolute gap [%]")
    handles = [plt.Line2D([], [], color="k", lw=2.0) if x == 1 else
               plt.Line2D([], [], color=colours[x], lw=1.15, ls=GRID_STYLE[x]) for x, _ in GRID]
    names = [r"1$\times$ (guideline)" if x == 1 else f"{name}$\\times$" for x, name in GRID]
    fig.legend(handles, names, title=r"Relative count ($S/N$ or $R/C$)", title_fontsize=8, fontsize=8,
               loc="outside lower center", ncols=6, handlelength=2.4, columnspacing=1.2)
    _save(fig, "counts")

    final = paired_gaps(16000)
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(COL, 2.45), layout="constrained")
    selected = [final[0][:, COUNT_S.index(5000)], final[1][:, MULTS.index(("C", 1.0))],
                final[1][:, MULTS.index(("Ck0.25", 0.25))]]
    for ax, values, title in zip(axes, selected, ["$S=N$", "$R=C$", "$R=C/4$"]):
        ax.set_title(title)
        ax.axvline(0, color="0.7", lw=.7)
        for y, row in enumerate(values):
            for value, dy in zip(row, np.linspace(-.19, .19, len(row))):
                marker = "<" if value < -10 else ">" if value > 10 else "o"
                ax.plot(np.clip(value, -10, 10), y + dy, marker, ms=2.4, mew=0, color="#75a7d1")
            ax.plot(np.median(row), y, "|", color="0.1", ms=6, mew=1.3)
        ax.set_xlim(-11, 11)
        ax.set_xticks([-10, 0, 10])
        ax.set_ylim(len(values) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(COUNT_SETTINGS)), [row[2] for row in COUNT_SETTINGS])
    fig.supxlabel("Gap [%]", fontsize=8)
    _save(fig, "counts_seeds")


# Rounding excess against data size
# ---------------------------------------------------------------------------
DATASIZE_ARMS = [  # (nsweep_score arm, direct label, colour, marker)
    ("floor", r"reference loss $F_N$", "k", "o"),
    ("gemm_inputs.fp8_e4m3", "fp8 forward input", "0.45", "D"),
    ("gemm_inputs.bf16", "bf16 forward input", ORANGE, "o"),
    ("gemm_inputs.fp16", "fp16 forward input", BLUE_DARK, "s"),
    ("phase_gradient.nvfp4", "NVFP4 backward input", GREEN, "^"),
]


FITS = ROOT / "results" / "formats_datasize" / "fits"
DATASIZE_CURVES = [  # mode, label, style
    ("P", "fp32", dict(color=SKY, lw=3.2, zorder=2)),
    ("Pgemm_inputs.fp8_e4m3", "fp8 forward input", dict(color="0.45", lw=1.1, zorder=3)),
    ("Pgemm_inputs.bf16", "bf16 forward input", dict(color=ORANGE, lw=1.2, ls=(0, (4, 2)), zorder=4)),
    ("Pgemm_inputs.fp16", "fp16 forward input", dict(color="k", lw=0.9, zorder=5)),
    ("Pphase_gradient.nvfp4", "NVFP4 backward input", dict(color=GREEN, lw=1.2, ls=(0, (1, 1.2)), zorder=6)),
]


def make_format_datasize() -> None:
    """Population MMD^2 relative to the fp32 median through training on the 16-qubit teacher (warm start,
    cosine decay), one panel per data size, each input rounded alone; medians over five paired initializations."""
    def median(mode, suffix):
        curves = [np.load(FITS / f"teacher-n16-own-b4-{mode}-seed{k}-cos-warm{suffix}.npz")["curve"] for k in range(5)]
        return curves[0][1:, 0], np.median([c[1:, 4] for c in curves], 0)

    fig, axes = plt.subplots(1, 4, sharey=True, figsize=(TEXT, 0.31 * TEXT), layout="constrained")
    for ax, n in zip(axes, (5000, 50000, 200000, 1000000)):
        suffix = "" if n == 5000 else f"-N{n}"
        steps, ref = median("P", suffix)
        for mode, _, style in DATASIZE_CURVES:
            if mode == "P":
                ax.axhline(1, **style)
            else:
                ax.plot(steps, median(mode, suffix)[1] / ref, **style)
        ax.set_yscale("log")
        ax.set_ylim(0.8, 300)
        ax.set_xlim(0, steps[-1])
        ax.set_xticks([0, 8000, 16000], ["0", "8,000", "16,000"])
        ax.set_title(f"$N = {n:,}$".replace(",", "{,}"))
        ax.set_xlabel("Training step")
    axes[0].set_ylabel("Population MMD$^2$ / fp32")
    fig.legend([plt.Line2D([], [], **{k: v for k, v in st.items() if k != "zorder"}) for _, _, st in DATASIZE_CURVES],
               [label for _, label, _ in DATASIZE_CURVES], loc="outside lower center", ncols=5, fontsize=6.8,
               handlelength=2.2)
    _save(fig, "format_datasize")


def make_format_excess() -> None:
    """Sec. 5.4: paired excess of the final training objective over the fp32 run on the 16-qubit teacher (warm start,
    step decayed to zero) against the data size N, beside the reference loss F_N; mean and standard error over 5 paired
    seeds. Each line is labelled at N = 10^6 with its share of F_N. Input results/formats_datasize/nsweep_scores.csv."""
    rows = list(csv.DictReader(line for line in (ROOT / "results" / "formats_datasize" / "nsweep_scores.csv").open()
                               if not line.startswith("#")))
    data = {}
    for r in rows:
        data.setdefault(r["arm"], []).append((int(r["N"]), float(r["mean"]), float(r["se"])))
    data = {arm: [np.array(v) for v in zip(*sorted(p))] for arm, p in data.items()}
    xf, floor, _ = data["floor"]

    fig, ax = plt.subplots(figsize=(COL, 0.8 * COL), layout="constrained")
    ax.fill_between(xf, floor, 1, color="0.92", lw=0)
    ax.text(6e3, 1e-3, "excess > $F_N$", fontsize=6.8, color="0.4")
    ends = []
    for arm, label, colour, marker in DATASIZE_ARMS:
        x, y, e = data[arm]
        ax.errorbar(x, y, yerr=(np.minimum(e, 0.95 * y), e), color=colour, marker=marker, ms=3.5,
                    lw=1.8 if arm == "floor" else 1.2, capsize=1.5, elinewidth=0.8, zorder=3 if arm == "floor" else 2)
        if arm != "floor":
            ratio = 100 * y[-1] / floor[-1]
            share = f"{ratio:.1g}%" if ratio < 0.1 else f"{ratio:.2g}%" if ratio < 100 else f"{ratio / 100:.0f}$\\times$"
            label += "\n" + share + (" of" if ratio < 100 else "") + r" $F_N$"
        ends.append((np.log10(y[-1]), label, colour))
    placed = [v for v, _, _ in ends]
    order = np.argsort(placed)
    for a, b in zip(order[:-1], order[1:]):  # end labels at least 0.9 decades apart
        placed[b] = max(placed[b], placed[a] + 0.9)
    for (_, label, colour), v in zip(ends, placed):
        ax.text(1.4e6, 10 ** v, label, fontsize=6.8, color=colour, va="center", linespacing=1.1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(3e3, 1.4e6)
    ax.set_ylim(1e-11, 3e-3)
    ax.set_xlabel(r"Dataset size $N$")
    ax.set_ylabel("Training-objective excess over fp32")
    _save(fig, "format_excess")


def make_sampling_rank() -> None:
    """Sec. III.B: Published vs. guideline counts (S, R) and resulting per-step SR cost ratio across literature models."""
    rows = [
        ("Parity checks (16q)",       1000,  2000,  1000,  1784),
        ("2D Ising (16q)",            1000,  5000,  2000,    38),
        ("Hopfield / Bernoulli (20q)", 400,  1000,  3072,    45.5),
        ("Clock model (36 qudits)",   1000, 10000,  1000,  1562),
        ("Cond. Curie–Weiss (64q)",   1024,   450,   512,   205.6),
        ("D-Wave (484q)",             1000, 10000,  3000,   104),
        ("MNIST (784q)",              1000, 50000,  3000,   335),
        ("Genomic (805q)",            1000,  3338,  3000,   792),
        ("Scale-free network (1000q)", 1000, 20000, 3000,   131),
        ("Cond. Curie–Weiss (2048q)", 5824,   450,  2880,   256.7),
    ]

    fig, (axS, axR, axSR) = plt.subplots(
        1, 3,
        figsize=(TEXT, 0.37 * TEXT),
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.96]},
        sharey=True,
        layout="constrained",
    )
    y = np.arange(len(rows))[::-1]
    pub_grey = "0.45"

    for i, (_, sp, sg, rp, rg) in enumerate(rows):
        yi = y[i]
        if i % 2 == 1:
            for ax in (axS, axR, axSR):
                ax.axhspan(yi - 0.5, yi + 0.5, color="0.96", zorder=0)

        col_s = BLUE_DARK if sg >= sp else GREEN
        axS.plot([sp, sg], [yi, yi], color=col_s, lw=1.6, zorder=2)
        axS.plot(sp, yi, "s", ms=4.2, color=pub_grey, zorder=3)
        axS.plot(sg, yi, "o", ms=4.8, mfc=col_s, mec=col_s, zorder=4)

        col_r = BLUE_DARK if rg >= rp else GREEN
        axR.plot([rp, rg], [yi, yi], color=col_r, lw=1.6, zorder=2)
        axR.plot(rp, yi, "s", ms=4.2, color=pub_grey, zorder=3)
        axR.plot(rg, yi, "o", ms=4.8, mfc=col_r, mec=col_r, zorder=4)

        ratio = (sg * rg) / (sp * rp)
        col_bar = GREEN if ratio < 1.0 else BLUE_DARK
        axSR.barh(yi, np.log10(ratio), height=0.52, color=col_bar, alpha=1.0, zorder=3)
        if ratio < 0.1:
            txt = f"{ratio:.3f}×"
        elif ratio < 1.0:
            txt = f"{ratio:.2f}×"
        else:
            txt = f"{ratio:.1f}×"
        if ratio < 1.0:
            axSR.text(np.log10(ratio) - 0.09, yi, txt, fontsize=8, color=col_bar, ha="right", va="center")
        else:
            axSR.text(np.log10(ratio) + 0.09, yi, txt, fontsize=8, color=col_bar, ha="left", va="center")

    axS.set_xscale("log")
    axS.set_xlim(250, 90000)
    axS.set_xticks([300, 1000, 3000, 10000, 50000], ["300", "1k", "3k", "10k", "50k"])
    axS.axvline(1000, color="0.78", ls="--", lw=0.7, zorder=1)
    axS.set_yticks(y, [r[0] for r in rows])
    axS.set_title(r"(a) Reference samples $S$")
    axS.tick_params(axis="y", length=0, labelsize=8)
    axS.tick_params(axis="x", labelsize=8)

    axR.set_xscale("log")
    axR.set_xlim(25, 5000)
    axR.set_xticks([30, 100, 300, 1000, 3000], ["30", "100", "300", "1k", "3k"])
    axR.axvline(1000, color="0.78", ls="--", lw=0.7, zorder=1)
    axR.set_title(r"(b) Observables $R$")
    axR.tick_params(axis="y", length=0)
    axR.tick_params(axis="x", labelsize=8)

    axSR.axvline(0.0, color="0.35", lw=0.8, zorder=2)
    axSR.set_xlim(-3.9, 2.6)
    axSR.set_xticks([-2, -1, 0, 1], ["0.01", "0.1", "1", "10"])
    minor_vals = [m * 10**e for e in (-3, -2, -1, 0, 1) for m in range(2, 10)]
    axSR.set_xticks([np.log10(v) for v in minor_vals if -3.9 < np.log10(v) < 2.6], minor=True)
    axSR.set_title("(c) Pairs/step ratio")
    axSR.tick_params(axis="y", length=0)
    axSR.tick_params(axis="x", labelsize=8)

    handles = [
        mpl.lines.Line2D([], [], marker="s", ls="none", ms=4.5, color=pub_grey, label="Published"),
        mpl.lines.Line2D([], [], marker="o", ls="-", ms=4.8, lw=1.5, color=BLUE_DARK, label="Guideline (increased)"),
        mpl.lines.Line2D([], [], marker="o", ls="-", ms=4.8, lw=1.5, color=GREEN, label="Guideline (reduced)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", fontsize=8, ncol=3, handletextpad=0.4, columnspacing=1.5)

    _save(fig, "sampling_rank")


def make_number_formats() -> None:
    """Sec. IV: Academic IEEE-style bit-layout schematic for fp32, fp16, bf16, and NVFP4."""
    fig, ax = plt.subplots(figsize=(COL, 0.65 * COL))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)

    sign_bg, sign_fg = "#e6e6e6", "black"
    exp_bg, exp_fg = "#f8e3ba", "#7a4700"
    mant_bg, mant_fg = "#d4e6f5", "#08519c"
    scale_bg, scale_fg = "#cfece3", "#005a42"

    rows = [
        ("fp32", 1, 8, 23, r"$2^{-24}$", "accumulation"),
        ("fp16", 1, 5, 10, r"$2^{-11}$", "forward pass"),
        ("bf16", 1, 8, 7, r"$2^{-8}$", "amplitude ratios"),
        ("NVFP4", 1, 2, 1, r"$2^{-2}$", "backward input"),
    ]

    ys = [3.25, 2.20, 1.15, 0.10]
    h = 0.70
    col_fmt = -8.8
    x0 = 0.0
    col_u = 35.4
    col_role = 39.0
    x_right = 58.2

    hdr_y = 4.28
    ax.text(col_fmt, hdr_y, "Format", ha="left", va="bottom", fontsize=8.5, color="black")
    ax.text(16.0, hdr_y, "Bit layout", ha="center", va="bottom", fontsize=8.5, color="black")
    ax.text(col_u, hdr_y, r"$u$", ha="center", va="bottom", fontsize=8.5, color="black")
    ax.text(col_role, hdr_y, "Role", ha="left", va="bottom", fontsize=8.5, color="black")
    ax.plot([col_fmt, x_right], [4.14, 4.14], color="black", lw=0.7)

    for y, (name, s, e, m, u_tex, role) in zip(ys, rows):
        ax.text(col_fmt, y + h / 2, name, ha="left", va="center", fontsize=8.5, color="black")
        ax.add_patch(Rectangle((x0, y), s, h, facecolor=sign_bg, edgecolor="0.45", lw=0.5))
        ax.text(x0 + s / 2, y + h / 2, "1", ha="center", va="center", fontsize=6.8, color=sign_fg)
        ax.add_patch(Rectangle((x0 + s, y), e, h, facecolor=exp_bg, edgecolor="#b88432", lw=0.5))
        ax.text(x0 + s + e / 2, y + h / 2, str(e), ha="center", va="center",
                fontsize=7.6, color=exp_fg)
        ax.add_patch(Rectangle((x0 + s + e, y), m, h, facecolor=mant_bg, edgecolor="#6b9bc9", lw=0.5))
        ax.text(x0 + s + e + m / 2, y + h / 2, str(m), ha="center", va="center",
                fontsize=6.8 if m == 1 else 7.6, color=mant_fg)
        if name == "NVFP4":
            bx = x0 + s + e + m + 1.8
            ax.text(bx - 0.9, y + h / 2, "+", ha="center", va="center", fontsize=8.0, color="black")
            ax.add_patch(Rectangle((bx, y), 25.0, h, facecolor=scale_bg, edgecolor="#4c9980", lw=0.5))
            ax.text(bx + 12.5, y + h / 2, "E4M3 per 16 values", ha="center", va="center",
                    fontsize=7.8, color=scale_fg)
        ax.text(col_u, y + h / 2, u_tex, ha="center", va="center", fontsize=8.0, color="black")
        ax.text(col_role, y + h / 2, role, ha="left", va="center", fontsize=8.3, color="black")

    ax.plot([col_fmt, x_right], [-0.15, -0.15], color="black", lw=0.7)

    handles = [
        Rectangle((0, 0), 1, 1, facecolor=bg, edgecolor=ec, lw=0.5)
        for bg, ec in ((sign_bg, "0.45"), (exp_bg, "#b88432"), (mant_bg, "#6b9bc9"), (scale_bg, "#4c9980"))
    ]
    ax.legend(
        handles, ["sign", "exponent", "mantissa", "block scale"],
        loc="lower center", bbox_to_anchor=(0.49, -0.06),
        ncols=4, fontsize=8.2, handlelength=0.95, handleheight=0.8,
        handletextpad=0.35, columnspacing=0.9, frameon=False,
    )

    ax.set_xlim(col_fmt - 0.2, x_right + 0.2)
    ax.set_ylim(-0.98, 4.90)
    ax.axis("off")
    _save(fig, "number_formats")


def make_equal_compute() -> None:
    """Fig. 9: equal-compute R and S sweep at matched total SR-pairs."""
    purple = "#6a3d9a"
    settings = [
        ("Ising, 2-local ($\\lceil C\\rceil=44$)",            44, BLUE_DARK, "o",
         {0.25: -3.0, 0.5: -1.2, 1.0: 0.0, 2.0: 5.1, 4.0: 1660.0},
         {256: 3760.0, 1000: 4470.0},
         {0.25: -1.2, 1.0: 0.0, 4.0: 3600.0}),
        ("Ising, square grid ($\\lceil C\\rceil=44$)",        44, SKY,       "s",
         {0.25: -0.7, 0.5: -0.5, 1.0: 0.0, 2.0: 1.4, 4.0: 3.2},
         {256: 3.9, 1000: 9.2},
         {0.25: -0.8, 1.0: 0.0, 4.0: 3.5}),
        ("Teacher, 2-local ($\\lceil C\\rceil=202$)",        202, ORANGE,    "^",
         {0.25: -9.8, 0.5: -7.1, 1.0: 0.0, 2.0: 40.7, 4.0: 171.0},
         {256: 8.9, 1000: 252.0},
         {0.25: -5.8, 1.0: 0.0, 4.0: 177.46}),
        ("MNIST crop, 2-local ($\\lceil C\\rceil=34$)",       34, GREEN,     "D",
         {0.25: -0.4, 0.5: -0.5, 1.0: 0.0, 2.0: 0.3, 4.0: 48.7},
         {256: 158.0, 1000: 326.0},
         {0.25: -0.4, 1.0: 0.0, 4.0: 65.2}),
        ("Bars & stripes, heavy hex ($\\lceil C\\rceil=17$)", 17, purple,    "v",
         {0.25: 0.0, 0.5: 0.0, 1.0: 0.0, 2.0: 0.1, 4.0: 0.4},
         {256: 26.7, 1000: 58.1},
         {0.25: 0.0, 1.0: 0.0, 4.0: 2.0}),
    ]

    fig, (axR, axS) = plt.subplots(
        1, 2, sharey=True,
        figsize=(TEXT, 0.36 * TEXT),
        gridspec_kw={"width_ratios": [1.55, 0.85]},
        layout="constrained",
    )

    for ax in (axR, axS):
        ax.axhspan(-15, 0.0, color="#edf7f2", zorder=0)
        ax.axhline(0.0, color="0.40", ls="--", lw=0.8, zorder=1)
        ax.axvline(1.0, color="0.55", ls=":", lw=0.8, zorder=1)
        ax.grid(axis="y", color="0.90", lw=0.5, zorder=0)

    handles = []
    for lbl, c_val, col, mkr, r_scaled, r_fixed, s_scaled in settings:
        pts_r = [(k, v, False) for k, v in r_scaled.items()] + [(r / c_val, v, True) for r, v in r_fixed.items()]
        pts_r.sort(key=lambda t: t[0])
        axR.plot([t[0] for t in pts_r], [t[1] for t in pts_r], "-", color=col, lw=1.2, alpha=0.85, zorder=3)
        for x, y, is_fixed in pts_r:
            if is_fixed:
                axR.plot(x, y, mkr, ms=4.8, mfc="white", mec=col, mew=1.2, zorder=5)
            else:
                axR.plot(x, y, mkr, ms=4.3, mfc=col, mec=col, zorder=4)

        xs_s = sorted(s_scaled)
        ys_s = [s_scaled[x] for x in xs_s]
        h, = axS.plot(xs_s, ys_s, "-", marker=mkr, ms=4.3, color=col, lw=1.25, label=lbl, zorder=4)
        handles.append(h)

    axR.set_xscale("log", base=2)
    axR.set_xlim(0.20, 80)
    axR.set_xticks([0.25, 0.5, 1, 2, 4, 16, 64], ["1/4", "1/2", "1", "2", "4", "16", "64"])
    axR.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    axR.tick_params(labelsize=8)
    axR.set_xlabel(r"Nominal observable count $R / \lceil C \rceil$")
    axR.set_title(r"(a) Varying observables $R$ (open: fixed $R=256, 1000$)")
    axR.text(68, -7.2, "better than guideline", fontsize=7.8, color="#1f6b4b", style="italic", ha="right", va="center")

    axS.set_xscale("log", base=2)
    axS.set_xlim(0.18, 5.5)
    axS.set_xticks([0.25, 1, 4], ["1/4", "1", "4"])
    axS.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    axS.tick_params(labelsize=8)
    axS.set_xlabel(r"Reference samples $S / N$")
    axS.set_title(r"(b) Varying samples $S$")

    axR.set_yscale("symlog", linthresh=10.0, linscale=0.65)
    axR.set_ylim(-14, 7500)
    axR.set_yticks([-10, 0, 10, 100, 1000], ["-10", "0", "+10", "+100", "+1000"])
    axR.set_yticks([-5, 5], minor=True)
    axR.set_ylabel(r"Change in final $\mathrm{MMD}^2$ [%]")

    fig.legend(handles=handles, loc="outside lower center", ncol=3, columnspacing=1.2, handletextpad=0.45, fontsize=8.0)
    _save(fig, "equal_compute")


if __name__ == "__main__":
    make_sampling_rank()
    make_number_formats()
    make_counts()
    make_equal_compute()
    make_formats_results()
    make_format_datasize()
    make_format_excess()
    make_formats_validation()
    make_formats_curves()
    make_time_to_loss()
