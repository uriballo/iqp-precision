#!/usr/bin/env python3
"""Plot wall-clock training time vs. held-out test MMD^2 from bench_time_vs_loss.py CSVs.

Usage:
  python -m experiments.gpu_benchmark.plot_time_vs_loss \
      results/gpu_time_to_loss/results_h100_ising256.csv \
      --out experiments/gpu_benchmark/fig_time_vs_loss_h100
"""

from __future__ import annotations

import argparse
import csv
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

# Match paper_figures.py typography and colorblind-safe Okabe-Ito palette
MM = 1 / 25.4
TEXT = 170.6 * MM

STYLE = {
    "fp32":       dict(label="fp32 (IEEE)",        color="#4d4d4d", ls="--", marker="o"),
    "tf32":       dict(label="tf32",               color="#8c8c8c", ls=":",  marker="d"),
    "bf16":       dict(label="bf16",               color="#E69F00", ls="-",  marker="s"),
    "fp16":       dict(label="fp16",               color="#08519c", ls="-",  marker="^"),
    "fp16_fp8":   dict(label="fp16 + FP8 bwd",     color="#009E73", ls="-",  marker="v"),
    "fp16_nvfp4": dict(label="fp16 + NVFP4 bwd",   color="#D55E00", ls="-",  marker="D"),
    "bf16_nvfp4": dict(label="bf16 + NVFP4 bwd",   color="#CC79A7", ls="-.", marker="P"),
}


def _configure_style() -> None:
    for fname in (
        "lmsans10-regular.otf",
        "lmsans10-oblique.otf",
        "lmsans10-bold.otf",
        "lmsans8-regular.otf",
        "lmroman10-italic.otf",
    ):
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
        "font.size": 8,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "lines.linewidth": 1.5,
        "lines.markersize": 3.8,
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
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    })


def load_csv(path: Path, include_emulated: bool = False):
    rows = []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if not include_emulated and r["backend"].startswith("emulated_"):
                continue
            rows.append(r)
    return rows


def aggregate(rows, schedule: str, metric: str):
    """Group by (precision, step) -> mean time, mean metric, se metric across seeds."""
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["schedule"] != schedule:
            continue
        step = int(r["step"])
        if step == 0:
            continue  # omit untrained t=0 point so training regime fills the y-axis cleanly
        val = float(r[metric])
        if not np.isfinite(val):
            continue
        grouped[r["precision"]][step].append((float(r["elapsed_train_s"]), val))

    out = {}
    for prec, by_step in grouped.items():
        steps = sorted(by_step)
        ts, means, ses = [], [], []
        n_seeds = 0
        for s in steps:
            pts = by_step[s]
            n_seeds = max(n_seeds, len(pts))
            t_arr = np.array([p[0] for p in pts])
            y_arr = np.array([p[1] for p in pts])
            ts.append(float(t_arr.mean()))
            means.append(float(y_arr.mean()))
            ses.append(float(y_arr.std(ddof=1) / np.sqrt(len(y_arr))) if len(y_arr) > 1 else 0.0)
        out[prec] = (np.array(ts), np.array(means), np.array(ses), n_seeds)
    return out


def plot_figure(csv_path: Path, out_stem: Path, include_emulated: bool = False, normalized: bool = False) -> None:
    _configure_style()
    rows = load_csv(csv_path, include_emulated=include_emulated)
    if not rows:
        raise SystemExit(f"No plottable rows in {csv_path}")

    gpu_name = rows[0]["gpu_name"]
    n_qubits = rows[0]["n_qubits"]
    S, R = rows[0]["S"], rows[0]["R"]
    max_step = max(int(r["step"]) for r in rows)
    schedules = [s for s in ("constant", "cosine") if any(r["schedule"] == s for r in rows)]
    metric = "test_mmd2_over_res" if normalized else "test_mmd2"
    ylabel = (
        r"Test $\mathrm{MMD}^2$ / statistical resolution"
        if normalized
        else r"Held-out test $\mathrm{MMD}^2$"
    )

    fig, axes = plt.subplots(
        1, len(schedules), sharey=True,
        figsize=(TEXT if len(schedules) > 1 else 0.52 * TEXT, 0.42 * TEXT),
        layout="constrained",
    )
    if len(schedules) == 1:
        axes = [axes]

    panel_titles = {
        "constant": "(a) Constant learning rate",
        "cosine": "(b) Cosine learning-rate decay",
    }
    order = ["fp32", "tf32", "bf16", "fp16", "fp16_fp8", "fp16_nvfp4", "bf16_nvfp4"]

    y_min_all = float("inf")
    for ax, sched in zip(axes, schedules):
        agg = aggregate(rows, sched, metric)
        for prec in order:
            if prec not in agg:
                continue
            ts, means, ses, n_seeds = agg[prec]
            y_min_all = min(y_min_all, float(means.min()))
            st = STYLE.get(prec, dict(label=prec, color="#333333", ls="-", marker="o"))
            ax.plot(
                ts, means,
                label=st["label"],
                color=st["color"],
                linestyle=st["ls"],
                marker=st["marker"],
                zorder=4 if prec != "fp32" else 3,
            )
            if n_seeds > 1:
                ax.fill_between(ts, means - ses, means + ses, color=st["color"], alpha=0.16, lw=0)

        # Annotate speedup to reach final fp32 loss cleanly below the arrow
        if "fp32" in agg:
            t_fp32_end = agg["fp32"][0][-1]
            y_fp32_end = agg["fp32"][1][-1]
            fast_arms = [p for p in ("fp16_nvfp4", "bf16_nvfp4", "fp16_fp8", "fp16", "bf16") if p in agg]
            if fast_arms:
                best_p = min(fast_arms, key=lambda p: agg[p][0][-1])
                t_fast_end = agg[best_p][0][-1]
                speedup = t_fp32_end / max(t_fast_end, 1e-9)
                ax.annotate(
                    "",
                    xy=(t_fast_end, y_fp32_end),
                    xytext=(t_fp32_end, y_fp32_end),
                    arrowprops=dict(arrowstyle="<->", color="0.35", lw=0.8, ls=":"),
                )
                ax.text(
                    0.5 * (t_fast_end + t_fp32_end),
                    y_fp32_end * 0.94,
                    f"{speedup:.1f}× faster",
                    ha="center", va="top", fontsize=7.5, color="0.25",
                )

        ax.set_title(panel_titles.get(sched, sched), loc="left", pad=4)
        ax.set_xlabel("Training wall-clock time [s]")
        ax.set_yscale("log")
        ax.grid(axis="y", which="major", color="0.90", lw=0.5)
        ax.set_xlim(left=0.0)

    if np.isfinite(y_min_all):
        axes[0].set_ylim(bottom=y_min_all * 0.82)
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="outside lower center",
        ncol=min(len(labels), 4),
        columnspacing=1.2,
        handlelength=1.8,
    )
    fig.suptitle(
        f"{n_qubits}-qubit Ising ($S={S}$, $R={R}$, {max_step} steps) — {gpu_name}",
        fontsize=8.5,
    )

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_stem.with_suffix('.pdf')} and {out_stem.with_suffix('.png')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot time vs. test MMD^2 from GPU benchmark CSV.")
    parser.add_argument("csv_path", type=Path, help="Input CSV produced by bench_time_vs_loss.py.")
    parser.add_argument("--out", type=Path, default=Path("fig_time_vs_loss"), help="Output path stem (without ext).")
    parser.add_argument("--include-emulated", action="store_true", help="Include software-emulated NVFP4 rows.")
    parser.add_argument("--normalized", action="store_true", help="Plot test MMD^2 / statistical resolution.")
    args = parser.parse_args()
    plot_figure(args.csv_path, args.out, include_emulated=args.include_emulated, normalized=args.normalized)


if __name__ == "__main__":
    main()
