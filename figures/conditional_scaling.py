"""Generate 3-panel asymmetric conditional_scaling.{pdf,png}:
(a) Total sample-observable pairs vs n, (b) Validation objective vs n, (c) n=2048 magnetization curve.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

MM = 1 / 25.4
TEXT = 170.6 * MM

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
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "lines.linewidth": 1.35,
    "lines.markersize": 4.2,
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
    "axes.titlepad": 4,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "errorbar.capsize": 2.0,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "condcw_scaling_corrected"
OUT_DIR = ROOT / "figures" / "out"
SIZES = np.array([64, 128, 256, 512, 1024, 2048])
BETAS = np.round(np.linspace(0.0, 2.0, 21), 2)
TRAIN_BETAS = np.array([0.6, 0.8, 1.2, 1.4])


def load_arm(n: int, arm: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(RES.glob(f"condcw-n{n}-{arm}-seed*.json"))]


def stat_series(arm_fn, key: str):
    means, sds = [], []
    for n in SIZES:
        rows = load_arm(int(n), arm_fn(int(n)))
        vals = np.array([r[key] for r in rows], dtype=float)
        means.append(vals.mean())
        sds.append(vals.std(ddof=1) if len(vals) > 1 else 0.0)
    return np.array(means), np.array(sds)


def main() -> None:
    fig = plt.figure(figsize=(TEXT, 0.47 * TEXT), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.10], height_ratios=[1.0, 1.0])
    ax_cost = fig.add_subplot(gs[0, 0])
    ax_obj = fig.add_subplot(gs[1, 0], sharex=ax_cost)
    ax_m2 = fig.add_subplot(gs[:, 1])

    pub32_obj, pub32_sd = stat_series(lambda n: "published-fp32", "objective")
    pubfp_obj, pubfp_sd = stat_series(lambda n: "published-fp16", "objective")
    gext_obj, gext_sd = stat_series(lambda n: "guideline80k-bf16" if n == 2048 else "guideline20k-bf16", "objective")
    pub_pairs, _ = stat_series(lambda n: "published-fp32", "total_pairs")
    gext_pairs, _ = stat_series(lambda n: "guideline80k-bf16" if n == 2048 else "guideline20k-bf16", "total_pairs")

    # Panel (a): Total sample-observable pairs vs n
    ax_cost.fill_between(SIZES, gext_pairs / 1e9, pub_pairs / 1e9, color=GREEN, alpha=0.11, zorder=1)
    ax_cost.plot(SIZES, pub_pairs / 1e9, color="black", marker="o", lw=1.4, ms=4.0, zorder=4)
    ax_cost.plot(SIZES, gext_pairs / 1e9, color=GREEN, marker="D", lw=1.5, ms=3.8, zorder=5)

    for idx, n, xoff in [(4, 1024, 0.84), (5, 2048, 0.86)]:
        hi, lo = pub_pairs[idx] / 1e9, gext_pairs[idx] / 1e9
        ratio = hi / lo
        lbl = f"{ratio:.0f}×" if ratio >= 10 else f"{ratio:.1f}×"
        ax_cost.annotate("", xy=(n, lo * 1.15), xytext=(n, hi * 0.87),
                         arrowprops=dict(arrowstyle="<->", color=GREEN, lw=0.9), zorder=3)
        ax_cost.text(n * xoff, np.sqrt(hi * lo), lbl, color=GREEN, fontsize=8.0,
                     fontweight="bold", ha="right", va="center")

    ax_cost.set_xscale("log", base=2)
    ax_cost.set_yscale("log")
    ax_cost.set_xlim(48, 2850)
    ax_cost.set_xticks(SIZES, [str(s) for s in SIZES])
    ax_cost.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_cost.set_ylim(1.1, 140)
    ax_cost.set_yticks([2, 10, 50, 100], ["2", "10", "50", "100"])
    ax_cost.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_cost.set_ylabel(r"Total $SR$-pairs [$10^9$]")
    ax_cost.tick_params(axis="x", labelbottom=False)
    ax_cost.set_title("(a) Total sample–observable pairs")
    ax_cost.grid(axis="y", color="0.90", lw=0.5, zorder=0)

    # Panel (b): Validation objective vs n
    h1 = ax_obj.errorbar(SIZES, pub32_obj * 1e3, yerr=pub32_sd * 1e3, color="black", marker="o",
                         lw=1.35, ms=4.1, zorder=4)
    h2 = ax_obj.errorbar(SIZES, pubfp_obj * 1e3, yerr=pubfp_sd * 1e3, color=ORANGE, ls="--",
                         marker="^", mfc="white", mew=1.1, lw=1.25, ms=4.5, zorder=5)
    h3 = ax_obj.errorbar(SIZES, gext_obj * 1e3, yerr=gext_sd * 1e3, color=GREEN, ls="-",
                         marker="D", lw=1.45, ms=3.9, zorder=6)

    ax_obj.set_xscale("log", base=2)
    ax_obj.set_xlim(48, 2850)
    ax_obj.set_xticks(SIZES, [str(s) for s in SIZES])
    ax_obj.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_obj.set_ylim(1.2, 4.45)
    ax_obj.set_yticks([2, 3, 4])
    ax_obj.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_obj.set_xlabel("Qubits $n$")
    ax_obj.set_ylabel(r"Validation obj. [$10^{-3}$]")
    ax_obj.set_title("(b) Validation objective")
    ax_obj.grid(axis="y", color="0.90", lw=0.5, zorder=0)

    # Panel (c): Squared magnetization <m^2(beta)> at n = 2048
    rows_pub32 = load_arm(2048, "published-fp32")
    rows_pubfp = load_arm(2048, "published-fp16")
    rows_g80k = load_arm(2048, "guideline80k-bf16")

    m2_exact = np.array(rows_pub32[0]["m2_exact"])
    m2_pub32 = np.mean([r["m2_est"] for r in rows_pub32], axis=0)
    m2_pubfp = np.mean([r["m2_est"] for r in rows_pubfp], axis=0)
    m2_g80k = np.mean([r["m2_est"] for r in rows_g80k], axis=0)
    m2_g80k_sd = np.std([r["m2_est"] for r in rows_g80k], axis=0, ddof=1)

    ax_m2.axvspan(0.6, 1.4, color="0.94", zorder=0)
    ax_m2.axvline(1.0, color="0.55", ls=":", lw=0.9, zorder=1)
    ax_m2.text(1.0, 0.96, r"$\beta_c = 1$", fontsize=7.8, color="0.25", ha="center", va="top",
               bbox=dict(boxstyle="square,pad=0.1", fc="0.94", ec="none"))
    ax_m2.text(0.64, 0.80, r"train $\beta$", fontsize=7.8, color="0.3", ha="left", va="top")
    for tb in TRAIN_BETAS:
        ax_m2.plot(tb, -0.04, "^", ms=3.6, color="0.35", clip_on=False, zorder=7)

    h_ex, = ax_m2.plot(BETAS, m2_exact, color="0.2", ls="--", lw=1.4, zorder=2)
    ax_m2.plot(BETAS, m2_pub32, color="black", ls="none", marker="o", ms=3.6, zorder=4)
    ax_m2.plot(BETAS, m2_pubfp, color=ORANGE, ls="none", marker="^", ms=4.3, mfc="white", mew=0.95, zorder=5)
    ax_m2.plot(BETAS, m2_g80k, color=GREEN, ls="-", marker="D", ms=3.2, lw=1.35, zorder=6)
    ax_m2.fill_between(BETAS, m2_g80k - m2_g80k_sd, m2_g80k + m2_g80k_sd, color=GREEN, alpha=0.18, zorder=5)

    ax_m2.set_xlim(-0.06, 2.06)
    ax_m2.set_ylim(-0.05, 1.02)
    ax_m2.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_m2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    ax_m2.set_xlabel(r"Inverse temperature $\beta$")
    ax_m2.set_ylabel(r"Squared magnetization $\langle m^2 \rangle$")
    ax_m2.set_title(r"(c) Magnetization at $n = 2048$")
    ax_m2.grid(axis="y", color="0.90", lw=0.5, zorder=0)

    fig.legend(
        [h1, h2, h3, h_ex],
        ["Published", "Published (mixed precision)", "Guideline", "Exact target"],
        loc="outside lower center",
        ncol=4,
        columnspacing=1.5,
        handletextpad=0.5,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "conditional_scaling.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "conditional_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved conditional_scaling.{pdf,png} to", OUT_DIR)


if __name__ == "__main__":
    main()
