"""Generate 2-panel conditional_scaling.{pdf,png}: (a) Validation MMD^2 vs n, (b) n=2048 magnetization curve."""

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
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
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
RES = ROOT / "results" / "condcw_scaling"
OUT_DIR = ROOT / "figures" / "out"
SIZES = np.array([64, 128, 256, 512, 1024, 2048])
BETAS = np.round(np.linspace(0.0, 2.0, 21), 2)
PAIR_SAVINGS = ["1.4×", "2.5×", "4.8×", "9.5×", "18×", "9.1×"]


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
    fig, (ax_obj, ax_m2) = plt.subplots(1, 2, figsize=(TEXT, 0.37 * TEXT), layout="constrained")

    pub32_obj, pub32_sd = stat_series(lambda n: "published-fp32", "objective")
    pubfp_obj, pubfp_sd = stat_series(lambda n: "published-fp16", "objective")
    gext_obj, gext_sd = stat_series(lambda n: "guideline80k-bf16" if n == 2048 else "guideline20k-bf16", "objective")

    # Panel (a): Validation MMD^2 vs n
    h1 = ax_obj.errorbar(SIZES, pub32_obj * 1e3, yerr=pub32_sd * 1e3, color="black", marker="o",
                         lw=1.35, ms=4.3, zorder=4)
    h2 = ax_obj.errorbar(SIZES, pubfp_obj * 1e3, yerr=pubfp_sd * 1e3, color=ORANGE, ls="--",
                         marker="^", mfc="white", mew=1.1, lw=1.25, ms=4.6, zorder=5)
    h3 = ax_obj.errorbar(SIZES, gext_obj * 1e3, yerr=gext_sd * 1e3, color=GREEN, ls="-",
                         marker="D", lw=1.45, ms=4.0, zorder=6)

    for n, y, lbl in zip(SIZES, gext_obj * 1e3, PAIR_SAVINGS):
        if n == 64:
            ax_obj.text(n * 1.12, y * 0.72, lbl, fontsize=6.9, color=GREEN, fontweight="bold", ha="left", va="top")
        else:
            ax_obj.text(n, y * 0.70, lbl, fontsize=6.9, color=GREEN, fontweight="bold", ha="center", va="top")
    ax_obj.text(360, 1.55, "total $SR$-pair reduction vs. published", fontsize=6.9, color=GREEN, ha="center")

    ax_obj.set_xscale("log", base=2)
    ax_obj.set_yscale("log")
    ax_obj.set_xlim(48, 2750)
    ax_obj.set_xticks(SIZES, [str(s) for s in SIZES])
    ax_obj.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_obj.set_ylim(1.3, 45)
    ax_obj.set_yticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"])
    ax_obj.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_obj.set_xlabel("Qubits $n$")
    ax_obj.set_ylabel(r"Validation $\mathrm{MMD}^2$ [$10^{-3}$]")
    ax_obj.text(0.03, 0.96, "(a)", transform=ax_obj.transAxes, fontsize=8.5, fontweight="bold", va="top", ha="left")
    ax_obj.grid(axis="y", color="#e5e5e5", lw=0.5, zorder=0)

    # Panel (b): Squared magnetization <m^2(beta)> at n = 2048
    rows_pub32 = load_arm(2048, "published-fp32")
    rows_pubfp = load_arm(2048, "published-fp16")
    rows_g80k = load_arm(2048, "guideline80k-bf16")

    m2_exact = np.array(rows_pub32[0]["m2_exact"])
    m2_pub32 = np.mean([r["m2_est"] for r in rows_pub32], axis=0)
    m2_pubfp = np.mean([r["m2_est"] for r in rows_pubfp], axis=0)
    m2_g80k = np.mean([r["m2_est"] for r in rows_g80k], axis=0)
    m2_g80k_sd = np.std([r["m2_est"] for r in rows_g80k], axis=0, ddof=1)

    ax_m2.axvspan(0.6, 1.4, color="#eeeeee", zorder=0)
    ax_m2.text(1.0, 0.94, r"train $\beta$", fontsize=7.0, color="#555555", ha="center", va="top")

    h_ex, = ax_m2.plot(BETAS, m2_exact, color="#333333", ls="--", lw=1.35, zorder=2)
    ax_m2.plot(BETAS, m2_pub32, color="black", ls="none", marker="o", ms=3.5, zorder=4)
    ax_m2.plot(BETAS, m2_pubfp, color=ORANGE, ls="none", marker="^", ms=4.2, mfc="white", mew=0.95, zorder=5)
    ax_m2.plot(BETAS, m2_g80k, color=GREEN, ls="-", marker="D", ms=3.1, lw=1.3, zorder=6)
    ax_m2.fill_between(BETAS, m2_g80k - m2_g80k_sd, m2_g80k + m2_g80k_sd, color=GREEN, alpha=0.18, zorder=5)

    ax_m2.set_xlim(0.0, 2.0)
    ax_m2.set_ylim(-0.03, 0.99)
    ax_m2.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_m2.set_xlabel(r"Inverse temperature $\beta$")
    ax_m2.set_ylabel(r"Squared magnetization $\langle m^2 \rangle$")
    ax_m2.text(0.03, 0.96, r"(b)  $n = 2048$", transform=ax_m2.transAxes, fontsize=8.5, fontweight="bold", va="top", ha="left")
    ax_m2.grid(axis="y", color="#e5e5e5", lw=0.5, zorder=0)

    fig.legend(
        [h1, h2, h3, h_ex],
        ["Published", "Published (mixed precision)", "Guideline", "Exact target"],
        loc="outside lower center",
        ncol=4,
        columnspacing=1.6,
        handletextpad=0.5,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "conditional_scaling.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "conditional_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved conditional_scaling.{pdf,png} to", OUT_DIR)


if __name__ == "__main__":
    main()
