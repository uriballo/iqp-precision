"""Sec. 5.4, 16 bits at the guideline: fp64, fp16 and bf16 against fp32 on the six settings of the 16-bit tier (the
library's native step, S = N, R = ceil(C), ten paired seeds; results/formats_per_operation, F modes). Outcome: the exact
MMD^2 at the last readout, or the held-out MMD^2 at 64 qubits.

Fig. 4b: bf16 throughout, mixed precision (Pbase.bf16+phase_gradient.nvfp4) and fp8 parameters (Pgemm_inputs.fp8_e4m3)
against fp32 of the same code path and seed, at 16 qubits from results/formats_per_operation and from 16 to 128 qubits
from results/formats_scaling (exact MMD^2 where the run has it, else the held-out MMD^2). Printed as exp(mean log
ratio) with exp(mean -+ one standard error), the figure's points, and the number of paired seeds.

    uv run python analysis/formats.py
"""

from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
RUNS = RESULTS / "formats_per_operation"
SETTINGS = ("bas-n16-heavyhex-b4", "mnist-n16-square-b4", "teacher-n16-w2-b4", "ising-n16-w2-b4", "ising-n20-square-b4",
            "ising-n64-square-b4")
BENCHMARKS = [  # (label, folder, run prefix, suffix, bf16 arm and its reference)
    ("Ising 16", RUNS, "ising-n16-w2-b4", "", "Fbf16", "Ffp32"),
    ("teacher 16", RUNS, "teacher-n16-w2-b4", "", "Fbf16", "Ffp32"),
    ("blobs 16", RESULTS / "formats_scaling", "blobs-n16-w2-b4", "", "Pbase.bf16", "P"),
    ("CW 16", RESULTS / "formats_scaling", "cw-n16-w2-mix2-5-7", "-T2000", "Pbase.bf16", "P"),
    ("teacher 32", RESULTS / "formats_scaling", "tiled-n32-w2-b4", "", "Pbase.bf16", "P"),
    ("Ising 36", RESULTS / "formats_scaling", "lattice-n36-w2-b4", "", "Pbase.bf16", "P"),
    ("teacher 64", RESULTS / "formats_scaling", "tiled-n64-w2-b4", "", "Pbase.bf16", "P"),
    ("Ising 64", RESULTS / "formats_scaling", "lattice-n64-w2-b4", "", "Pbase.bf16", "P"),
    ("Ising 100", RESULTS / "formats_scaling", "lattice-n100-w2-b4", "", "Pbase.bf16", "P"),
    ("teacher 128", RESULTS / "formats_scaling", "tiled-n128-w2-b4", "", "Pbase.bf16", "P"),
]


def outcome(path):
    curve = np.load(path)["curve"]
    return float(curve[-1, 4] if curve.shape[1] > 4 else curve[-1, 1])


def sixteen_bits():
    for fmt in ("Ffp64", "Ffp16", "Fbf16"):
        means, worst = [], []
        for s in SETTINGS:
            r = np.array([outcome(RUNS / f"{s}-{fmt}-seed{k}.npz") / outcome(RUNS / f"{s}-Ffp32-seed{k}.npz") - 1
                          for k in range(10)])
            means.append(r.mean())
            worst.append(np.abs(r).max())
        print(f"{fmt[1:]}: mean change per setting {np.round(100 * np.array(means), 3)}%, largest |mean| "
              f"{100 * np.abs(means).max():.3f}%, largest single seed {100 * max(worst):.2f}%")


def scaling():
    print("Fig. 4b, MMD relative to fp32, exp(mean log ratio) [-+ one standard error] (paired seeds):")
    for label, folder, prefix, suffix, bf16, bf16_ref in BENCHMARKS:
        row = []
        for name, mode, ref in (("bf16", bf16, bf16_ref), ("mixed", "Pbase.bf16+phase_gradient.nvfp4", "P"),
                                ("fp8 parameters", "Pgemm_inputs.fp8_e4m3", "P")):
            d = np.log([outcome(folder / f"{prefix}-{mode}-seed{k}{suffix}.npz")
                        / outcome(folder / f"{prefix}-{ref}-seed{k}{suffix}.npz")
                        for k in range(10) if (folder / f"{prefix}-{mode}-seed{k}{suffix}.npz").exists()
                        and (folder / f"{prefix}-{ref}-seed{k}{suffix}.npz").exists()])
            se = d.std(ddof=1) / np.sqrt(len(d))
            row.append(f"{name} {np.exp(d.mean()):.3f} [{np.exp(d.mean() - se):.3f}, {np.exp(d.mean() + se):.3f}] ({len(d)})")
        print(f"  {label:12s} " + ", ".join(row))


if __name__ == "__main__":
    sixteen_bits()
    scaling()
