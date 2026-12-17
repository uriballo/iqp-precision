"""Numbers of Sec. 5.2 (reference samples) and the reference-samples paragraph of the supplementary checks.

S = N against exact training, from results/exact_reference/ (gap_to_exact.py at 16 qubits, whole kernel, S5000;
gap_to_exact_n.py at 20 qubits, J5000x16384; curve columns step, exact MMD^2 to the data, to the truth, TVD). Outcome:
the MMD^2 to the truth at the last readout
(LAST = 1; the mean of the last three readouts, the convention of the other scripts, is printed for comparison).
Spread over fresh datasets: 1.4826 times the median absolute deviation of log outcome of exact training (start seed 0)
on the 16 fresh datasets (DATA_SEED other than the default). A seed has plateaued when exact training's log outcome
moves by less than that spread over the last quarter of the steps. Gap: the median over plateaued seeds of the paired
log ratio S = N / exact; "undecided" with fewer than 8 plateaued seeds; "insensitive" when the spread is below 0.005.
Logs are printed as percentages, exp(x) - 1. The paper's 25 + 4 settings are marked *; the others are later runs.

S = N/4 and 4N against S = N, from results/observables/ (bench.py Cs0.25 and Cs4 with MATCH=1, column 4, mean of the
last three readouts).

    uv run python analysis/samples.py
"""

import re
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[1] / "results" / "exact_reference"
BENCH = Path(__file__).resolve().parents[1] / "results" / "observables"
LATER = {"ising-w2-g2", "ising-w2-g4", "ising-w2-g8", "ising-heavyhex-g8", "ising-square-g8"}


def outcome(path, column=2, last=1):
    return float(np.load(path)["curve"][-last:, column].mean())


def pct(x):
    return 100 * np.expm1(x)


def gap(setting, mode, suffix="", last=1):
    """Median paired log gap over plateaued seeds and over all seeds, the spread, and the counts."""
    fresh = np.log([outcome(f, last=last) for f in RUNS.glob(f"{setting}-exact-seed0-D*{suffix}.npz")
                    if re.fullmatch(rf"{re.escape(setting)}-exact-seed0-D\d+{suffix}\.npz", f.name)])
    tol = 1.4826 * np.median(np.abs(fresh - np.median(fresh)))
    gaps, plateaued = [], []
    for k in range(16):
        a, b = RUNS / f"{setting}-{mode}-seed{k}{suffix}.npz", RUNS / f"{setting}-exact-seed{k}{suffix}.npz"
        if a.exists() and b.exists():
            curve = np.load(b)["curve"]
            late = curve[np.searchsorted(curve[:, 0], 0.75 * curve[-1, 0]), 2]
            gaps.append(np.log(outcome(a, last=last) / outcome(b, last=last)))
            plateaued.append(abs(np.log(curve[-1, 2] / late)) < tol)
    gaps, plateaued = np.array(gaps), np.array(plateaued)
    on = np.median(gaps[plateaued]) if plateaued.any() else np.nan
    return on, np.median(gaps), tol, len(fresh), int(plateaued.sum()), len(gaps)


def against_exact():
    rows = sorted([(f.name.split("-S5000-")[0], "S5000") for f in RUNS.glob("*-S5000-seed0.npz")]
                  + [(f.name.split("-J5000x16384-")[0], "J5000x16384") for f in RUNS.glob("*-J5000x16384-seed0.npz")])
    counts = {}
    for s, mode in rows:
        paper = s not in LATER and (mode == "S5000" or "-b4" in s)
        on, every, tol, datasets, k, total = gap(s, mode)
        if k < 8:
            verdict = "undecided"
        elif tol < 0.005:
            verdict = "insensitive"
        else:
            verdict = "within" if on <= tol else "above"
        counts[(paper, mode, verdict)] = counts.get((paper, mode, verdict), 0) + 1
        print(f"  {'*' if paper else ' '} {s:24s} gap {pct(on):+6.2f}% on {k:2d}/{total:2d} plateaued seeds (all seeds "
              f"{pct(every):+6.2f}%), spread {pct(tol):5.2f}% over {datasets} datasets: {verdict}")
    for paper in (True, False):
        print(f"  {'paper' if paper else 'later'}: " + ", ".join(
            f"{'16' if mode == 'S5000' else '20'} qubits {v} {c}" for (p, mode, v), c in sorted(counts.items()) if p == paper))
    on, every, tol, *_ = gap("teacher-w2-g4", "S5000", last=3)
    print(f"  teacher, mean of the last three readouts: {pct(on):+.2f}% on plateaued seeds (all {pct(every):+.2f}%), "
          f"spread {pct(tol):.2f}%")


def fewer_samples():
    print(f"  teacher at 64 000 steps against exact at 64 000 ({512 * 64000 / (5000 * 16000):.2f} of the reference samples "
          f"of S = N over 16 000 for S = 512):")
    for size in ("S512", "S2048", "S5000", "S8192"):
        line = []
        for last in (1, 3):
            on, every, tol, _, k, total = gap("teacher-w2-g4", size, "-T64000", last)
            line.append(f"{pct(on):+.2f}% on {k}/{total} plateaued seeds, spread {pct(tol):.2f}%")
        print(f"    {size}: last readout {line[0]}; last three {line[1]}")


def around_n():
    for s in ("ising-n16-square-b4", "mnist-n16-w2-b4", "teacher-n16-w2-b4"):
        for n_rows in ("", "-N500", "-N50000"):
            row = []
            for mode in ("Cs0.25", "Cs4"):
                r = [outcome(BENCH / f"{s}-{mode}-seed{k}-fp32{n_rows}-eq.npz", 4, 3)
                     / outcome(BENCH / f"{s}-C-seed{k}-fp32{n_rows}.npz", 4, 3) - 1
                     for k in range(5) if (BENCH / f"{s}-{mode}-seed{k}-fp32{n_rows}-eq.npz").exists()]
                if r:
                    row.append(f"{mode} {100 * np.mean(r):+.2f}% (seeds {100 * min(r):+.1f} to {100 * max(r):+.1f}%)")
            if row:
                ref = [outcome(BENCH / f"{s}-C-seed{k}-fp32{n_rows}.npz", 4, 3) for k in range(5)]
                print(f"  {s}{n_rows}: " + ", ".join(row) + f"; S = N seed spread (sd/mean) "
                      f"{100 * np.std(ref, ddof=1) / np.mean(ref):.1f}%")


if __name__ == "__main__":
    print("S = N against exact training (* the paper's settings):")
    against_exact()
    print("Fewer reference samples over more steps:")
    fewer_samples()
    print("S = N/4 over four times the steps and S = 4N over the same steps, against S = N (mean over seeds):")
    around_n()
