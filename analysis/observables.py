"""Numbers of Sec. 5.3 (observables), Fig. 7 and the observables paragraph of the supplementary checks, from
results/observables/ (bench.py runs: curve columns step, held-out MMD^2, training-row MMD^2, covariance RMS error,
exact MMD^2 to the truth, TVD). A run's outcome is the mean of its last three readouts; gaps are paired by seed.

    uv run python analysis/observables.py
"""

import os
import re
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[1] / "results" / "observables"


def load(name):
    path = RUNS / f"{name}.npz"
    return np.load(path) if path.exists() else None


def final(z, column=4):
    return float(z["curve"][-3:, column].mean())


def paired(setting, mode, ref_mode, suffix, ref_suffix=None, column=4, seeds=range(5)):
    """Per-seed ratio run / reference - 1 over the seeds both have."""
    out = []
    for s in seeds:
        a, b = load(f"{setting}-{mode}-seed{s}-{suffix}"), load(f"{setting}-{ref_mode}-seed{s}-{ref_suffix or suffix}")
        if a is not None and b is not None:
            out.append(final(a, column) / final(b, column) - 1)
    return np.array(out)


def settings(pattern):
    found = set()
    for f in os.listdir(RUNS):
        m = re.match(pattern, f)
        if m:
            found.add(m.group(1))
    return sorted(found)


def against_analytical():
    """R = C against the analytical kernel at 16 and 20 qubits, constant learning rate 1e-3."""
    gaps, costs, cs = [], [], []
    for s in settings(r"(.+-n(?:16|20)-.+?)-C-seed\d-fp32\.npz$"):
        g = paired(s, "C", "all", "fp32")
        if not len(g):
            continue
        gaps.append(g.mean())
        seed = next(k for k in range(5) if load(f"{s}-C-seed{k}-fp32") and load(f"{s}-all-seed{k}-fp32"))
        z, za = load(f"{s}-C-seed{seed}-fp32"), load(f"{s}-all-seed{seed}-fp32")
        costs.append(float(z["cost"]) / float(za["cost"]))
        cs.append(float(z["C"]))
    print(f"16 and 20 qubits: {len(gaps)} settings, C from {min(cs):.0f} to {max(cs):.0f}; R = 1000 spans "
          f"{1000 / max(cs):.2f} to {1000 / min(cs):.0f} times C")
    print(f"  R = C against the analytical kernel: median gap {100 * np.median(gaps):+.2f}% (mean over paired seeds), "
          f"cost {100 * min(costs):.3f}% to {100 * max(costs):.1f}%")


def sampling_rank():
    """C against r_eff of the centred Gram matrix, R_0 + 1 (bench.py stores both, from the same 512 drawn
    observables, median of three draws) over every setting with a C run; settings clamped at C = 2 are left out."""
    ratios = []
    for f in RUNS.glob("*-C-seed0-fp32.npz"):
        z = np.load(f)
        C, r_eff = float(z["C"]), float(z["R0"]) + 1
        if C > 2:
            ratios.append((C / r_eff, (C + 1) / r_eff))
    ratios = np.array(ratios)
    print(f"  {len(ratios)} settings: C / r_eff {ratios[:, 0].min():.3f} to {ratios[:, 0].max():.3f}, "
          f"(C + 1) / r_eff {ratios[:, 1].min():.3f} to {ratios[:, 1].max():.3f}")


def data_spread():
    """Supplementary checks: the median paired gap of R = C against the analytical kernel (lr 1e-3) and the
    analytical kernel's spread over four fresh datasets (DATA_SEED 101-104, seed 0, sd over mean)."""
    inside = []
    for s in settings(r"(.+-n16-.+?)-all-seed0-fp32-D101\.npz$"):
        fresh = [final(load(f"{s}-all-seed0-fp32-D{d}")) for d in range(101, 105)]
        g = paired(s, "C", "all", "fp32")
        inside.append((abs(np.median(g)) <= np.std(fresh, ddof=1) / np.mean(fresh),
                       abs(g.mean()) <= np.std(fresh, ddof=1) / np.mean(fresh)))
    inside = np.array(inside)
    print(f"  R = C within the analytical kernel's spread over fresh datasets: {inside[:, 0].sum()} of {len(inside)} "
          f"settings at 16 qubits ({inside[:, 1].sum()} with the mean over seeds instead of the median)")


def floor_ratio():
    """Fig. 7: the gap of R = C to the analytical kernel at lr 1e-2 against Eq. (floor), (lr / 4) sqrt(m A / R),
    with A = R (M - M_K) from the probes (4096 fixed observables, every 100 steps) over the last quarter of each
    R = C run and R = ceil(C). Median over seeds of the per-seed ratio, in the exact MMD^2 to the truth (column 4) and
    the training-row MMD^2 (column 2). Settings whose lr 1e-2 runs have probes only, so the figure's heavy-hex Ising
    setting is absent; the paper quotes the square-grid Ising settings and MNIST."""
    for s in settings(r"(.+-n16-.+?)-C-seed\d-fp32-lr0\.01\.npz$"):
        ratios = []
        for k in range(5):
            c, a = load(f"{s}-C-seed{k}-fp32-lr0.01"), load(f"{s}-all-seed{k}-fp32-lr0.01")
            if c is None or a is None or not c["probes"].size:
                continue
            p = c["probes"]
            A = p[p[:, 0] >= 0.75 * p[-1, 0], 2].mean()
            floor = 1e-2 / 4 * np.sqrt(float(c["m"]) * A / np.ceil(float(c["C"])))
            ratios.append([(final(c, col) - final(a, col)) / floor for col in (4, 2)])
        if ratios:
            r = np.median(ratios, 0)
            print(f"  {s}: gap / floor {r[0]:.2f} (exact MMD^2), {r[1]:.2f} (training rows), {len(ratios)} seeds")


def efficiency():
    """Fig. 3: compute to come within 1% of the analytical kernel's final test MMD, and equal compute."""
    arms = [("C", "fp32-T64000-cos"), ("Ck2", "fp32-T32000-cos"), ("Ck4", "fp32-cos"), ("Rf1000", "fp32-cos"),
            ("all", "fp32-cos")]
    for s in ("ising-n16-square-b4", "ising-n16-w2-b4", "teacher-n16-w2-b4", "mnist-n16-w2-b4", "bas-n16-heavyhex-conv"):
        curves = {}
        for mode, suffix in arms:
            runs = [load(f"{s}-{mode}-seed{k}-{suffix}") for k in range(3)]
            steps = runs[0]["curve"][:, 0]
            curves[mode] = (steps * float(runs[0]["cost"]) / steps[-1], np.median([r["curve"][:, 4] for r in runs], 0))
        target = 1.01 * curves["all"][1][-1]
        first = {m: x[np.argmax(y <= target)] if (y <= target).any() else np.nan for m, (x, y) in curves.items()}
        ratios = ", ".join(f"{m} {first[m] / first['C']:.1f}" for m in first if m != "C")
        eq4 = np.median(paired(s, "C", "Ck4", "fp32-T64000-cos", "fp32-cos", seeds=range(3)))
        r1000 = np.median(paired(s, "Rf1000", "C", "fp32-cos", "fp32-T64000-cos", seeds=range(3)))
        cost1000 = curves["Rf1000"][0][-1] / curves["C"][0][-1]
        print(f"  {s}: compute to within 1% relative to R = C: {ratios}; R = C over 64k against 4C over 16k "
              f"{100 * eq4:+.1f}%; R = 1000 at {cost1000:.1f}x the compute of R = C ends {100 * r1000:+.1f}%")


def step_floor():
    """Fig. 7: the gap at a constant learning rate 1e-2, its slope in R, and the step decayed to zero."""
    mults = [("Ck0.5", 0.5), ("C", 1.0), ("Ck2", 2.0), ("Ck4", 4.0), ("Ck8", 8.0)]
    at_c, decayed, slopes = {}, {}, []
    for s in ("ising-n16-square-b4", "ising-n16-heavyhex-b4", "isingcold-n16-square-b4", "teacher-n16-w2-b4",
              "mnist-n16-w2-b4", "bas-n16-heavyhex-conv"):
        pts = [(x, np.median(paired(s, m, "all", "fp32-lr0.01"))) for m, x in mults if len(paired(s, m, "all", "fp32-lr0.01"))]
        if s.startswith("isingcold"):
            pts = [p for p in pts if p[0] >= 1]
        at_c[s] = dict(pts)[1.0]
        x, y = np.array(pts).T
        if (y > 0).all():
            slopes.append(np.polyfit(np.log(x), np.log(y), 1)[0])
        decayed[s] = np.median(paired(s, "C", "all", "fp32-cos-lr0.01"))
    print("  lr 1e-2, gap of R = C: " + ", ".join(f"{s.split('-')[0]} {100 * v:.2f}%" for s, v in at_c.items()))
    print(f"  slope of log gap against log R, per setting: {np.round(slopes, 2)}, median {np.median(slopes):.2f}")
    print("  decayed to zero, gap of R = C: " + ", ".join(f"{s.split('-')[0]} {100 * v:.2f}%" for s, v in decayed.items()))


def at_step(z, step, column=4):
    rows = z["curve"]
    return float(rows[rows[:, 0] == step][0, column])


def around_c():
    """R from C/4 to 4C on six settings, constant learning rate 1e-3: the gap to the analytical kernel at 16 000
    steps, and at the end of the runs that equalize compute with R = C (MATCH=1, readouts every 1000 steps)."""
    for s in settings(r"(.+-n16-.+?)-Ck0\.25-seed\d-fp32-eq\.npz$"):
        row = []
        for m in ("Ck0.25", "Ck0.5", "Ck2", "Ck4"):
            same, equal = [], []
            for k in range(5):
                a, b = load(f"{s}-{m}-seed{k}-fp32-eq"), load(f"{s}-all-seed{k}-fp32")
                if a is not None and b is not None:
                    same.append(at_step(a, 16000) / at_step(b, 16000) - 1)
                    equal.append(final(a) / final(b) - 1)
            if same:
                row.append(f"{m[2:]} {100 * np.median(same):+.1f}% ({100 * np.median(equal):+.1f}%)")
        print(f"  {s}: " + ", ".join(row))


def adaptive():
    """The norm test (mode Cg) against the analytical kernel and its cost relative to R = C."""
    gaps, costs = [], []
    for s in settings(r"(.+-n(?:16|20)-.+?)-Cg-seed\d-fp32\.npz$"):
        g = paired(s, "Cg", "all", "fp32")
        if not len(g):
            continue
        gaps.append(g.mean())
        a, c = load(f"{s}-Cg-seed0-fp32"), load(f"{s}-C-seed0-fp32")
        if a is not None and c is not None:
            costs.append(float(a["cost"]) / float(c["cost"]))
    print(f"  norm test: {len(gaps)} settings, median gap {100 * np.median(gaps):+.2f}%, median cost "
          f"{np.median(costs):.0f}x that of R = C")


def large_lattices():
    """R = C against R = 8192 at 32 and 64 qubits, pairwise covariance error (column 3)."""
    gaps, costs = [], []
    for s in settings(r"(.+-n(?:32|64)-(?:square|heavyhex)-.+?)-C-seed\d-fp32\.npz$"):
        g = paired(s, "C", "J5000x8192", "fp32", column=3)
        if not len(g):
            continue
        gaps.append(g.mean())
        z, zr = load(f"{s}-C-seed0-fp32"), load(f"{s}-J5000x8192-seed0-fp32")
        if z is not None and zr is not None:
            costs.append(float(z["cost"]) / float(zr["cost"]))
    gaps = np.array(gaps)
    print(f"32 and 64 qubits: {len(gaps)} settings, R = C against R = 8192 in covariance error: median gap "
          f"{100 * np.median(gaps):+.1f}%, largest {100 * gaps.max():+.1f}%, cost {100 * min(costs):.1f}% to {100 * max(costs):.0f}%")


def more_data():
    for s in ("teacher-n16-w2-b4", "ising-n16-square-b4"):
        c5, c50 = load(f"{s}-C-seed0-fp32"), load(f"{s}-C-seed0-fp32-N50000")
        g = np.median(paired(s, "C", "all", "fp32-N50000"))
        line = f"  {s}: C {float(c5['C']):.0f} at N = 5000, {float(c50['C']):.0f} at N = 50 000; R = C gap at 16k {100 * g:+.1f}%"
        if load(f"{s}-C-seed0-fp32-T64000-N50000") is not None:
            longer = paired(s, "C", "all", "fp32-T64000-N50000")
            wider = paired(s, "Ck4", "all", "fp32-T64000-N50000")
            line += f"; at 64k steps {100 * np.median(longer):+.1f}% (4C {100 * np.median(wider):+.1f}%)"
        print(line)



def c4_equal_compute():
    """R = C/4 over 64 000 steps against R = C over 16 000 at 256 qubits, constant step: escape and paired outcome."""
    folder = RUNS.parent / "observables_256"
    gaps, escapes = [], []
    for s in range(5):
        q = np.load(folder / f"curieweiss-n256-w2-b4-Ck0.25-seed{s}-fp32-T64000-beta1.3.npz")["curve"]
        p = np.load(folder / f"curieweiss-n256-w2-b4-P-seed{s}-beta1.3.npz")["curve"]
        escapes.append(q[np.argmax(q[:, 4] < 0.01), 0])
        gaps.append(q[-3:, 4].mean() / p[-3:, 4].mean() - 1)
    gaps = 100 * np.array(gaps)
    print(f"256 qubits: R = C/4 escapes at {min(escapes):.0f} to {max(escapes):.0f} steps; against R = C at equal compute "
          f"{gaps.mean():+.1f} +- {gaps.std(ddof=1) / np.sqrt(len(gaps)):.1f}%")

if __name__ == "__main__":
    against_analytical()
    sampling_rank()
    data_spread()
    print("Fig. 3, decaying step:")
    efficiency()
    print("Fig. 7, constant learning rate 1e-2:")
    step_floor()
    floor_ratio()
    print("R around C, learning rate 1e-3, gap at 16 000 steps (at equal compute):")
    around_c()
    adaptive()
    large_lattices()
    print("More data:")
    more_data()
    c4_equal_compute()
