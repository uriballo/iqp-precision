"""Verdicts of the per-operation format study (2026-12-01, the paper, Sec. 6)
and the queue of its stage 2.

Runs are bench.py's npz files at 16 qubits, student w2: P modes (the step through the per-operation library) and the
native F modes. Outcome L = exact MMD^2 to the truth at the last readout (`curve[-1, 4]`); a run whose parameters are
non-finite has L = inf. Per seed d = log(L / L_ref), the reference the fp32 run of the same cell (dataset, kernel, N,
steps) and seed through the same code path: P for P modes, Ffp32 for F modes. Over the k common seeds, with the
one-sided 95 % t quantile: pass if mean + t se < log 1.05, fail if mean - t se > log 1.05 (or any L = inf), else
unresolved, which does not pass.

Q1, per operation and N: the lowest rung (4, 6, 8, 16 bits) with a format that passes on both datasets at kernel weight
4. Equal bits: round-to-nearest before stochastic rounding, then the smaller largest mean d. 16 bits are credited to
the forward operations and the backward product input when the native Fbf16 (else Ffp16) passes on both datasets at
that N; statistics only through their own bf16 arm. An arm not run at N = 5000 is credited there when it passes at
N = 50 000 (the floor must hide in a smaller noise at the larger N). Q3: the joint recipe has every operation at its
Q1 minimum (no minimum: fp32); the fallback is the forward operations in bf16 with the backward input at its minimum.
Q4: the stored-parameter minimum at N = 50 000.

With --jobs FILE, writes the stage-2 queue (problem, nq, student, kernel, mode, seed, nrows, steps) for a batch system:
the joint and fallback in the four cells of stage 1; the joint with the stored-parameter minimum at N = 50 000; P,
joint and fallback at kernel weight 8 and N = 50 000 (teacher 5 seeds at 32 000 steps, Ising 3 seeds at 48 000); the
forward 6- and 4-bit arms at N = 50 000 that pass at N = 5000; Ffp16 at N = 50 000 when Fbf16 does not pass there.
Runs whose file exists are left out. The joint at N = 50 000 uses only the forward rungs run there in stage 1.

With --cases, only the scaling cases (2026-12-02): eight blobs, Curie-Weiss (kernel mix2-5-7, 2000 steps), Ising
lattices (36, 64, 100 qubits) and tiled teachers (32, 64, 128 qubits), student w2, and the evidence batch (2026-12-04:
Curie-Weiss at beta = 1.3 from 32 to 256 qubits, Ising lattice at 256), 16 000 steps otherwise. L is the
exact MMD^2 to the truth where a run has it (blobs: the test rows' law; Curie-Weiss and Hamming balls: the true laws, averaged over its
cells), else the held-out MMD^2 on the test rows (`curve[-1, 1]`, fixed masks and samples shared by every arm). Each
arm against P of the same seed; rows add the ratio exp(mean d) and the difference of the arm's mean L from P's (the
held-out test set adds an offset shared by every arm, which shrinks the ratio), and note non-positive L, a non-finite
reference (both make the cell unresolved) and per-seed ratios more than 1.5x apart (basin flips).

    PYTHONPATH=. python -m experiments.precision_study.ops_score [FOLDER ...] [--jobs FILE | --cases]
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
MARGIN = np.log(1.05)
DATASETS = ("teacher", "ising")
STEPS = {("teacher", 4): 32000, ("teacher", 8): 32000, ("teacher", 2): 32000, ("teacher", 0): 32000, ("ising", 4): 16000, ("ising", 8): 48000}  # at N = 50 000
SEEDS = 5
SEEDS_W8 = {"teacher": 5, "ising": 5}
FORWARD = ("gemm_inputs", "phases", "cosines", "statistics")
OPERATIONS = (*FORWARD, "phase_gradient")
BITS = {"fp4_e2m1": 4, "mxfp4": 4, "nvfp4": 4, "fp6_e2m3": 6, "fp6_e3m2": 6, "fp8_e4m3": 8, "fp8_e5m2": 8, "mxfp8": 8,
        "bf16": 16, "fp16": 16}
CASE_STEPS = {"blobs": 16000, "cw": 2000, "curieweiss": 16000, "hamming": 16000, "chain": 16000, "lattice": 16000, "tiled": 16000}
CASE = re.compile(r"(?P<problem>blobs|cw|curieweiss|hamming|chain|lattice|tiled)-n(?P<n>\d+)-w2-(?P<kernel>b\d+|mix\d+(?:-\d+)*)-(?P<mode>P[^-]*)"
                  r"-seed(?P<seed>\d+)(?:-T(?P<T>\d+))?(?:-cos(?P<cos>[\d.]+))?(?:-initdata)?(?:-beta[\d.]+)?\.npz")
NAME = re.compile(r"(?P<problem>[a-z]+)-n16-w2-(?:b(?P<b>\d+)|(?P<conv>conv)|(?P<mix>mix2-8))-(?P<mode>P[^-]*|F(?:fp64|fp32|fp16|bf16))-seed(?P<seed>\d+)"
                  r"(?:-T(?P<T>\d+))?(?:-N(?P<N>\d+))?\.npz")


def steps_of(problem, b, N):
    return STEPS.get((problem, b), 16000) if N == 50000 else 16000


def outcome(path):
    """L of a finished run (None if unfinished): the exact MMD^2 at the last readout where the run has it, else the
    held-out MMD^2; inf for non-finite parameters."""
    with np.load(path) as z:
        broken = "broken" in z.files or not np.all(np.isfinite(z["kept"][-1]))
        if not (broken or bool(z["done"])):
            return None
        curve = z["curve"]
        return np.inf if broken else float(curve[-1, 4] if curve.shape[1] > 4 else curve[-1, 1])


def load(folders):
    """{(problem, b, N, T): {mode: {seed: L}}} over finished runs; L = inf for non-finite parameters."""
    runs = defaultdict(lambda: defaultdict(dict))
    for folder in folders:
        for path in folder.glob("*.npz"):
            match = NAME.fullmatch(path.name)
            if match is None or match["mode"].startswith("Ph") or match["problem"] not in DATASETS:
                continue
            L = outcome(path)
            if L is not None:
                cell = (match["problem"], 0 if match["conv"] else -28 if match["mix"] else int(match["b"]), int(match["N"] or 5000), int(match["T"] or 16000))
                runs[cell][match["mode"]][int(match["seed"])] = L
    return runs


def load_cases(folders):
    """{(problem, n, kernel, cosine tail): {mode: {seed: L}}} over the finished runs of the ops5 cases at their step
    budgets (2026-12-05: runs with the cosine tail, COSINE=f, form their own cells; -initdata runs are matched too)."""
    runs = defaultdict(lambda: defaultdict(dict))
    for folder in folders:
        for path in folder.glob("*.npz"):
            match = CASE.fullmatch(path.name)
            if match is None or int(match["T"] or 16000) != CASE_STEPS[match["problem"]]:
                continue
            L = outcome(path)
            if L is not None:
                runs[match["problem"], int(match["n"]), match["kernel"], match["cos"] or ""][match["mode"]][int(match["seed"])] = L
    return runs


def print_cases(runs):
    for (problem, n, kernel, cos), modes in sorted(runs.items()):
        reference = modes.get("P", {})
        print(f"\n{problem}, n = {n}, kernel {kernel}" + (f", cosine tail {cos}" if cos else "") + f" (reference seeds: P {len(reference)})")
        for mode, L in sorted(modes.items()):
            if mode == "P":
                continue
            result, mean, se, k = verdict(L, reference)
            seeds = sorted(set(L) & set(reference))
            arm, ref = np.array([L[s] for s in seeds]), np.array([reference[s] for s in seeds])
            notes = [f"{np.sum(arm <= 0) + np.sum(ref <= 0)} L <= 0"] if np.any(arm <= 0) or np.any(ref <= 0) else []
            notes += ["non-finite reference"] if not np.all(np.isfinite(ref)) else []
            ratios = arm / ref
            if not notes and len(seeds) > 1 and ratios.max() > 1.5 * ratios.min():
                notes.append(f"seed ratios {ratios.min():.2f}-{ratios.max():.2f}")
            print(f"  {mode:40s} k {k:2d}  d {mean:+.4f} +- {se:.4f}  ratio {np.exp(mean):.3f}  "
                  f"diff {arm.mean() - ref.mean():+.2e} of {ref.mean():.2e}  {result}" + (f"  ({'; '.join(notes)})" if notes else ""))


def verdict(arm, reference, expected=SEEDS):
    """(verdict, mean d, se, k) over the seeds both have; fewer than ``expected`` paired seeds is "missing"."""
    seeds = sorted(set(arm) & set(reference))
    if len(seeds) < expected:
        return "missing", np.nan, np.nan, len(seeds)
    L, L_ref = np.array([arm[s] for s in seeds]), np.array([reference[s] for s in seeds])
    if not np.all(np.isfinite(L_ref)):
        return "unresolved", np.nan, np.nan, len(seeds)
    if not np.all(np.isfinite(L)):
        return "fail", np.inf, np.nan, len(seeds)
    if np.any(L <= 0) or np.any(L_ref <= 0):  # a held-out estimate can be non-positive: no log ratio
        return "unresolved", np.nan, np.nan, len(seeds)
    d = np.log(L / L_ref)
    if len(d) < 2:
        return "unresolved", float(d.mean()), np.nan, len(d)
    mean, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    t = stats.t.ppf(0.95, len(d) - 1)
    return ("pass" if mean + t * se < MARGIN else "fail" if mean - t * se > MARGIN else "unresolved"), mean, se, len(d)


def parse(mode):
    """P spec -> ({knob: format}, set of stochastic knobs)."""
    knobs, sr = {}, set()
    for item in filter(None, mode[1:].split("+")):
        knob, fmt = item.split(".")
        if knob == "sr":
            sr.add(fmt)
        else:
            knobs[knob] = fmt
    return knobs, sr


def verdicts(runs):
    """{(problem, b, N): {mode: (verdict, mean, se, k)}}."""
    out = {}
    for (problem, b, N, T), modes in runs.items():
        if T != steps_of(problem, b, N):
            continue
        expected = SEEDS_W8[problem] if b == 8 else SEEDS
        out[problem, b, N] = {mode: verdict(L, modes.get("Ffp32" if mode[0] == "F" else "P", {}), expected)
                              for mode, L in modes.items() if mode not in ("P", "Ffp32")}
    return out


def passes_both(table, b, N, mode):
    """(passes on both datasets, largest mean d) for the mode at kernel weight b and N."""
    rows = [table.get((problem, b, N), {}).get(mode) for problem in DATASETS]
    if any(row is None for row in rows):
        return None, np.inf
    return all(row[0] == "pass" for row in rows), max(row[1] for row in rows)


def minimum(table, operation, N):
    """Q1: (format, stochastic) of the operation's lowest passing rung at N, or None."""
    candidates = []
    modes = {mode for cells in table.values() for mode in cells if mode[0] == "P"}
    for mode in modes:
        knobs, sr = parse(mode)
        if set(knobs) != {operation} or sr - {operation}:
            continue
        ok, worst = passes_both(table, 4, N, mode)
        if ok is None and N == 5000:
            ok, worst = passes_both(table, 4, 50000, mode)
        if ok:
            candidates.append((BITS[knobs[operation]], bool(sr), worst, knobs[operation]))
    if operation != "statistics":
        for native in ("Fbf16", "Ffp16"):
            ok, worst = passes_both(table, 4, N, native)
            if ok and not (native == "Ffp16" and operation == "phase_gradient"):  # no emulated fp16 backward input
                candidates.append((16, False, worst, native[1:]))
                break
    if not candidates:
        return None
    bits, stochastic, _, fmt = min(candidates)
    return fmt, stochastic


def recipes(table, N):
    """(joint spec, fallback spec) at N."""
    items, rounded = [], []
    for operation in OPERATIONS:
        found = minimum(table, operation, N)
        if found:
            items.append(f"{operation}.{found[0]}")
            rounded += [f"sr.{operation}"] if found[1] else []
    joint = "P" + "+".join(items + rounded)
    fmt, stochastic = minimum(table, "phase_gradient", N) or ("fp32", False)
    fallback = "Pbase.bf16" + ("" if fmt == "bf16" else f"+phase_gradient.{fmt}") + ("+sr.phase_gradient" if stochastic else "")
    return joint, fallback


def stored_minimum(table):
    candidates = []
    for mode in ("Pstored.fp16", "Pstored.bf16", "Pstored.bf16+sr.stored"):
        ok, worst = passes_both(table, 4, 50000, mode)
        if ok:
            candidates.append((BITS[mode.split("+")[0].split(".")[1]], "sr." in mode, worst, mode[1:]))
    return min(candidates)[3] if candidates else None


def jobs(table, runs):
    lines = []

    def add(problem, b, N, mode, seeds):
        T = steps_of(problem, b, N)
        done = runs.get((problem, b, N, T), {}).get(mode, {})
        lines.extend(f"{problem}, 16, w2, {b}, {mode}, {seed}, {N}, {T}" for seed in range(seeds) if seed not in done)

    specs = {N: recipes(table, N) for N in (5000, 50000)}
    for N, (joint, fallback) in specs.items():
        for problem in DATASETS:
            for mode in dict.fromkeys((joint, fallback)):
                add(problem, 4, N, mode, SEEDS)
    joint, fallback = specs[50000]
    stored = stored_minimum(table)
    for problem in DATASETS:
        if stored:
            add(problem, 4, 50000, joint + "+" + stored if joint != "P" else "P" + stored, SEEDS)
        for mode in dict.fromkeys(("P", joint, fallback)):
            add(problem, 8, 50000, mode, SEEDS_W8[problem])
        for operation in FORWARD:
            for fmt in ("fp6_e2m3", "fp4_e2m1"):
                if passes_both(table, 4, 5000, f"P{operation}.{fmt}")[0]:
                    add(problem, 4, 50000, f"P{operation}.{fmt}", SEEDS)
        if not passes_both(table, 4, 50000, "Fbf16")[0]:
            add(problem, 4, 50000, "Ffp16", SEEDS)
    return lines, specs, stored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folders", type=Path, nargs="*", default=[HERE / "bench"])
    parser.add_argument("--jobs", type=Path)
    parser.add_argument("--cases", action="store_true", help="the ops5 cases only")
    args = parser.parse_args()
    if args.cases:
        print_cases(load_cases(args.folders))
        return
    runs = load(args.folders)
    table = verdicts(runs)
    for (problem, b, N), rows in sorted(table.items()):
        print(f"\n{problem}, {'convolutional' if b == 0 else 'mixture 2-8' if b == -28 else f'weight {b}'}, N = {N} (reference seeds: P {len(runs[problem, b, N, steps_of(problem, b, N)].get('P', {}))})")
        for mode, (result, mean, se, k) in sorted(rows.items()):
            print(f"  {mode:52s} k {k:2d}  d {mean:+.4f} +- {se:.4f}  {result}")
    for problem, N in [(p, N) for p in DATASETS for N in (5000, 50000)]:  # the two code paths at fp32, paired by seed
        cell = runs.get((problem, 4, N, steps_of(problem, 4, N)), {})
        P, F = cell.get("P", {}), cell.get("Ffp32", {})
        seeds = sorted(set(P) & set(F))
        if seeds:
            d = np.log([P[s] / F[s] for s in seeds])
            print(f"\nP against Ffp32, {problem}, N = {N}: {len(seeds)} seeds, mean d {d.mean():+.2e}, max |d| {np.abs(d).max():.2e}")
    for N in (5000, 50000):
        print(f"\nN = {N}: " + ", ".join(f"{operation} {minimum(table, operation, N)}" for operation in OPERATIONS))
    lines, specs, stored = jobs(table, runs)
    for N, (joint, fallback) in specs.items():
        print(f"joint at N = {N}: {joint}; fallback: {fallback}")
    print(f"stored-parameter minimum at N = 50000: {stored}")
    if args.jobs:
        missing = [(cell, mode) for cell, rows in table.items() if cell[1] == 4 for mode, row in rows.items() if row[0] == "missing"]
        reference = [p for p in DATASETS if len(runs.get((p, 4, 5000, 16000), {}).get("Ffp32", {})) < SEEDS]
        if missing or reference:
            raise SystemExit(f"stage 1 incomplete: {len(missing)} arms missing seeds, Ffp32 N = 5000 missing for {reference}; no queue written")
        args.jobs.write_text("".join(line + "\n" for line in lines))
        print(f"{len(lines)} stage-2 runs written to {args.jobs}")
    else:
        print("\n".join(lines))


if __name__ == "__main__":
    main()
