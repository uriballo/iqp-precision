"""Figures 5 and 9 with cosine decay.

Figure 5 averages the last three readouts. For equal compute each schedule
ends at the matched budget, so we compare the final readout for each seed.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
import paper_figures as pf

EQ_SETTINGS = [
    "ising-n16-w2-b4",
    "ising-n16-square-b4",
    "teacher-n16-w2-b4",
    "mnist-n16-w2-b4",
    "bas-n16-heavyhex-conv",
]


def fig3():
    print("Fig. 5a S =", pf.COUNT_S, "Fig. 5b R/C =", [x for _, x in pf.MULTS])
    for step in (4000, 16000):
        samples, obs = pf.paired_gaps(step)
        print(step, "median absolute gaps [%]")
        for panel in (samples, obs):
            print(np.median(np.abs(panel), axis=(0, 2)).round(3))
    print("Final median gaps by setting [%], four sample pairs and five observable pairs")
    for (tag, _, _), s, r in zip(pf.COUNT_SETTINGS, samples, obs):
        print(tag, np.median(s, axis=1).round(2), np.median(r, axis=1).round(2))


def equal_compute():
    arms = ["Ck0.25", "Ck0.5", "Ck2", "Ck4", "Rf256", "Rf1000", "Cs0.25", "Cs4"]
    runs = {}
    counts = {}
    with (pf.DECAY / "manifest.csv").open() as f:
        for row in csv.DictReader(f):
            if row["panel"] != "table3":
                continue
            setting, suffix = row["file"].split("-seed")
            tag, arm = setting.rsplit("-", 1)
            seed = int(suffix.split("-")[0])
            with np.load(pf.DECAY / "table3" / row["file"]) as z:
                assert z["done"] and z["curve"][-1, 0] == int(row["steps"])
                runs.setdefault((tag, arm), {})[seed] = z["curve"][-1, -2]
            if arm == "C":
                counts[tag] = int(row["R_per_bandwidth"])
    followup_dir = pf.DECAY / "table3_followup"
    followup_runs = {}
    if followup_dir.exists():
        for path in sorted(followup_dir.glob("*.npz")):
            setting, suffix = path.stem.split("-seed")
            tag, arm = setting.rsplit("-", 1)
            seed = int(suffix.split("-")[0])
            with np.load(path) as z:
                assert z["done"]
                followup_runs.setdefault((tag, arm), {})[seed] = z["curve"][-1, -2]
    print("Equal compute, median change [%]", arms)
    for tag in EQ_SETTINGS:
        baseline = runs[tag, "C"]
        changes = []
        for arm in arms:
            if (tag, arm) in runs:
                values = runs[tag, arm]
                ref = baseline
            elif (tag, arm) in followup_runs and (tag, "C") in followup_runs:
                values = followup_runs[tag, arm]
                ref = followup_runs[tag, "C"]
            else:
                changes.append("--")
                continue
            assert values.keys() == ref.keys() == set(range(5))
            change = np.median([100 * (values[s] / ref[s] - 1) for s in ref])
            changes.append(f"{change:+.1f}")
        print(tag, counts[tag], *changes)


if __name__ == "__main__":
    fig3()
    equal_compute()
    print("Additional constant-step sweep, median gap at R=C [%]")
    for _, tag, *_ in pf.COUNT_SETTINGS:
        ref = pf._count_final(tag, "all", "fp32-lr0.01")
        run = pf._count_final(tag, "C", "fp32-lr0.01")
        if run:
            print(tag, np.median([100 * (run[s] / ref[s] - 1) for s in run]))

    print("Constant vs cosine at matched counts, paired change [%]")
    for tag in ("ising-n16-w2-b4", "teacher-n16-w2-b4"):
        for mode in ("C", "Ck0.25", "Ck0.125"):
            decay = pf._count_final(tag, mode, "fp32-cos-lr0.01")
            gaps = []
            for seed in range(5):
                path = pf.RUNS / "constant_matched" / f"{tag}-{mode}-seed{seed}-fp32-lr0.01.npz"
                with np.load(path) as fixed:
                    gaps.append(100 * (fixed["curve"][-3:, -2].mean() / decay[seed] - 1))
            print(tag, mode, "median", round(np.median(gaps), 2), "seeds", np.round(gaps, 2))
