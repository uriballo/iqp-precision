"""Paired format comparisons for the cosine runs, using each run's final readout."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from experiments.precision_study.ops_score import outcome, verdict

RESULTS = Path(__file__).resolve().parents[1] / "results/cosine"
MIXED = "Pbase.bf16+phase_gradient.nvfp4"
VALIDATION_PANELS = ("fig6_g", "fig6_t", "fig6_v", "fig6_v_proportional")


def runs(*panels):
    """{tag: {mode: {seed: final MMD^2}}} over finished runs."""
    cells = defaultdict(lambda: defaultdict(dict))
    for panel in panels:
        for path in sorted((RESULTS / panel).glob("*.npz")):
            prefix, rest = path.stem.split("-seed")
            tag, mode = prefix.rsplit("-", 1)
            seed, suffix = rest.split("-", 1)
            suffix = ("-" + suffix).replace("-cos", "").removesuffix("-initdata")
            tag += suffix
            value = outcome(path)
            if value is not None:
                cells[tag][mode][int(seed)] = value
    return cells


def ratios(mode, *panels):
    """{tag: per-seed ratios of final MMD^2 against the paired fp32 run}."""
    out = {}
    for tag, modes in runs(*panels).items():
        if mode in modes and "P" in modes:
            seeds = sorted(set(modes[mode]) & set(modes["P"]))
            out[tag] = np.array([modes[mode][k] / modes["P"][k] for k in seeds])
    return out


def comparisons(*panels):
    cells = runs(*panels)
    scores = {}
    for tag, modes in cells.items():
        scores[tag] = {}
        for mode, values in modes.items():
            ref = "P" if mode.startswith("P") else "Ffp32"
            if mode == ref:
                continue
            status, mean, se, k = verdict(values, modes.get(ref, {}))
            if status != "missing":
                scores[tag][mode] = mean, se, status, k
    return scores


if __name__ == "__main__":
    import math
    from collections import Counter

    from scipy.stats import t

    fp16 = "Pbase.fp16+ratios.bf16+phase_gradient.nvfp4"

    def teacher_scores(folder, mode):
        values = {}
        for seed in range(5):
            name = f"teacher-n16-own-b4-{mode}-seed{seed}-cos-warm-N1000000.npz"
            with np.load(RESULTS.parent / "formats_datasize" / folder / name) as fit:
                assert fit["done"] and fit["curve"][-1, 0] == 16000
                values[seed] = fit["curve"][-1, 4]
        return values

    for folder, modes in [
        ("followup", [fp16]),
        ("fits", [MIXED, "Pgemm_inputs.bf16", "Pgemm_inputs.fp16", "Pphase_gradient.nvfp4"]),
    ]:
        reference = teacher_scores(folder, "P")
        for mode in modes:
            values = teacher_scores(folder, mode)
            changes = [100 * (values[k] / reference[k] - 1) for k in reference]
            status, d, se, k = verdict(values, reference)
            upper = d + t.ppf(0.95, k - 1) * se
            print("Million-point teacher, median, geometric mean and upper bound [%]",
                  mode, status, np.median(changes), 100 * math.expm1(d), 100 * math.expm1(upper))

    scores = comparisons(*VALIDATION_PANELS)
    highn_scores = comparisons("highn_followup")
    for mode in (MIXED, "Pgemm_inputs.fp8_e4m3"):
        paired = ratios(mode, *VALIDATION_PANELS)
        combined_scores = dict(scores)
        if mode == MIXED:
            paired.update(ratios(mode, "highn_followup"))
            combined_scores.update(highn_scores)
        changes = 100 * (np.concatenate(list(paired.values())) - 1)
        medians = [100 * (np.median(x) - 1) for x in paired.values()]
        print(
            mode, len(paired), "settings, median range [%]", min(medians), max(medians)
        )
        print(
            len(changes),
            "pairs, below -5% / above +5%",
            sum(changes < -5),
            sum(changes > 5),
        )
        print(mode, Counter(row[mode][2] for row in combined_scores.values() if mode in row))
        for tag, row in combined_scores.items():
            if mode in row and row[mode][2] != "pass":
                d, se, status, k = row[mode]
                upper = d + t.ppf(0.95, k - 1) * se
                print(tag, k, status, "mean change and upper bound [%]",
                      round(100 * math.expm1(d), 2), round(100 * math.expm1(upper), 2))
                if mode == MIXED:
                    print("paired changes [%]", np.round(100 * (paired[tag] - 1), 2))
    fp64 = "Pbase.fp64+statistics.fp64+gemm_accumulate.fp64+backward_accumulate.fp64"
    checks = ratios(fp64, *VALIDATION_PANELS, "fp64")
    differences = 100 * np.abs(np.concatenate(list(checks.values())) - 1)
    print("fp64 vs fp32, pairs and largest absolute change [%]", len(differences), differences.max())

    print("fp16 forward vs fp32, geometric mean change and one-sided upper bound [%]")
    fp16_rows = []
    for panels in (
        ("fig6_g", "fig6_t", "fig6_v", "fp16_g", "fp16_t", "fp16L_t", "fp16L_v"),
        ("fp16_followup",),
        ("highn_followup",),
    ):
        paired_fp16 = ratios(fp16, *panels)
        for tag, row in comparisons(*panels).items():
            if fp16 in row:
                d, se, status, k = row[fp16]
                upper = d + t.ppf(0.95, k - 1) * se
                med = float(100 * (np.median(paired_fp16[tag]) - 1))
                fp16_rows.append((tag, k, status, med))
                print(tag, k, status, round(med, 3), round(100 * math.expm1(d), 3), round(100 * math.expm1(upper), 3))
    print("fp16 combined summary:", len(fp16_rows), "settings,", sum(r[1] for r in fp16_rows), "pairs,",
          Counter(r[2] for r in fp16_rows))
    for tag, row in comparisons("fig4_t", "fig4_r", "fig6_t").items():
        if tag.startswith(("ising-n16", "teacher-n16")) and "-b8" not in tag:
            print(tag, {mode: result[2] for mode, result in row.items()})
