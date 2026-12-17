"""Table II: Kurkin et al.'s parity-check benchmarks. Per arm and size, the mean over five seeds of
the lowest and the final exact TVD, the step of the mean curve's minimum, C and the per-step cost S R relative to their
S = R = 1000, and the prediction C + 1 = 1 / (4 / 2^n + 1 / N). Reads results/kurkin/*/ (run.npz curve columns: step,
TVD, ...; config.yaml).

    uv run python analysis/kurkin.py
"""

from pathlib import Path

import re

import numpy as np
import yaml

RUNS = Path(__file__).resolve().parents[1] / "results" / "kurkin"

for n in (12, 14, 16):
    for arm in ("theirs", "theirs-cos", "theirs-cos-eq", "recipe", "recipe-cos"):
        base = arm.split("-")[0]
        dirs = [d for d in sorted(RUNS.glob(f"kurkin-n{n}-{base}-seed*"))
                if re.fullmatch(rf"kurkin-n{n}-{base}-seed\d+{arm[len(base):]}", d.name)]
        if not dirs:
            continue
        curves = np.array([np.load(d / "run.npz")["curve"] for d in dirs])
        c = yaml.safe_load((dirs[0] / "config.yaml").read_text())
        steps, tvd = curves[0, :, 0], curves[:, :, 1]
        mean = tvd.mean(axis=0)
        if arm == "theirs-cos":
            baseline_min = mean.min()
        elif arm == "recipe-cos":
            hits = steps[mean <= baseline_min]
            print("First step matching or beating the baseline minimum:", hits[0] if hits.size else "never")
            best = mean.argmin()
            print(f"Minimum mean TVD {mean[best]:.5f}, runs ending higher than at this step: "
                  f"{sum(tvd[:, -1] > tvd[:, best])}/{len(tvd)}")
        print(f"n = {n:2d} {arm:10s}: lowest {tvd.min(1).mean():.3f}, final {tvd[:, -1].mean():.5f} +/- {tvd[:, -1].std(ddof=1):.5f}, mean curve lowest "
              f"at step {steps[mean.argmin()]:.0f}; S = {c['S']}, R = {c['R']}, C = {c['C']:.0f}, "
              f"S R / 10^6 = {c['S'] * c['R'] / 1e6:.2f}")
    print(f"n = {n:2d} prediction C + 1 = {1 / (4 / 2**n + 1 / 2000):.0f}")
