"""Their selection and evaluation of a guideline-arm repeat, run on the saved checkpoints.

Scores every checkpoint of every start with paper_experiments.cw_followup_fit.evaluate on grid A (J and P from
curve_scores), selects one with select_checkpoint (lowest J, then the lowest P within 0.01 of it), and evaluates the
selected parameters on the final F grid (101 betas), as run_fit does
(cw_followup_fit.py:332-445). Writes metrics.json (with the published repeat's values beside) and evaluation.npz into
the repeat folder.

Run with the iqp-cond pinned environment (their library at f90875d), after guideline.py:
    OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu $IQP_COND_REPO/.venv/bin/python \
        experiments/published_recipes/curie_weiss/evaluate.py RUN_FOLDER/repeat<r>
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from published import published_fit  # noqa: E402

from paper_experiments.cw_followup_config import protocol, selection_betas, stage_betas  # noqa: E402
from paper_experiments.cw_followup_fit import evaluate  # noqa: E402
from paper_experiments.cw_followup_metrics import curve_scores  # noqa: E402
from paper_experiments.cw_followup_metrics import select_checkpoint  # noqa: E402

FAMILY = "shared_twisted_parity"


def main(folder):
    folder = Path(folder)
    settings = json.loads((folder / "config.json").read_text())
    candidate = settings["candidate"]
    scale, kappa = candidate["beta_scale"], candidate["kappa"]
    spec = protocol()
    records, params = [], []
    for path in sorted(folder.glob("start-*.npz")):
        start = int(path.stem.split("-")[1])
        with np.load(path) as archive:
            for step, theta in zip(archive["checkpoint_steps"], archive["checkpoint_params"], strict=True):
                report = evaluate(FAMILY, selection_betas(spec), theta, scale, kappa=kappa)
                scores = curve_scores(report["tvd"], report["magnetization_error"], report["heat_error"],
                                      report["beta"])
                records.append(dict(step=int(step), start=start, **scores))
                params.append(theta)
    selected = select_checkpoint(records)
    best = params[records.index(selected)]
    report = evaluate(FAMILY, stage_betas(spec, "final"), best, scale, kappa=kappa)
    scores = curve_scores(report["tvd"], report["magnetization_error"], report["heat_error"], report["beta"])
    np.savez(folder / "evaluation.npz", best_params=best, **report)
    published = json.loads((published_fit(settings["repeat"]) / "metrics.json").read_text())
    keys = ("mean_tvd", "max_tvd", "J", "P", "selected_start", "selected_step")
    result = dict(**scores, selected_start=selected["start"], selected_step=selected["step"],
                  selection_J=selected["J"], selection_P=selected["P"], checkpoints=records,
                  published={key: published[key] for key in keys})
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: [result[key], published[key]] for key in keys}))


if __name__ == "__main__":
    main(sys.argv[1])
