"""Where the published Curie-Weiss experiment lives: the iqp-cond repo and its final-stage fits of C-IQP (TP)."""

import json
import sys
import os
from pathlib import Path

REPO = Path(os.environ.get("IQP_COND_REPO", "../iqp-cond"))  # the published code
PUBLISHED = REPO / "results/cw-twisted-hpo-20261018/results/campaign/final"
sys.path.insert(0, str(REPO))


def published_fit(repeat: int) -> Path:
    """The published fit directory of one final-stage repeat (trial 55)."""
    for job in sorted((PUBLISHED / "fits").glob("*/job.json")):
        value = json.loads(job.read_text())
        if value["repeat"] == repeat and value["trial_id"] == 55 and value["stage"] == "final":
            return job.parent
    raise FileNotFoundError(f"no published final fit for repeat {repeat}")
