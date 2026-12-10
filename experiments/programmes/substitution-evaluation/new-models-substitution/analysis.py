"""Analysis of the new-models-substitution experiment.

Regenerates the tables the record cites from the test sets; for now, the size,
fields and statistics of the two original test sets every model substitutes.

Args:
    none; paths are fixed relative to the repository root

Example:
    PYTHONPATH=. .venv/bin/python experiments/programmes/substitution-evaluation/new-models-substitution/analysis.py
"""

import json
import sys
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR.parents[2] / "tools"))

from analysis_helpers import (  # noqa: E402
    REPO_DIR,
    dataset_fields_rows,
    dataset_statistics_rows,
    dataset_summary_rows,
)
from table_rules import save_table  # noqa: E402


# ======================================
# Constants
# ======================================


TABLES_DIR = EXPERIMENT_DIR / "tables"
# the original test sets as the earlier experiment copied them from the first author
COPIED_DIR = REPO_DIR / "data" / "experiments" / "fixed-scoring-significance" / "raw"
DATASETS = ["synthetic-pii", "conll2003"]


# ======================================
# Main function
# ======================================


def main():

    # describe the test sets the runs consume
    TABLES_DIR.mkdir(exist_ok=True)
    for dataset in DATASETS:
        with open(COPIED_DIR / f"{dataset}-test-sets" / "original.json", "r", encoding="utf8") as f:
            examples = json.load(f)
        for kind, rows in [
            ("statistics", dataset_statistics_rows(examples, dataset)),
            ("summary", dataset_summary_rows(examples, dataset)),
            ("fields", dataset_fields_rows(examples)),
        ]:
            save_table(rows, TABLES_DIR / f"dataset-{dataset}-{kind}.csv")
            print(f"dataset-{dataset}-{kind}: {len(rows)} rows")


if __name__ == "__main__":
    main()
