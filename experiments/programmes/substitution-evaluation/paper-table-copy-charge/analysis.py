"""Analysis of the paper-table-copy-charge experiment.

Describes the inputs it reads: the paper's original and substituted test sets,
GLiNER's saved predictions on each, and each model's replacement file. The
scoring tables follow once the clauses are registered. The scoping tables were
counted once, at planning.

Args:
    none; paths are fixed relative to the repository root

Example:
    PYTHONPATH=. .venv/bin/python experiments/programmes/substitution-evaluation/paper-table-copy-charge/analysis.py
"""

import json
import sys
from pathlib import Path

EXPERIMENTS = next(p for p in Path(__file__).resolve().parents if p.name == "experiments")
sys.path.insert(0, str(EXPERIMENTS / "tools"))

from analysis_helpers import (  # noqa: E402
    REPO_DIR,
    dataset_fields_rows,
    dataset_statistics_rows,
    dataset_summary_rows,
    load_runs,
    load_test_set,
    saved_predictions,
    substituted_statistics_rows,
)
from table_rules import save_table  # noqa: E402


# ======================================
# Constants
# ======================================


EXPERIMENT_DIR = Path(__file__).resolve().parent
TABLES_DIR = EXPERIMENT_DIR / "tables"
DATASETS = ["synthetic-pii", "conll2003"]

# the fixed scores keep every gold label on both datasets ([fixed-scoring-significance:D7])
FIXED_LABEL_FILTER = "none"


# ======================================
# Dataset statistics
# ======================================


def input_statistics_rows(runs: list) -> list:
    """Per test set: its saved predictions and the source texts of its replacement file."""
    rows = []
    for run in runs:
        sentences = saved_predictions(run["dataset"], FIXED_LABEL_FILTER, run["id"])
        replacements = None
        if run["id"] != "original":
            with open(REPO_DIR / run["replacements"], "r", encoding="utf8") as f:
                replacements = json.load(f)
        rows.append({
            "test_set": f"{run['dataset']}/{run['id']}",
            "dataset": run["dataset"],
            "sentences": len(sentences),
            "gold_entities": sum(len(s["gold"]) for s in sentences),
            "predicted_entities": sum(len(s["pred"]) for s in sentences),
            "replacement_sources": len(replacements) if replacements is not None else None,
            "blank_substitutes": sum(not str(v).strip() for v in replacements.values()) if replacements else None,
        })
    return sorted(rows, key=lambda row: (row["dataset"], -row["gold_entities"]))


# ======================================
# Main function
# ======================================


def main():
    runs = load_runs()

    # describe the test sets, the saved predictions and the replacement files
    for dataset in DATASETS:
        examples = load_test_set(dataset, "original")
        save_table(dataset_statistics_rows(examples, dataset), TABLES_DIR / f"dataset-{dataset}-statistics.csv")
        save_table(dataset_summary_rows(examples, dataset), TABLES_DIR / f"dataset-{dataset}-summary.csv")
        save_table(dataset_fields_rows(examples), TABLES_DIR / f"dataset-{dataset}-fields.csv")
    save_table(substituted_statistics_rows(runs), TABLES_DIR / "dataset-substituted-test-sets-statistics.csv")
    save_table(input_statistics_rows(runs), TABLES_DIR / "dataset-saved-predictions-statistics.csv")


if __name__ == "__main__":
    main()
