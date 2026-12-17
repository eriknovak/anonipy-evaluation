"""Describe the test sets of the prompt-language-effect experiment.

Writes the statistics tables of the two test sets to tables/.

Example:
    PYTHONPATH=. .venv/bin/python \
        experiments/programmes/substitution-evaluation/prompt-language-effect/analysis.py
"""

import json
import sys
from pathlib import Path

import yaml

EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR.parents[2] / "tools"))

from analysis_helpers import (  # noqa: E402
    REPO_DIR,
    dataset_fields_rows,
    dataset_statistics_rows,
    dataset_summary_rows,
)
from table_rules import save_table  # noqa: E402

from src.utils.vllm_label_generator import substitute_requests  # noqa: E402


# ======================================
# Constants
# ======================================


TABLES_DIR = EXPERIMENT_DIR / "tables"
RUN_MAP_PATH = EXPERIMENT_DIR / "configs" / "ablation-prompt-language.yaml"
JUDGE_PATH = EXPERIMENT_DIR / "configs" / "judge-substitute-fit.yaml"


# ======================================
# Dataset statistics
# ======================================


def substituted_entities(examples: list, person_labels: dict) -> dict:
    """The substituted entities and the persons among them per language.

    A span labelled twice is substituted once, so these counts are below the labelled entities.
    """
    counts = {}
    for request in substitute_requests(examples, run_seed=0):
        language = examples[request["sentence_index"]]["language"]
        persons = {label.casefold() for label in person_labels[language]}
        row = counts.setdefault(language, {"substituted_entities": 0, "substituted_persons": 0})
        row["substituted_entities"] += 1
        row["substituted_persons"] += request["label"].casefold() in persons
    return counts


# ======================================
# Main function
# ======================================


def main():
    run_map = yaml.safe_load(RUN_MAP_PATH.read_text(encoding="utf8"))
    person_labels = yaml.safe_load(JUDGE_PATH.read_text(encoding="utf8"))["person_labels"]

    # describe the test sets the runs consume
    for dataset, path in run_map["originals"].items():
        examples = json.loads((REPO_DIR / path).read_text(encoding="utf8"))
        statistics = dataset_statistics_rows(examples, dataset)
        if dataset == "synthetic-pii":
            counts = substituted_entities(examples, person_labels)
            statistics = [{**row, **counts[row["language"]]} for row in statistics]
        save_table(statistics, TABLES_DIR / f"dataset-{dataset}-statistics.csv")
        save_table(dataset_summary_rows(examples, dataset), TABLES_DIR / f"dataset-{dataset}-summary.csv")
        save_table(dataset_fields_rows(examples), TABLES_DIR / f"dataset-{dataset}-fields.csv")


if __name__ == "__main__":
    main()
