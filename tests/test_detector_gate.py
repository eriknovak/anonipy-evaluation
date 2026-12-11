import importlib.util
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = REPO_DIR / "experiments" / "programmes" / "substitution-evaluation" / "substitute-quality-metrics"

# other experiments also have an analysis module, so this one loads under its own name
_spec = importlib.util.spec_from_file_location("substitute_quality_analysis", EXPERIMENT_DIR / "analysis.py")
analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analysis)


# ======================================
# Helpers
# ======================================


def unit(language, gold, pred):
    return {
        "language": language,
        "gold": [{"text": t, "label": label} for t, label in gold],
        "pred": [{"text": t, "label": label, "score": 0.9} for t, label in pred],
    }


# ======================================
# Tests
# ======================================


def test_gate_scores_each_dataset_and_each_language_of_a_multilingual_one():
    predictions = {
        "mapa": [
            unit("Greek", [("Ana", "person"), ("Atene", "location")], [("Ana", "person"), ("Atene", "location")]),
            unit("Maltese", [("Ġorġ", "person"), ("Malta", "location")], [("Ġorġ", "location")]),
        ],
        "tab": [unit("English", [("Bob", "person")], [("Bob", "person"), ("Court", "organization")])],
    }

    by_dataset, by_language = analysis.gate_rows(predictions, gate_f1=0.5)

    rows = {row["dataset"]: row for row in by_dataset}
    # mapa: 2 true positives, 1 false positive, 2 misses
    assert rows["mapa"]["exact_f1"] == pytest.approx(2 * (2 / 3) * (2 / 4) / (2 / 3 + 2 / 4))
    assert rows["tab"]["exact_precision"] == pytest.approx(0.5)
    assert {row["language"]: row["passes_gate"] for row in by_language} == {"Greek": "yes", "Maltese": "no"}
