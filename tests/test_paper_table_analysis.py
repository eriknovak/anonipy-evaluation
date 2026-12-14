import importlib.util
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = REPO_DIR / "experiments" / "programmes" / "substitution-evaluation" / "paper-table-copy-charge"

# other experiments also have their own analysis modules, so this one loads under its own name
_spec = importlib.util.spec_from_file_location("paper_table_analysis", EXPERIMENT_DIR / "analysis.py")
analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analysis)


# ======================================
# Tests
# ======================================


def test_left_in_place_misses_drop_a_repeated_prediction_once():
    # one sentence: two distinct false positives, one of them predicted twice
    counts = np.array([[0, 2, 0, 0]])
    sentences = [{
        "gold": [],
        "pred": [
            {"text": "582913", "label": "number"},
            {"text": "582913", "label": "number"},
            {"text": "Ana", "label": "person"},
        ],
    }]
    standing = [(0, "582913", "other")]

    adjusted = analysis.left_in_place_counts(counts, sentences, standing)

    assert adjusted.tolist() == [[0, 1, 1]]
