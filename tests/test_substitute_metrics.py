import importlib.util
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = REPO_DIR / "experiments" / "programmes" / "substitution-evaluation" / "substitute-quality-metrics"

# other experiments also have their own modules, so this one loads under its own name
_spec = importlib.util.spec_from_file_location("substitute_quality_metrics", EXPERIMENT_DIR / "substitute_metrics.py")
metrics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(metrics)


# ======================================
# Helpers
# ======================================


def sentence(index, source, substitute, found, label="person"):
    """One rebuilt sentence holding one gold entity, its substitute record and its prediction."""
    tokens = ["He", "met"] + substitute.split()
    rebuilt = {"tokenized_text": tokens, "ner": [[2, len(tokens) - 1, label]]}
    record = {"sentence_index": index, "original_text": source, "generated_text": substitute}
    pred = [{"text": substitute, "label": label, "score": 0.9}] if found else []
    return rebuilt, {"labels": [label], "pred": pred}, record


def score(*sentences):
    rebuilt, predictions, substitutes = zip(*sentences)
    return metrics.protected_scores(list(rebuilt), list(predictions), list(substitutes))


# ======================================
# Tests
# ======================================


@pytest.mark.parametrize(
    "source, substitute, expected",
    [
        ("Ivan Horvat", "ivan horvat", "copied"),
        ("Ivan Horvat", "Ivan Horvath", "near-copied"),
        ("Ivan Horvat", "Dr. Ivan Horvat", "contained"),
        ("Dr. Ivan Horvat", "Ivan Horvat", "contained"),
        ("Ivan Horvat", "Ana Novak", "clean"),
        ("12 March 2019", "15 March 2019", "clean"),
        ("Ana", "Anabel", "clean"),
        ("Ana", "ana", "copied"),
    ],
)
def test_copy_class_names_each_kind(source, substitute, expected):
    assert metrics.copy_class(source, substitute) == expected


def test_protected_scores_charge_copies_and_near_copies_as_misses():
    scores = score(
        sentence(0, "Ivan Horvat", "Ana Novak", found=True),
        sentence(1, "Ivan Horvat", "Ivan Horvat", found=True),
        sentence(2, "Ivan Horvat", "Ivan Horvath", found=True),
        sentence(3, "Ivan Horvat", "Dr. Ivan Horvat", found=True),
        sentence(4, "12 March 2019", "15 March 2019", found=True, label="date"),
        sentence(5, "Ana", "Anabel", found=True),
    )

    assert (scores["tp"], scores["fp"], scores["fn"], scores["charged"]) == (3, 0, 3, 3)
    assert scores["precision"] == 1.0
    assert scores["recall"] == 0.5
    assert scores["f1"] == pytest.approx(2 / 3)


def test_protected_scores_keep_a_wrong_prediction_as_false_positive():
    rebuilt, prediction, record = sentence(0, "Ivan Horvat", "Ana Novak", found=True)
    prediction["pred"].append({"text": "Ana", "label": "person", "score": 0.6})

    scores = metrics.protected_scores([rebuilt], [prediction], [record])

    assert (scores["tp"], scores["fp"], scores["fn"]) == (1, 1, 0)


def test_protected_scores_charge_gold_with_two_sources_when_either_is_copied():
    rebuilt, prediction, copied = sentence(0, "Marko Kovac", "Marko Kovac", found=True)
    clean = {**copied, "original_text": "Ana Novak"}

    scores = metrics.protected_scores([rebuilt], [prediction], [copied, clean])

    assert (scores["tp"], scores["fp"], scores["fn"], scores["charged"]) == (0, 0, 1, 1)


# ======================================
# Substitute statistics
# ======================================


def record(index, label, source, substitute, schema_ok=True, cut_off=False):
    return {
        "sentence_index": index,
        "label": label,
        "original_text": source,
        "generated_text": substitute,
        "schema_ok": schema_ok,
        "cut_off": cut_off,
    }


TOY_SUBSTITUTES = [
    record(0, "person", "Ivan Horvat", "Ivan Horvat"),
    record(1, "person", "Ivan Horvat", "Ivan Horvath"),
    record(2, "person", "Ana Novak", "Dr. Ana Novak"),
    record(3, "person", "Marko Kos", "John Doe"),
    record(4, "person", "Petra Zor", " john doe "),
    record(5, "date", "12 March 2019", "15 March 2019"),
    record(6, "person", "Luka Bor", "", schema_ok=False),
    record(7, "person", "Eva Maj", "John Doe", cut_off=True),
]


def test_substitute_statistics_match_a_toy_file():
    stats = metrics.substitute_statistics(TOY_SUBSTITUTES)

    assert stats["n"] == 8
    assert (stats["copied"], stats["near_copied"], stats["contained"]) == (1 / 8, 1 / 8, 1 / 8)
    assert stats["charged"] == 3 / 8
    # six distinct substitutes (john doe thrice, one empty) over seven distinct sources
    assert stats["distinct_per_source"] == 6 / 7
    # john doe takes three, the other four substitutes one each
    assert stats["top_five_share"] == 7 / 8
    assert (stats["empty"], stats["schema_broken"], stats["cut_off"]) == (1, 1, 1)
    ratios = [1, 12 / 11, 13 / 9, 8 / 9, 8 / 9, 1, 0, 8 / 7]
    assert stats["mean_length_ratio"] == pytest.approx(sum(ratios) / 8)


def test_substitute_rows_let_the_statistics_group_by_label():
    rows = [row for row in metrics.substitute_rows(TOY_SUBSTITUTES) if row["label"] == "date"]

    stats = metrics.aggregate_rows(rows)

    assert (stats["n"], stats["charged"], stats["distinct_per_source"]) == (1, 0.0, 1.0)


def test_source_text_share_counts_sources_still_in_the_rebuilt_text():
    rebuilt = [{"text": "He met IVAN HORVAT today"}, {"text": "He met Ana"}, {"text": "Ana left"}]
    substitutes = [
        record(0, "person", "Ivan Horvat", "Ivan Horvat"),
        record(1, "person", "Ana Novak", "Ana Kos"),
        record(2, "person", "Ana", "Ana"),
    ]

    assert metrics.source_text_share(rebuilt, substitutes) == 0.5


def test_source_text_share_finds_a_source_whose_tokens_the_rebuild_could_not_replace():
    # the gold text joins spaCy's tokens with spaces, the unit's text keeps its own spacing
    rebuilt = [{"text": "Rewe-Zentral AG appealed"}]
    substitutes = [record(0, "organization", "Rewe - Zentral AG", "Nordhandel GmbH")]

    assert metrics.source_text_share(rebuilt, substitutes) == 1.0
