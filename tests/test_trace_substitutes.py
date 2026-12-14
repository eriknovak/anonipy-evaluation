import importlib.util
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = REPO_DIR / "experiments" / "programmes" / "substitution-evaluation" / "paper-table-copy-charge"

# other experiments also have their own modules, so this one loads under its own name
_spec = importlib.util.spec_from_file_location("paper_table_trace_substitutes", EXPERIMENT_DIR / "trace_substitutes.py")
trace = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trace)


# ======================================
# Helpers
# ======================================


def example(text, tokens, ner):
    """A GLiNER example: its text, tokens and gold spans as [start, end, label]."""
    return {"text": text, "language": "English", "tokenized_text": tokens, "ner": ner}


ORIGINAL = example(
    "Ivan Novak paid on October 1, 2023 in Ljubljana.",
    ["Ivan", "Novak", "paid", "on", "October", "1", ",", "2023", "in", "Ljubljana", "."],
    [[0, 1, "person"], [4, 7, "date"], [9, 9, "city"]],
)


def by_source(records):
    return {record["original_text"]: record for record in records}


# ======================================
# Tests
# ======================================


def test_trace_recovers_the_sentences_own_substitute_over_the_files():
    substituted = example(
        "Janez Horvat paid on October 1, 2023 in Celje.",
        ["Janez", "Horvat", "paid", "on", "October", "1", ",", "2023", "in", "Celje", "."],
        [[0, 1, "person"], [9, 9, "city"]],
    )
    # the file keeps the substitute another sentence got for the same names
    replacements = {"Ivan Novak": "Marko Kos", "Ljubljana": "Maribor", "October 1 , 2023": "May 5, 2020"}

    records = by_source(trace.trace_substitutes([ORIGINAL], [substituted], replacements))

    assert records["Ivan Novak"]["generated_text"] == "Janez Horvat"
    assert records["Ljubljana"]["generated_text"] == "Celje"
    assert records["Ivan Novak"]["traced_by"] == "alignment"


def test_trace_falls_back_to_the_file_for_a_source_the_rebuild_never_placed():
    substituted = example(
        "Janez Horvat paid on October 1, 2023 in Celje.",
        ["Janez", "Horvat", "paid", "on", "October", "1", ",", "2023", "in", "Celje", "."],
        [[0, 1, "person"], [9, 9, "city"]],
    )
    replacements = {"Ivan Novak": "Janez Horvat", "Ljubljana": "Celje", "October 1 , 2023": "May 5, 2020"}

    records = by_source(trace.trace_substitutes([ORIGINAL], [substituted], replacements))

    assert records["October 1 , 2023"]["generated_text"] == "May 5, 2020"
    assert records["October 1 , 2023"]["traced_by"] == "replacement file"


def test_trace_marks_a_gold_entity_no_source_explains():
    substituted = example(
        "Janez Horvat paid on October 1, 2023 in Celje.",
        ["Janez", "Horvat", "paid", "on", "October", "1", ",", "2023", "in", "Celje", "."],
        # the rebuild also annotated "paid", which no source produced
        [[0, 1, "person"], [2, 2, "person"], [9, 9, "city"]],
    )
    replacements = {"Ivan Novak": "Janez Horvat", "Ljubljana": "Celje", "October 1 , 2023": "May 5, 2020"}

    records = trace.trace_substitutes([ORIGINAL], [substituted], replacements)

    untraced = [r for r in records if r["traced_by"] == "untraced"]
    assert [(r["original_text"], r["generated_text"]) for r in untraced] == [("", "paid")]


@pytest.mark.parametrize(
    "substituted_text, span, substitute, expected",
    [
        ("Janez Horvat paid on October 1, 2023 in Celje.", (4, 7), "May 5, 2020", trace.SPACING),
        ("Janez Horvat paid on May 5, 2020 in Ljubljana.", (9, 9), " ", trace.EMPTY_REPLY),
        ("Ivan Novak paid on May 5, 2020 in Celje.", (0, 1), "Ivan Novak", trace.COPIED),
        ("Janez Horvat paid on May 5, 2020 in Celje.", (0, 1), "Janez Horvat", None),
    ],
)
def test_left_in_place_cause_takes_the_first_cause_that_fits(substituted_text, span, substitute, expected):
    substituted = example(substituted_text, substituted_text.split(), [])

    assert trace.left_in_place_cause(ORIGINAL, substituted, span, substitute) == expected


def test_left_in_place_cause_names_a_source_repeated_in_its_sentence():
    original = example(
        "Ana met Ana Kos.", ["Ana", "met", "Ana", "Kos", "."], [[0, 0, "person"], [2, 3, "person"]]
    )
    # "Ana" was replaced, but its text still stands inside "Ana Kos"
    substituted = example("Maja met Ana Kos.", ["Maja", "met", "Ana", "Kos", "."], [])

    assert trace.left_in_place_cause(original, substituted, (0, 0), "Maja") == trace.REPEATED
