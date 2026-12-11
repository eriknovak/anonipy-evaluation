import json
from collections import Counter
from pathlib import Path

import pytest

from src.utils.evaluate import get_true_entities
from src.utils.helpers import rebuild_test_set


# ======================================
# Constants
# ======================================


REPO_DIR = Path(__file__).resolve().parents[1]
PAPER_TEST_SETS = REPO_DIR / "data" / "experiments" / "fixed-scoring-significance" / "raw"
PAPER_REPLACEMENTS = {
    "synthetic-pii": REPO_DIR / "results" / "ollama" / "E3-JSI" / "gemma3_12b" / "replacements.json",
    "conll2003": REPO_DIR / "results" / "ollama" / "conll2003" / "replacements" / "gemma3_12b.json",
}


# ======================================
# Helpers
# ======================================


def sentence(text, tokens, ner):
    return {"text": text, "language": "English", "tokenized_text": tokens, "ner": ner}


def substitute(sentence_index, start_index, end_index, generated_text):
    return {
        "sentence_index": sentence_index,
        "start_index": start_index,
        "end_index": end_index,
        "generated_text": generated_text,
    }


def unique_text_substitutes(test_set, replacements):
    """The sentences whose entity texts occur at one span only, and their substitutes from a paper replacement file.

    The file maps each original text to one substitute, the last one generated,
    so only these sentences can be rebuilt from it; substitutes are indexed by
    position in the kept list.
    """
    spans = [
        {(ent["start_index"], ent["end_index"], ent["text"]) for ent in get_true_entities(ex["ner"], ex["tokenized_text"])}
        for ex in test_set
    ]
    text_count = Counter(text for sentence_spans in spans for _, _, text in sentence_spans)
    kept = [i for i, sentence_spans in enumerate(spans) if all(text_count[text] == 1 for _, _, text in sentence_spans)]
    substitutes = [
        substitute(position, start, end, replacements[text])
        for position, i in enumerate(kept)
        for start, end, text in spans[i]
    ]
    return kept, substitutes


# ======================================
# Tests
# ======================================


def test_substitute_replaces_entity_in_text_tokens_and_gold():
    test_set = [sentence("Ana Novak lives in Ljubljana.", ["Ana", "Novak", "lives", "in", "Ljubljana", "."],
                         [[0, 1, "person"], [4, 4, "city"]])]
    substitutes = [substitute(0, 0, 1, "Maja Kovač"), substitute(0, 4, 4, "Novo mesto")]

    rebuilt = rebuild_test_set(test_set, substitutes)

    assert rebuilt[0]["text"] == "Maja Kovač lives in Novo mesto."
    assert rebuilt[0]["tokenized_text"] == ["Maja", "Kovač", "lives", "in", "Novo", "mesto", "."]
    assert rebuilt[0]["ner"] == [[0, 1, "person"], [4, 5, "city"]]


def test_span_labelled_twice_is_replaced_once_under_both_labels():
    test_set = [sentence("Ana Novak called.", ["Ana", "Novak", "called", "."], [[0, 1, "person"], [0, 1, "name"]])]

    rebuilt = rebuild_test_set(test_set, [substitute(0, 0, 1, "Maja Kovač")])

    assert rebuilt[0]["text"] == "Maja Kovač called."
    assert sorted(rebuilt[0]["ner"]) == [[0, 1, "name"], [0, 1, "person"]]


def test_fields_other_than_text_and_gold_are_kept():
    test_set = [{**sentence("Bob left.", ["Bob", "left", "."], [[0, 0, "person"]]), "domain": "news"}]

    rebuilt = rebuild_test_set(test_set, [substitute(0, 0, 0, "Tim")])

    assert rebuilt[0]["domain"] == "news"
    assert test_set[0]["text"] == "Bob left."


def test_language_without_spacy_rules_rebuilds_with_the_multi_language_tokenizer():
    test_set = [{**sentence("Ġorġ Borg mar.", ["Ġorġ", "Borg", "mar", "."], [[0, 1, "person"]]), "language": "Maltese"}]

    rebuilt = rebuild_test_set(test_set, [substitute(0, 0, 1, "Marija Vella")])

    assert rebuilt[0]["tokenized_text"] == ["Marija", "Vella", "mar", "."]
    assert rebuilt[0]["ner"] == [[0, 1, "person"]]


@pytest.mark.parametrize("dataset", ["synthetic-pii", "conll2003"])
def test_reproduces_paper_test_set_where_entity_text_is_unique(dataset):
    original_path = PAPER_TEST_SETS / f"{dataset}-test-sets" / "original.json"
    if not original_path.exists():
        pytest.skip(f"paper test sets not found in {original_path.parent}")
    original = json.loads(original_path.read_text(encoding="utf8"))
    paper = json.loads((original_path.parent / "gemma3-12b.json").read_text(encoding="utf8"))
    replacements = json.loads(PAPER_REPLACEMENTS[dataset].read_text(encoding="utf8"))
    kept, substitutes = unique_text_substitutes(original, replacements)

    rebuilt = rebuild_test_set([original[i] for i in kept], substitutes)

    # gold as a set: some paper sets repeat a span, which no scoring counts twice
    mismatched = [
        i for i, example in zip(kept, rebuilt)
        if (example["text"], example["tokenized_text"], {tuple(ent) for ent in example["ner"]})
        != (paper[i]["text"], paper[i]["tokenized_text"], {tuple(ent) for ent in paper[i]["ner"]})
    ]
    assert kept and not mismatched, f"{len(mismatched)} of {len(kept)} sentences differ, first {mismatched[:5]}"
