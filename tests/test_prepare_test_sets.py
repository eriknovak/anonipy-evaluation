import sys
from pathlib import Path

import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = REPO_DIR / "experiments" / "programmes" / "substitution-evaluation" / "substitute-quality-metrics"
sys.path.insert(0, str(EXPERIMENT_DIR))

import prepare_test_sets as prep  # noqa: E402


# ======================================
# Helpers
# ======================================


def gold_texts(example):
    return [(" ".join(example["tokenized_text"][s:e + 1]), label) for s, e, label in example["ner"]]


# ======================================
# Tests
# ======================================


def test_mapa_row_keeps_mapped_labels_and_drops_the_rest():
    frame = pd.DataFrame([{
        "language": "en", "file_name": "doc_en", "sentence_number": 3,
        "tokens": ["Mr", "Ivan", "Horvat", "paid", "EUR", "5", "on", "12", "March", "2019", "."],
        "coarse_grained": ["O", "B-PERSON", "I-PERSON", "O", "B-AMOUNT", "I-AMOUNT", "O",
                           "B-DATE", "I-DATE", "I-DATE", "O"],
    }])

    examples, counts = prep.convert_units(prep.mapa_units(frame, {"en": "English"}), {"PERSON": "person",
                                                                                      "DATE": "date"})

    assert gold_texts(examples[0]) == [("Ivan Horvat", "person"), ("12 March 2019", "date")]
    assert examples[0]["language"] == "English"
    assert examples[0]["document"] == "doc_en"
    assert counts["dropped_AMOUNT"] == 1


def test_tab_document_keeps_offsets_through_line_breaks_and_picks_the_checked_annotator():
    text = "The applicant,  Galip\nYalman, was born in 1950 in Ankara."
    mention = {"start_offset": 16, "end_offset": 28, "entity_type": "PERSON", "identifier_type": "DIRECT"}
    frame = pd.DataFrame([
        {"doc_id": "001", "annotator_id": "annotator2", "quality_checked": ["annotator5"], "text": text,
         "entity_mentions": [{"start_offset": 42, "end_offset": 46, "entity_type": "DATETIME", "identifier_type": "QUASI"}]},
        {"doc_id": "001", "annotator_id": "annotator5", "quality_checked": ["annotator5"], "text": text,
         "entity_mentions": [mention, {"start_offset": 50, "end_offset": 56, "entity_type": "LOC", "identifier_type": "NO_MASK"}]},
    ])

    examples, _ = prep.convert_units(prep.tab_units(frame), {"PERSON": "person", "LOC": "location"})

    assert examples[0]["text"] == "The applicant, Galip Yalman, was born in 1950 in Ankara."
    assert gold_texts(examples[0]) == [("Galip Yalman", "person"), ("Ankara", "location")]
    assert examples[0]["annotator"] == "annotator5"


def test_tab_entity_keeps_the_most_protective_identifier_type_of_the_mentions_it_merges():
    text = "Mr Yalman met Mr Yalman."
    mentions = [
        {"start_offset": 3, "end_offset": 9, "entity_type": "PERSON", "identifier_type": "QUASI"},
        {"start_offset": 3, "end_offset": 9, "entity_type": "PERSON", "identifier_type": "DIRECT"},
        {"start_offset": 17, "end_offset": 23, "entity_type": "PERSON", "identifier_type": "NO_MASK"},
    ]
    frame = pd.DataFrame([
        {"doc_id": "001", "annotator_id": "annotator1", "quality_checked": ["annotator1"], "text": text,
         "entity_mentions": mentions},
    ])

    examples, _ = prep.convert_units(prep.tab_units(frame), {"PERSON": "person"})

    assert examples[0]["identifier_types"] == ["DIRECT", "NO_MASK"]


def test_ssj_sentence_places_tokens_in_its_text_line():
    conllu = (
        "# sent_id = ssj1.1.1\n"
        "# text = Janez Novak živi v Ljubljani.\n"
        "1\tJanez\tJanez\tPROPN\t_\t_\t_\t_\t_\tB-per\n"
        "2\tNovak\tNovak\tPROPN\t_\t_\t_\t_\t_\tI-per\n"
        "3\tživi\tživeti\tVERB\t_\t_\t_\t_\t_\tO\n"
        "4\tv\tv\tADP\t_\t_\t_\t_\t_\tO\n"
        "5\tLjubljani\tLjubljana\tPROPN\t_\t_\t_\t_\tSpaceAfter=No\tB-loc\n"
        "6\t.\t.\tPUNCT\t_\t_\t_\t_\t_\tO\n"
    )

    examples, _ = prep.convert_units(prep.ssj_units(conllu), {"per": "person", "loc": "location"})

    assert examples[0]["text"] == "Janez Novak živi v Ljubljani."
    assert gold_texts(examples[0]) == [("Janez Novak", "person"), ("Ljubljani", "location")]
    assert examples[0]["sentence_id"] == "ssj1.1.1"


def test_chunks_end_between_sentences_and_keep_each_mention_whole():
    text = "Ana Novak was born. She left Ljubljana in May. The Court disagreed."
    spans = [(0, 9, "PERSON"), (29, 38, "LOC"), (42, 45, "DATETIME")]
    unit = {"text": text, "language": "English", "spans": spans, "fields": {"document": "001"}}

    chunks = list(prep.chunk_units([unit], max_words=11))

    assert [c["text"] for c in chunks] == ["Ana Novak was born. She left Ljubljana in May. ", "The Court disagreed."]
    assert chunks[0]["spans"] == spans
    assert [c["fields"]["chunk"] for c in chunks] == [0, 1]


def test_long_sentence_is_cut_between_words_outside_a_mention():
    text = "On 1 May 2001 the applicant met the Ministry of Internal Affairs officials"
    spans = [(36, 64, "ORG")]

    bounds = prep.chunk_bounds(text, [0], spans, max_words=8)

    assert all(not (s < end < e) for _, end in bounds[:-1] for s, e, _ in spans)
    assert text[bounds[1][0]:bounds[1][1]].startswith("Ministry")


def test_unit_without_a_kept_entity_is_left_out():
    unit = {"text": "Nothing here.", "language": "English", "spans": [(0, 7, "MISC")], "fields": {}}

    examples, counts = prep.convert_units([unit], {"PERSON": "person"})

    assert examples == []
    assert counts["units"] == 1 and counts["units_kept"] == 0


def test_bound_inside_a_token_widens_the_entity_and_is_counted():
    unit = {"text": "Prešernova ulica", "language": "Slovene", "spans": [(0, 8, "per")], "fields": {}}

    examples, counts = prep.convert_units([unit], {"per": "person"})

    assert gold_texts(examples[0]) == [("Prešernova", "person")]
    assert counts["expanded"] == 1
