import json
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest

PROGRAMME_DIR = Path(__file__).resolve().parents[1] / "experiments" / "programmes" / "substitution-evaluation"
sys.path.insert(0, str(PROGRAMME_DIR / "prompt-language-effect"))
sys.path.insert(0, str(PROGRAMME_DIR.parents[1] / "tools"))

from analysis_helpers import substitute_rating  # noqa: E402

import rate_substitute_fit  # noqa: E402
from rate_substitute_fit import (  # noqa: E402
    batch_gaps,
    batch_key,
    build_gaps,
    parse_ratings,
    rate_batch,
    rate_calls,
    rating_request,
    repeated_batches,
    shuffled_candidates,
    split_at_entity,
)

EXAMPLE = {
    "text": "Ana Novak (Bled) kliče.",
    "tokenized_text": ["Ana", "Novak", "(", "Bled", ")", "kliče", "."],
    "ner": [[0, 1, "ime"], [3, 3, "mesto"]],
    "language": "Slovene",
}
PERSONS = {"Slovene": ["ime"]}


def record(entity_index, start, end, source, label, substitute):
    return {
        "sentence_index": 0,
        "entity_index": entity_index,
        "start_index": start,
        "end_index": end,
        "original_text": source,
        "label": label,
        "generated_text": substitute,
    }


def example_gaps():
    substitutes = {
        "gemma-english": [record(0, 0, 1, "Ana Novak", "ime", "Eleanor Vance"), record(1, 3, 3, "Bled", "mesto", "Bled")],
        "gemma-native": [record(0, 0, 1, "Ana Novak", "ime", "Maja Kos"), record(1, 3, 3, "Bled", "mesto", "Kranj")],
        "qwen-native": [record(0, 0, 1, "Ana Novak", "ime", "Maja  Kos"), record(1, 3, 3, "Bled", "mesto", " ")],
    }
    return build_gaps("toy", [EXAMPLE], substitutes, PERSONS, ["Mary Smith", "Bob"])


def test_grouped_gaps_hold_only_their_groups_substitutes_and_share_the_references():
    substitutes = {
        "a": [record(0, 0, 1, "Ana Novak", "ime", "Mary Smith")],
        "b": [record(0, 0, 1, "Ana Novak", "ime", "Maja Kos")],
    }

    one, two = build_gaps("toy", [EXAMPLE], substitutes, PERSONS, ["Mary Smith", "Jane Roe"], {"1": ["a"], "2": ["b"]})

    # the English name is one that no group's model gave, so both groups show the same
    assert one["candidates"] == ["Ana Novak", "Jane Roe", "Mary Smith"]
    assert two["candidates"] == ["Ana Novak", "Jane Roe", "Maja Kos"]
    assert all(len({gap["group"] for gap in batch}) == 1 for batch in batch_gaps([one, two], size=20))


def test_split_at_entity_cuts_the_text_at_the_entitys_own_place():
    assert split_at_entity(EXAMPLE, 3, 3) == ("Ana Novak (", "Bled", ") kliče.")


def test_the_original_is_shown_as_the_sentence_writes_it_and_a_respaced_copy_is_not():
    example = {"text": "Popust 60% velja.", "tokenized_text": ["Popust", "60", "%", "velja", "."], "language": "Slovene"}
    substitutes = {"a": [record(0, 1, 2, "60 %", "delež", "60%")], "b": [record(0, 1, 2, "60 %", "delež", "45 %")]}

    (gap,) = build_gaps("toy", [example], substitutes, PERSONS, [])

    assert gap["candidates"] == ["45 %", "60%"] and gap["original"] == "60%"
    assert substitute_rating("60 %", "60%", {"60%": 5, "45 %": 4}) == 1


def test_a_gap_holds_each_distinct_substitute_once_with_the_original_and_an_english_name():
    person, city = example_gaps()

    assert person["candidates"] == ["Ana Novak", "Eleanor Vance", "Maja Kos", "Mary Smith"]
    assert person["english_name"] == "Mary Smith"
    # the copied and the empty substitute are rated by rule, so the judge never sees them
    assert city["candidates"] == ["Bled", "Kranj"] and city["english_name"] is None


def test_rating_request_names_no_variant_and_hides_the_source():
    person, _ = example_gaps()

    message = rating_request([person], order=0)

    assert "Sentence: [GAP] (Bled) kliče." in message
    assert not any(word in message for word in ("gemma", "qwen", "native", "english"))


def test_parse_ratings_maps_each_letter_back_to_its_candidate():
    person, _ = example_gaps()

    (ratings,) = parse_ratings({"tasks": [{"number": 1, "ratings": "A1 B2 C3 D4"}]}, [person], order=1)

    assert ratings == dict(zip(shuffled_candidates(person, 1), [1, 2, 3, 4]))


@pytest.mark.parametrize("line", ["A1 B2 C3", "A1 B2 C3 C4", "A1 B2 C3 D6"])
def test_parse_ratings_rejects_a_missing_repeated_or_out_of_range_rating(line):
    person, _ = example_gaps()
    with pytest.raises(ValueError, match="task 1"):
        parse_ratings({"tasks": [{"number": 1, "ratings": line}]}, [person], order=0)


@pytest.mark.parametrize(
    "models, tasks",
    [(["toy"], []), (["older-toy", "toy"], [{"number": 1, "ratings": "A3 B3 C3 D3"}, {"number": 2, "ratings": "A3 B3 C3"}])],
)
def test_a_declined_call_is_kept_without_ratings_and_not_asked_again(monkeypatch, models, tasks):
    usage = dict.fromkeys(["input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"], 1)
    asked = []

    def declined_reply(*call):
        asked.append(call)
        reply = {"structured_output": {"tasks": tasks}, "usage": usage, "total_cost_usd": 0.1}
        return {**reply, "modelUsage": dict.fromkeys(models, {})}

    monkeypatch.setattr(rate_substitute_fit, "ask_claude", declined_reply)

    rated = rate_batch(example_gaps(), 0, {"model": "toy", "effort": "high", "timeout_seconds": 1, "attempts": 3})

    assert rated["gaps"] == []
    assert len(asked) == 1


@pytest.mark.parametrize("saved_declines, stops", [(0, False), (1, True)])
def test_the_declined_limit_counts_every_start_against_all_calls(monkeypatch, tmp_path, saved_declines, stops):
    batches = [[{"dataset": "toy", "sentence_index": i, "entity_index": 0, "candidates": ["Bled"]}] for i in range(20)]
    paths = {0: tmp_path / "order0.jsonl"}
    # an earlier start saved all calls but the last, which is declined now: one in 20 is allowed, two are not
    lines = [{"key": batch_key(batch), "order": 0, "gaps": batch if i >= saved_declines else []} for i, batch in enumerate(batches[:-1])]
    paths[0].write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf8")
    monkeypatch.setattr(rate_substitute_fit, "rate_batch", lambda batch, order, config: {"order": order, "gaps": []})

    with pytest.raises(RuntimeError, match="declined 2 of 20") if stops else nullcontext():
        rate_calls({0: batches}, paths, {"workers": 1})

    assert len(paths[0].read_text(encoding="utf8").splitlines()) == 20


def test_a_near_copy_and_an_empty_substitute_rate_lowest():
    ratings = {"Maja Kos": 5}
    assert substitute_rating("Ana Novak", "Maja  Kos", ratings) == 5
    assert substitute_rating("Ana Novak", "ana novak", ratings) == 1
    assert substitute_rating("Ana Novak", " ", ratings) == 1


def test_batch_gaps_never_puts_two_gaps_of_one_sentence_in_a_call():
    gaps = [{"dataset": "toy", "language": "Slovene", "sentence_index": i // 3} for i in range(12)]

    batches = batch_gaps(gaps, size=4)

    # three gaps per sentence need three calls, however large a call may be
    for batches in (batches, batch_gaps(gaps, size=12)):
        assert all(len({gap["sentence_index"] for gap in batch}) == len(batch) for batch in batches)
        assert sum(map(len, batches)) == 12


def test_repeated_batches_cover_every_language():
    batches = [[{"dataset": "toy", "language": language, "call": i}] for language in ("Slovene", "Greek") for i in range(5)]

    repeated = repeated_batches(batches, per_group=2)

    assert [batch[0]["language"] for batch in repeated] == ["Slovene", "Slovene", "Greek", "Greek"]
