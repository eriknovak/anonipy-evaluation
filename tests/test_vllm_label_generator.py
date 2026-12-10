import inspect
import os
import re
import sys
import types
from pathlib import Path

import yaml

from src.utils.vllm_label_generator import (
    REPLY_PATTERN,
    Reply,
    generate_substitutes,
    generation_summary,
    request_seed,
    split_reply,
    vllm_engine,
)

EXPERIMENT_DIR = (
    Path(__file__).resolve().parents[1] / "experiments" / "programmes" / "substitution-evaluation" / "new-models-substitution"
)

TEST_SET = [
    {
        "text": "Ana Novak lives in Ljubljana",
        "tokenized_text": ["Ana", "Novak", "lives", "in", "Ljubljana"],
        # the same span under two labels is substituted once, as the paper's script does
        "ner": [[0, 1, "person"], [0, 1, "name"], [4, 4, "city"]],
        "language": "English",
    },
    {"text": "Rain today", "tokenized_text": ["Rain", "today"], "ner": [], "language": "English"},
    {"text": "Bob called", "tokenized_text": ["Bob", "called"], "ner": [[0, 0, "person"]], "language": "English"},
]


class RecordingEngine:
    """Answers every request in the reply schema and records what it was sent."""

    def __call__(self, conversations, seeds):
        self.conversations, self.seeds = conversations, seeds
        return [Reply(text='{"replacement": "X%d"}' % i, generated_tokens=5, cut_off=False) for i in range(len(seeds))]


def test_generate_substitutes_sends_one_request_per_span_with_the_paper_prompt():
    engine = RecordingEngine()

    substitutes = generate_substitutes(TEST_SET, engine, run_seed=0)

    assert [(s["sentence_index"], s["original_text"], s["label"]) for s in substitutes] == [
        (0, "Ana Novak", "person"),
        (0, "Ljubljana", "city"),
        (2, "Bob", "person"),
    ]
    assert engine.conversations[0][1]["content"] == (
        "What is a random  person replacement for Ana Novak? Respond only with the replacement."
    )
    assert [s["generated_text"] for s in substitutes] == ["X0", "X1", "X2"]
    assert engine.seeds == [s["seed"] for s in substitutes]


def test_request_seed_repeats_for_a_rerun_and_differs_across_entities_and_runs():
    assert request_seed(0, 3, 1) == request_seed(0, 3, 1)
    assert len({request_seed(0, 3, 1), request_seed(0, 3, 2), request_seed(0, 4, 1), request_seed(1, 3, 1)}) == 4


def test_split_reply_keeps_the_reasoning_apart_from_the_schema_answer():
    assert split_reply('<think>a city in Slovenia</think>{"replacement": "Maribor."}') == (
        "<think>a city in Slovenia</think>",
        "Maribor",
        True,
    )


def test_split_reply_keeps_a_substitute_that_holds_a_brace():
    assert split_reply('{"replacement": "user{42}"}') == ("", "user{42}", True)


def test_split_reply_keeps_a_reply_outside_the_schema_as_free_text():
    assert split_reply("  Maribor\n") == ("", "Maribor", False)
    assert split_reply("") == ("", " ", False)


def substitute_record(original_text, generated_text, schema_ok=True, cut_off=False, generated_tokens=10):
    return {
        "original_text": original_text,
        "generated_text": generated_text,
        "schema_ok": schema_ok,
        "cut_off": cut_off,
        "generated_tokens": generated_tokens,
    }


def test_generation_summary_counts_reply_failures_and_speed():
    substitutes = [
        substitute_record("Ana Novak", "Maja Kovač"),
        substitute_record("Bob", " ", generated_tokens=2),
        substitute_record("Ljubljana", "Maribor and more", schema_ok=False),
        substitute_record("Bled", "Bled", cut_off=True, generated_tokens=18),
    ]

    summary = generation_summary(substitutes, seconds=2.0)

    assert summary == {
        "substitutes": 4,
        "seconds_per_substitute": 0.5,
        "generated_tokens_per_substitute": 10.0,
        "empty_replies": 1,
        "schema_breaking_replies": 1,
        "cut_off_replies": 1,
        "copied_substitutes": 1,
    }


def test_reply_pattern_holds_the_schema_with_bounded_whitespace():
    # replies as models write them, compact or pretty-printed, pass
    for reply in ['{"replacement": "Ana Kos"}', '{"replacement":"Ana \\"Kos\\""}', '{\n  "replacement": "Ana Kos"\n}']:
        assert re.fullmatch(REPLY_PATTERN, reply), reply
        assert split_reply(reply)[2]
    # a reply that loops on whitespace after its opening brace does not
    assert not re.fullmatch(REPLY_PATTERN, "{" + " " * 20 + '"replacement": "Ana Kos"}')


def test_vllm_engine_spawns_its_engine_process(monkeypatch):
    # a stand-in vllm package: the engine is built, never run
    fake_vllm = types.SimpleNamespace(LLM=lambda **_: None, SamplingParams=dict)
    fake_sampling_params = types.SimpleNamespace(StructuredOutputsParams=dict)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", fake_sampling_params)
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)

    vllm_engine(model="m", temperature=0.7, top_p=0.95, max_tokens=8)

    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"


def test_run_map_gives_every_declared_variant_its_model_and_engine_arguments():
    declared = yaml.safe_load((EXPERIMENT_DIR / "variants.yaml").read_text(encoding="utf8"))["variants"]
    run_map = yaml.safe_load((EXPERIMENT_DIR / "configs" / "baseline-model.yaml").read_text(encoding="utf8"))
    engine_arguments = set(inspect.signature(vllm_engine).parameters) - {"temperature", "top_p"}

    assert set(run_map["variants"]) == set(declared)
    for name, settings in run_map["variants"].items():
        assert {"model", "max_tokens"} <= set(settings) <= engine_arguments, name
        # a child's model is its own change, else its parent's
        if "parent" in declared[name]:
            parent_model = run_map["variants"][declared[name]["parent"]]["model"]
            assert settings["model"] == declared[name].get("changes", {}).get("model", parent_model), name
