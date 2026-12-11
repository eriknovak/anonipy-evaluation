import importlib.util
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = REPO_DIR / "experiments" / "programmes" / "substitution-evaluation" / "substitute-quality-metrics"

# other experiments also have an analysis module, so this one loads under its own name
_spec = importlib.util.spec_from_file_location("substitute_quality_analysis", EXPERIMENT_DIR / "analysis.py")
analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analysis)

SIX = ["qwen3-8b", "qwen3-14b", "gemma3n-e4b", "mistral-small-24b", "olmo2-13b", "gemma3-4b-vllm"]


@pytest.mark.parametrize(
    "low, high, dataset_highs, outcome",
    [
        (0.03, 0.06, [0.0, 0.01], "better"),
        (-0.01, 0.01, [0.0, 0.01], "equivalent"),
        (-0.03, 0.01, [0.0, 0.01], "undecided"),
        (-0.06, -0.03, [0.0, 0.01], "worse"),
        # D7: an average that passes fails on one dataset's clear loss
        (-0.01, 0.01, [0.0, -0.06], "worse"),
        (0.03, 0.06, [-0.07, 0.1], "worse"),
        # the floor applies only to a model that would pass
        (-0.03, 0.01, [-0.06], "undecided"),
    ],
)
def test_comparison_outcome_reads_the_average_with_the_floor_on_each_dataset(low, high, dataset_highs, outcome):
    assert analysis.comparison_outcome(low, high, dataset_highs) == outcome


def test_h1_is_refuted_when_one_model_passes_on_one_score_and_reads_worse_on_the_other():
    single = dict.fromkeys(SIX, "equivalent")
    broad = {**single, "qwen3-8b": "worse"}

    assert analysis.h1_reading(single, broad) == "refuted"


def test_h1_takes_an_undecided_word_as_no_disagreement():
    single = {**dict.fromkeys(SIX, "equivalent"), "olmo2-13b": "undecided"}
    broad = {**single, "olmo2-13b": "worse"}

    assert analysis.h1_reading(single, broad) == "confirmed"


def test_h1_is_inconclusive_when_four_models_read_undecided_on_either_score():
    single = {**dict.fromkeys(SIX, "equivalent"), "qwen3-8b": "undecided", "qwen3-14b": "undecided"}
    broad = {**dict.fromkeys(SIX, "equivalent"), "gemma3n-e4b": "undecided", "olmo2-13b": "undecided"}

    assert analysis.h1_reading(single, broad) == "inconclusive"


def test_mapa_and_tab_units_resample_by_document_and_the_rest_by_unit():
    examples = [{"document": "a"}, {"document": "a"}, {"document": "b"}]

    assert analysis.unit_clusters("tab", examples) == ["a", "a", "b"]
    assert analysis.unit_clusters("ssj500k", examples) == [0, 1, 2]


def test_the_reused_datasets_read_the_earlier_tracked_generations():
    reused = analysis.generation_path("test_set", "scratch", "synthetic-pii", "qwen3-8b", 1)
    generated = analysis.generation_path("test_set", "scratch", "mapa", "qwen3-8b", 1)

    assert reused.parts[-6:-3] == ("new-models-substitution", "generations", "tracked")
    assert generated.parts[-6:-3] == ("substitute-quality-metrics", "generations", "scratch")


def test_the_single_score_words_cover_the_six_compared_models_only():
    # the earlier table also lists gpt-oss-20b, which never ran (D4)
    assert sorted(analysis.earlier_words()) == sorted(SIX)
