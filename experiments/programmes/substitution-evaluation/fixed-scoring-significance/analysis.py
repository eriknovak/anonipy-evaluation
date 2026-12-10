"""Analysis of the fixed-scoring-significance experiment.

Checks that every stored run maps to its row of the paper's Table 1, and
regenerates the tables the record cites from the test sets and the runs' saved
predictions; tables/scoping-inputs.csv is a count made once, at planning.

Args:
    none; paths are fixed relative to the repository root

Example:
    PYTHONPATH=. .venv/bin/python experiments/programmes/substitution-evaluation/fixed-scoring-significance/analysis.py
"""

import csv
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import mean

import mlflow
import yaml
from datachart.charts import BoxPlot, ForestChart

EXPERIMENTS = next(p for p in Path(__file__).resolve().parents if p.name == "experiments")
TOOLS = EXPERIMENTS / "tools"
sys.path.insert(0, str(TOOLS if (TOOLS / "create_assets.py").is_file() else EXPERIMENTS))

from create_assets import FULL_WIDTH, ONE_COLUMN, Claim, save_figure  # noqa: E402
from table_rules import check_table  # noqa: E402

from src.utils.evaluate import load_sentences, score_sentences  # noqa: E402
from src.utils.ner_evaluation import (  # noqa: E402
    Scoring,
    bootstrap_f1,
    compute_metrics,
    count_lost_entities,
    count_ner_matches,
    holm,
    paired_bootstrap,
    permutation_test,
)


# ======================================
# Constants
# ======================================


EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_DIR = EXPERIMENT_DIR.parents[3]
RUNS_CONFIG = EXPERIMENT_DIR / "configs" / "runs.yaml"
TABLES_DIR = EXPERIMENT_DIR / "tables"
FIGURES_DIR = EXPERIMENT_DIR / "figures"
MLFLOW_EXPERIMENT = "anonipy-evaluation/fixed-scoring-significance"
# tables the pre-registered clauses name, kept under those names though they break the naming rule
PREREGISTERED_TABLES = {"pair-list", "scoring-fix-delta", "f1-with-dropped-entities", "pairwise-tests"}
DATA_DIR = REPO_DIR / "data" / "experiments" / "fixed-scoring-significance"
# one folder per run tier, so the analysis never reads a scratch run
PREDICTIONS_DIR = DATA_DIR / "predictions"
# the first author's test sets, as <dataset>-test-sets/<id>.json
RAW_DIR = DATA_DIR / "raw"
DATASETS = ["synthetic-pii", "conll2003"]

# the fixed scores keep every gold label on both datasets (D7)
FIXED_LABEL_FILTER = "none"

# the pairs Q1 and H1 name, fixed before the runs (D1)
GEMMA3 = ["gemma3-4b", "gemma3-12b"]
# the higher-scoring Gemma3 on Synthetic PII, resolved after the fixed scoring (H1)
TOP_GEMMA3 = "gemma3-top"
CONLL_TIED = ["qwen2.5-7b", "qwen2.5-14b", "llama3.3-70b", "gemma3-4b"]

# resampling settings (D1, D2); one seed draws the same sentences for every pair
BOOTSTRAP_RESAMPLES = 1000
PERMUTATIONS = 10000
SEED = 0
SIGNIFICANCE_LEVEL = 0.05

# the order of the paper's values in configs/runs.yaml
PAPER_COLUMNS = ["exact_p", "exact_r", "exact_f1", "relaxed_p", "relaxed_r", "relaxed_f1"]
# the paper rounds to two decimals
PAPER_TOLERANCE = 0.005 + 1e-9


# ======================================
# Run map
# ======================================


def load_runs() -> list:
    """Load the run map, one dictionary per dataset and paper row.

    Returns:
        The rows, each with its "dataset", "evaluator" and "label_filters" added
        and its paper values keyed by `PAPER_COLUMNS`.
    """
    with open(RUNS_CONFIG, "r", encoding="utf8") as f:
        config = yaml.safe_load(f)

    runs = []
    for dataset, spec in config["datasets"].items():
        for row in spec["rows"]:
            runs.append({
                **row,
                "dataset": dataset,
                "evaluator": spec["evaluator"],
                "label_filters": spec["label_filters"],
                "paper": dict(zip(PAPER_COLUMNS, row["paper"])),
            })

    return runs


def flatten_scores(scores: dict) -> dict:
    """Nested {"exact": {"p": ...}, "relaxed": {...}} scores, keyed by `PAPER_COLUMNS`."""
    return {f"{m}_{q}": scores[m][q] for m in ["exact", "relaxed"] for q in ["p", "r", "f1"]}


def stored_scores(run: dict) -> dict:
    """Read a run's stored aggregate scores, keyed by `PAPER_COLUMNS`.

    Args:
        run: A row of the run map.

    Returns:
        The stored exact and relaxed precision, recall and F1.

    Raises:
        KeyError: If the stored file holds no entry for the run.
    """
    stored = run["stored"]
    with open(REPO_DIR / stored["file"], "r", encoding="utf8") as f:
        entries = json.load(f)

    entries = entries if isinstance(entries, list) else [entries]
    matches = [e for e in entries if e.get(stored["key"]) == stored["value"]]
    if len(matches) != 1:
        raise KeyError(f"{stored['file']} holds {len(matches)} entries with {stored['key']}={stored['value']!r}")

    return flatten_scores(matches[0])


def run_map_mismatches(runs: list) -> list:
    """List every value where a stored run differs from its paper row.

    Args:
        runs: The rows of the run map.

    Returns:
        One (dataset, id, column, stored, paper) tuple per value that differs at two decimals.
    """
    mismatches = []
    for run in runs:
        scores = stored_scores(run)
        for column, paper in run["paper"].items():
            if abs(scores[column] - paper) > PAPER_TOLERANCE:
                mismatches.append((run["dataset"], run["id"], column, scores[column], paper))

    return mismatches


def pair_list_rows(runs: list) -> list:
    """The pairs whose F1 difference is tested, one Holm family (D1).

    Args:
        runs: The rows of the run map.

    Returns:
        One row per pair: its dataset, the two test sets, the clause it serves and why it is tested.
    """
    models = {dataset: [r["id"] for r in runs if r["dataset"] == dataset and r["id"] != "original"]
              for dataset in ["synthetic-pii", "conll2003"]}
    pairs = []

    # the top gemma3 against every other model on synthetic pii
    for model in models["synthetic-pii"]:
        if model not in GEMMA3:
            pairs.append(("synthetic-pii", TOP_GEMMA3, model, "H1", "the Gemma3 lead on Synthetic PII"))

    # the gaps the paper names
    pairs.append(("synthetic-pii", GEMMA3[0], GEMMA3[1], "Q1", "the paper reads the two Gemma3 models as on par"))
    for i, model_a in enumerate(CONLL_TIED):
        for model_b in CONLL_TIED[i + 1:]:
            pairs.append(("conll2003", model_a, model_b, "Q1", "tied at 0.93 exact F1 on CoNLL-2003 in Table 1"))
    for dataset, dataset_models in models.items():
        for model in dataset_models:
            pairs.append((dataset, model, "original", "Q1", "the paper compares each model with the original test set"))

    return [
        {"pair": f"{dataset}: {a} vs {b}", "dataset": dataset, "test_set_a": a, "test_set_b": b,
         "clause": clause, "why": why}
        for dataset, a, b, clause, why in pairs
    ]


# ======================================
# Dataset statistics
# ======================================


def load_test_set(dataset: str, run_id: str) -> list:
    """Load one of the first author's test sets."""
    with open(RAW_DIR / f"{dataset}-test-sets" / f"{run_id}.json", "r", encoding="utf8") as f:
        return json.load(f)


def entity_chars(example: dict, span: list) -> int:
    """The length in characters of a gold span, its tokens joined by spaces."""
    return len(" ".join(example["tokenized_text"][span[0]:span[1] + 1]))


def original_statistics_rows(dataset: str) -> list:
    """Per-language (Synthetic PII) or per-label (CoNLL-2003) counts of an original test set."""
    examples = load_test_set(dataset, "original")
    rows = []
    if dataset == "synthetic-pii":
        for language in sorted({e["language"] for e in examples}):
            subset = [e for e in examples if e["language"] == language]
            spans = [(e, s) for e in subset for s in e["ner"]]
            rows.append({
                "language": language,
                "sentences": len(subset),
                "entities": len(spans),
                "labels": len({s[2] for _, s in spans}),
                "mean_entity_chars": sum(entity_chars(e, s) for e, s in spans) / len(spans),
                "mean_sentence_tokens": sum(len(e["tokenized_text"]) for e in subset) / len(subset),
            })
        return sorted(rows, key=lambda row: -row["sentences"])

    for label in sorted({s[2] for e in examples for s in e["ner"]}):
        spans = [(e, s) for e in examples for s in e["ner"] if s[2] == label]
        rows.append({
            "label": label,
            "entities": len(spans),
            "sentences": len({id(e) for e, _ in spans}),
            "mean_entity_chars": sum(entity_chars(e, s) for e, s in spans) / len(spans),
        })
    return sorted(rows, key=lambda row: -row["entities"])


def original_summary_rows(dataset: str) -> list:
    """The size of an original test set: sentences, its main grouping and entities."""
    examples = load_test_set(dataset, "original")
    grouping = (
        ("languages", len({e["language"] for e in examples}), "")
        if dataset == "synthetic-pii"
        else ("labels", len({s[2] for e in examples for s in e["ner"]}), "")
    )
    return [
        {"statistic": "sentences", "value": len(examples), "note": "each substituted set holds the same sentences"},
        {"statistic": grouping[0], "value": grouping[1], "note": grouping[2]},
        {"statistic": "entities", "value": sum(len(e["ner"]) for e in examples), "note": "gold spans"},
        {"statistic": "distinct labels", "value": len({s[2] for e in examples for s in e["ner"]}), "note": ""},
    ]


def original_fields_rows(dataset: str) -> list:
    """The fields of one sentence of an original test set."""
    examples = load_test_set(dataset, "original")
    rows = [
        {"field": "text", "type": "text", "distinct": None, "values": ""},
        {"field": "tokenized_text", "type": "text", "distinct": None, "values": ""},
        {"field": "ner", "type": "text", "distinct": None, "values": ""},
    ]
    for field in ["language", "domain"]:
        if field in examples[0]:
            counts = Counter(e[field] for e in examples)
            rows.append({"field": field, "type": "categorical", "distinct": len(counts),
                         "values": "; ".join(value for value, _ in counts.most_common(5))})
    return rows


def substituted_statistics_rows(runs: list) -> list:
    """Per substituted test set: its sentences, gold entities and mean entity length."""
    rows = []
    for run in runs:
        if run["id"] == "original":
            continue
        examples = load_test_set(run["dataset"], run["id"])
        spans = [(e, s) for e in examples for s in e["ner"]]
        rows.append({
            "test_set": f"{run['dataset']}/{run['id']}",
            "dataset": run["dataset"],
            "sentences": len(examples),
            "gold_entities": len(spans),
            "mean_entity_chars": sum(entity_chars(e, s) for e, s in spans) / len(spans) if spans else None,
        })
    return sorted(rows, key=lambda row: (row["dataset"], -row["gold_entities"]))


# ======================================
# Saved predictions
# ======================================


@lru_cache(maxsize=None)
def finished_child_runs(tier: str):
    """The finished R1 child runs of one tier, oldest first, as an MLflow runs table.

    Raises:
        KeyError: If MLFLOW_TRACKING_URI is not set.
    """
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    runs = mlflow.search_runs(
        experiment_names=[MLFLOW_EXPERIMENT],
        filter_string=f"tags.tier = '{tier}' and tags.round = 'R1' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time ASC"],
    )
    return runs[runs["params.id"].notna()] if len(runs) else runs


@lru_cache(maxsize=None)
def tracked_run_ids() -> dict:
    """The MLflow id of the latest finished tracked run per (dataset, test set, label filter)."""
    children = finished_child_runs("tracked")
    return {
        (row["params.dataset"], row["params.id"], row["params.label_filter"]): row["run_id"]
        for _, row in children.iterrows()
    }


def predictions_path(dataset: str, label_filter: str, run_id: str, tier: str = "tracked") -> Path:
    """The file holding one test set's saved predictions under one label filter, per run tier."""
    return PREDICTIONS_DIR / tier / dataset / label_filter / f"{run_id}.jsonl"


@lru_cache(maxsize=None)
def saved_predictions(dataset: str, label_filter: str, run_id: str):
    """A tracked run's sentence records for one test set.

    Raises:
        FileNotFoundError: If the tracked predictions file is missing.
        ValueError: If the file holds fewer or more sentences than the test set.
    """
    path = predictions_path(dataset, label_filter, run_id)
    if not path.exists():
        raise FileNotFoundError(f"tracked predictions missing: {path.relative_to(REPO_DIR)}")

    # a truncated file comes from a stopped run
    sentences = load_sentences(path)
    expected = len(load_test_set(dataset, run_id))
    if len(sentences) != expected:
        raise ValueError(f"{path} holds {len(sentences)} sentences, its test set {expected}")
    return sentences


def fixed_exact_counts(sentences: list):
    """Per-sentence exact (tp, fp, fn) under the fixed scoring, shape (sentences, 3)."""
    return count_ner_matches([s["gold"] for s in sentences], [s["pred"] for s in sentences], "exact", "fixed-scoring")


def flat_scores(sentences: list, scoring: Scoring) -> dict:
    """Exact and relaxed precision, recall and F1 of the sentences, keyed by `PAPER_COLUMNS`."""
    return flatten_scores(score_sentences(sentences, scoring))


def reproduction_rows(runs: list) -> list:
    """Recompute the paper's scoring from saved predictions and compare it with Table 1.

    Args:
        runs: The rows of the run map.

    Returns:
        One row per test set and label filter with saved predictions: the recomputed
        scores, the largest gap to the paper, the columns past the tolerance, whether every
        value matches at two decimals, and the largest gap to the first author's unrounded scores.
    """
    rows = []
    for run in runs:
        stored = stored_scores(run)
        for label_filter in run["label_filters"]:
            sentences = saved_predictions(run["dataset"], label_filter, run["id"])

            scores = flat_scores(sentences, "paper-scoring")
            max_gap = max(abs(scores[c] - run["paper"][c]) for c in PAPER_COLUMNS)
            rows.append({
                "run": f"{run['dataset']}/{run['id']}",
                "label_filter": label_filter,
                "run_id": tracked_run_ids().get((run["dataset"], run["id"], label_filter)),
                **scores,
                **{f"paper_{c}": run["paper"][c] for c in PAPER_COLUMNS},
                "max_gap": max_gap,
                "columns_past_tolerance": " ".join(
                    c for c in PAPER_COLUMNS if abs(scores[c] - run["paper"][c]) > PAPER_TOLERANCE
                ),
                "reproduces": "yes" if max_gap <= PAPER_TOLERANCE else "no",
                "max_gap_to_stored": max(abs(scores[c] - stored[c]) for c in PAPER_COLUMNS),
            })

    return rows


def passing_test_sets(reproduction: list) -> set:
    """The (dataset, id) of every test set that reproduces Table 1 under at least one label filter (D6)."""
    return {tuple(row["run"].split("/", 1)) for row in reproduction if row["reproduces"] == "yes"}


def scoring_fix_rows(runs: list, passing: set) -> list:
    """Exact F1 under the paper's and the fixed scoring, from the same saved predictions.

    Args:
        runs: The rows of the run map.
        passing: The test sets that reproduce Table 1; the others are left out (D6).

    Returns:
        One row per test set and label filter: both exact F1 scores, their
        difference and the number of sentences with no gold and no predicted entity.
    """
    rows = []
    for run in runs:
        if (run["dataset"], run["id"]) not in passing:
            continue
        for label_filter in run["label_filters"]:
            sentences = saved_predictions(run["dataset"], label_filter, run["id"])

            paper_f1 = flat_scores(sentences, "paper-scoring")["exact_f1"]
            fixed_f1 = flat_scores(sentences, "fixed-scoring")["exact_f1"]
            rows.append({
                "run": f"{run['dataset']}/{run['id']}",
                "label_filter": label_filter,
                "run_id": tracked_run_ids().get((run["dataset"], run["id"], label_filter)),
                "exact_f1_paper_scoring": paper_f1,
                "exact_f1_fixed_scoring": fixed_f1,
                "exact_f1_inflation": paper_f1 - fixed_f1,
                "empty_sentences": sum(1 for s in sentences if not s["gold"] and not s["pred"]),
                "sentences": len(sentences),
            })

    return sorted(rows, key=lambda row: -row["exact_f1_inflation"])


def without_spaces(text: str) -> str:
    """The text with all whitespace removed; gold texts are tokens joined by spaces, replacement texts are raw."""
    return "".join(text.split())


def single_sentence_texts(source_gold: list) -> set:
    """The source entity texts that occur in exactly one sentence, where a replacement file maps them exactly."""
    sentences_per_text = Counter(text for gold in source_gold for text in {e["text"] for e in gold})
    return {text for text, count in sentences_per_text.items() if count == 1}


def split_lost_entities(
    source_gold: list, substituted_gold: list, substituted_texts: list, replacements: dict, exact_texts: set
) -> dict:
    """Split lost source entities into failed searches and merges, on names a replacement file maps exactly.

    A replacement file keeps one substitute per source text, so only a text in one
    sentence has a known substitute there (D5). Texts are compared without whitespace.

    Args:
        source_gold: The original test set's gold entities per sentence.
        substituted_gold: The substituted test set's gold entities for the same sentences.
        substituted_texts: The substituted sentences' texts.
        replacements: The run's replacement file, source text to substitute.
        exact_texts: The source texts that occur in one sentence only.

    Returns:
        The count of exactly mapped source entities, those whose substitute is missing
        from the substituted gold, how many of those were left unchanged in the sentence
        text, and those sharing a found substitute with another.
    """
    substitutes = {without_spaces(source): substitute for source, substitute in replacements.items()}
    counts = Counter()
    for source, substituted, text_after in zip(source_gold, substituted_gold, substituted_texts):
        substituted_pairs = {(without_spaces(e["text"]), e["label"]) for e in substituted}
        found = Counter()
        for text, label in {(e["text"], e["label"]) for e in source}:
            if text not in exact_texts or without_spaces(text) not in substitutes:
                continue
            counts["exact_subset_entities"] += 1
            pair = (without_spaces(substitutes[without_spaces(text)]), label)
            if pair in substituted_pairs:
                found[pair] += 1
            else:
                counts["failed_searches"] += 1
                # the source text still in the sentence: never replaced, now unannotated
                counts["failed_left_unchanged"] += without_spaces(text) in without_spaces(text_after)
        counts["merged_entities"] += sum(n - 1 for n in found.values())

    keys = ["exact_subset_entities", "failed_searches", "failed_left_unchanged", "merged_entities"]
    return {key: counts[key] for key in keys}


def dropped_entity_rows(runs: list, passing: set) -> list:
    """Fixed exact F1 with every source entity lost from the substituted gold counted as a miss.

    Args:
        runs: The rows of the run map.
        passing: The test sets that reproduce Table 1; the others are left out (D6).

    Returns:
        One row per substituted test set with saved predictions and an original beside it: its
        gold-entity count; the net lost-or-merged count over all source entities; on the
        exactly mapped subset, its share and its failed searches and merges; and fixed exact F1
        without lost entities, with the subset's failed searches as misses (a lower bound on all
        failed searches) and with the net lost-or-merged count as misses.
    """
    rows = []
    for run in runs:
        if run["id"] == "original" or (run["dataset"], run["id"]) not in passing:
            continue
        source = saved_predictions(run["dataset"], FIXED_LABEL_FILTER, "original")
        sentences = saved_predictions(run["dataset"], FIXED_LABEL_FILTER, run["id"])

        # count the matches and the lost entities per sentence
        source_gold, gold = [s["gold"] for s in source], [s["gold"] for s in sentences]
        counts = fixed_exact_counts(sentences)
        lost_or_merged = int(count_lost_entities(source_gold, gold).sum())
        with open(REPO_DIR / run["replacements"], "r", encoding="utf8") as f:
            replacements = json.load(f)
        texts = [example["text"] for example in load_test_set(run["dataset"], run["id"])]
        split = split_lost_entities(source_gold, gold, texts, replacements, single_sentence_texts(source_gold))

        source_entities = sum(len({(e["text"], e["label"]) for e in g}) for g in source_gold)

        tp, fp, fn = (int(c) for c in counts.sum(axis=0))
        rows.append({
            "run": f"{run['dataset']}/{run['id']}",
            "run_id": tracked_run_ids().get((run["dataset"], run["id"], FIXED_LABEL_FILTER)),
            "gold_entities": tp + fn,
            "lost_or_merged_entities": lost_or_merged,
            "exact_subset_share": split["exact_subset_entities"] / source_entities,
            **split,
            "exact_f1": compute_metrics(tp, fp, fn)[2],
            "exact_f1_failed_as_misses": compute_metrics(tp, fp, fn + split["failed_searches"])[2],
            "exact_f1_lost_or_merged_as_misses": compute_metrics(tp, fp, fn + lost_or_merged)[2],
        })

    return sorted(rows, key=lambda row: -row["exact_f1_failed_as_misses"])


def top_gemma3(passing: set):
    """The Gemma3 test set with the higher fixed exact F1 on Synthetic PII, ties broken by relaxed F1 (H1).

    Only Gemma3 sets that reproduce Table 1 compete; None while one lacks predictions or none passes.
    """
    scored = []
    for run_id in GEMMA3:
        if ("synthetic-pii", run_id) not in passing:
            continue
        sentences = saved_predictions("synthetic-pii", FIXED_LABEL_FILTER, run_id)
        scores = flat_scores(sentences, "fixed-scoring")
        scored.append((round(scores["exact_f1"], 3), scores["relaxed_f1"], run_id))

    return max(scored)[2] if scored else None


def pairwise_test_rows(pairs: list, passing: set) -> list:
    """Test the fixed exact F1 difference of every pair, with Holm correction over the whole family.

    A pair with a test set that fails the Table 1 check stays in the family untested,
    entering Holm's correction with p = 1, so the family keeps every pair (D6).

    Args:
        pairs: The rows of the pair list.
        passing: The test sets that reproduce Table 1.

    Returns:
        One row per pair with saved predictions for both test sets or left out by the check: the
        difference, its paired bootstrap interval, the permutation p and, once no pair lacks
        predictions, the Holm-adjusted p.
    """
    gemma3 = top_gemma3(passing)
    rows = []
    for pair in pairs:
        run_a = gemma3 if pair["test_set_a"] == TOP_GEMMA3 else pair["test_set_a"]
        run_b = pair["test_set_b"]
        row = {"pair": pair["pair"], "dataset": pair["dataset"], "clause": pair["clause"],
               "test_set_a": run_a, "test_set_b": run_b}

        # a pair left out by the table 1 check is listed untested
        fails = [run or "top Gemma3" for run in [run_a, run_b] if run is None or (pair["dataset"], run) not in passing]
        if fails:
            rows.append({**row, "exact_f1_difference": None, "ci_low": None, "ci_high": None, "p": None,
                         "left_out": f"fails the Table 1 check: {', '.join(fails)}"})
            continue

        sentences_a = saved_predictions(pair["dataset"], FIXED_LABEL_FILTER, run_a)
        sentences_b = saved_predictions(pair["dataset"], FIXED_LABEL_FILTER, run_b)

        counts_a, counts_b = fixed_exact_counts(sentences_a), fixed_exact_counts(sentences_b)
        difference, low, high = paired_bootstrap(counts_a, counts_b, BOOTSTRAP_RESAMPLES, SEED)
        rows.append({
            **row,
            "exact_f1_difference": difference,
            "ci_low": low,
            "ci_high": high,
            "p": permutation_test(counts_a, counts_b, PERMUTATIONS, SEED),
            "left_out": "",
        })

    # holm over the whole family, a left-out pair entering with p = 1 (D6)
    adjusted = holm([1.0 if row["p"] is None else row["p"] for row in rows])
    for row, p_holm in zip(rows, adjusted):
        p_holm = None if row["p"] is None else p_holm
        row["p_holm"] = p_holm
        row["separated"] = "" if p_holm is None else ("yes" if p_holm < SIGNIFICANCE_LEVEL else "no")

    return rows


def language_rows(runs: list, passing: set) -> list:
    """Fixed exact F1 with its bootstrap 95% interval per Synthetic PII test set and language (Q3).

    Args:
        runs: The rows of the run map.
        passing: The test sets that reproduce Table 1; the others are left out (D6).

    Returns:
        One row per test set and language with saved predictions, under every label.
    """
    rows = []
    for run in runs:
        if run["dataset"] != "synthetic-pii" or (run["dataset"], run["id"]) not in passing:
            continue
        sentences = saved_predictions(run["dataset"], FIXED_LABEL_FILTER, run["id"])

        counts = fixed_exact_counts(sentences)
        languages = [s["language"] for s in sentences]
        for language in sorted(set(languages)):
            index = [i for i, lang in enumerate(languages) if lang == language]
            f1, low, high = bootstrap_f1(counts[index], BOOTSTRAP_RESAMPLES, SEED)
            rows.append({
                "run": f"{run['dataset']}/{run['id']}",
                "language": language,
                "run_id": tracked_run_ids().get((run["dataset"], run["id"], FIXED_LABEL_FILTER)),
                "sentences": len(index),
                "exact_f1": f1,
                "ci_low": low,
                "ci_high": high,
            })

    return sorted(rows, key=lambda row: (row["language"], -row["exact_f1"]))


# ======================================
# Replacement quality
# ======================================


def replacement_quality_rows(runs: list) -> list:
    """Per model and dataset, how its replacement file treats the distinct source entities.

    Args:
        runs: The rows of the run map.

    Returns:
        One row per substituted test set: its distinct source texts, the share left empty,
        the share whose reply spans several lines (a malformed reply), the share copied
        unchanged, and the share of distinct sources that get a substitute no other source shares.
    """
    rows = []
    for run in runs:
        if run["id"] == "original":
            continue
        with open(REPO_DIR / run["replacements"], "r", encoding="utf8") as f:
            replacements = json.load(f)

        substitutes = Counter(without_spaces(value) for value in replacements.values())
        sources = len(replacements)
        rows.append({
            "test_set": f"{run['dataset']}/{run['id']}",
            "dataset": run["dataset"],
            "source_texts": sources,
            "empty_share": sum(not value.strip() for value in replacements.values()) / sources,
            "multiline_share": sum("\n" in value.strip() for value in replacements.values()) / sources,
            "copied_share": sum(without_spaces(k) == without_spaces(v) for k, v in replacements.items()) / sources,
            "distinct_substitute_share": sum(
                substitutes[without_spaces(value)] == 1 for value in replacements.values()
            ) / sources,
        })

    return sorted(rows, key=lambda row: (row["dataset"], -row["distinct_substitute_share"]))


# ======================================
# Clause readings and audit
# ======================================


def h1_outcome(rows: list) -> str:
    """H1's outcome from its pair rows: every non-Gemma set beaten and separated, or one ahead and separated."""
    if any(row["separated"] == "yes" and row["exact_f1_difference"] < 0 for row in rows):
        return "refuted"
    tested = [row for row in rows if row["p"] is not None]
    if len(tested) == len(rows) and all(row["separated"] == "yes" and row["exact_f1_difference"] > 0 for row in rows):
        return "confirmed"
    return "inconclusive"


def coverage_outcome(read: int) -> str:
    """A measured reading's outcome: answered when any pair or set was read; the qualifier says how many."""
    return "answered" if read else "unanswered"


def clause_reading_rows(pairs_tested: list, scoring_fix: list, languages: list, dropped: list) -> list:
    """One reading per clause and qualifier, from the strict tables (D6), for the record's predictions block.

    A measured qualifier reads answered when the Table 1 check left any of its pairs or test sets in,
    and its text says how many.
    """
    rows = []

    # h1: the closest tested gap, with the outcome over all 16 pairs
    h1 = [row for row in pairs_tested if row["clause"] == "H1"]
    tested = [row for row in h1 if row["p"] is not None]
    closest = min(tested, key=lambda row: row["exact_f1_difference"]) if tested else None
    rows.append({
        "clause": "H1", "qualifier": f"top Gemma3 minus closest tested model, {len(tested)} of {len(h1)} pairs tested",
        "value": closest and closest["exact_f1_difference"], "ci_low": closest and closest["ci_low"],
        "ci_high": closest and closest["ci_high"], "bar": 0.0, "margin": None, "outcome": h1_outcome(h1),
    })

    # q1: one reading per group of pairs
    groups = [
        ("Gemma3-4B vs Gemma3-12B, Synthetic PII", "synthetic-pii", False),
        ("tied models, CoNLL-2003", "conll2003", False),
        ("each model vs original, Synthetic PII", "synthetic-pii", True),
        ("each model vs original, CoNLL-2003", "conll2003", True),
    ]
    for name, dataset, against_original in groups:
        group = [r for r in pairs_tested if r["clause"] == "Q1" and r["dataset"] == dataset
                 and (r["test_set_b"] == "original") == against_original]
        read = [r for r in group if r["p"] is not None]
        single = read[0] if len(group) == 1 and read else None
        rows.append({
            "clause": "Q1", "qualifier": f"{name}, {len(read)} of {len(group)} pairs tested",
            "value": single and single["exact_f1_difference"], "ci_low": single and single["ci_low"],
            "ci_high": single and single["ci_high"], "bar": None, "margin": None,
            "outcome": coverage_outcome(len(read)),
        })

    # q2: the largest inflation on the paper's path, every label (D7)
    for dataset in DATASETS:
        sets = [r for r in scoring_fix if r["run"].startswith(dataset) and r["label_filter"] == FIXED_LABEL_FILTER]
        rows.append({
            "clause": "Q2", "qualifier": f"largest exact F1 inflation, {dataset}, {len(sets)} test sets",
            "value": max((r["exact_f1_inflation"] for r in sets), default=None), "ci_low": None, "ci_high": None,
            "bar": None, "margin": None, "outcome": coverage_outcome(len(sets)),
        })

    # q3: mean fixed exact f1 per language over the test sets that pass the check
    for language in sorted({r["language"] for r in languages}):
        values = [r["exact_f1"] for r in languages if r["language"] == language]
        rows.append({
            "clause": "Q3", "qualifier": f"mean fixed exact F1, {language}, {len(values)} test sets",
            "value": mean(values), "ci_low": None, "ci_high": None, "bar": None, "margin": None,
            "outcome": coverage_outcome(len(values)),
        })

    # q4: the largest drop when the subset's failed searches count as misses
    for dataset in DATASETS:
        sets = [r for r in dropped if r["run"].startswith(dataset)]
        rows.append({
            "clause": "Q4", "qualifier": f"largest F1 drop with failed searches as misses, {dataset}, {len(sets)} sets",
            "value": max((r["exact_f1"] - r["exact_f1_failed_as_misses"] for r in sets), default=None),
            "ci_low": None, "ci_high": None, "bar": None, "margin": None,
            "outcome": coverage_outcome(len(sets)),
        })

    return rows


def audit_rows(runs: list, languages: list) -> list:
    """The counts the clause critique checks for leakage, thin cells and seeds (tables.md, audit table)."""
    run_ids = tracked_run_ids()
    return [
        {"check": "rows shared between splits", "count": None, "expected": 0,
         "note": "the checkpoints' training splits stayed with the first author, so overlap was not counted"},
        {"check": "fewest rows per cell", "count": min((r["sentences"] for r in languages), default=None),
         "expected": None, "note": "the smallest language cell of Synthetic PII"},
        {"check": "fewest seeds per configuration", "count": 1, "expected": 1,
         "note": "asserted, not counted: GLiNER inference is deterministic, one run per test set and filter"},
        {"check": "tracked runs", "count": len(run_ids), "expected": sum(len(r["label_filters"]) for r in runs),
         "note": "one per test set and label filter in the run map"},
        {"check": "scratch runs", "count": len(finished_child_runs("scratch")), "expected": None,
         "note": "smoke runs; no table reads them"},
    ]


# ======================================
# Figures
# ======================================


def draw_h1_figure(strict: list, all_sets: list) -> None:
    """The top Gemma3's lead over each non-Gemma model on Synthetic PII, tested rows first (H1)."""
    tested = {r["test_set_b"]: r for r in strict if r["clause"] == "H1" and r["p"] is not None}
    rows = [
        {
            "model": row["test_set_b"],
            "table1_check": "passes" if row["test_set_b"] in tested else "left out",
            "exact_f1_difference": row["exact_f1_difference"],
            "ci_low": row["ci_low"],
            "ci_high": row["ci_high"],
            "p_holm": tested[row["test_set_b"]]["p_holm"] if row["test_set_b"] in tested else None,
        }
        for row in all_sets if row["clause"] == "H1"
    ]
    rows.sort(key=lambda r: (r["table1_check"] != "passes", r["exact_f1_difference"]))
    save_table(rows, "h1-f1-difference-by-model")

    # mute the untested rows and print the test result in the value cell
    records = []
    for r in rows:
        interval = f"{r['exact_f1_difference']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
        is_tested = r["table1_check"] == "passes"
        records.append({
            "label": r["model"], "estimate": r["exact_f1_difference"], "low": r["ci_low"], "high": r["ci_high"],
            "group": "reproduces Table 1 (tested)" if is_tested else "does not reproduce Table 1 (not tested)",
            "text": f"{interval}, p {r['p_holm']:.3f}" if is_tested else f"{interval}, not tested",
            "emphasis": None if is_tested else "background",
        })
    top = strict[0]["test_set_a"] if strict else "gemma3"

    def build():
        return ForestChart(
            data=records,
            title=f"{top} lead on Synthetic PII",
            xlabel=f"{top} minus model, fixed exact F1",
            ylabel="model",
            xmin=-0.05,
            # clip the axis so the small gaps stay readable; the value column keeps the rest
            xmax=0.30,
            vlines={"x": 0},
            show_values=True,
            values_title="Difference [95% CI], Holm p",
            figsize=FULL_WIDTH,
        )

    save_figure(build, FIGURES_DIR / "h1-f1-difference-by-model.svg",
                claim=Claim("H1", "fixed exact F1 difference", threshold=0.0), width="full-width")


def draw_dataset_figure() -> None:
    """The spread of entities per sentence in each language of Synthetic PII, by median."""
    examples = load_test_set("synthetic-pii", "original")
    records = [{"label": e["language"], "value": len(e["ner"])} for e in examples]

    def build():
        return BoxPlot(
            data=records,
            title="Synthetic PII entities per sentence",
            xlabel="language",
            ylabel="entities per sentence (count)",
            sort="descending",
            figsize=ONE_COLUMN,
        )

    save_figure(build, FIGURES_DIR / "dataset-synthetic-pii-entities-per-sentence-by-language.svg")


def save_table(rows: list, name: str) -> None:
    """Check rows under the table rules, then write them to tables/<name>.csv.

    The shared writer in table_rules has no exemption from the naming rule, which the
    tables the pre-registered clauses name need, so this one writes a scratch copy,
    checks it, and only then replaces the table.

    Raises:
        ValueError: If the table breaks a rule, the naming rule aside for a pre-registered name.
    """
    if not rows:
        print(f"{name}: no rows, table not written")
        return

    # write a scratch copy under the same file name and check it
    with tempfile.TemporaryDirectory() as folder:
        # the table check reads the folder name, so the scratch folder is tables/ too
        scratch = Path(folder) / TABLES_DIR.name / f"{name}.csv"
        scratch.parent.mkdir()
        with open(scratch, "w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        breaches = [b for b in check_table(scratch) if not (b.rule == "TAB-001" and name in PREREGISTERED_TABLES)]
        if breaches:
            raise ValueError(f"table {name}.csv breaks {len(breaches)} rules: " + "; ".join(map(str, breaches)))

        # replace the table
        TABLES_DIR.mkdir(exist_ok=True)
        shutil.copyfile(scratch, TABLES_DIR / f"{name}.csv")
    print(f"{name}: {len(rows)} rows")


# ======================================
# Main function
# ======================================


def main():
    # check the run map against the stored scores
    runs = load_runs()
    mismatches = run_map_mismatches(runs)
    print(f"run map: {len(runs)} rows, {len(mismatches)} values differ from the paper at two decimals")
    for dataset, run_id, column, stored, paper in mismatches:
        print(f"  {dataset} {run_id} {column}: stored {stored:.4f}, paper {paper:.2f}")

    # describe the test sets the runs consume
    for dataset in DATASETS:
        save_table(original_statistics_rows(dataset), f"dataset-{dataset}-statistics")
        save_table(original_summary_rows(dataset), f"dataset-{dataset}-summary")
        save_table(original_fields_rows(dataset), f"dataset-{dataset}-fields")
    save_table(substituted_statistics_rows(runs), "dataset-substituted-test-sets-statistics")

    # write the pairs tested, fixed before the runs (D1)
    pairs = pair_list_rows(runs)
    save_table(pairs, "pair-list")

    # check that the saved predictions reproduce Table 1, the gate on every fixed score (D6)
    reproduction = reproduction_rows(runs)
    save_table(reproduction, "paper-score-reproduction-by-run")
    passing = passing_test_sets(reproduction)

    # size the exact-F1 inflation of the scoring bug (Q2)
    scoring_fix = scoring_fix_rows(runs, passing)
    save_table(scoring_fix, "scoring-fix-delta")

    # score lost source entities as misses (Q4)
    dropped = dropped_entity_rows(runs, passing)
    save_table(dropped, "f1-with-dropped-entities")
    save_table(replacement_quality_rows(runs), "replacement-quality-by-model")

    # score each language of synthetic pii (Q3)
    languages = language_rows(runs, passing)
    save_table(languages, "f1-by-language")

    # test the named gaps against the test-set noise (H1, Q1), and beside it every test set (D6)
    strict = pairwise_test_rows(pairs, passing)
    save_table(strict, "pairwise-tests")
    every_set = {(run["dataset"], run["id"]) for run in runs}
    all_sets = pairwise_test_rows(pairs, every_set)
    save_table(all_sets, "f1-difference-all-test-sets-by-pair")

    # the standard tables and the figures the record reads
    save_table(clause_reading_rows(strict, scoring_fix, languages, dropped), "clause-readings")
    save_table(audit_rows(runs, languages), "audit-count-by-check")
    FIGURES_DIR.mkdir(exist_ok=True)
    draw_h1_figure(strict, all_sets)
    draw_dataset_figure()


if __name__ == "__main__":
    main()
