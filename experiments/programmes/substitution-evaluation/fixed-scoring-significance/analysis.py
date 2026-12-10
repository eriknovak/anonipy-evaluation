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
from collections import Counter
from functools import lru_cache
from pathlib import Path

import yaml

from src.utils.evaluate import load_sentences, score_sentences
from src.utils.ner_evaluation import (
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


def predictions_path(dataset: str, label_filter: str, run_id: str, tier: str = "tracked") -> Path:
    """The file holding one test set's saved predictions under one label filter, per run tier."""
    return PREDICTIONS_DIR / tier / dataset / label_filter / f"{run_id}.jsonl"


@lru_cache(maxsize=None)
def saved_predictions(dataset: str, label_filter: str, run_id: str):
    """A tracked run's sentence records for one test set, or None while the file is missing.

    Raises:
        ValueError: If the file holds fewer or more sentences than the test set.
    """
    path = predictions_path(dataset, label_filter, run_id)
    if not path.exists():
        print(f"  missing predictions: {path.relative_to(REPO_DIR)}")
        return None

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
        scores, the largest gap to the paper and whether every value matches at two decimals.
    """
    rows = []
    for run in runs:
        for label_filter in run["label_filters"]:
            sentences = saved_predictions(run["dataset"], label_filter, run["id"])
            if sentences is None:
                continue

            scores = flat_scores(sentences, "paper-scoring")
            max_gap = max(abs(scores[c] - run["paper"][c]) for c in PAPER_COLUMNS)
            rows.append({
                "run": f"{run['dataset']}/{run['id']}",
                "label_filter": label_filter,
                **scores,
                **{f"paper_{c}": run["paper"][c] for c in PAPER_COLUMNS},
                "max_gap": max_gap,
                "reproduces": "yes" if max_gap <= PAPER_TOLERANCE else "no",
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
            if sentences is None:
                continue

            paper_f1 = flat_scores(sentences, "paper-scoring")["exact_f1"]
            fixed_f1 = flat_scores(sentences, "fixed-scoring")["exact_f1"]
            rows.append({
                "run": f"{run['dataset']}/{run['id']}",
                "label_filter": label_filter,
                "exact_f1_paper_scoring": paper_f1,
                "exact_f1_fixed_scoring": fixed_f1,
                "exact_f1_inflation": paper_f1 - fixed_f1,
                "empty_sentences": sum(1 for s in sentences if not s["gold"] and not s["pred"]),
                "sentences": len(sentences),
            })

    return sorted(rows, key=lambda row: -row["exact_f1_inflation"])


def dropped_entity_rows(runs: list, passing: set) -> list:
    """Fixed exact F1 with every source entity lost from the substituted gold counted as a miss.

    Args:
        runs: The rows of the run map.
        passing: The test sets that reproduce Table 1; the others are left out (D6).

    Returns:
        One row per substituted test set with saved predictions and an original beside it:
        its gold-entity count, its lost entities and fixed exact F1 with and without them.
    """
    rows = []
    for run in runs:
        if run["id"] == "original" or (run["dataset"], run["id"]) not in passing:
            continue
        source = saved_predictions(run["dataset"], FIXED_LABEL_FILTER, "original")
        sentences = saved_predictions(run["dataset"], FIXED_LABEL_FILTER, run["id"])
        if source is None or sentences is None:
            continue

        # count the matches and the lost entities per sentence
        counts = fixed_exact_counts(sentences)
        lost = count_lost_entities([s["gold"] for s in source], [s["gold"] for s in sentences])

        tp, fp, fn = (int(c) for c in counts.sum(axis=0))
        rows.append({
            "run": f"{run['dataset']}/{run['id']}",
            "gold_entities": tp + fn,
            "lost_entities": int(lost.sum()),
            "exact_f1": compute_metrics(tp, fp, fn)[2],
            "exact_f1_lost_as_misses": compute_metrics(tp, fp, fn + int(lost.sum()))[2],
        })

    return sorted(rows, key=lambda row: -row["exact_f1_lost_as_misses"])


def top_gemma3(passing: set):
    """The Gemma3 test set with the higher fixed exact F1 on Synthetic PII, ties broken by relaxed F1 (H1).

    Only Gemma3 sets that reproduce Table 1 compete; None while one lacks predictions or none passes.
    """
    scored = []
    for run_id in GEMMA3:
        if ("synthetic-pii", run_id) not in passing:
            continue
        sentences = saved_predictions("synthetic-pii", FIXED_LABEL_FILTER, run_id)
        if sentences is None:
            return None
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
        row = {"pair": pair["pair"], "clause": pair["clause"], "test_set_a": run_a, "test_set_b": run_b}

        # a pair left out by the table 1 check is listed untested
        fails = [run for run in [run_a, run_b] if run and (pair["dataset"], run) not in passing]
        has_predictions = all(
            run and saved_predictions(pair["dataset"], FIXED_LABEL_FILTER, run) is not None for run in [run_a, run_b]
        )
        if fails and has_predictions:
            rows.append({**row, "exact_f1_difference": None, "ci_low": None, "ci_high": None, "p": None,
                         "left_out": f"fails the Table 1 check: {', '.join(fails)}"})
            continue
        if not has_predictions:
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

    # holm over the whole family only, or a missing pair would shrink it
    complete = len(rows) == len(pairs)
    adjusted = holm([1.0 if row["p"] is None else row["p"] for row in rows]) if complete else [None] * len(rows)
    if not complete:
        print(f"pairwise-tests: {len(rows)} of {len(pairs)} pairs present, Holm-adjusted p left empty")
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
        if sentences is None:
            continue

        counts = fixed_exact_counts(sentences)
        languages = [s["language"] for s in sentences]
        for language in sorted(set(languages)):
            index = [i for i, lang in enumerate(languages) if lang == language]
            f1, low, high = bootstrap_f1(counts[index], BOOTSTRAP_RESAMPLES, SEED)
            rows.append({
                "run": f"{run['dataset']}/{run['id']}",
                "language": language,
                "sentences": len(index),
                "exact_f1": f1,
                "ci_low": low,
                "ci_high": high,
            })

    return sorted(rows, key=lambda row: (row["language"], -row["exact_f1"]))


def save_table(rows: list, name: str) -> None:
    """Write rows to tables/<name>.csv, or say there are none yet."""
    if not rows:
        print(f"{name}: no rows yet, table not written")
        return

    TABLES_DIR.mkdir(exist_ok=True)
    with open(TABLES_DIR / f"{name}.csv", "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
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
    save_table(scoring_fix_rows(runs, passing), "scoring-fix-delta")

    # score lost source entities as misses (Q4)
    save_table(dropped_entity_rows(runs, passing), "f1-with-dropped-entities")

    # score each language of synthetic pii (Q3)
    save_table(language_rows(runs, passing), "f1-by-language")

    # test the named gaps against the test-set noise (H1, Q1)
    save_table(pairwise_test_rows(pairs, passing), "pairwise-tests")


if __name__ == "__main__":
    main()
