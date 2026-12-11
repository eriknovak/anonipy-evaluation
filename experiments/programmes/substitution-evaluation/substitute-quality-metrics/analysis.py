"""Analysis of the substitute-quality-metrics experiment.

Regenerates the tables and figures the record cites: the size, fields and
statistics of the five original test sets, the detector gate, each model's
comparison with the reference on protected exact F1 averaged over seeds and
datasets (C1-C6), the single score's words beside it (H1), the leakage and
repetition of the substitutes (Q1, Q2), the clause readings and the audit
counts. Reads the tracked generations and predictions from the data folder,
and counts the tracked runs in MLflow.

Args:
    none; paths are fixed relative to the repository root

Example:
    ~/.claude/skills/exp/scripts/tracking-env.sh -- env PYTHONPATH=. .venv/bin/python \
        experiments/programmes/substitution-evaluation/substitute-quality-metrics/analysis.py
"""

import csv
import json
import os
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import mlflow
import numpy as np
import yaml
from datachart.charts import BarChart, ForestChart
from datachart.constants import LEGEND_LOCATION, ORIENTATION, SORT
from scipy import sparse

EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR.parents[2] / "tools"))
sys.path.insert(0, str(EXPERIMENT_DIR))

from analysis_helpers import REPO_DIR, entity_chars  # noqa: E402
from create_assets import FULL_WIDTH, HALF_TALL, Claim, save_figure  # noqa: E402
from substitute_metrics import (  # noqa: E402
    CLEAN,
    TOP_COUNT,
    aggregate_rows,
    protected_counts,
    source_text_share,
    substitute_rows,
)
from table_rules import save_table  # noqa: E402

from src.utils.evaluate import load_sentences, score_sentences  # noqa: E402
from src.utils.ner_evaluation import averaged_bootstrap, count_ner_matches, paired_bootstrap  # noqa: E402


# ======================================
# Constants
# ======================================


TABLES_DIR = EXPERIMENT_DIR / "tables"
FIGURES_DIR = EXPERIMENT_DIR / "figures"
MLFLOW_EXPERIMENT = "anonipy-evaluation/substitute-quality-metrics"
ROUND = "R1"
CONFIG_PATH = EXPERIMENT_DIR / "configs" / "datasets.yaml"
DETECTOR_PATH = EXPERIMENT_DIR / "configs" / "detector.yaml"
DATASETS = ["synthetic-pii", "conll2003", "mapa", "tab", "ssj500k"]
GENERATION_PATH = EXPERIMENT_DIR / "configs" / "generation.yaml"
VARIANTS_PATH = EXPERIMENT_DIR / "variants.yaml"
# the earlier experiment, whose substitutes and paper-checkpoint predictions are reused (D4, D5)
EARLIER_DIR = EXPERIMENT_DIR.parent / "new-models-substitution"
EARLIER_RUN_MAP = EARLIER_DIR / "configs" / "baseline-model.yaml"
EARLIER_DIFFERENCES = EARLIER_DIR / "tables" / "synthetic-pii-f1-difference-by-variant.csv"
REUSED_DATASETS = ["synthetic-pii", "conll2003"]
# the field naming each unit's document, the cluster the bootstrap resamples (D1)
DOCUMENT_FIELDS = {"mapa": "document", "tab": "document"}
# the word pattern GLiNER splits a text with before it reads it
GLINER_WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")
# what one unit of each test set is
UNIT_NAMES = {"tab": "chunks"}

# the comparisons of C1-C6 and H1 (D1, D4, D7)
REFERENCE = "gemma3-12b-vllm"
# the clause that compares each model with the reference, as the record numbers them
CLAUSES = {
    "qwen3-8b": "C1",
    "qwen3-14b": "C2",
    "gemma3n-e4b": "C3",
    "mistral-small-24b": "C4",
    "olmo2-13b": "C5",
    "gemma3-4b-vllm": "C6",
}
MARGIN = 0.02
FLOOR = -0.05
DECISIVE_LEVEL = 0.983
RESAMPLES = 10000
RESAMPLING_SEED = 0
# the level of Q1's and Q2's intervals, which no pass rule reads
DIAGNOSTIC_LEVEL = 0.95
# resamples drawn at once by the diagnostic bootstrap
RESAMPLE_BATCH = 500
# the fewest substitutes per seed a label needs for its own leakage row
MIN_LABEL_SUBSTITUTES = 50
PASSING = ("better", "equivalent")
# the scoring every reading uses: a unit with no gold and no prediction counts nothing
SCORING = "fixed-scoring"


# ======================================
# Inputs
# ======================================


@lru_cache(maxsize=None)
def dataset_config() -> dict:
    """The dataset config, configs/datasets.yaml."""
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf8"))


@lru_cache(maxsize=None)
def detector_config() -> dict:
    """The detector config, configs/detector.yaml."""
    return yaml.safe_load(DETECTOR_PATH.read_text(encoding="utf8"))


def predictions_path(tier: str, dataset: str, test_set: str) -> Path:
    """Where the multilingual GLiNER's predictions of one test set are saved."""
    return REPO_DIR / detector_config()["predictions"].format(tier=tier, dataset=dataset, test_set=test_set)


def kept_labels(dataset: str) -> Optional[List[str]]:
    """The gold labels a dataset keeps at prediction; None keeps every label (D6)."""
    labels = dataset_config()["datasets"][dataset]["labels"]
    if labels == "all":
        return None
    return sorted(labels.values()) if isinstance(labels, dict) else sorted(labels)


def original_test_set_path(dataset: str, split: str = "test") -> Path:
    """Where a dataset's original split lives: the copied file, or the converted one in final/."""
    spec = dataset_config()["datasets"][dataset]
    if spec["source"] == "copied":
        if split != "test":
            raise ValueError(f"{dataset} has a copied test split only, not {split}")
        return REPO_DIR / spec["path"]
    return REPO_DIR / dataset_config()["data_dir"] / "final" / f"{dataset}-{split}" / "original.json"


def original_test_set(dataset: str, split: str = "test") -> list:
    """A dataset's original split in the paper's format, every label kept."""
    with open(original_test_set_path(dataset, split), "r", encoding="utf8") as f:
        return json.load(f)


def conversion_counts(dataset: str, split: str = "test") -> dict:
    """The counts prepare_test_sets.py wrote beside a converted split; empty for a copied one."""
    path = original_test_set_path(dataset, split).with_name("conversion.json")
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def kept_entities(examples: list, dataset: str) -> list:
    """The examples with only the gold entities their dataset keeps at prediction."""
    labels = kept_labels(dataset)
    if labels is None:
        return examples
    return [{**e, "ner": [s for s in e["ner"] if s[2] in labels]} for e in examples]


@lru_cache(maxsize=None)
def generation_config(earlier: bool = False) -> dict:
    """The generation run map: this experiment's, or the earlier experiment's for the reused datasets."""
    return yaml.safe_load((EARLIER_RUN_MAP if earlier else GENERATION_PATH).read_text(encoding="utf8"))


@lru_cache(maxsize=None)
def declared_variants() -> dict:
    """The setups of variants.yaml, each with its round, parent and what it changes."""
    return yaml.safe_load(VARIANTS_PATH.read_text(encoding="utf8"))["variants"]


def seeds() -> List[int]:
    """The run seeds every model generates with (D5)."""
    return generation_config()["generation"]["seeds"]


def generation_path(name: str, tier: str, dataset: str, variant: str, seed: int) -> Path:
    """One generation's substitutes or rebuilt test set; the reused datasets read the earlier tracked files."""
    earlier = dataset in REUSED_DATASETS
    template = generation_config(earlier)["paths"][name]
    return REPO_DIR / template.format(tier="tracked" if earlier else tier, dataset=dataset, variant=variant, seed=seed)


def rebuilt_test_set(tier: str, dataset: str, variant: str, seed: int) -> list:
    """One model's rebuilt test set at one seed."""
    with open(generation_path("test_set", tier, dataset, variant, seed), "r", encoding="utf8") as f:
        return json.load(f)


def unit_clusters(dataset: str, examples: list) -> list:
    """The cluster of each unit the bootstrap resamples: its document in MAPA and TAB, else itself (D1)."""
    field = DOCUMENT_FIELDS.get(dataset)
    return [example[field] for example in examples] if field else list(range(len(examples)))


# ======================================
# Dataset statistics
# ======================================


def is_cut_by_language(examples: list) -> bool:
    """A test set in several languages is described per language, else per label."""
    return len({e["language"] for e in examples}) > 1


def dataset_statistics_rows(examples: list, dataset: str) -> list:
    """Per-language or per-label counts of a test set, its kept entities only."""
    unit = UNIT_NAMES.get(dataset, "sentences")
    has_documents = "document" in examples[0]
    by_language = is_cut_by_language(examples)

    rows = []
    groups = sorted({e["language"] for e in examples} if by_language else {s[2] for e in examples for s in e["ner"]})
    for group in groups:
        if by_language:
            subset = [e for e in examples if e["language"] == group]
            spans = [(e, s) for e in subset for s in e["ner"]]
        else:
            spans = [(e, s) for e in examples for s in e["ner"] if s[2] == group]
            subset = list({id(e): e for e, _ in spans}.values())
        row = {"language" if by_language else "label": group, unit: len(subset), "entities": len(spans)}
        if has_documents:
            row["documents"] = len({e["document"] for e in subset})
        if by_language:
            row["labels"] = len({s[2] for _, s in spans})
        row["mean_entity_chars"] = sum(entity_chars(e, s) for e, s in spans) / len(spans)
        row[f"mean_{unit[:-1]}_words"] = sum(len(GLINER_WORD.findall(e["text"])) for e in subset) / len(subset)
        rows.append(row)
    return sorted(rows, key=lambda row: -row[unit])


def dataset_summary_rows(examples: list, dataset: str) -> list:
    """The size of a test set: units, its main grouping, entities and what the conversion changed."""
    unit = UNIT_NAMES.get(dataset, "sentences")
    entities = sum(len(e["ner"]) for e in examples)
    grouping = (
        ("languages", len({e["language"] for e in examples}))
        if is_cut_by_language(examples)
        else ("labels", len({s[2] for e in examples for s in e["ner"]}))
    )
    rows = [
        {"statistic": unit, "value": len(examples), "note": "each substituted set holds the same units"},
        {"statistic": grouping[0], "value": grouping[1], "note": ""},
        {"statistic": "entities", "value": entities, "note": "gold spans of the kept labels"},
    ]
    if "document" in examples[0]:
        rows.append({"statistic": "documents", "value": len({e["document"] for e in examples}),
                     "note": "the unit the bootstrap resamples"})

    counts = conversion_counts(dataset)
    if counts:
        dropped = sum(value for key, value in counts.items() if key.startswith("dropped_"))
        rows += [
            {"statistic": "dropped entities", "value": dropped,
             "note": "labels the dataset does not keep: " + ", ".join(
                 key.removeprefix("dropped_") for key in counts if key.startswith("dropped_"))},
            {"statistic": "entities with changed text", "value": counts["text_changed"],
             "note": "spaCy tokens joined by spaces differ from the source text, as when a hyphen is split off"},
            {"statistic": "units without a kept entity", "value": counts["units"] - counts["units_kept"],
             "note": "left out of the test set"},
        ]
    return rows


def dataset_fields_rows(examples: list) -> list:
    """The fields of one unit of a test set."""
    rows = []
    for field, value in examples[0].items():
        if isinstance(value, (list, dict)) or field == "text":
            rows.append({"field": field, "type": "text", "distinct": None, "values": ""})
        elif isinstance(value, (int, float)):
            rows.append({"field": field, "type": "numeric", "distinct": None, "values": ""})
        else:
            counts = Counter(e[field] for e in examples)
            rows.append({"field": field, "type": "categorical", "distinct": len(counts),
                         "values": "; ".join(str(value) for value, _ in counts.most_common(5))})
    return rows


# ======================================
# Detector gate
# ======================================


def gate_row(name: str, sentences: list, gate_f1: float) -> dict:
    """Exact precision, recall and F1 of the detector on a group of original units, and whether F1 passes the gate."""
    exact = score_sentences(sentences, SCORING)["exact"]
    return {
        "group": name,
        "units": len(sentences),
        "gold_entities": sum(len(sentence["gold"]) for sentence in sentences),
        "exact_precision": exact["p"],
        "exact_recall": exact["r"],
        "exact_f1": exact["f1"],
        "passes_gate": "yes" if exact["f1"] >= gate_f1 else "no",
    }


def gate_rows(predictions: dict, gate_f1: float) -> tuple:
    """The detector gate on each dataset's original test set, and on each language of a multilingual one (D3).

    Args:
        predictions: The saved prediction records of each dataset's original test set.
        gate_f1: The exact F1 a dataset must reach to enter the average.

    Returns:
        One row per dataset, largest F1 first, and one row per dataset and
        language of the datasets in several languages, largest F1 first.
    """
    datasets = [{**gate_row(d, s, gate_f1), "dataset": d} for d, s in predictions.items()]
    languages = [
        {**gate_row(language, [s for s in sentences if s["language"] == language], gate_f1), "dataset": dataset}
        for dataset, sentences in predictions.items()
        if len({s["language"] for s in sentences}) > 1
        for language in sorted({s["language"] for s in sentences})
    ]

    def ordered(rows, first):
        rows = [{first: row["group"], **{k: v for k, v in row.items() if k not in ("group", first)}} for row in rows]
        return sorted(rows, key=lambda row: -row["exact_f1"])

    return ordered(datasets, "dataset"), ordered(languages, "language")


def saved_original_predictions() -> tuple:
    """The tier whose original-set predictions exist for every dataset, tracked first, and those predictions."""
    for tier in ("tracked", "scratch"):
        if all(predictions_path(tier, d, "original").exists() for d in DATASETS):
            return tier, {d: load_sentences(predictions_path(tier, d, "original")) for d in DATASETS}
    return None, {}


# ======================================
# Model comparisons
# ======================================


def comparison_outcome(low: float, high: float, dataset_highs: Sequence[float] = ()) -> str:
    """C1-C6's reading of an interval against the margin, with the floor on each dataset's (D1, D7).

    Without dataset intervals it is the earlier experiment's rule, which the one-change reading uses.
    """
    if high < -MARGIN:
        return "worse"
    outcome = "better" if low > MARGIN else "equivalent" if low > -MARGIN else "undecided"
    if outcome in PASSING and any(dataset_high < FLOOR for dataset_high in dataset_highs):
        return "worse"
    return outcome


def crosses_pass_line(word: str, other: str) -> bool:
    """Whether two outcome words disagree for H1: one passes and the other reads worse."""
    return (word in PASSING or other in PASSING) and "worse" in (word, other)


def h1_reading(single_words: Dict[str, str], broad_words: Dict[str, str]) -> str:
    """H1's reading of each model's word on the single score against its word on the broad score (D4)."""
    if any(crosses_pass_line(single_words[m], broad_words[m]) for m in single_words):
        return "refuted"
    undecided = sum("undecided" in (single_words[m], broad_words[m]) for m in single_words)
    return "confirmed" if undecided <= 3 else "inconclusive"


def protected_seed_counts(tier: str, dataset: str, variant: str, prediction_paths: List[Path]) -> np.ndarray:
    """Per seed and unit, protected exact (tp, fp, fn) of one model, shape (seeds, units, 3) (M5)."""
    counts = []
    for seed, path in zip(seeds(), prediction_paths):
        substitutes = load_sentences(generation_path("substitutes", tier, dataset, variant, seed))
        rebuilt = rebuilt_test_set(tier, dataset, variant, seed)
        counts.append(protected_counts(rebuilt, load_sentences(path), substitutes, SCORING)[:, :3])
    return np.stack(counts)


@lru_cache(maxsize=None)
def broad_counts(tier: str, dataset: str, variant: str) -> np.ndarray:
    """Protected exact counts of one model on one dataset under the multilingual GLiNER."""
    paths = [predictions_path(tier, dataset, f"{variant}-seed{seed}") for seed in seeds()]
    return protected_seed_counts(tier, dataset, variant, paths)


@lru_cache(maxsize=None)
def plain_counts(tier: str, dataset: str, variant: str) -> np.ndarray:
    """Per seed and unit, exact (tp, fp, fn) of one model without the copy charge, under the multilingual GLiNER."""
    counts = []
    for seed in seeds():
        sentences = load_sentences(predictions_path(tier, dataset, f"{variant}-seed{seed}"))
        gold, pred = [s["gold"] for s in sentences], [s["pred"] for s in sentences]
        counts.append(count_ner_matches(gold, pred, "exact", SCORING).astype(int))
    return np.stack(counts)


@lru_cache(maxsize=None)
def dataset_clusters(tier: str, dataset: str) -> tuple:
    """The cluster of each unit of a dataset's rebuilt sets, read from the reference's seed-0 set (D1)."""
    # rebuilt sets keep each unit's document, and a scratch set its subset of units
    return tuple(unit_clusters(dataset, rebuilt_test_set(tier, dataset, REFERENCE, seeds()[0])))


def seed_averaged_f1(counts: np.ndarray) -> float:
    """Exact F1 from (seeds, units, 3) counts, each seed's counts summed over units, averaged over seeds."""
    tp, fp, fn = counts.sum(axis=1).T
    return float(np.mean(2 * tp / (2 * tp + fp + fn)))


@lru_cache(maxsize=None)
def one_change_counts(variant: str) -> np.ndarray:
    """Protected exact counts on Synthetic PII under the paper's checkpoint, from the earlier predictions (D4)."""
    template = generation_config(earlier=True)["paths"]["predictions"]
    paths = [
        REPO_DIR / template.format(tier="tracked", dataset="synthetic-pii", label_filter="none", variant=variant, seed=seed)
        for seed in seeds()
    ]
    return protected_seed_counts("tracked", "synthetic-pii", variant, paths)


def averaged_difference(tier: str, datasets: List[str], variant: str, counts=broad_counts) -> tuple:
    """A model's F1 difference from the reference averaged over the datasets, with its 98.3% interval (M6)."""
    return averaged_bootstrap(
        [counts(tier, d, variant) for d in datasets],
        [counts(tier, d, REFERENCE) for d in datasets],
        [list(dataset_clusters(tier, d)) for d in datasets],
        n=RESAMPLES,
        seed=RESAMPLING_SEED,
        level=DECISIVE_LEVEL,
    )


def broad_comparison(tier: str, datasets: List[str], variant: str, counts=broad_counts) -> dict:
    """One model against the reference on F1 averaged over the datasets, read by C1-C6 (M6).

    `counts` gives the per-unit counts: protected by default, plain for the read-beside score.
    """
    # the average over datasets, then each dataset alone for the floor
    difference, low, high = averaged_difference(tier, datasets, variant, counts)
    by_dataset = {d: averaged_difference(tier, [d], variant, counts) for d in datasets}
    return {
        "variant": variant,
        "difference": difference,
        "ci_low": low,
        "ci_high": high,
        **{f"{d}_{k}": v for d, values in by_dataset.items() for k, v in zip(("difference", "ci_low", "ci_high"), values)},
        "outcome": comparison_outcome(low, high, [values[2] for values in by_dataset.values()]),
    }


def one_change_comparison(variant: str) -> dict:
    """The one-change reading: the earlier sentence bootstrap and rule, with copies charged (D4)."""
    difference, low, high = paired_bootstrap(
        one_change_counts(variant), one_change_counts(REFERENCE), n=RESAMPLES, seed=RESAMPLING_SEED, level=DECISIVE_LEVEL
    )
    return {
        "variant": variant,
        "difference": difference,
        "ci_low": low,
        "ci_high": high,
        "outcome": comparison_outcome(low, high),
    }


def earlier_words() -> Dict[str, str]:
    """Each model's outcome word against the reference in the earlier experiment, the single score of H1 (D4)."""
    compared = set(declared_variants()) - {REFERENCE}
    rows = list(csv.DictReader(EARLIER_DIFFERENCES.open(encoding="utf8")))
    words = {
        r["variant"]: r["outcome"]
        for r in rows
        if r["variant"] in compared and r["against"] == REFERENCE and float(r["level"]) == DECISIVE_LEVEL
    }
    if set(words) != compared:
        raise ValueError(f"{EARLIER_DIFFERENCES} has words for {sorted(words)}, not for {sorted(compared)}")
    return words


# ======================================
# Comparison tables
# ======================================


def column_key(dataset: str) -> str:
    """A dataset name as a column prefix."""
    return dataset.replace("-", "_")


def difference_rows(tier: str, comparisons: Dict[str, dict]) -> list:
    """C1-C6: each model's averaged and per-dataset difference from the reference, best first, the reference last."""
    columns = ["variant", "clause", "protected_f1", "difference", "difference_low", "difference_high"]
    columns += [f"{column_key(d)}_difference{end}" for d in DATASETS for end in ("", "_low", "_high")] + ["outcome"]
    rows = []
    for variant, c in sorted(comparisons.items(), key=lambda item: -item[1]["difference"]):
        row = {"variant": variant, "clause": CLAUSES[variant], "difference": c["difference"],
               "difference_low": c["ci_low"], "difference_high": c["ci_high"], "outcome": c["outcome"]}
        for d in DATASETS:
            for end, key in (("", "difference"), ("_low", "ci_low"), ("_high", "ci_high")):
                row[f"{column_key(d)}_difference{end}"] = c[f"{d}_{key}"]
        rows.append(row)
    rows.append({"variant": REFERENCE})

    # each model's protected exact F1 averaged over seeds, then over datasets
    for row in rows:
        row["protected_f1"] = float(np.mean([seed_averaged_f1(broad_counts(tier, d, row["variant"])) for d in DATASETS]))
    return [{column: row.get(column) for column in columns} for row in rows]


def left_out_rows(tier: str, comparisons: Dict[str, dict]) -> list:
    """C1-C6 with each dataset left out in turn, the floor read on the datasets kept (D1)."""
    rows = []
    for left_out in DATASETS:
        kept = [d for d in DATASETS if d != left_out]
        for variant in CLAUSES:
            difference, low, high = averaged_difference(tier, kept, variant)
            highs = [comparisons[variant][f"{d}_ci_high"] for d in kept]
            rows.append({"left_out_dataset": left_out, "variant": variant, "difference": difference,
                         "difference_low": low, "difference_high": high,
                         "outcome": comparison_outcome(low, high, highs)})
    return rows


def single_score_rows(comparisons: Dict[str, dict], plain: Dict[str, dict], words: Dict[str, str]) -> list:
    """H1: each model's word on the single score beside the one-change, plain and protected readings (D4)."""
    rows = []
    for variant in CLAUSES:
        one_change = one_change_comparison(variant)
        rows.append({
            "variant": variant,
            "single_score_outcome": words[variant],
            "one_change_difference": one_change["difference"],
            "one_change_difference_low": one_change["ci_low"],
            "one_change_difference_high": one_change["ci_high"],
            "one_change_outcome": one_change["outcome"],
            "plain_difference": plain[variant]["difference"],
            "plain_difference_low": plain[variant]["ci_low"],
            "plain_difference_high": plain[variant]["ci_high"],
            "plain_outcome": plain[variant]["outcome"],
            "protected_outcome": comparisons[variant]["outcome"],
            "crosses_pass_line": "yes" if crosses_pass_line(words[variant], comparisons[variant]["outcome"]) else "no",
        })
    return sorted(rows, key=lambda row: row["crosses_pass_line"] != "yes")


# ======================================
# Leakage and repetition
# ======================================


def diagnostic_intervals(statistic, n_clusters: int) -> list:
    """The 95% percentile interval of each statistic of cluster weights, one row of weights per resample (M7).

    `statistic` maps (resamples, clusters) weights to (resamples, statistics) values. Every call draws the
    same weights for the same number of clusters, so models are paired on a dataset.
    """
    rng = np.random.default_rng(RESAMPLING_SEED)
    values = []
    for start in range(0, RESAMPLES, RESAMPLE_BATCH):
        size = min(RESAMPLE_BATCH, RESAMPLES - start)
        weights = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=size)
        values.append(statistic(weights))
    tail = (1 - DIAGNOSTIC_LEVEL) / 2 * 100
    lows, highs = np.percentile(np.concatenate(values), [tail, 100 - tail], axis=0)
    return [(float(low), float(high)) for low, high in zip(lows, highs)]


def charged_share_interval(seed_rows: list, n_clusters: int) -> tuple:
    """The interval of the seed-averaged charged share; `seed_rows` holds (rows, cluster of each row) per seed."""
    sums = [
        (np.bincount(units, [row["class"] != CLEAN for row in rows], n_clusters), np.bincount(units, minlength=n_clusters))
        for rows, units in seed_rows
    ]
    def share(weights: np.ndarray) -> np.ndarray:
        return np.mean([(weights @ charged) / (weights @ total) for charged, total in sums], axis=0)[:, None]

    return diagnostic_intervals(share, n_clusters)[0]


def top_five_interval(seed_rows: list, n_clusters: int) -> tuple:
    """The interval of the seed-averaged top-five substitute share (Q2, D8).

    Distinct substitutes per source gets none: resampling whole clusters changes how many distinct
    names a draw holds, so its percentile interval can miss the value itself.
    """
    matrices = []
    for rows, units in seed_rows:
        _, ids = np.unique([row["substitute"] for row in rows], return_inverse=True)
        matrices.append(sparse.csr_matrix((np.ones(len(rows)), (units, ids)), shape=(n_clusters, ids.max() + 1)))

    def share(weights: np.ndarray) -> np.ndarray:
        per_seed = []
        for substitutes in matrices:
            counts = (substitutes.T @ weights.T).T
            per_seed.append(np.partition(counts, -TOP_COUNT, axis=1)[:, -TOP_COUNT:].sum(axis=1) / counts.sum(axis=1))
        return np.mean(per_seed, axis=0)[:, None]

    return diagnostic_intervals(share, n_clusters)[0]


def substitute_cell(tier: str, dataset: str, variant: str) -> dict:
    """Q1's and Q2's statistics of one model on one dataset, averaged over seeds, with 95% intervals (M7)."""
    _, cluster_index = np.unique(dataset_clusters(tier, dataset), return_inverse=True)
    n_clusters = int(cluster_index.max()) + 1

    # each seed's substitute rows and the cluster of each row's unit
    seed_rows, seed_stats, shares = [], [], []
    for seed in seeds():
        substitutes = load_sentences(generation_path("substitutes", tier, dataset, variant, seed))
        rows = substitute_rows(substitutes)
        seed_rows.append((rows, cluster_index[[record["sentence_index"] for record in substitutes]]))
        seed_stats.append(aggregate_rows(rows))
        shares.append(source_text_share(rebuilt_test_set(tier, dataset, variant, seed), substitutes))

    # the dataset's statistics, then each label's leakage
    mean = {key: float(np.mean([stats[key] for stats in seed_stats])) for key in seed_stats[0]}
    labels = {}
    for label in sorted({row["label"] for rows, _ in seed_rows for row in rows}):
        kept = [([r for r in rows if r["label"] == label], units[[r["label"] == label for r in rows]]) for rows, units in seed_rows]
        if min(len(rows) for rows, _ in kept) < MIN_LABEL_SUBSTITUTES:
            continue
        label_stats = [aggregate_rows(rows) for rows, _ in kept]
        labels[label] = {
            **{key: float(np.mean([stats[key] for stats in label_stats])) for key in ("n", "copied", "near_copied", "contained", "charged")},
            "charged_interval": charged_share_interval(kept, n_clusters),
        }
    return {
        **mean,
        "totals": {key: int(sum(stats[key] for stats in seed_stats)) for key in ("empty", "schema_broken", "cut_off")},
        "source_text_share": float(np.mean(shares)),
        "charged_interval": charged_share_interval(seed_rows, n_clusters),
        "top_five_share_interval": top_five_interval(seed_rows, n_clusters),
        "labels": labels,
    }


def leakage_rows(cells: Dict[tuple, dict]) -> list:
    """Q1: each model's charged share per dataset with its interval, and its leak classes averaged over datasets."""
    rows = []
    for variant in declared_variants():
        row = {"variant": variant}
        for d in DATASETS:
            cell = cells[(variant, d)]
            row.update({f"{column_key(d)}_charged_share": cell["charged"],
                        f"{column_key(d)}_charged_share_low": cell["charged_interval"][0],
                        f"{column_key(d)}_charged_share_high": cell["charged_interval"][1]})
        for key in ("charged", "copied", "near_copied", "contained", "source_text_share"):
            name = key if key == "source_text_share" else f"{key}_share"
            row[name] = float(np.mean([cells[(variant, d)][key] for d in DATASETS]))
        for key in ("cut_off", "schema_broken", "empty"):
            row[f"{key}_substitutes"] = sum(cells[(variant, d)]["totals"][key] for d in DATASETS)
        rows.append(row)
    return sorted(rows, key=lambda row: -row["charged_share"])


def leakage_label_rows(cells: Dict[tuple, dict]) -> list:
    """Q1 per label with enough substitutes: each model's leak classes on each label of each dataset, leakiest first."""
    rows = [
        {"label": label, "dataset": d, "variant": variant, "substitutes": round(stats["n"]),
         "copied_share": stats["copied"], "near_copied_share": stats["near_copied"],
         "contained_share": stats["contained"], "charged_share": stats["charged"],
         "charged_share_low": stats["charged_interval"][0], "charged_share_high": stats["charged_interval"][1]}
        for (variant, d), cell in cells.items()
        for label, stats in cell["labels"].items()
    ]
    return sorted(rows, key=lambda row: -row["charged_share"])


def repetition_rows(cells: Dict[tuple, dict]) -> list:
    """Q2: each model's top-five share per dataset with its interval, and distinct substitutes per source (D8)."""
    rows = []
    for variant in declared_variants():
        row = {"variant": variant}
        for d in DATASETS:
            cell = cells[(variant, d)]
            row.update({f"{column_key(d)}_top_five_share": cell["top_five_share"],
                        f"{column_key(d)}_top_five_share_low": cell["top_five_share_interval"][0],
                        f"{column_key(d)}_top_five_share_high": cell["top_five_share_interval"][1],
                        f"{column_key(d)}_distinct_per_source": cell["distinct_per_source"]})
        rows.append(row)
    return rows


# ======================================
# Clause readings and audit
# ======================================


def clause_rows(comparisons: Dict[str, dict], h1: str, crossing: int) -> list:
    """One reading per clause: C1-C6's averaged difference, H1's crossings, Q1 and Q2 answered on their tables."""
    rows = [
        {"clause": CLAUSES[variant], "qualifier": variant, "value": c["difference"], "ci_low": c["ci_low"],
         "ci_high": c["ci_high"], "bar": None, "margin": MARGIN, "outcome": c["outcome"]}
        for variant, c in comparisons.items()
    ]
    rows.append({"clause": "H1", "qualifier": "models crossing the pass line", "value": crossing, "ci_low": None,
                 "ci_high": None, "bar": None, "margin": None, "outcome": h1})
    for clause, quantity in (("Q1", "charged share"), ("Q2", "top-five substitute share")):
        rows.append({"clause": clause, "qualifier": quantity, "value": None, "ci_low": None, "ci_high": None,
                     "bar": None, "margin": None, "outcome": "answered"})
    return rows


def tracked_run_counts() -> tuple:
    """This experiment's finished tracked R1 generation and prediction runs, one per model, dataset and seed.

    Raises:
        KeyError: If MLFLOW_TRACKING_URI is not set.
    """
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    runs = mlflow.search_runs(
        experiment_names=[MLFLOW_EXPERIMENT],
        filter_string=f"tags.tier = 'tracked' and tags.round = '{ROUND}' and attributes.status = 'FINISHED'",
    )
    names = runs["tags.mlflow.runName"]
    generation = runs[names.str.startswith("generate-") & runs["params.seed"].notna()]
    prediction = runs[names.str.startswith("gliner-multi-") & runs["tags.variant"].notna()]
    return generation, prediction


def audit_rows() -> list:
    """The counts the clause critique checks for leakage, thin cells and seeds (tables.md, audit table)."""
    generation, prediction = tracked_run_counts()
    new_datasets = [d for d in DATASETS if d not in REUSED_DATASETS]
    seeds_per_cell = prediction.groupby(["tags.variant", "params.dataset"])["params.seed"].nunique()
    return [
        {"check": "rows shared between splits", "count": None, "expected": 0,
         "note": "no training or tuning split: the multilingual GLiNER is used zero-shot"},
        {"check": "fewest rows per cell", "count": min(len(dataset_clusters("tracked", d)) for d in DATASETS),
         "expected": None, "note": "SSJ500k sentences, one model on one dataset"},
        {"check": "fewest seeds per configuration", "count": int(seeds_per_cell.min()), "expected": len(seeds()),
         "note": "prediction runs per model and dataset"},
        {"check": "tracked generation runs", "count": len(generation),
         "expected": len(declared_variants()) * len(new_datasets) * len(seeds()),
         "note": "one per model, new dataset and seed; the two old datasets reuse the earlier experiment's"},
        {"check": "tracked prediction runs", "count": len(prediction),
         "expected": len(declared_variants()) * len(DATASETS) * len(seeds()),
         "note": "one per model, dataset and seed"},
        {"check": "scratch runs", "count": 0, "expected": None, "note": "no clause reads a scratch file"},
    ]


# ======================================
# Figure
# ======================================


def signed(value: float) -> str:
    """A difference with its sign and a true minus."""
    return f"{value:+.3f}".replace("-", "\u2212")


def draw_difference_figure(rows: list) -> None:
    """Each model's protected exact F1 difference from the reference, averaged over the datasets, with the margin."""
    records = [
        {"label": r["variant"], "group": f"averaged over five datasets, {DECISIVE_LEVEL:.1%} CI",
         "estimate": r["difference"], "low": r["difference_low"], "high": r["difference_high"],
         "text": f"{signed(r['difference'])} [{signed(r['difference_low'])}, {signed(r['difference_high'])}], {r['outcome']}"}
        for r in rows
        if r["variant"] != REFERENCE
    ]

    def build():
        return ForestChart(
            data=records,
            title="Difference from Gemma3-12B",
            xlabel="model minus Gemma3-12B, protected exact F1",
            ylabel="model",
            vspans={"xmin": -MARGIN, "xmax": MARGIN, "label": f"margin \u00b1{MARGIN}"},
            # the bound C1-C6 read against, dashed and dark; zero thin and solid
            vlines=[
                {"x": -MARGIN, "label": f"non-inferiority bound \u2212{MARGIN}",
                 "style": {"plot_vline_style": "dashed", "plot_vline_width": 1.4, "plot_vline_color": "#1f252f",
                           "plot_vline_alpha": 1.0}},
                {"x": 0, "style": {"plot_vline_style": "solid", "plot_vline_width": 0.6}},
            ],
            show_legend=True,
            # the upper left stays empty: every model sits right of -0.08
            legend={"location": LEGEND_LOCATION.UPPER_LEFT},
            show_values=True,
            values_title="Difference [CI], reading",
            sort=SORT.DESCENDING,
            # the earlier record's range, so the whole margin band and zero show
            xmin=-0.08,
            xmax=0.04,
            figsize=FULL_WIDTH,
        )

    save_figure(build, FIGURES_DIR / "protected-f1-difference-by-variant.svg",
                claim=Claim("C1", "protected exact F1 difference", threshold=-MARGIN), width="full-width")


def draw_dataset_figure(statistics: list) -> None:
    """MAPA's kept entities per language, from its statistics rows; no finding rests on it."""
    records = [{"label": row["language"], "y": row["entities"]} for row in statistics]

    def build():
        return BarChart(
            data=records,
            title="Entities per language",
            xlabel="kept entities (count)",
            ylabel="language",
            orientation=ORIENTATION.HORIZONTAL,
            # fewest first, so the largest language ends at the top
            sort=SORT.ASCENDING,
            xmin=0,
            figsize=HALF_TALL,
        )

    save_figure(build, FIGURES_DIR / "dataset-mapa-entities-by-language.svg")


# ======================================
# Main function
# ======================================


def main():

    # describe the test sets the runs consume, and draw MAPA's languages
    TABLES_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    for dataset in DATASETS:
        examples = kept_entities(original_test_set(dataset), dataset)
        statistics = dataset_statistics_rows(examples, dataset)
        for kind, rows in [
            ("statistics", statistics),
            ("summary", dataset_summary_rows(examples, dataset)),
            ("fields", dataset_fields_rows(examples)),
        ]:
            save_table(rows, TABLES_DIR / f"dataset-{dataset}-{kind}.csv")
        if dataset == "mapa":
            draw_dataset_figure(statistics)

    # the detector gate on the original test sets, read once before pre-registration (D3)
    tier, predictions = saved_original_predictions()
    print(f"[analysis] detector gate read from the {tier} predictions" if predictions else "[analysis] detector gate skipped: no tier predicted every original")
    if predictions:
        by_dataset, by_language = gate_rows(predictions, detector_config()["gate_f1"])
        save_table([{**row, "tier": tier} for row in by_dataset], TABLES_DIR / "detector-gate-f1-by-dataset.csv")
        save_table([{**row, "tier": tier} for row in by_language], TABLES_DIR / "detector-gate-f1-by-language.csv")

    # C1-C6 on the tracked runs, each dataset left out in turn, and the plain score beside them
    comparisons = {variant: broad_comparison("tracked", DATASETS, variant) for variant in CLAUSES}
    differences = difference_rows("tracked", comparisons)
    save_table(differences, TABLES_DIR / "protected-f1-difference-by-variant.csv")
    save_table(left_out_rows("tracked", comparisons), TABLES_DIR / "protected-f1-difference-by-left-out-dataset.csv")
    plain = {variant: broad_comparison("tracked", DATASETS, variant, plain_counts) for variant in CLAUSES}

    # H1: the single score's words against the protected ones (D4)
    words = earlier_words()
    single = single_score_rows(comparisons, plain, words)
    save_table(single, TABLES_DIR / "single-score-outcome-by-variant.csv")
    h1 = h1_reading(words, {variant: c["outcome"] for variant, c in comparisons.items()})

    # Q1 and Q2 on every model and dataset
    cells = {(variant, d): substitute_cell("tracked", d, variant) for variant in declared_variants() for d in DATASETS}
    save_table(leakage_rows(cells), TABLES_DIR / "leakage-by-variant.csv")
    save_table(leakage_label_rows(cells), TABLES_DIR / "leakage-by-label.csv")
    save_table(repetition_rows(cells), TABLES_DIR / "repetition-by-variant.csv")

    # the clause readings, the audit counts and the figure C1-C6 rest on
    crossing = sum(row["crosses_pass_line"] == "yes" for row in single)
    save_table(clause_rows(comparisons, h1, crossing), TABLES_DIR / "clause-readings.csv")
    save_table(audit_rows(), TABLES_DIR / "audit-count-by-check.csv")
    draw_difference_figure(differences)


if __name__ == "__main__":
    main()
