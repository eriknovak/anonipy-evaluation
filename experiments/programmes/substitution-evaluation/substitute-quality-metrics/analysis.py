"""Analysis of the substitute-quality-metrics experiment.

Regenerates the tables and figures the record cites: the size, fields and
statistics of the five original test sets, the detector gate, each model's
comparison with the reference on protected exact F1 averaged over seeds and
datasets (C1-C6), the single score's words beside it (H1), the leakage and
repetition of the substitutes (Q1, Q2), the read-beside checks (lost
entities, CoNLL-2003 under both detectors, precision and recall, TAB's
identifiers, the seed spread), the clause readings and the audit counts. Reads the tracked generations and predictions from the data folder,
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
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import mlflow
import numpy as np
import yaml
from datachart.charts import BarChart, ForestChart, Heatmap
from datachart.constants import COLOR_NORM, LEGEND_LOCATION, ORIENTATION, SORT
from scipy import sparse

EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR.parents[2] / "tools"))
sys.path.insert(0, str(EXPERIMENT_DIR))

from analysis_helpers import REPO_DIR, entity_chars  # noqa: E402
from create_assets import FULL_WIDTH, HALF_TALL, Claim, save_figure  # noqa: E402
from substitute_metrics import (  # noqa: E402
    CLEAN,
    CONTAINED,
    COPIED,
    NEAR_COPIED,
    TOP_COUNT,
    _compact,
    aggregate_rows,
    protected_counts,
    source_text_share,
    substitute_rows,
)
from table_rules import save_table  # noqa: E402

from src.utils.evaluate import load_sentences, score_sentences  # noqa: E402
from src.utils.helpers import get_true_entities  # noqa: E402
from src.utils.ner_evaluation import averaged_bootstrap, count_lost_entities, count_ner_matches, paired_bootstrap  # noqa: E402


# ======================================
# Constants
# ======================================


TABLES_DIR = EXPERIMENT_DIR / "tables"
FIGURES_DIR = EXPERIMENT_DIR / "figures"
MLFLOW_EXPERIMENT = "anonipy-evaluation/substitute-quality-metrics"
# the round the originals' runs belong to; a rebuilt set's comes from its variant
ROUND = "R1"
CONFIG_PATH = EXPERIMENT_DIR / "configs" / "datasets.yaml"
DETECTOR_PATH = EXPERIMENT_DIR / "configs" / "detector.yaml"
DATASETS = ["synthetic-pii", "conll2003", "mapa", "tab", "ssj500k"]
DATASET_NAMES = {"synthetic-pii": "Synthetic PII", "conll2003": "CoNLL-2003", "mapa": "MAPA", "tab": "TAB", "ssj500k": "SSJ500k"}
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
# the leak classes Q1 reports apart, by the name of their share
LEAK_CLASSES = {"copied": COPIED, "near_copied": NEAR_COPIED, "contained": CONTAINED}
# the TAB identifier type of an entity that needs no masking
NO_MASK = "NO_MASK"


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


def f1_by_seed(counts: np.ndarray) -> np.ndarray:
    """Exact F1 of each seed from (seeds, units, 3) counts summed over units."""
    tp, fp, fn = counts.sum(axis=1).T
    return 2 * tp / (2 * tp + fp + fn)


def seed_averaged_f1(counts: np.ndarray) -> float:
    """Exact F1 from (seeds, units, 3) counts, each seed's counts summed over units, averaged over seeds."""
    return float(np.mean(f1_by_seed(counts)))


@lru_cache(maxsize=None)
def one_change_counts(variant: str) -> np.ndarray:
    """Protected exact counts on Synthetic PII under the paper's checkpoint, from the earlier predictions (D4)."""
    template = generation_config(earlier=True)["paths"]["predictions"]
    paths = [
        REPO_DIR / template.format(tier="tracked", dataset="synthetic-pii", label_filter="none", variant=variant, seed=seed)
        for seed in seeds()
    ]
    return protected_seed_counts("tracked", "synthetic-pii", variant, paths)


def averaged_difference(
    tier: str, datasets: List[str], variant: str, counts=broad_counts, resample_seeds: bool = False
) -> tuple:
    """A model's F1 difference from the reference averaged over the datasets, with its 98.3% interval (M6)."""
    return averaged_bootstrap(
        [counts(tier, d, variant) for d in datasets],
        [counts(tier, d, REFERENCE) for d in datasets],
        [list(dataset_clusters(tier, d)) for d in datasets],
        n=RESAMPLES,
        seed=RESAMPLING_SEED,
        level=DECISIVE_LEVEL,
        resample_seeds=resample_seeds,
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


def leak_share_intervals(seed_rows: list, n_clusters: int) -> Dict[str, tuple]:
    """The intervals of the seed-averaged charged share and of each leak class's share, on one draw (M7).

    `seed_rows` holds (rows, cluster of each row) per seed.
    """
    sums = []
    for rows, units in seed_rows:
        flags = [[row["class"] != CLEAN for row in rows]] + [[row["class"] == c for row in rows] for c in LEAK_CLASSES.values()]
        counted = np.stack([np.bincount(units, flag, n_clusters) for flag in flags], axis=1)
        sums.append((counted, np.bincount(units, minlength=n_clusters)))

    def shares(weights: np.ndarray) -> np.ndarray:
        return np.mean([(weights @ counted) / (weights @ total)[:, None] for counted, total in sums], axis=0)

    return dict(zip(["charged", *LEAK_CLASSES], diagnostic_intervals(shares, n_clusters)))


def consistency_shares(rows: list) -> Dict[str, float]:
    """The share of distinct sources given several distinct substitutes, and of distinct substitutes given to several sources (Q2)."""
    by_source, by_substitute = defaultdict(set), defaultdict(set)
    for row in rows:
        by_source[row["source"]].add(row["substitute"])
        by_substitute[row["substitute"]].add(row["source"])
    return {"varied_source_share": float(np.mean([len(s) > 1 for s in by_source.values()])),
            "shared_substitute_share": float(np.mean([len(s) > 1 for s in by_substitute.values()]))}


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
    consistency = [consistency_shares(rows) for rows, _ in seed_rows]
    labels = {}
    for label in sorted({row["label"] for rows, _ in seed_rows for row in rows}):
        kept = [([r for r in rows if r["label"] == label], units[[r["label"] == label for r in rows]]) for rows, units in seed_rows]
        if min(len(rows) for rows, _ in kept) < MIN_LABEL_SUBSTITUTES:
            continue
        label_stats = [aggregate_rows(rows) for rows, _ in kept]
        labels[label] = {
            **{key: float(np.mean([stats[key] for stats in label_stats])) for key in ("n", "copied", "near_copied", "contained", "charged")},
            "charged_interval": leak_share_intervals(kept, n_clusters)["charged"],
        }
    return {
        **mean,
        "totals": {key: int(sum(stats[key] for stats in seed_stats)) for key in ("empty", "schema_broken", "cut_off")},
        "source_text_share": float(np.mean(shares)),
        **{key: float(np.mean([c[key] for c in consistency])) for key in consistency[0]},
        "leak_intervals": leak_share_intervals(seed_rows, n_clusters),
        "top_five_share_interval": top_five_interval(seed_rows, n_clusters),
        "labels": labels,
    }


def leakage_rows(cells: Dict[tuple, dict]) -> list:
    """Q1: each model's charged share averaged over datasets, then per dataset its charged share and leak
    classes with intervals and its source-text share, and its reply totals."""
    rows = []
    for variant in declared_variants():
        row = {"variant": variant, "charged_share": float(np.mean([cells[(variant, d)]["charged"] for d in DATASETS]))}
        for d in DATASETS:
            cell = cells[(variant, d)]
            for key in ("charged", *LEAK_CLASSES):
                low, high = cell["leak_intervals"][key]
                row.update({f"{column_key(d)}_{key}_share": cell[key],
                            f"{column_key(d)}_{key}_share_low": low, f"{column_key(d)}_{key}_share_high": high})
            row[f"{column_key(d)}_source_text_share"] = cell["source_text_share"]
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
                        f"{column_key(d)}_distinct_per_source": cell["distinct_per_source"],
                        f"{column_key(d)}_varied_source_share": cell["varied_source_share"],
                        f"{column_key(d)}_shared_substitute_share": cell["shared_substitute_share"]})
        rows.append(row)
    return rows


# ======================================
# Read-beside checks
# ======================================


@lru_cache(maxsize=None)
def original_gold(tier: str, dataset: str) -> list:
    """Each original unit's gold entities, from the detector's predictions on the original test set."""
    return [sentence["gold"] for sentence in load_sentences(predictions_path(tier, dataset, "original"))]


@lru_cache(maxsize=None)
def lost_entities(tier: str, dataset: str, variant: str) -> np.ndarray:
    """Per seed and unit, the source entities missing from a model's rebuilt gold, shape (seeds, units) (M3)."""
    source = original_gold(tier, dataset)
    return np.stack([
        count_lost_entities(source, [s["gold"] for s in load_sentences(predictions_path(tier, dataset, f"{variant}-seed{seed}"))])
        for seed in seeds()
    ])


@lru_cache(maxsize=None)
def lost_as_misses_counts(tier: str, dataset: str, variant: str) -> np.ndarray:
    """Protected exact counts with each lost entity added as a miss."""
    counts = broad_counts(tier, dataset, variant).copy()
    counts[:, :, 2] += lost_entities(tier, dataset, variant)
    return counts


def lost_share(tier: str, dataset: str, variant: str) -> float:
    """The share of distinct source entities lost from the rebuilt gold, averaged over seeds."""
    sources = sum(len({(e["text"], e["label"]) for e in gold}) for gold in original_gold(tier, dataset))
    return float(lost_entities(tier, dataset, variant).sum(axis=1).mean() / sources)


def lost_entity_rows(tier: str, comparisons: Dict[str, dict]) -> list:
    """C1-C6 with lost entities counted as misses, beside each model's lost share per dataset."""
    columns = ["variant", "clause", "difference", "difference_low", "difference_high", "outcome", "protected_outcome"]
    columns += [f"{column_key(d)}_lost_share" for d in DATASETS]
    rows = []
    for variant in declared_variants():
        row = {"variant": variant, **{f"{column_key(d)}_lost_share": lost_share(tier, d, variant) for d in DATASETS}}
        if variant in CLAUSES:
            c = broad_comparison(tier, DATASETS, variant, lost_as_misses_counts)
            row.update({"clause": CLAUSES[variant], "difference": c["difference"], "difference_low": c["ci_low"],
                        "difference_high": c["ci_high"], "outcome": c["outcome"],
                        "protected_outcome": comparisons[variant]["outcome"]})
        rows.append(row)
    return [{column: row.get(column) for column in columns} for row in rows]


def kept_label_record(record: dict, labels: List[str]) -> dict:
    """A prediction record cut to the given labels: its prompted labels, its gold and its predictions."""
    return {**record,
            "labels": [label for label in record["labels"] if label in labels],
            "gold": [e for e in record["gold"] if e["label"] in labels],
            "pred": [e for e in record["pred"] if e["label"] in labels]}


@lru_cache(maxsize=None)
def paper_conll_counts(variant: str, kept_only: bool, protected: bool) -> np.ndarray:
    """Per seed and unit, exact counts on CoNLL-2003 under the paper's checkpoint, from the earlier predictions."""
    template = generation_config(earlier=True)["paths"]["predictions"]
    counts = []
    for seed in seeds():
        path = REPO_DIR / template.format(tier="tracked", dataset="conll2003", label_filter="none", variant=variant, seed=seed)
        sentences = load_sentences(path)
        if kept_only:
            sentences = [kept_label_record(s, kept_labels("conll2003")) for s in sentences]
        if protected:
            substitutes = load_sentences(generation_path("substitutes", "tracked", "conll2003", variant, seed))
            rebuilt = rebuilt_test_set("tracked", "conll2003", variant, seed)
            counts.append(protected_counts(rebuilt, sentences, substitutes, SCORING)[:, :3])
        else:
            counts.append(count_ner_matches([s["gold"] for s in sentences], [s["pred"] for s in sentences], "exact", SCORING))
    return np.stack(counts)


def dataset_difference(tier: str, counts_a: np.ndarray, counts_b: np.ndarray, dataset: str) -> tuple:
    """A seed-averaged F1 difference on one dataset, with its 98.3% cluster interval."""
    return averaged_bootstrap([counts_a], [counts_b], [list(dataset_clusters(tier, dataset))],
                              n=RESAMPLES, seed=RESAMPLING_SEED, level=DECISIVE_LEVEL)


def conll_detector_rows(tier: str) -> list:
    """Each model's CoNLL-2003 F1 and difference from the reference under each detector and label set."""
    # the paper's checkpoint read the earlier experiment's sets, which exist as tracked runs only
    settings = {
        "paper_all_labels_plain": lambda v: paper_conll_counts(v, False, False),
        "paper_kept_labels_plain": lambda v: paper_conll_counts(v, True, False),
        "paper_kept_labels_protected": lambda v: paper_conll_counts(v, True, True),
        "multilingual_kept_labels_plain": lambda v: plain_counts(tier, "conll2003", v),
        "multilingual_kept_labels_protected": lambda v: broad_counts(tier, "conll2003", v),
    }
    columns = ["variant"] + [f"{name}{end}" for name in settings for end in ("_f1", "_difference", "_difference_low", "_difference_high")]
    rows = []
    for variant in [*CLAUSES, REFERENCE]:
        row = {"variant": variant}
        for name, counts in settings.items():
            row[f"{name}_f1"] = seed_averaged_f1(counts(variant))
            if variant != REFERENCE:
                values = dataset_difference(tier, counts(variant), counts(REFERENCE), "conll2003")
                row.update(dict(zip([f"{name}_difference{end}" for end in ("", "_low", "_high")], values)))
        rows.append(row)
    return [{column: row.get(column) for column in columns} for row in rows]


def precision_recall_rows(tier: str, cells: Dict[tuple, dict]) -> list:
    """Each model's protected precision, recall and F1, plain F1, F1 minus the original set's and length ratio, per dataset."""
    originals = {d: score_sentences(load_sentences(predictions_path(tier, d, "original")), SCORING)["exact"]["f1"] for d in DATASETS}
    rows = []
    for variant in declared_variants():
        row = {"variant": variant}
        for d in DATASETS:
            counts = broad_counts(tier, d, variant)
            tp, fp, fn = counts.sum(axis=1).T
            key = column_key(d)
            row.update({
                f"{key}_protected_precision": float(np.mean(tp / (tp + fp))),
                f"{key}_protected_recall": float(np.mean(tp / (tp + fn))),
                f"{key}_protected_f1": seed_averaged_f1(counts),
                f"{key}_plain_f1": seed_averaged_f1(plain_counts(tier, d, variant)),
                f"{key}_protected_minus_original_f1": seed_averaged_f1(counts) - originals[d],
                f"{key}_length_ratio": cells[(variant, d)]["mean_length_ratio"],
            })
        rows.append(row)
    return rows


def identifier_units(original: list, rebuilt: list, predictions: list, substitutes: list) -> tuple:
    """TAB units cut to the entities whose source is a direct or quasi identifier.

    A rebuilt entity's source is found through the substitute records that produced its text,
    and a prediction of a dropped entity counts for nothing.
    """
    # the identifier types behind each rebuilt text of each unit
    types = defaultdict(lambda: defaultdict(set))
    for record in substitutes:
        source_types = original[record["sentence_index"]]["identifier_types"]
        types[record["sentence_index"]][_compact(record["generated_text"])].add(source_types[record["entity_index"]])

    # keep the spans with an identifier source, and drop the predictions of the rest
    units, records = [], []
    for index, (example, prediction) in enumerate(zip(rebuilt, predictions)):
        kept, dropped = [], set()
        for span in example["ner"]:
            entity = get_true_entities([span], example["tokenized_text"])[0]
            if types[index][_compact(entity["text"])] - {NO_MASK}:
                kept.append(span)
            else:
                dropped.add((entity["text"], entity["label"]))
        dropped -= {(e["text"], e["label"]) for e in get_true_entities(kept, example["tokenized_text"])}
        units.append({**example, "ner": kept})
        records.append({**prediction, "pred": [e for e in prediction["pred"] if (e["text"], e["label"]) not in dropped]})
    return units, records


@lru_cache(maxsize=None)
def tab_counts(tier: str, variant: str, label: Optional[str] = None, identifiers_only: bool = False) -> np.ndarray:
    """Per seed and unit, protected exact counts on TAB, cut to one label or to direct and quasi identifiers."""
    original = kept_entities(original_test_set("tab"), "tab")
    counts = []
    for seed in seeds():
        rebuilt = rebuilt_test_set(tier, "tab", variant, seed)
        predictions = load_sentences(predictions_path(tier, "tab", f"{variant}-seed{seed}"))
        substitutes = load_sentences(generation_path("substitutes", tier, "tab", variant, seed))
        if label:
            predictions = [kept_label_record(p, [label]) for p in predictions]
        if identifiers_only:
            rebuilt, predictions = identifier_units(original, rebuilt, predictions, substitutes)
        counts.append(protected_counts(rebuilt, predictions, substitutes, SCORING)[:, :3])
    return np.stack(counts)


def tab_rows(tier: str, comparisons: Dict[str, dict]) -> list:
    """TAB: each model's protected F1 per label and on direct and quasi identifiers, and C1-C6 with TAB so cut."""
    def with_identifiers(tier: str, dataset: str, variant: str) -> np.ndarray:
        return tab_counts(tier, variant, identifiers_only=True) if dataset == "tab" else broad_counts(tier, dataset, variant)

    labels = kept_labels("tab")
    ends = ("", "_low", "_high")
    columns = ["variant", "clause"] + [f"{label}_protected_f1" for label in labels] + ["identifiers_protected_f1"]
    columns += [f"identifiers_difference{end}" for end in ends] + [f"averaged_difference{end}" for end in ends]
    columns += ["outcome", "protected_outcome"]
    rows = []
    for variant in declared_variants():
        row = {"variant": variant, "identifiers_protected_f1": seed_averaged_f1(tab_counts(tier, variant, identifiers_only=True)),
               **{f"{label}_protected_f1": seed_averaged_f1(tab_counts(tier, variant, label)) for label in labels}}
        if variant in CLAUSES:
            tab_only = dataset_difference(
                tier, tab_counts(tier, variant, identifiers_only=True), tab_counts(tier, REFERENCE, identifiers_only=True), "tab"
            )
            averaged = averaged_difference(tier, DATASETS, variant, with_identifiers)
            highs = [tab_only[2] if d == "tab" else comparisons[variant][f"{d}_ci_high"] for d in DATASETS]
            row.update({"clause": CLAUSES[variant], "outcome": comparison_outcome(averaged[1], averaged[2], highs),
                        "protected_outcome": comparisons[variant]["outcome"],
                        **dict(zip([f"identifiers_difference{end}" for end in ends], tab_only)),
                        **dict(zip([f"averaged_difference{end}" for end in ends], averaged))})
        rows.append(row)
    return [{column: row.get(column) for column in columns} for row in rows]


def seed_spread_rows(tier: str, comparisons: Dict[str, dict]) -> list:
    """Each model's seed spread of protected F1 per dataset and averaged, and C1-C6 with seeds resampled too."""
    columns = ["variant", "clause"] + [f"{column_key(d)}_seed_sd" for d in DATASETS] + ["averaged_seed_sd"]
    columns += [f"two_level_difference{end}" for end in ("", "_low", "_high")] + ["outcome", "protected_outcome"]
    rows = []
    for variant in declared_variants():
        per_seed = {d: f1_by_seed(broad_counts(tier, d, variant)) for d in DATASETS}
        row = {"variant": variant, **{f"{column_key(d)}_seed_sd": float(np.std(per_seed[d], ddof=1)) for d in DATASETS},
               "averaged_seed_sd": float(np.std(np.mean(list(per_seed.values()), axis=0), ddof=1))}
        if variant in CLAUSES:
            difference, low, high = averaged_difference(tier, DATASETS, variant, resample_seeds=True)
            highs = [comparisons[variant][f"{d}_ci_high"] for d in DATASETS]
            row.update({"clause": CLAUSES[variant], "two_level_difference": difference, "two_level_difference_low": low,
                        "two_level_difference_high": high, "outcome": comparison_outcome(low, high, highs),
                        "protected_outcome": comparisons[variant]["outcome"]})
        rows.append(row)
    return [{column: row.get(column) for column in columns} for row in rows]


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


def audit_rows(tier: str) -> list:
    """The counts the clause critique checks for leakage, thin cells and seeds (tables.md, audit table)."""
    generation, prediction = tracked_run_counts()
    new_datasets = [d for d in DATASETS if d not in REUSED_DATASETS]
    seeds_per_cell = prediction.groupby(["tags.variant", "params.dataset"])["params.seed"].nunique()
    return [
        {"check": "rows shared between splits", "count": None, "expected": 0,
         "note": "no training or tuning split: the multilingual GLiNER is used zero-shot"},
        {"check": "fewest rows per cell", "count": min(len(dataset_clusters(tier, d)) for d in DATASETS),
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
        {"label": r["variant"],
         "estimate": r["difference"], "low": r["difference_low"], "high": r["difference_high"],
         "text": f"{signed(r['difference'])} [{signed(r['difference_low'])}, {signed(r['difference_high'])}], {r['outcome']}"}
        for r in rows
        if r["variant"] != REFERENCE
    ]

    def build():
        return ForestChart(
            data=records,
            title="Difference from Gemma3-12B",
            xlabel="model minus Gemma3-12B, protected exact F1, mean of five datasets",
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
            values_title=f"Difference [{DECISIVE_LEVEL:.1%} CI], reading",
            sort=SORT.DESCENDING,
            # the earlier record's range, so the whole margin band and zero show
            xmin=-0.08,
            xmax=0.04,
            figsize=FULL_WIDTH,
        )

    save_figure(build, FIGURES_DIR / "protected-f1-difference-by-variant.svg",
                claim=Claim("C1", "protected exact F1 difference", threshold=-MARGIN), width="full-width")


def dataset_difference_rows(rows: list) -> list:
    """Each dataset's protected exact F1 difference from the reference per model, with its interval."""
    models = [r for r in rows if r["variant"] != REFERENCE]
    ends = ("", "_low", "_high")
    return [
        {"dataset": DATASET_NAMES[d],
         **{f"{column_key(r['variant'])}_difference{end}": r[f"{column_key(d)}_difference{end}"] for r in models for end in ends}}
        for d in DATASETS
    ]


def draw_dataset_difference_figure(rows: list) -> None:
    """Each model's protected exact F1 difference from the reference on each dataset, as a heatmap."""
    models = [r for r in rows if r["variant"] != REFERENCE]
    data = {
        "x": [DATASET_NAMES[d] for d in DATASETS],
        "y": [r["variant"] for r in models],
        "z": [[r[f"{column_key(d)}_difference"] for d in DATASETS] for r in models],
    }

    def build():
        return Heatmap(
            data=data,
            title="Difference by dataset",
            xlabel="dataset",
            ylabel="model",
            # zero in the middle of the diverging scale: losses and gains read apart
            norm=COLOR_NORM.CENTERED,
            vcenter=0,
            show_values=True,
            value_format="{x:+.3f}",
            colorbar={"label": "model minus Gemma3-12B, protected exact F1"},
            figsize=FULL_WIDTH,
        )

    # a heatmap draws no reference line, so its claim carries no threshold
    save_figure(build, FIGURES_DIR / "protected-f1-difference-by-dataset.svg",
                claim=Claim("C1", "protected exact F1 difference"), width="full-width")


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
    save_table(dataset_difference_rows(differences), TABLES_DIR / "protected-f1-difference-by-dataset.csv")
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

    # the read-beside checks: lost entities, CoNLL-2003's detectors, per-dataset scores, TAB and seeds
    save_table(lost_entity_rows("tracked", comparisons), TABLES_DIR / "lost-entity-difference-by-variant.csv")
    save_table(conll_detector_rows("tracked"), TABLES_DIR / "conll2003-detector-difference-by-variant.csv")
    save_table(precision_recall_rows("tracked", cells), TABLES_DIR / "precision-recall-by-variant.csv")
    save_table(tab_rows("tracked", comparisons), TABLES_DIR / "tab-identifier-f1-by-variant.csv")
    save_table(seed_spread_rows("tracked", comparisons), TABLES_DIR / "seed-spread-by-variant.csv")

    # the clause readings, the audit counts and the figure C1-C6 rest on
    crossing = sum(row["crosses_pass_line"] == "yes" for row in single)
    save_table(clause_rows(comparisons, h1, crossing), TABLES_DIR / "clause-readings.csv")
    save_table(audit_rows("tracked"), TABLES_DIR / "audit-count-by-check.csv")
    draw_difference_figure(differences)
    draw_dataset_difference_figure(differences)


if __name__ == "__main__":
    main()
