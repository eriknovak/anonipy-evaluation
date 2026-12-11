"""Analysis of the substitute-quality-metrics experiment.

Regenerates the tables the record cites: the size, fields and statistics of
the five original test sets the runs consume, and the detector gate. Holds the
comparison of each model with the reference: protected exact F1 per unit,
averaged over seeds and datasets with a paired bootstrap, read by the rule of
C1-C6, the one-change reading on the paper's checkpoint, and H1's reading.

Args:
    none; paths are fixed relative to the repository root

Example:
    PYTHONPATH=. .venv/bin/python experiments/programmes/substitution-evaluation/substitute-quality-metrics/analysis.py
"""

import csv
import json
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import yaml

EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR.parents[2] / "tools"))
sys.path.insert(0, str(EXPERIMENT_DIR))

from analysis_helpers import REPO_DIR, entity_chars  # noqa: E402
from substitute_metrics import protected_counts  # noqa: E402
from table_rules import save_table  # noqa: E402

from src.utils.evaluate import load_sentences, score_sentences  # noqa: E402
from src.utils.ner_evaluation import averaged_bootstrap, paired_bootstrap  # noqa: E402


# ======================================
# Constants
# ======================================


TABLES_DIR = EXPERIMENT_DIR / "tables"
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
MARGIN = 0.02
FLOOR = -0.05
DECISIVE_LEVEL = 0.983
RESAMPLES = 10000
RESAMPLING_SEED = 0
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


def broad_counts(tier: str, dataset: str, variant: str) -> np.ndarray:
    """Protected exact counts of one model on one dataset under the multilingual GLiNER."""
    paths = [predictions_path(tier, dataset, f"{variant}-seed{seed}") for seed in seeds()]
    return protected_seed_counts(tier, dataset, variant, paths)


def one_change_counts(variant: str) -> np.ndarray:
    """Protected exact counts on Synthetic PII under the paper's checkpoint, from the earlier predictions (D4)."""
    template = generation_config(earlier=True)["paths"]["predictions"]
    paths = [
        REPO_DIR / template.format(tier="tracked", dataset="synthetic-pii", label_filter="none", variant=variant, seed=seed)
        for seed in seeds()
    ]
    return protected_seed_counts("tracked", "synthetic-pii", variant, paths)


def broad_comparison(tier: str, datasets: List[str], variant: str) -> dict:
    """One model against the reference on protected exact F1 averaged over the datasets, read by C1-C6 (M6)."""
    units_a = [broad_counts(tier, d, variant) for d in datasets]
    units_b = [broad_counts(tier, d, REFERENCE) for d in datasets]
    # rebuilt sets keep each unit's document, and a scratch set its subset of units
    clusters = [unit_clusters(d, rebuilt_test_set(tier, d, REFERENCE, seeds()[0])) for d in datasets]
    settings = {"n": RESAMPLES, "seed": RESAMPLING_SEED, "level": DECISIVE_LEVEL}

    # the average over datasets, then each dataset alone for the floor
    difference, low, high = averaged_bootstrap(units_a, units_b, clusters, **settings)
    by_dataset = {
        d: averaged_bootstrap([a], [b], [c], **settings) for d, a, b, c in zip(datasets, units_a, units_b, clusters)
    }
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
# Main function
# ======================================


def main():

    # describe the test sets the runs consume
    TABLES_DIR.mkdir(exist_ok=True)
    for dataset in DATASETS:
        examples = kept_entities(original_test_set(dataset), dataset)
        for kind, rows in [
            ("statistics", dataset_statistics_rows(examples, dataset)),
            ("summary", dataset_summary_rows(examples, dataset)),
            ("fields", dataset_fields_rows(examples)),
        ]:
            save_table(rows, TABLES_DIR / f"dataset-{dataset}-{kind}.csv")

    # the detector gate on the original test sets, read once before pre-registration (D3)
    tier, predictions = saved_original_predictions()
    print(f"[analysis] detector gate read from the {tier} predictions" if predictions else "[analysis] detector gate skipped: no tier predicted every original")
    if predictions:
        by_dataset, by_language = gate_rows(predictions, detector_config()["gate_f1"])
        save_table([{**row, "tier": tier} for row in by_dataset], TABLES_DIR / "detector-gate-f1-by-dataset.csv")
        save_table([{**row, "tier": tier} for row in by_language], TABLES_DIR / "detector-gate-f1-by-language.csv")


if __name__ == "__main__":
    main()
