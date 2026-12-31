"""Helpers the scripts of several experiments share: run lineage, file digests,
test-set statistics, the paper's test sets with their saved predictions, the
fit rating of a substitute and the paired sentence bootstrap.

Imported flat, as `create_assets` and `table_rules` are, with this folder on
the import path.
"""

import hashlib
import json
import re
import subprocess
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Callable, List, NamedTuple

import numpy as np
import yaml

from src.utils.evaluate import load_sentences, score_sentences
from src.utils.ner_evaluation import Scoring, count_ner_matches
from src.utils.substitute_metrics import CLEAN, copy_class, without_spaces


# ======================================
# Constants
# ======================================


REPO_DIR = Path(__file__).resolve().parents[2]
# the run map of the paper's Table 1, written by fixed-scoring-significance
PAPER_RUN_MAP = REPO_DIR / "experiments" / "programmes" / "substitution-evaluation" / "fixed-scoring-significance" / "configs" / "runs.yaml"
PAPER_DATA_DIR = REPO_DIR / "data" / "experiments" / "fixed-scoring-significance"
# the first author's test sets, as <dataset>-test-sets/<id>.json
PAPER_RAW_DIR = PAPER_DATA_DIR / "raw"
# one folder per run tier, so an analysis never reads a scratch run
PAPER_PREDICTIONS_DIR = PAPER_DATA_DIR / "predictions"
# the order of the paper's values in the run map
PAPER_COLUMNS = ["exact_p", "exact_r", "exact_f1", "relaxed_p", "relaxed_r", "relaxed_f1"]
# the fit rating scale; a near-copy or an empty substitute rates lowest by rule
LOWEST, HIGHEST = 1, 5
# the paired sentence bootstrap: 10,000 resamples for a 95% percentile interval
RESAMPLES = 10_000
RESAMPLING_SEED = 0
TAILS = (2.5, 97.5)


# ======================================
# Lineage
# ======================================


def git_value(*args: str) -> str:
    """The output of a git command run in the repository."""
    return subprocess.run(["git", *args], cwd=REPO_DIR, capture_output=True, text=True, check=True).stdout.strip()


def file_sha256(path: Path) -> str:
    """The SHA-256 digest of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_branch(experiment_dir: Path) -> str:
    """The experiment's branch, from its record; a snapshot checkout is detached."""
    record = experiment_dir / "README.md"
    match = re.search(r"^branch: (\S+)$", record.read_text(encoding="utf8"), re.MULTILINE)
    if not match:
        raise ValueError(f"no branch: line in {record}")
    return match.group(1)


def config_experiment(config_path: Path) -> tuple:
    """The folder, MLflow experiment and variants file of the experiment a config belongs to."""
    experiment_dir = Path(config_path).resolve().parents[1]
    return experiment_dir, f"anonipy-evaluation/{experiment_dir.name}", experiment_dir / "variants.yaml"


def copied_digests(raw_dir: Path) -> dict:
    """The SHA-256 of each file listed in a SHA256SUMS file, keyed by its last two path parts."""
    digests = {}
    for line in (raw_dir / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, path = line.split(maxsplit=1)
        digests["/".join(Path(path).parts[-2:])] = digest
    return digests


# ======================================
# Test-set statistics
# ======================================


def entity_chars(example: dict, span: list) -> int:
    """The length in characters of a gold span, its tokens joined by spaces."""
    return len(" ".join(example["tokenized_text"][span[0]:span[1] + 1]))


def dataset_statistics_rows(examples: list, dataset: str) -> list:
    """Per-language (Synthetic PII) or per-label (CoNLL-2003) counts of a test set."""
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


def dataset_summary_rows(examples: list, dataset: str) -> list:
    """The size of a test set: sentences, its main grouping and entities."""
    grouping = (
        ("languages", len({e["language"] for e in examples}))
        if dataset == "synthetic-pii"
        else ("labels", len({s[2] for e in examples for s in e["ner"]}))
    )
    return [
        {"statistic": "sentences", "value": len(examples), "note": "each substituted set holds the same sentences"},
        {"statistic": grouping[0], "value": grouping[1], "note": ""},
        {"statistic": "entities", "value": sum(len(e["ner"]) for e in examples), "note": "gold spans"},
        {"statistic": "distinct labels", "value": len({s[2] for e in examples for s in e["ner"]}), "note": ""},
    ]


def dataset_fields_rows(examples: list) -> list:
    """The fields of one sentence of a test set."""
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


# ======================================
# The paper's test sets and saved predictions
# ======================================


def load_runs() -> list:
    """Load the run map, one dictionary per dataset and paper row.

    Returns:
        The rows, each with its "dataset", "evaluator" and "label_filters" added
        and its paper values keyed by `PAPER_COLUMNS`.
    """
    with open(PAPER_RUN_MAP, "r", encoding="utf8") as f:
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


def load_test_set(dataset: str, run_id: str) -> list:
    """Load one of the first author's test sets."""
    with open(PAPER_RAW_DIR / f"{dataset}-test-sets" / f"{run_id}.json", "r", encoding="utf8") as f:
        return json.load(f)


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


def predictions_path(dataset: str, label_filter: str, run_id: str, tier: str = "tracked") -> Path:
    """The file holding one test set's saved predictions under one label filter, per run tier."""
    return PAPER_PREDICTIONS_DIR / tier / dataset / label_filter / f"{run_id}.jsonl"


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


def single_sentence_texts(source_gold: list) -> set:
    """The source entity texts that occur in exactly one sentence, where a replacement file maps them exactly."""
    sentences_per_text = Counter(text for gold in source_gold for text in {e["text"] for e in gold})
    return {text for text, count in sentences_per_text.items() if count == 1}


def fixed_exact_counts(sentences: list):
    """Per-sentence exact (tp, fp, fn) under the fixed scoring, shape (sentences, 3)."""
    return count_ner_matches([s["gold"] for s in sentences], [s["pred"] for s in sentences], "exact", "fixed-scoring")


def flat_scores(sentences: list, scoring: Scoring) -> dict:
    """Exact and relaxed precision, recall and F1 of the sentences, keyed by `PAPER_COLUMNS`."""
    return flatten_scores(score_sentences(sentences, scoring))


# ======================================
# Fit ratings
# ======================================


def load_json(path: Path) -> list:
    with open(path, "r", encoding="utf8") as f:
        return json.load(f)


def load_lines(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def one_line(text: str) -> str:
    """The text with every whitespace run as one space, the form a candidate is shown and looked up in."""
    return " ".join(text.split())


def is_shown(source: str, substitute: str) -> bool:
    """Whether the judge rates a substitute: near-copies and empty ones rate lowest by rule.

    A source is its tokens joined by spaces, so a copy that only spaces them otherwise is a copy too.
    """
    is_respaced = without_spaces(source).casefold() == without_spaces(substitute).casefold()
    return bool(one_line(substitute)) and not is_respaced and copy_class(source, substitute) == CLEAN


def substitute_rating(source: str, substitute: str, ratings: dict) -> int:
    """The rating of one substitute: its text's, or the lowest for a near-copy or an empty reply."""
    return ratings[one_line(substitute)] if is_shown(source, substitute) else LOWEST


def substitutes_path(config: dict, run_map: dict, tier: str, dataset: str, variant: str) -> Path:
    """A variant's substitutes at the judge config's seed; a tracked stored variant reads the earlier experiment's."""
    fields = {"tier": tier, "dataset": dataset, "variant": variant, "seed": config["seed"]}
    if tier == "tracked" and variant in config["stored_variants"]:
        template = config["stored_substitutes"][dataset]
        fields["variant"] = config["stored_variants"][variant]
    else:
        template = run_map["paths"]["substitutes"]
    return REPO_DIR / template.format(**fields)


# ======================================
# Paired sentence bootstrap
# ======================================


class Estimate(NamedTuple):
    """A value on all sentences and on each resample of them."""

    value: float
    draws: np.ndarray

    def minus(self, other: "Estimate") -> "Estimate":
        return Estimate(self.value - other.value, self.draws - other.draws)

    def columns(self, name: str) -> dict:
        """The value and its 95% interval as three table columns."""
        low, high = np.percentile(self.draws, TAILS)
        return {name: self.value, f"{name}_low": float(low), f"{name}_high": float(high)}


@lru_cache(maxsize=None)
def resample_weights(count: int) -> np.ndarray:
    """How often each resample draws each of count sentences, the sentences themselves as the first row.

    The same count gives the same draws, so values read on one set of sentences are paired.
    """
    draws = np.random.default_rng(RESAMPLING_SEED).multinomial(count, np.full(count, 1 / count), size=RESAMPLES)
    return np.vstack([np.ones(count, dtype=int), draws]).astype(np.float64)


def estimate(count: int, statistic: Callable[[np.ndarray], np.ndarray]) -> Estimate:
    """A statistic of the weights of count sentences, on all of them and on every resample."""
    values = statistic(resample_weights(count))
    return Estimate(float(values[0]), values[1:])


def mean_estimate(sentences: np.ndarray, rows_by_seed: List[List[tuple]]) -> Estimate:
    """The mean of a value over entities, averaged over seeds; rows are (sentence index, value).

    Args:
        sentences: The indices of the sentences that are resampled, every row's among them.
        rows_by_seed: One list of rows per seed.
    """
    position = {int(sentence): i for i, sentence in enumerate(sentences)}
    count = len(position)

    def statistic(weights: np.ndarray) -> np.ndarray:
        means = []
        for rows in rows_by_seed:
            places = [position[sentence] for sentence, _ in rows]
            totals = np.bincount(places, [value for _, value in rows], count)
            means.append((weights @ totals) / (weights @ np.bincount(places, minlength=count)))
        return np.mean(means, axis=0)

    return estimate(count, statistic)
