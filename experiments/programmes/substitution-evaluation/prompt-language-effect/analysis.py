"""Read the results of the prompt-language-effect experiment.

Writes the statistics of the two test sets, the tables the clauses are read on
and the figure to tables/ and figures/. Every interval is a 95% percentile
interval over resampled sentences, with the same draws for every variant, so a
difference of two variants is paired. The draws of a top-five share are shifted
to centre on its value, since a resample repeats the frequent substitutes.

Example:
    PYTHONPATH=. .venv/bin/python \
        experiments/programmes/substitution-evaluation/prompt-language-effect/analysis.py
"""

import re
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple

import numpy as np
import yaml
from scipy import sparse

EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR.parents[2] / "tools"))

from datachart.charts import ForestChart  # noqa: E402

from analysis_helpers import (  # noqa: E402
    REPO_DIR,
    dataset_fields_rows,
    dataset_statistics_rows,
    dataset_summary_rows,
    load_runs,
)
from create_assets import FULL_WIDTH, Claim, save_figure  # noqa: E402
from rate_substitute_fit import load_json, load_lines, substitute_rating, substitutes_path  # noqa: E402
from table_rules import save_table  # noqa: E402

from src.utils.substitute_metrics import CLEAN, COPIED, TOP_COUNT, protected_counts, substitute_rows  # noqa: E402
from src.utils.vllm_label_generator import substitute_requests  # noqa: E402


# ======================================
# Constants
# ======================================


TABLES_DIR = EXPERIMENT_DIR / "tables"
FIGURES_DIR = EXPERIMENT_DIR / "figures"
RUN_MAP = yaml.safe_load((EXPERIMENT_DIR / "configs" / "ablation-prompt-language.yaml").read_text(encoding="utf8"))
JUDGE = yaml.safe_load((EXPERIMENT_DIR / "configs" / "judge-substitute-fit.yaml").read_text(encoding="utf8"))
VARIANTS = list(yaml.safe_load((EXPERIMENT_DIR / "variants.yaml").read_text(encoding="utf8"))["variants"])
# the earlier experiment's predictions of the sets built under the English prompt
STORED_PREDICTIONS = "data/experiments/substitute-quality-metrics/predictions/tracked/{dataset}/{variant}-seed{seed}.jsonl"

SEEDS = RUN_MAP["generation"]["seeds"]
MODELS = {"gemma3-12b": "Gemma3-12B", "gemma3-4b": "Gemma3-4B", "qwen3-8b": "Qwen3-8B", "olmo2-13b": "OLMo 2 13B"}
MAIN_MODEL = "gemma3-12b"
DATASETS = {"synthetic-pii": "Synthetic PII", "ssj500k": "SSJ500k"}
MAIN_DATASET = "synthetic-pii"
LANGUAGES = ["Slovene", "German", "Dutch", "French", "Italian", "Greek"]
# the order the prompts are listed in
PROMPTS = {"english": "English", "named": "language-naming", "native": "translated", "english-request": "request-form English"}

RESAMPLES = 10_000
RESAMPLING_SEED = 0
RESAMPLE_BATCH = 1000
TAILS = (2.5, 97.5)

GREEK = re.compile(r"[Ͱ-Ͽἀ-῿]")
LATIN = re.compile(r"[A-Za-z]")
# a reply that repeats its prompt shows whether the language stood before the type
NAMED_ECHO = re.compile(rf"\brandom,?\s+({'|'.join([*LANGUAGES, 'English'])})\b", re.IGNORECASE)
UNNAMED_ECHO = re.compile(r"\brandom\s+(person|location|organization|miscellaneous)\b", re.IGNORECASE)


# ======================================
# Inputs
# ======================================


def prompt_of(variant: str) -> str:
    """The prompt's name in a variant's name."""
    return next(prompt for prompt in PROMPTS if variant.endswith(f"-{prompt}"))


def model_of(variant: str) -> str:
    """The model's name in a variant's name."""
    return variant.removesuffix(f"-{prompt_of(variant)}")


@lru_cache(maxsize=None)
def test_set(dataset: str) -> list:
    return load_json(REPO_DIR / RUN_MAP["originals"][dataset])


@lru_cache(maxsize=None)
def read_sentences(dataset: str) -> np.ndarray:
    """The indices of the non-English sentences, which every value is read on (D1)."""
    return np.array([i for i, example in enumerate(test_set(dataset)) if example["language"] != "English"])


def is_person(record: dict, language: str) -> bool:
    """Whether an entity's type word names a person, both sides case-folded."""
    return record["label"].casefold() in {label.casefold() for label in JUDGE["person_labels"][language]}


@lru_cache(maxsize=None)
def substitutes(dataset: str, variant: str, seed: int) -> list:
    """A variant's tracked substitutes with their copy class and failure flags, sentence language and person flag."""
    records = load_lines(substitutes_path({**JUDGE, "seed": seed}, RUN_MAP, "tracked", dataset, variant))
    for record, row in zip(records, substitute_rows(records)):
        record.update({key: row[key] for key in ("substitute", "class", "empty", "schema_broken", "cut_off")})
        record["language"] = test_set(dataset)[record["sentence_index"]]["language"]
        record["is_person"] = is_person(record, record["language"])
    return records


def read_substitutes(dataset: str, variant: str, seed: int) -> list:
    """A variant's substitutes in the non-English sentences."""
    return [r for r in substitutes(dataset, variant, seed) if r["language"] != "English"]


@lru_cache(maxsize=None)
def ratings(order: int) -> Dict[tuple, dict]:
    """The judge's gaps by dataset, sentence and entity, rated under one candidate order."""
    path = REPO_DIR / JUDGE["ratings"].format(tier="tracked", order=order)
    gaps = [gap for line in load_lines(path) for gap in line["gaps"]]
    return {(gap["dataset"], gap["sentence_index"], gap["entity_index"]): gap for gap in gaps}


@lru_cache(maxsize=None)
def detection_counts(dataset: str, variant: str) -> np.ndarray:
    """Per seed and non-English sentence, protected exact (tp, fp, fn) under the multilingual GLiNER (M3)."""
    counts = []
    for seed in SEEDS:
        path = substitutes_path({**JUDGE, "seed": seed}, RUN_MAP, "tracked", dataset, variant)
        rebuilt = load_json(path.with_name(f"seed{seed}-test-set.json"))
        stored = JUDGE["stored_variants"].get(variant)
        template = STORED_PREDICTIONS if stored else RUN_MAP["paths"]["predictions"]
        predictions = load_lines(REPO_DIR / template.format(tier="tracked", dataset=dataset, variant=stored or variant, seed=seed))
        counts.append(protected_counts(rebuilt, predictions, load_lines(path))[read_sentences(dataset), :3])
    return np.stack(counts)


class Cut(NamedTuple):
    """The entities a value is read on: everything, or one group of them."""

    name: str
    keeps: Callable[[dict], bool]


ALL = Cut("all", lambda record: True)
PERSON = Cut("person", lambda record: record["is_person"])
OTHER = Cut("not person", lambda record: not record["is_person"])
LABEL_CUTS = [Cut(label, lambda record, label=label: record["label"] == label) for label in ("location", "organization")]
LANGUAGE_CUTS = [Cut(language.lower(), lambda record, language=language: record["language"] == language) for language in LANGUAGES]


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
def sentence_weights(dataset: str) -> np.ndarray:
    """How often each resample draws each non-English sentence, the sentences themselves as the first row."""
    count = len(read_sentences(dataset))
    draws = np.random.default_rng(RESAMPLING_SEED).multinomial(count, np.full(count, 1 / count), size=RESAMPLES)
    return np.vstack([np.ones(count, dtype=int), draws]).astype(np.float64)


def estimate(dataset: str, statistic: Callable[[np.ndarray], np.ndarray]) -> Estimate:
    """A statistic of sentence weights on all sentences and on every resample."""
    values = statistic(sentence_weights(dataset))
    return Estimate(float(values[0]), values[1:])


def mean_estimate(dataset: str, rows_by_seed: List[List[tuple]]) -> Estimate:
    """The mean of a value over entities, averaged over seeds; rows are (sentence index, value)."""
    position = {int(sentence): i for i, sentence in enumerate(read_sentences(dataset))}
    count = len(position)

    def statistic(weights: np.ndarray) -> np.ndarray:
        means = []
        for rows in rows_by_seed:
            places = [position[sentence] for sentence, _ in rows]
            totals = np.bincount(places, [value for _, value in rows], count)
            means.append((weights @ totals) / (weights @ np.bincount(places, minlength=count)))
        return np.mean(means, axis=0)

    return estimate(dataset, statistic)


@lru_cache(maxsize=None)
def detection_estimate(dataset: str, variant: str) -> Estimate:
    """Protected exact F1, averaged over seeds."""

    def statistic(weights: np.ndarray) -> np.ndarray:
        tp, fp, fn = np.moveaxis(np.einsum("bs,ksc->kbc", weights, detection_counts(dataset, variant)), -1, 0)
        return (2 * tp / (2 * tp + fp + fn)).mean(axis=0)

    return estimate(dataset, statistic)


def top_five_estimate(dataset: str, variant: str, cut: Cut) -> Estimate:
    """The share of a cut's substitutes its five most frequent take, averaged over seeds."""
    position = {int(sentence): i for i, sentence in enumerate(read_sentences(dataset))}

    def statistic(weights: np.ndarray) -> np.ndarray:
        shares = []
        for seed in SEEDS:
            records = [r for r in read_substitutes(dataset, variant, seed) if cut.keeps(r)]
            _, texts = np.unique([r["substitute"] for r in records], return_inverse=True)
            places = [position[r["sentence_index"]] for r in records]
            uses = sparse.csr_matrix((np.ones(len(records)), (texts, places)), shape=(texts.max() + 1, len(position)))
            top = []
            for start in range(0, len(weights), RESAMPLE_BATCH):
                counts = (uses @ weights[start : start + RESAMPLE_BATCH].T).T
                top.append(np.partition(counts, -TOP_COUNT, axis=1)[:, -TOP_COUNT:].sum(axis=1) / counts.sum(axis=1))
            shares.append(np.concatenate(top))
        return np.mean(shares, axis=0)

    share = estimate(dataset, statistic)
    # a resample repeats frequent substitutes, so its share runs high
    return share._replace(draws=share.draws - share.draws.mean() + share.value)


# ======================================
# Fit ratings
# ======================================


@lru_cache(maxsize=None)
def fit_estimate(dataset: str, variant: str, cut: Cut) -> Estimate:
    """The mean fit rating of a variant's substitutes at the rated seed, near-copies and empty replies at 1 (D2)."""
    rows = []
    for record in read_substitutes(dataset, variant, JUDGE["seed"]):
        if cut.keeps(record):
            gap = ratings(0)[(dataset, record["sentence_index"], record["entity_index"])]
            rows.append((record["sentence_index"], substitute_rating(record["original_text"], record["generated_text"], gap["ratings"])))
    return mean_estimate(dataset, [rows])


def model_variants(model: str) -> List[str]:
    """A model's variants in the order the prompts are listed."""
    return [f"{model}-{prompt}" for prompt in PROMPTS if f"{model}-{prompt}" in VARIANTS]


def fit_rows() -> list:
    """Q1: each Gemma3-12B prompt's fit rating on all entities, person names and each language."""
    return [
        {
            "variant": variant,
            **{k: v for cut in [ALL, PERSON, *LANGUAGE_CUTS] for k, v in fit_estimate(MAIN_DATASET, variant, cut).columns(f"{cut.name}_fit").items()},
        }
        for variant in model_variants(MAIN_MODEL)
    ]


def fit_difference_rows() -> list:
    """Q1, Q3: the paired fit difference between every two prompts of a model, on every cut of each dataset."""
    rows = []
    for dataset in DATASETS:
        # SSJ500k is Slovene throughout, so it is cut by its labels
        narrower = LANGUAGE_CUTS if dataset == MAIN_DATASET else LABEL_CUTS
        for model in MODELS:
            for cut in [ALL, PERSON, OTHER, *narrower]:
                for second, first in combinations(model_variants(model), 2):
                    kept = [r for r in read_substitutes(dataset, first, JUDGE["seed"]) if cut.keeps(r)]
                    difference = fit_estimate(dataset, first, cut).minus(fit_estimate(dataset, second, cut))
                    rows.append({"model": MODELS[model], "dataset": DATASETS[dataset], "cut": cut.name.replace("_", " "),
                                 "prompt": PROMPTS[prompt_of(first)], "minus_prompt": PROMPTS[prompt_of(second)],
                                 "entities": len(kept), **difference.columns("difference")})
    return rows


def model_fit_rows() -> list:
    """Q3: each model's fit rating per prompt and dataset, and its difference from the English prompt."""
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            for variant in model_variants(model):
                row = {"model": MODELS[model], "dataset": DATASETS[dataset], "prompt": PROMPTS[prompt_of(variant)]}
                for cut in [ALL, PERSON]:
                    fit, english = (fit_estimate(dataset, v, cut) for v in (variant, f"{model}-english"))
                    row.update(fit.columns(f"{cut.name}_fit"))
                    blank = dict.fromkeys(fit.columns(f"{cut.name}_difference"))
                    row.update(blank if variant == f"{model}-english" else fit.minus(english).columns(f"{cut.name}_difference"))
                rows.append(row)
    return rows


# ======================================
# Detection score
# ======================================


def detection_rows() -> list:
    """Q2: protected exact F1 per variant on each dataset, and its difference from the English prompt."""
    rows = []
    for model in MODELS:
        for variant in model_variants(model):
            row = {"variant": variant}
            for dataset in DATASETS:
                name = dataset.replace("-", "_")
                score, english = (detection_estimate(dataset, v) for v in (variant, f"{model}-english"))
                row.update(score.columns(f"{name}_f1"))
                blank = dict.fromkeys(score.columns(f"{name}_difference"))
                row.update(blank if variant == f"{model}-english" else score.minus(english).columns(f"{name}_difference"))
            rows.append(row)
    return rows


# ======================================
# Substitute traits
# ======================================


def english_names(model: str) -> set:
    """The person names a model gives for the English sentences under the English prompt, over all seeds."""
    records = (r for seed in SEEDS for r in substitutes(MAIN_DATASET, f"{model}-english", seed))
    return {r["substitute"] for r in records if r["language"] == "English" and r["is_person"]}


@lru_cache(maxsize=None)
def trait_estimates(dataset: str, variant: str) -> Dict[str, Estimate]:
    """Q4: a variant's English-name, Latin-script, copied, charged and top-five shares, averaged over seeds."""
    names = english_names(model_of(variant))
    by_seed = [read_substitutes(dataset, variant, seed) for seed in SEEDS]

    def share(keeps: Callable[[dict], bool], holds: Callable[[dict], bool]) -> Estimate:
        return mean_estimate(dataset, [[(r["sentence_index"], holds(r)) for r in records if keeps(r)] for records in by_seed])

    traits = {"english_name_share": share(PERSON.keeps, lambda r: r["substitute"] in names)}
    if dataset == MAIN_DATASET:
        # a Greek source is one with a Greek letter; a Latin reply has Latin letters and no Greek one
        traits["latin_for_greek_share"] = share(
            lambda r: r["language"] == "Greek" and GREEK.search(r["original_text"]),
            lambda r: bool(LATIN.search(r["generated_text"])) and not GREEK.search(r["generated_text"]),
        )
    return {
        **traits,
        "copied_share": share(ALL.keeps, lambda r: r["class"] == COPIED),
        # copied, near-copied or contained: the substitutes the score charges and the judge's rule rates 1
        "charged_share": share(ALL.keeps, lambda r: r["class"] != CLEAN),
        "top_five_share": top_five_estimate(dataset, variant, ALL),
        "person_top_five_share": top_five_estimate(dataset, variant, PERSON),
    }


def trait_rows(dataset: str) -> list:
    """Q4: each variant's traits with intervals, and its failed replies over all seeds."""
    rows = []
    for model in MODELS:
        for variant in model_variants(model):
            records = [r for seed in SEEDS for r in read_substitutes(dataset, variant, seed)]
            rows.append({
                "variant": variant,
                **{k: v for name, share in trait_estimates(dataset, variant).items() for k, v in share.columns(name).items()},
                "schema_breaking_replies": sum(r["schema_broken"] for r in records),
                "empty_replies": sum(r["empty"] for r in records),
                "cut_off_replies": sum(r["cut_off"] for r in records),
            })
    return rows


def paper_prompt_rows() -> list:
    """Per stored run of the paper, the replies that repeat its prompt with and without the language.

    A Gemma3 run on the multilingual set also gets its English-name share, counted
    as Q4 counts it, to set beside the same model's share under each prompt.
    """
    rows = []
    for run in load_runs():
        if "replacements" not in run:
            continue
        stored = load_json(REPO_DIR / run["replacements"])
        row = {
            "test_set": f"{run['dataset']}/{run['id']}",
            "dataset": run["dataset"],
            "framework": run["framework"],
            "stored_replies": len(stored),
            "echoes_with_language": sum(bool(NAMED_ECHO.search(reply)) for reply in stored.values()),
            "echoes_without_language": sum(bool(UNNAMED_ECHO.search(reply)) for reply in stored.values()),
            "english_name_share": None,
        }
        if run["dataset"] == MAIN_DATASET and run["id"] in MODELS:
            names = english_names(run["id"])
            persons = [r for r in read_substitutes(MAIN_DATASET, f"{run['id']}-english", SEEDS[0]) if r["is_person"]]
            replies = [stored[r["original_text"]].strip() for r in persons if r["original_text"] in stored]
            row["english_name_share"] = sum(reply in names for reply in replies) / len(replies)
        rows.append(row)
    return rows


# ======================================
# Judge checks
# ======================================


def judge_rows() -> list:
    """How the judge rates the original and an English name, and how far two ratings of one gap agree (D5)."""
    groups = defaultdict(list)
    for (dataset, _, _), gap in ratings(0).items():
        groups[(dataset, gap["language"])].append(gap)

    rows = []
    for (dataset, language), gaps in groups.items():
        persons = [gap for gap in gaps if gap["is_person"]]
        # pair the two ratings of every candidate of a repeated gap
        repeated = [gap for key, gap in ratings(1).items() if key[0] == dataset and gap["language"] == language]
        pairs = np.array([
            (value, ratings(0)[(dataset, gap["sentence_index"], gap["entity_index"])]["ratings"][text])
            for gap in repeated for text, value in gap["ratings"].items()
        ])
        rows.append({
            "language": language,
            "dataset": DATASETS[dataset],
            "gaps": len(gaps),
            "original_fit": float(np.mean([gap["ratings"][gap["original"]] for gap in gaps])),
            "person_gaps": len(persons),
            "original_name_fit": float(np.mean([gap["ratings"][gap["original"]] for gap in persons])),
            "english_name_fit": float(np.mean([gap["ratings"][gap["english_name"]] for gap in persons])),
            "original_above_english_share": float(np.mean([gap["ratings"][gap["original"]] > gap["ratings"][gap["english_name"]] for gap in persons])),
            "repeated_gaps": len(repeated),
            "repeated_candidates": len(pairs),
            "same_rating_share": float(np.mean(pairs[:, 0] == pairs[:, 1])),
            "within_one_share": float(np.mean(np.abs(pairs[:, 0] - pairs[:, 1]) <= 1)),
        })
    return sorted(rows, key=lambda row: (row["dataset"] != DATASETS[MAIN_DATASET], row["original_name_fit"] - row["english_name_fit"]))


# ======================================
# Standard tables
# ======================================


def reading(clause: str, qualifier: str, result: Estimate) -> dict:
    """One clause reading; a measured clause has no bar and no margin (D7)."""
    values = result.columns("value")
    return {"clause": clause, "qualifier": qualifier, "value": values["value"], "ci_low": values["value_low"],
            "ci_high": values["value_high"], "bar": None, "margin": None, "outcome": "answered"}


def clause_reading_rows() -> list:
    """The readings each clause is answered by, as differences from the English prompt."""
    rows = []
    main = {prompt: f"{MAIN_MODEL}-{prompt}" for prompt in PROMPTS}

    # Q1: the main model's fit rating
    for cut, words in ((ALL, "all entities"), (PERSON, "person names")):
        for prompt in ("native", "named", "english-request"):
            difference = fit_estimate(MAIN_DATASET, main[prompt], cut).minus(fit_estimate(MAIN_DATASET, main["english"], cut))
            rows.append(reading("Q1", f"{PROMPTS[prompt]} minus English prompt, fit rating, {words}", difference))
        difference = fit_estimate(MAIN_DATASET, main["native"], cut).minus(fit_estimate(MAIN_DATASET, main["named"], cut))
        rows.append(reading("Q1", f"translated minus language-naming prompt, fit rating, {words}", difference))

    # Q2: its detection score
    for prompt in ("native", "named", "english-request"):
        difference = detection_estimate(MAIN_DATASET, main[prompt]).minus(detection_estimate(MAIN_DATASET, main["english"]))
        rows.append(reading("Q2", f"{PROMPTS[prompt]} minus English prompt, protected exact F1", difference))

    # Q3: the other models and real text
    for dataset in DATASETS:
        for model in MODELS:
            if (dataset, model) != (MAIN_DATASET, MAIN_MODEL):
                difference = fit_estimate(dataset, f"{model}-native", ALL).minus(fit_estimate(dataset, f"{model}-english", ALL))
                rows.append(reading("Q3", f"{MODELS[model]}, {DATASETS[dataset]}, translated minus English prompt, fit rating", difference))
    for model in MODELS:
        difference = fit_estimate("ssj500k", f"{model}-native", ALL).minus(fit_estimate("ssj500k", f"{model}-named", ALL))
        rows.append(reading("Q3", f"{MODELS[model]}, SSJ500k, translated minus language-naming prompt, fit rating", difference))

    # Q4: the traits of the main model's substitutes
    traits = {prompt: trait_estimates(MAIN_DATASET, main[prompt]) for prompt in ("english", "native", "named")}
    for prompt in ("native", "named"):
        for name, english in traits["english"].items():
            difference = traits[prompt][name].minus(english)
            rows.append(reading("Q4", f"{PROMPTS[prompt]} minus English prompt, {name.replace('_', ' ')}", difference))

    return rows


def audit_rows() -> list:
    """The counts the clause critique checks."""
    # the smallest cell a fit rating is read on
    fewest = min(
        (sum(gap["language"] == language and gap["is_person"] for key, gap in ratings(0).items() if key[0] == MAIN_DATASET), language)
        for language in LANGUAGES
    )

    # the tracked files of the new variants
    generated = [v for v in RUN_MAP["variants"] if v not in JUDGE["stored_variants"]]
    paths = [RUN_MAP["paths"][kind].format(tier="tracked", dataset=d, variant=v, seed=s)
             for kind in ("substitutes", "predictions") for d in DATASETS for v in generated for s in SEEDS]
    found = sum((REPO_DIR / path).exists() for path in paths)

    # the judge's calls; a rerun that saved an entity twice would lift the rated count
    first, repeats = (load_lines(REPO_DIR / JUDGE["ratings"].format(tier="tracked", order=order)) for order in (0, 1))
    calls = [*first, *repeats]
    failed = sum(len(line["failed_attempts"]) for line in calls)
    tokens = {kind: sum(line[f"{kind}_tokens"] for line in calls) for kind in ("input", "output")}
    rated = sum(len(line["gaps"]) for line in first)
    expected_gaps = sum(len(read_substitutes(d, VARIANTS[0], JUDGE["seed"])) for d in DATASETS)

    return [
        {"check": "rows shared between splits", "count": None, "expected": 0, "note": "no training or tuning split: every model is used as released"},
        {"check": "fewest rows per cell", "count": fewest[0], "expected": None, "note": f"{fewest[1]} person names, one variant at one seed"},
        {"check": "fewest seeds per configuration", "count": 1, "expected": None, "note": "fit rating at seed 0; every other value is averaged over 3 seeds"},
        {"check": "tracked generation and prediction sets", "count": found, "expected": len(paths), "note": "one generation and one prediction per new variant, dataset and seed"},
        {"check": "judge calls", "count": len(calls), "expected": None,
         "note": f"{len(repeats)} of them repeats, {failed} failed attempts, {tokens['input']} input and {tokens['output']} output tokens"},
        {"check": "rated entities", "count": rated, "expected": expected_gaps, "note": ""},
        {"check": "scratch runs", "count": 0, "expected": None, "note": "no clause reads a scratch file"},
    ]


# ======================================
# Figures
# ======================================


def draw_fit_figure(rows: list) -> None:
    """The fit gain of naming the language and of translating the prompt over all entities, per model and dataset."""
    panels = [
        [
            {"group": row["model"], "label": f"{row['model']}, {row['prompt']}",
             "estimate": row["all_difference"], "low": row["all_difference_low"], "high": row["all_difference_high"],
             "emphasis": "highlight" if row["prompt"] == PROMPTS["native"] else None}
            for row in rows
            if row["dataset"] == dataset and row["prompt"] in (PROMPTS["named"], PROMPTS["native"])
        ]
        for dataset in DATASETS.values()
    ]

    def build():
        return ForestChart(
            data=panels,
            subplots=True,
            max_cols=2,
            sharex=True,
            sharey=True,
            subtitle=["Synthetic PII, six languages", "SSJ500k, Slovene"],
            title="Fit change by prompt",
            xlabel="fit rating minus English prompt (points on the 1 to 5 scale)",
            ylabel="model and prompt",
            vlines={"x": 0},
            xmin=-0.8,
            xmax=1.1,
            figsize=FULL_WIDTH,
        )

    save_figure(build, FIGURES_DIR / "fit-by-model-and-dataset.svg",
                claim=Claim("Q3", "fit rating difference", threshold=0.0), width="full-width")


# ======================================
# Dataset statistics
# ======================================


def substituted_entities(examples: list) -> dict:
    """The substituted entities and the persons among them per language.

    A span labelled twice is substituted once, so these counts are below the labelled entities.
    """
    counts = {}
    for request in substitute_requests(examples, run_seed=0):
        language = examples[request["sentence_index"]]["language"]
        row = counts.setdefault(language, {"substituted_entities": 0, "substituted_persons": 0})
        row["substituted_entities"] += 1
        row["substituted_persons"] += is_person(request, language)
    return counts


def save_dataset_tables() -> None:
    """Describe the test sets the runs consume."""
    for dataset in DATASETS:
        examples = test_set(dataset)
        statistics = dataset_statistics_rows(examples, dataset)
        if dataset == MAIN_DATASET:
            counts = substituted_entities(examples)
            statistics = [{**row, **counts[row["language"]]} for row in statistics]
        save_table(statistics, TABLES_DIR / f"dataset-{dataset}-statistics.csv")
        save_table(dataset_summary_rows(examples, dataset), TABLES_DIR / f"dataset-{dataset}-summary.csv")
        save_table(dataset_fields_rows(examples), TABLES_DIR / f"dataset-{dataset}-fields.csv")


# ======================================
# Main function
# ======================================


def main():
    FIGURES_DIR.mkdir(exist_ok=True)
    save_dataset_tables()

    # the tables the clauses are read on
    save_table(fit_rows(), TABLES_DIR / "fit-by-variant.csv")
    save_table(fit_difference_rows(), TABLES_DIR / "fit-difference-by-prompt-pair.csv")
    save_table(detection_rows(), TABLES_DIR / "detection-by-variant.csv")
    model_rows = model_fit_rows()
    save_table(model_rows, TABLES_DIR / "fit-by-model-and-dataset.csv")
    save_table(trait_rows(MAIN_DATASET), TABLES_DIR / "substitute-traits-by-variant.csv")
    save_table(trait_rows("ssj500k"), TABLES_DIR / "ssj500k-substitute-traits-by-variant.csv")

    # the checks read beside them
    save_table(judge_rows(), TABLES_DIR / "judge-checks-by-language.csv")

    # the prompt behind the paper's own runs
    save_table(paper_prompt_rows(), TABLES_DIR / "paper-prompt-echoes-by-test-set.csv")

    # the standard tables
    save_table(clause_reading_rows(), TABLES_DIR / "clause-readings.csv")
    save_table(audit_rows(), TABLES_DIR / "audit-count-by-check.csv")

    draw_fit_figure(model_rows)


if __name__ == "__main__":
    main()
