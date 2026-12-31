"""Read the results of the prompt-language-paper-models experiment.

Writes the tables the clauses are read on and the figures to tables/ and
figures/. Every interval is a 95% percentile interval over resampled
sentences, with the same draws for every variant, so a difference of two
prompts is paired. A model's entities that the judge left unrated, in a call
its safety filter declined, are left out under both of its prompts.

Example:
    PYTHONPATH=. .venv/bin/python \
        experiments/programmes/substitution-evaluation/prompt-language-paper-models/analysis.py
"""

import csv
import re
import sys
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple

import numpy as np
import yaml
from scipy.stats import rankdata

EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR.parents[2] / "tools"))

from datachart.charts import ForestChart, Heatmap  # noqa: E402

from analysis_helpers import (  # noqa: E402
    REPO_DIR,
    TAILS,
    Estimate,
    estimate,
    is_shown,
    load_json,
    load_lines,
    mean_estimate,
    substitute_rating,
    substitutes_path,
)
from create_assets import FULL_WIDTH, Claim, save_figure  # noqa: E402
from table_rules import save_table  # noqa: E402

from src.utils.substitute_metrics import CLEAN, COPIED, protected_counts, substitute_rows  # noqa: E402


# ======================================
# Constants
# ======================================


TABLES_DIR = EXPERIMENT_DIR / "tables"
FIGURES_DIR = EXPERIMENT_DIR / "figures"
PROGRAMME_DIR = EXPERIMENT_DIR.parent
RUN_MAP = yaml.safe_load((EXPERIMENT_DIR / "configs" / "ablation-translated-prompt.yaml").read_text(encoding="utf8"))
JUDGE = yaml.safe_load((EXPERIMENT_DIR / "configs" / "judge-substitute-fit.yaml").read_text(encoding="utf8"))
# the two Gemma3 models ran in prompt-language-effect, under the same two prompts
EARLIER_RUN_MAP = yaml.safe_load(
    (PROGRAMME_DIR / "prompt-language-effect" / "configs" / "ablation-prompt-language.yaml").read_text(encoding="utf8")
)
# the paper's stored runs with their copy counts, from paper-table-copy-charge
PAPER_RUNS = PROGRAMME_DIR / "paper-table-copy-charge" / "tables" / "protected-f1-by-test-set.csv"

SEEDS = RUN_MAP["generation"]["seeds"]
# the 16 models, in the order of the paper's ranking
MODELS = {
    "llama3-8b": "Llama3-8B",
    "qwen2-5-14b": "Qwen2.5-14B",
    "llama3-3-70b": "Llama3.3-70B",
    "qwen2-5-7b": "Qwen2.5-7B",
    "olmo2-7b": "OLMo 2 7B",
    "llama3-1-8b": "Llama3.1-8B",
    "llama3-2-3b": "Llama3.2-3B",
    "dolphin3-8b": "Dolphin3-8B",
    "deepseek-r1-8b": "DeepSeek-R1-8B",
    "mistral-openorca-7b": "Mistral-OpenOrca-7B",
    "llama3-2-1b": "Llama3.2-1B",
    "phi4-14b": "Phi-4-14B",
    "smollm2-1-7b": "SmolLM2-1.7B",
    "mistral-7b": "Mistral-7B",
    "smollm2-360m": "SmolLM2-360M",
    "smollm2-135m": "SmolLM2-135M",
}
EARLIER_MODELS = {"gemma3-12b": "Gemma3-12B", "gemma3-4b": "Gemma3-4B"}
SHARED_MODEL = "gemma3-12b"
DATASETS = {"synthetic-pii": "Synthetic PII", "ssj500k": "SSJ500k"}
MAIN_DATASET = "synthetic-pii"
LANGUAGES = ["Slovene", "German", "Dutch", "French", "Italian", "Greek"]
PROMPTS = {"named": "language-naming", "native": "translated"}
GROUPS = list(JUDGE["groups"])

GREEK = re.compile(r"[Ͱ-Ͽἀ-῿]")
LATIN = re.compile(r"[A-Za-z]")


# ======================================
# Inputs
# ======================================


@lru_cache(maxsize=None)
def test_set(dataset: str) -> list:
    return load_json(REPO_DIR / RUN_MAP["originals"][dataset])


@lru_cache(maxsize=None)
def read_sentences(dataset: str) -> np.ndarray:
    """The indices of the non-English sentences, which every value is read on."""
    return np.array([i for i, example in enumerate(test_set(dataset)) if example["language"] != "English"])


def run_map_of(model: str) -> dict:
    """The run map a model's generations and predictions follow."""
    return EARLIER_RUN_MAP if model in EARLIER_MODELS else RUN_MAP


def is_person(record: dict, language: str) -> bool:
    """Whether an entity's type word names a person, both sides case-folded."""
    return record["label"].casefold() in {label.casefold() for label in JUDGE["person_labels"][language]}


@lru_cache(maxsize=None)
def substitutes(dataset: str, model: str, prompt: str, seed: int) -> list:
    """A variant's tracked substitutes with their copy class and failure flags, sentence language and person flag."""
    path = substitutes_path({**JUDGE, "seed": seed}, run_map_of(model), "tracked", dataset, f"{model}-{prompt}")
    records = load_lines(path)
    for record, row in zip(records, substitute_rows(records)):
        record.update({key: row[key] for key in ("substitute", "class", "empty", "schema_broken", "cut_off")})
        record["language"] = test_set(dataset)[record["sentence_index"]]["language"]
        record["is_person"] = is_person(record, record["language"])
    return records


def read_substitutes(dataset: str, model: str, prompt: str, seed: int) -> list:
    """A variant's substitutes in the non-English sentences."""
    return [r for r in substitutes(dataset, model, prompt, seed) if r["language"] != "English"]


@lru_cache(maxsize=None)
def ratings(order: int) -> Dict[tuple, dict]:
    """The judge's gaps by dataset, sentence, entity and group, rated under one candidate order."""
    path = REPO_DIR / JUDGE["ratings"].format(tier="tracked", order=order)
    gaps = [gap for line in load_lines(path) for gap in line["gaps"]]
    return {(gap["dataset"], gap["sentence_index"], gap["entity_index"], gap["group"]): gap for gap in gaps}


def group_of(model: str) -> str:
    """The judge group a model's substitutes were rated in (D3)."""
    return next(group for group, members in JUDGE["groups"].items() if f"{model}-named" in members)


@lru_cache(maxsize=None)
def detection_counts(dataset: str, model: str, prompt: str) -> np.ndarray:
    """Per seed and non-English sentence, protected exact (tp, fp, fn) under the multilingual GLiNER (M2)."""
    paths, counts = run_map_of(model)["paths"], []
    for seed in SEEDS:
        fields = {"tier": "tracked", "dataset": dataset, "variant": f"{model}-{prompt}", "seed": seed}
        rebuilt, predictions, records = (REPO_DIR / paths[kind].format(**fields) for kind in ("test_set", "predictions", "substitutes"))
        counts.append(protected_counts(load_json(rebuilt), load_lines(predictions), load_lines(records))[read_sentences(dataset), :3])
    return np.stack(counts)


class Cut(NamedTuple):
    """The entities a value is read on: everything, or one group of them."""

    name: str
    keeps: Callable[[dict], bool]


ALL = Cut("all", lambda record: True)
PERSON = Cut("person", lambda record: record["is_person"])
LANGUAGE_CUTS = [Cut(language.lower(), lambda record, language=language: record["language"] == language) for language in LANGUAGES]
LABEL_CUTS = [Cut(label, lambda record, label=label: record["label"] == label) for label in ("location", "organization")]


def cuts_of(dataset: str) -> List[Cut]:
    """Synthetic PII is cut by language; SSJ500k is Slovene throughout, so it is cut by its labels."""
    return [ALL, PERSON, *(LANGUAGE_CUTS if dataset == MAIN_DATASET else LABEL_CUTS)]


# ======================================
# Fit ratings
# ======================================


class RatedPair(NamedTuple):
    """One entity's substitutes under the two prompts, as the judge rated them."""

    sentence: int
    named: int
    native: int
    named_shown: bool
    native_shown: bool


@lru_cache(maxsize=None)
def rated_pairs(dataset: str, model: str, group: str, cut: Cut) -> List[RatedPair]:
    """A model's rated entities of a cut at the rated seed; an entity the judge left unrated is dropped."""
    pairs = []
    named, native = (read_substitutes(dataset, model, prompt, JUDGE["seed"]) for prompt in PROMPTS)
    for first, second in zip(named, native, strict=True):
        gap = ratings(0).get((dataset, first["sentence_index"], first["entity_index"], group))
        if gap is None or not cut.keeps(first):
            continue
        pairs.append(RatedPair(
            first["sentence_index"],
            substitute_rating(first["original_text"], first["generated_text"], gap["ratings"]),
            substitute_rating(second["original_text"], second["generated_text"], gap["ratings"]),
            is_shown(first["original_text"], first["generated_text"]),
            is_shown(second["original_text"], second["generated_text"]),
        ))
    return pairs


def mean_of(dataset: str, rows: list) -> Estimate:
    return mean_estimate(read_sentences(dataset), [rows])


def fit_difference(pairs: list, dataset: str) -> Estimate:
    """The translated prompt's mean fit minus the language-naming one's, on the same entities."""
    return mean_of(dataset, [(p.sentence, p.native) for p in pairs]).minus(mean_of(dataset, [(p.sentence, p.named) for p in pairs]))


def fit_columns(dataset: str, model: str, group: str, cut: Cut) -> dict:
    """A model's fit under each prompt, their paired difference and the two views of D6."""
    pairs = rated_pairs(dataset, model, group, cut)
    both = [p for p in pairs if p.named_shown and p.native_shown]
    named = mean_of(dataset, [(p.sentence, p.named) for p in pairs])
    native = mean_of(dataset, [(p.sentence, p.native) for p in pairs])
    columns = {
        "entities": len(pairs),
        **named.columns("named_fit"),
        **native.columns("native_fit"),
        **fit_difference(pairs, dataset).columns("difference"),
        "named_rule_share": float(np.mean([not p.named_shown for p in pairs])),
        "native_rule_share": float(np.mean([not p.native_shown for p in pairs])),
        "both_rated_entities": len(both),
    }
    if both:
        columns.update(mean_of(dataset, [(p.sentence, p.native - p.named) for p in both]).columns("both_rated_difference"))
    else:
        columns.update(dict.fromkeys(["both_rated_difference", "both_rated_difference_low", "both_rated_difference_high"]))
    return columns


def fit_rows() -> list:
    """Q1, Q2: each model's fit under both prompts on every cut of each dataset, the largest gains first."""
    rows = []
    for dataset in DATASETS:
        for cut in cuts_of(dataset):
            block = [
                {"model": name, "dataset": DATASETS[dataset], "cut": cut.name, **fit_columns(dataset, model, group_of(model), cut)}
                for model, name in MODELS.items()
            ]
            rows += sorted(block, key=lambda row: -row["difference"])
    return rows


# ======================================
# Detection score
# ======================================


@lru_cache(maxsize=None)
def detection_estimate(model: str, prompt: str) -> Estimate:
    """Protected exact F1 on the non-English sentences of Synthetic PII, averaged over seeds."""
    counts = detection_counts(MAIN_DATASET, model, prompt)

    def statistic(weights: np.ndarray) -> np.ndarray:
        tp, fp, fn = np.moveaxis(np.einsum("bs,ksc->kbc", weights, counts), -1, 0)
        return (2 * tp / (2 * tp + fp + fn)).mean(axis=0)

    return estimate(len(read_sentences(MAIN_DATASET)), statistic)


def ranked_models() -> Dict[str, str]:
    return {**MODELS, **EARLIER_MODELS}


def is_clear(difference: Estimate) -> int:
    """+1 or -1 when the difference's interval lies above or below zero, else 0."""
    low, high = np.percentile(difference.draws, TAILS)
    return int(np.sign(low)) if np.sign(low) == np.sign(high) else 0


def clear_swaps() -> list:
    """The model pairs ordered one way under one prompt and the other way under the other, both clear of zero."""
    swaps = []
    for first, second in combinations(ranked_models(), 2):
        signs = [is_clear(detection_estimate(first, prompt).minus(detection_estimate(second, prompt))) for prompt in PROMPTS]
        if signs[0] * signs[1] == -1:
            swaps.append((first, second))
    return swaps


def rank_correlation() -> Estimate:
    """Spearman's correlation of the models' order under the two prompts, on all sentences and each resample."""
    named, native = (np.stack([np.r_[detection_estimate(m, p).value, detection_estimate(m, p).draws] for m in ranked_models()], axis=1) for p in PROMPTS)
    ranks = [rankdata(values, axis=1) for values in (named, native)]
    centred = [r - r.mean(axis=1, keepdims=True) for r in ranks]
    rho = (centred[0] * centred[1]).sum(axis=1) / np.sqrt((centred[0] ** 2).sum(axis=1) * (centred[1] ** 2).sum(axis=1))
    return Estimate(float(rho[0]), rho[1:])


def ranking_rows() -> list:
    """Q3: each model's protected exact F1 under both prompts, its rank under each and its clear swaps."""
    values = {(m, p): detection_estimate(m, p) for m in ranked_models() for p in PROMPTS}
    ranks = {p: dict(zip(ranked_models(), rankdata([-values[(m, p)].value for m in ranked_models()]).astype(int))) for p in PROMPTS}
    swaps = clear_swaps()
    rows = [
        {
            "model": name,
            "source": "prompt-language-effect" if model in EARLIER_MODELS else "this experiment",
            **values[(model, "named")].columns("named_f1"),
            **values[(model, "native")].columns("native_f1"),
            **values[(model, "native")].minus(values[(model, "named")]).columns("difference"),
            "named_rank": int(ranks["named"][model]),
            "native_rank": int(ranks["native"][model]),
            "clear_swaps": sum(model in pair for pair in swaps),
            "swapped_with": "; ".join(ranked_models()[b if a == model else a] for a, b in swaps if model in (a, b)),
        }
        for model, name in ranked_models().items()
    ]
    return sorted(rows, key=lambda row: row["named_rank"])


# ======================================
# Gemma3-12B against each model
# ======================================


def fit_lead(dataset: str, model: str, prompt: str) -> Estimate:
    """Gemma3-12B's fit minus a model's under one prompt, on the entities rated in the model's group."""
    group = group_of(model)
    reference, other = (
        mean_of(dataset, [(pair.sentence, getattr(pair, prompt)) for pair in rated_pairs(dataset, name, group, ALL)])
        for name in (SHARED_MODEL, model)
    )
    return reference.minus(other)


def lead_rows() -> list:
    """D8: Gemma3-12B minus each other model on protected exact F1 and on fit, the smallest F1 leads first.

    F1 is read on the six non-English languages of Synthetic PII and averaged
    over three seeds. Fit is read at seed 0 over all entities, so a near-copy
    or an empty reply counts as 1. Gemma3-4B was not rated beside these
    models, so its fit columns stay empty.
    """
    rows = []
    for prompt, prompt_name in PROMPTS.items():
        block = []
        for model, name in ranked_models().items():
            if model == SHARED_MODEL:
                continue
            row = {
                "model": name,
                "prompt": prompt_name,
                **detection_estimate(SHARED_MODEL, prompt).minus(detection_estimate(model, prompt)).columns("synthetic_pii_f1_lead"),
            }
            for dataset, column in (("synthetic-pii", "synthetic_pii_fit_lead"), ("ssj500k", "ssj500k_fit_lead")):
                if model in MODELS:
                    row.update(fit_lead(dataset, model, prompt).columns(column))
                else:
                    row.update(dict.fromkeys([column, f"{column}_low", f"{column}_high"]))
            block.append(row)
        rows += sorted(block, key=lambda row: row["synthetic_pii_f1_lead"])
    return rows


# ======================================
# Substitute traits
# ======================================


@lru_cache(maxsize=None)
def english_names(model: str) -> frozenset:
    """The person names a model gives for the English sentences of its translated set, over all seeds (M2)."""
    records = (r for seed in SEEDS for r in substitutes(MAIN_DATASET, model, "native", seed))
    return frozenset(r["substitute"] for r in records if r["language"] == "English" and r["is_person"])


@lru_cache(maxsize=None)
def trait_estimates(dataset: str, model: str, prompt: str) -> Dict[str, Estimate]:
    """Q4: a variant's copied, charged, English-name and Latin-script shares, averaged over seeds."""
    names = english_names(model)
    by_seed = [read_substitutes(dataset, model, prompt, seed) for seed in SEEDS]

    def share(keeps: Callable[[dict], bool], holds: Callable[[dict], bool]) -> Estimate:
        return mean_estimate(read_sentences(dataset), [[(r["sentence_index"], holds(r)) for r in rs if keeps(r)] for rs in by_seed])

    traits = {
        "copied_share": share(ALL.keeps, lambda r: r["class"] == COPIED),
        # copied, near-copied or contained: what the score charges and the judge's rule rates 1
        "charged_share": share(ALL.keeps, lambda r: r["class"] != CLEAN),
        "english_name_share": share(PERSON.keeps, lambda r: r["substitute"] in names),
    }
    if dataset == MAIN_DATASET:
        # a Greek source is one with a Greek letter; a Latin reply has Latin letters and no Greek one
        traits["latin_for_greek_share"] = share(
            lambda r: r["language"] == "Greek" and bool(GREEK.search(r["original_text"])),
            lambda r: bool(LATIN.search(r["generated_text"])) and not GREEK.search(r["generated_text"]),
        )
    return traits


@lru_cache(maxsize=None)
def paper_charged_shares() -> Dict[str, float]:
    """The share of charged substitutes in each model's stored paper run on Synthetic PII, all seven languages."""
    shares = {}
    with open(PAPER_RUNS, encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["dataset"] != MAIN_DATASET:
                continue
            charged = sum(int(row[k]) for k in ("copied_substitutes", "near_copied_substitutes", "contained_substitutes"))
            shares[row["test_set"].split("/")[1].replace(".", "-")] = charged / (charged + int(row["clean_substitutes"]))
    return shares


def trait_rows(dataset: str) -> list:
    """Q4: each variant's traits with intervals, and its failed replies over all seeds."""
    rows = []
    for model in MODELS:
        for prompt in PROMPTS:
            records = [r for seed in SEEDS for r in read_substitutes(dataset, model, prompt, seed)]
            row = {
                "variant": f"{model}-{prompt}",
                **{k: v for name, share in trait_estimates(dataset, model, prompt).items() for k, v in share.columns(name).items()},
                "english_names": len(english_names(model)),
                "schema_breaking_replies": sum(r["schema_broken"] for r in records),
                "empty_replies": sum(r["empty"] for r in records),
                "cut_off_replies": sum(r["cut_off"] for r in records),
            }
            if dataset == MAIN_DATASET:
                # beside the paper's stored run, both over all seven languages at every seed
                every = [r for seed in SEEDS for r in substitutes(dataset, model, prompt, seed)]
                row["all_languages_charged_share"] = float(np.mean([r["class"] != CLEAN for r in every]))
                row["paper_charged_share"] = paper_charged_shares().get(model) if prompt == "named" else None
            rows.append(row)
    return rows


# ======================================
# Judge checks
# ======================================


def judge_rows() -> list:
    """Per dataset and group: the original, an English name, Gemma3-12B's two prompts and repeat agreement (D3)."""
    rows = []
    for dataset in DATASETS:
        for group in GROUPS:
            gaps = [gap for key, gap in ratings(0).items() if key[0] == dataset and key[3] == group]
            persons = [gap for gap in gaps if gap["is_person"]]
            # pair the two ratings of every candidate of a repeated gap the first pass rated
            repeated = [(key, gap) for key, gap in ratings(1).items() if key[0] == dataset and key[3] == group and key in ratings(0)]
            pairs = np.array([(value, ratings(0)[key]["ratings"][text]) for key, gap in repeated for text, value in gap["ratings"].items()])
            shared = fit_columns(dataset, SHARED_MODEL, group, ALL)
            rows.append({
                "group": f"{DATASETS[dataset]}, group {group}",
                "rated_entities": len(gaps),
                "unrated_entities": len(read_sentences_entities(dataset)) - len(gaps),
                "original_fit": float(np.mean([gap["ratings"][gap["original"]] for gap in gaps])),
                "original_name_fit": float(np.mean([gap["ratings"][gap["original"]] for gap in persons])),
                "english_name_fit": float(np.mean([gap["ratings"][gap["english_name"]] for gap in persons])),
                **{f"gemma3_12b_{k}": v for k, v in shared.items() if k.startswith(("named_fit", "native_fit", "difference"))},
                "repeated_candidates": len(pairs),
                "same_rating_share": float(np.mean(pairs[:, 0] == pairs[:, 1])),
                "within_one_share": float(np.mean(np.abs(pairs[:, 0] - pairs[:, 1]) <= 1)),
            })
    return rows


@lru_cache(maxsize=None)
def read_sentences_entities(dataset: str) -> list:
    """The substituted entities of the non-English sentences, each once."""
    return read_substitutes(dataset, next(iter(MODELS)), "named", JUDGE["seed"])


# ======================================
# Standard tables
# ======================================


def reading(clause: str, qualifier: str, result: Estimate) -> dict:
    """One clause reading; a measured clause has no bar and no margin (D5)."""
    values = result.columns("value")
    return {"clause": clause, "qualifier": qualifier, "value": values["value"], "ci_low": values["value_low"],
            "ci_high": values["value_high"], "bar": None, "margin": None, "outcome": "answered"}


def clause_reading_rows() -> list:
    """The readings each clause is answered by, as the translated prompt minus the language-naming one."""
    rows = []

    # Q1, Q2: each model's fit rating
    for clause, dataset in (("Q1", "synthetic-pii"), ("Q2", "ssj500k")):
        for model, name in MODELS.items():
            rows.append(reading(clause, f"{name}, {DATASETS[dataset]}, translated minus language-naming prompt, fit rating", fit_difference(rated_pairs(dataset, model, group_of(model), ALL), dataset)))

    # Q3: the order of the 18 models
    rows.append(reading("Q3", "Spearman correlation of the 18 models' order by protected exact F1 under the two prompts", rank_correlation()))
    swaps = len(clear_swaps())
    rows.append({"clause": "Q3", "qualifier": "model pairs whose order swaps with both intervals clear of zero", "value": swaps,
                 "ci_low": None, "ci_high": None, "bar": None, "margin": None, "outcome": "answered"})

    # Q4: what changes in the substitutes
    for model, name in MODELS.items():
        for trait in ("charged_share", "english_name_share"):
            difference = trait_estimates(MAIN_DATASET, model, "native")[trait].minus(trait_estimates(MAIN_DATASET, model, "named")[trait])
            rows.append(reading("Q4", f"{name}, translated minus language-naming prompt, {trait.replace('_', ' ')}", difference))
    return rows


def audit_rows() -> list:
    """The counts the clause critique checks."""
    # the smallest cell a fit rating is read on, and the smallest both-rated one (D6)
    cells = [(dataset, model, cut) for dataset in DATASETS for model in MODELS for cut in cuts_of(dataset)]
    fewest = min((len(rated_pairs(*cell[:2], group_of(cell[1]), cell[2])), cell) for cell in cells)
    fewest_both = min((sum(p.named_shown and p.native_shown for p in rated_pairs(d, m, group_of(m), c)), (d, m, c)) for d, m, c in cells)

    # the tracked files of the new variants
    paths = [RUN_MAP["paths"][kind].format(tier="tracked", dataset=d, variant=v, seed=s)
             for kind in ("substitutes", "predictions") for d in DATASETS for v in RUN_MAP["variants"] for s in SEEDS]
    found = sum((REPO_DIR / path).exists() for path in paths)

    # the judge's calls; a rerun that saved an entity twice would lift the rated count
    first, repeats = (load_lines(REPO_DIR / JUDGE["ratings"].format(tier="tracked", order=order)) for order in (0, 1))
    calls = [*first, *repeats]
    failed = sum(len(line["failed_attempts"]) for line in calls)
    declined = sum(not line["gaps"] for line in calls)
    tokens = {kind: sum(line[f"{kind}_tokens"] for line in calls) for kind in ("input", "output")}
    rated = sum(len(line["gaps"]) for line in first)
    expected = len(GROUPS) * sum(len(read_sentences_entities(d)) for d in DATASETS)

    return [
        {"check": "rows shared between splits", "count": None, "expected": 0, "note": "no training or tuning split: every model is used as released"},
        {"check": "fewest rows per cell", "count": fewest[0], "expected": None,
         "note": f"{MODELS[fewest[1][1]]}, {DATASETS[fewest[1][0]]}, {fewest[1][2].name}: entities rated, one variant at one seed"},
        {"check": "fewest rows per both-rated cell", "count": fewest_both[0], "expected": None,
         "note": f"{MODELS[fewest_both[1][1]]}, {DATASETS[fewest_both[1][0]]}, {fewest_both[1][2].name}: entities the judge rated under both prompts"},
        {"check": "fewest seeds per configuration", "count": 1, "expected": None, "note": "fit rating at seed 0; every other value is averaged over 3 seeds"},
        {"check": "tracked generation and prediction sets", "count": found, "expected": len(paths), "note": "one generation and one prediction per new variant, dataset and seed"},
        {"check": "judge calls", "count": len(calls), "expected": None,
         "note": f"{len(repeats)} of them repeats, {declined} declined by the safety filter, {failed} failed attempts, "
                 f"{tokens['input']} input and {tokens['output']} output tokens"},
        {"check": "rated entities", "count": rated, "expected": expected, "note": "each entity once per group; the missing ones sit in the declined calls"},
        {"check": "scratch runs", "count": 0, "expected": None, "note": "no clause reads a scratch file"},
    ]


# ======================================
# Figures
# ======================================


def draw_fit_figure(rows: list) -> None:
    """The fit change from translating the prompt over all entities, per model and dataset, in the paper's order."""
    order = list(MODELS.values())
    panels = [
        sorted(
            [
                {"label": row["model"], "estimate": row["difference"], "low": row["difference_low"], "high": row["difference_high"],
                 # an interval clear of zero stands out; one that includes it recedes
                 "emphasis": "background" if row["difference_low"] <= 0 <= row["difference_high"] else "highlight"}
                for row in rows
                if row["dataset"] == dataset and row["cut"] == ALL.name
            ],
            key=lambda point: order.index(point["label"]),
        )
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
            title="Fit change from translating",
            xlabel="translated minus language-naming prompt, fit rating (points on the 1 to 5 scale)",
            ylabel="model, by the paper's protected F1, best first",
            vlines={"x": 0},
            show_grid="both",
            figsize=FULL_WIDTH,
        )

    save_figure(build, FIGURES_DIR / "fit-by-model.svg", claim=Claim("Q1", "fit rating difference", threshold=0.0), width="full-width")


def language_rows(rows: list) -> list:
    """The per-language fit changes on Synthetic PII, the rows of the fit table the language figure draws."""
    columns = ("entities", "difference", "difference_low", "difference_high")
    return [
        {"model": row["model"], "language": language, **{column: row[column] for column in columns}}
        for language in LANGUAGES
        for row in rows
        if row["dataset"] == DATASETS[MAIN_DATASET] and row["cut"] == language.lower()
    ]


def draw_language_figure(rows: list) -> None:
    """The fit change from translating the prompt per model and language of Synthetic PII, in the paper's order."""
    cells = {(row["model"], row["language"]): row for row in rows}
    grid = [[cells[(model, language)] for language in LANGUAGES] for model in MODELS.values()]
    # one limit on both sides, so equal gains and losses get equally strong colours
    limit = max(abs(cell["difference"]) for line in grid for cell in line)

    def build():
        return Heatmap(
            data={
                "x": LANGUAGES,
                "y": list(MODELS.values()),
                "z": [[cell["difference"] for cell in line] for line in grid],
                # a cell whose interval includes zero recedes
                "emphasis": [["background" if cell["difference_low"] <= 0 <= cell["difference_high"] else None for cell in line] for line in grid],
            },
            title="Fit change by language",
            xlabel="language of the text",
            ylabel="model, by the paper's protected F1, best first",
            norm="centered",
            vmin=-limit,
            vmax=limit,
            show_values=True,
            value_format="{x:+.2f}",
            show_colorbar=True,
            colorbar={"label": "fit rating difference (points)"},
            aspect_ratio="auto",
            figsize=FULL_WIDTH,
        )

    save_figure(build, FIGURES_DIR / "fit-by-model-and-language.svg", claim=Claim("Q1", "fit rating difference"), width="full-width")


# ======================================
# Main function
# ======================================


def main():
    FIGURES_DIR.mkdir(exist_ok=True)

    # the tables the clauses are read on
    rows = fit_rows()
    save_table(rows, TABLES_DIR / "fit-by-model.csv")
    by_language = language_rows(rows)
    save_table(by_language, TABLES_DIR / "fit-by-model-and-language.csv")
    save_table(ranking_rows(), TABLES_DIR / "ranking-by-prompt.csv")
    save_table(lead_rows(), TABLES_DIR / "gemma3-12b-lead-by-model.csv")
    save_table(trait_rows(MAIN_DATASET), TABLES_DIR / "substitute-traits-by-variant.csv")
    save_table(trait_rows("ssj500k"), TABLES_DIR / "ssj500k-substitute-traits-by-variant.csv")

    # the checks read beside them
    save_table(judge_rows(), TABLES_DIR / "judge-checks-by-group.csv")

    # the standard tables
    save_table(clause_reading_rows(), TABLES_DIR / "clause-readings.csv")
    save_table(audit_rows(), TABLES_DIR / "audit-count-by-check.csv")

    draw_fit_figure(rows)
    draw_language_figure(by_language)


if __name__ == "__main__":
    main()
