"""Analysis of the new-models-substitution experiment.

Regenerates the tables and the figure the record cites: the size, fields and
statistics of the two original test sets, then, from round R1's tracked runs
and their saved substitutes and predictions, each model's difference in exact
F1 from the reference with its intervals, the spread between seeds, the clause
readings, the verdict rows and the audit counts.

Args:
    none; paths are fixed relative to the repository root

MLFLOW_TRACKING_URI must be set, by ~/.claude/skills/exp/scripts/tracking-env.sh.

Example:
    PYTHONPATH=. .venv/bin/python experiments/programmes/substitution-evaluation/new-models-substitution/analysis.py
"""

import json
import os
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import mlflow
import numpy as np
import yaml
from datachart.charts import ForestChart
from datachart.constants import LEGEND_LOCATION, SORT
from scipy import stats
from transformers import AutoTokenizer

EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR.parents[2] / "tools"))

from analysis_helpers import (  # noqa: E402
    REPO_DIR,
    dataset_fields_rows,
    dataset_statistics_rows,
    dataset_summary_rows,
    file_sha256,
)
from create_assets import FULL_WIDTH, Claim, save_figure  # noqa: E402
from table_rules import save_table  # noqa: E402

from src.utils.evaluate import get_true_entities, load_sentences  # noqa: E402
from src.utils.ner_evaluation import (  # noqa: E402
    count_lost_entities,
    count_ner_matches,
    paired_bootstrap,
    two_level_bootstrap,
)


# ======================================
# Constants
# ======================================


TABLES_DIR = EXPERIMENT_DIR / "tables"
FIGURES_DIR = EXPERIMENT_DIR / "figures"
RUN_MAP_PATH = EXPERIMENT_DIR / "configs" / "baseline-model.yaml"
MLFLOW_EXPERIMENT = "anonipy-evaluation/new-models-substitution"
# the original test sets as the earlier experiment copied them from the first author
COPIED_DIR = REPO_DIR / "data" / "experiments" / "fixed-scoring-significance" / "raw"
DATASETS = ["synthetic-pii", "conll2003"]
ROUND = "R1"
LABEL_FILTER = "none"

# the comparisons the clauses name
REFERENCE = "gemma3-12b-vllm"
NEWER_MODELS = {
    "C1": "qwen3-8b",
    "C2": "qwen3-14b",
    "C3": "gemma3n-e4b",
    "C4": "gpt-oss-20b",
    "C5": "mistral-small-24b",
    "C6": "olmo2-13b",
}
# not run on the generation path (D7)
NOT_RUN = {"gpt-oss-20b"}
CHEAPER_REFERENCE = "gemma3-4b-vllm"
THINKING, THINKING_OFF = "qwen3-8b-thinking", "qwen3-8b"

# reading rules (D1, D2, D3) and resampling settings (M4)
MARGIN = 0.02
DECISIVE_LEVEL = 0.983
DIAGNOSTIC_LEVEL = 0.95
RESAMPLES = 10000
RESAMPLING_SEED = 0
# the spread test of Q1: resamples per seed pair and its level
SPREAD_RESAMPLES = 2000
SPREAD_LEVEL = 0.05
# the paper's Gemma3-12B set on Synthetic PII under the fixed scoring, every label
PAPER_REFERENCE_F1 = 0.808
REFERENCE_DROP = 0.03


# ======================================
# Inputs
# ======================================


@lru_cache(maxsize=None)
def run_map() -> dict:
    """The experiment's run map."""
    return yaml.safe_load(RUN_MAP_PATH.read_text(encoding="utf8"))


def run_map_path(name: str, **fields) -> Path:
    """One file of the run map's path templates, filled with the tracked tier."""
    return REPO_DIR / run_map()["paths"][name].format(tier="tracked", **fields)


@lru_cache(maxsize=None)
def original_test_set(dataset: str) -> list:
    """One of the copied original test sets."""
    with open(COPIED_DIR / f"{dataset}-test-sets" / "original.json", "r", encoding="utf8") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def tracked_runs() -> tuple:
    """The latest finished tracked R1 nested runs, keyed by kind and (variant, dataset, seed).

    Raises:
        KeyError: If MLFLOW_TRACKING_URI is not set.
    """
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    runs = mlflow.search_runs(
        experiment_names=[MLFLOW_EXPERIMENT],
        filter_string=f"tags.tier = 'tracked' and tags.round = '{ROUND}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time ASC"],
    )
    generation, prediction = {}, {}
    for _, run in runs.iterrows():
        name = run["tags.mlflow.runName"]
        if name.startswith("generate-") and isinstance(run["params.seed"], str):
            generation[(run["tags.variant"], run["params.dataset"], int(run["params.seed"]))] = run
        elif name.startswith("gliner-") and isinstance(run.get("params.id"), str):
            variant, seed = run["params.id"].rsplit("-seed", 1)
            prediction[(variant, run["params.dataset"], int(seed))] = run
    return generation, prediction


def tracked_variants() -> list:
    """The variants with a tracked generation, in run map order."""
    return [variant for variant in run_map()["variants"] if variant not in NOT_RUN]


def seeds() -> list:
    """The run seeds of the run map."""
    return run_map()["generation"]["seeds"]


@lru_cache(maxsize=None)
def saved_predictions(dataset: str, variant: str, seed: int) -> list:
    """One tracked prediction file's sentence records.

    Raises:
        FileNotFoundError: If the predictions file is missing.
        ValueError: If the file holds another number of sentences than the original, or its
            test set changed after the prediction run read it.
    """
    path = run_map_path("predictions", dataset=dataset, variant=variant, seed=seed, label_filter=LABEL_FILTER)
    if not path.exists():
        raise FileNotFoundError(f"tracked predictions missing: {path.relative_to(REPO_DIR)}")

    # a truncated file comes from a stopped run
    sentences = load_sentences(path)
    expected = len(original_test_set(dataset))
    if len(sentences) != expected:
        raise ValueError(f"{path} holds {len(sentences)} sentences, the original {expected}")

    # a rerun of generation rewrites the test set in place
    test_set = run_map_path("test_set", dataset=dataset, variant=variant, seed=seed)
    logged = tracked_runs()[1][(variant, dataset, seed)]["params.test_set_sha256"]
    if file_sha256(test_set) != logged:
        raise ValueError(f"{test_set} changed after its prediction run read it")
    return sentences


@lru_cache(maxsize=None)
def saved_substitutes(dataset: str, variant: str, seed: int) -> list:
    """One tracked generation's substitute records."""
    return load_sentences(run_map_path("substitutes", dataset=dataset, variant=variant, seed=seed))


# ======================================
# Counts and comparisons
# ======================================


@lru_cache(maxsize=None)
def exact_counts(dataset: str, variant: str, lost_as_misses: bool = False) -> np.ndarray:
    """Per seed and sentence, exact (tp, fp, fn) under the fixed scoring, shape (seeds, sentences, 3).

    With `lost_as_misses`, each source entity missing from a sentence's substituted gold
    also counts as a false negative.
    """
    source = [get_true_entities(e["ner"], e["tokenized_text"]) for e in original_test_set(dataset)]
    counts = []
    for seed in seeds():
        sentences = saved_predictions(dataset, variant, seed)
        seed_counts = count_ner_matches(
            [s["gold"] for s in sentences], [s["pred"] for s in sentences], "exact", "fixed-scoring"
        ).astype(int)
        if lost_as_misses:
            seed_counts[:, 2] += count_lost_entities(source, [s["gold"] for s in sentences])
        counts.append(seed_counts)
    return np.stack(counts)


def f1_by_seed(counts: np.ndarray) -> np.ndarray:
    """Exact F1 per seed from (seeds, sentences, 3) counts, each count summed over sentences."""
    tp, fp, fn = counts.sum(axis=1).T
    return 2 * tp / (2 * tp + fp + fn)


def compare(dataset: str, variant: str, against: str, level: float) -> dict:
    """The seed-averaged exact F1 difference of two variants with its sentence and two-level intervals (M4)."""
    a, b = exact_counts(dataset, variant), exact_counts(dataset, against)
    difference, low, high = paired_bootstrap(a, b, n=RESAMPLES, seed=RESAMPLING_SEED, level=level)
    _, two_low, two_high = two_level_bootstrap(a, b, n=RESAMPLES, seed=RESAMPLING_SEED, level=level)
    lost_a = exact_counts(dataset, variant, lost_as_misses=True)
    lost_b = exact_counts(dataset, against, lost_as_misses=True)
    lost, lost_low, lost_high = paired_bootstrap(lost_a, lost_b, n=RESAMPLES, seed=RESAMPLING_SEED, level=level)
    return {
        "exact_f1_difference": difference, "ci_low": low, "ci_high": high,
        "two_level_ci_low": two_low, "two_level_ci_high": two_high,
        "lost_as_misses_difference": lost, "lost_as_misses_ci_low": lost_low, "lost_as_misses_ci_high": lost_high,
    }


def non_inferiority_outcome(low: float, high: float) -> str:
    """C1-C6's reading of an interval against the margin (D1)."""
    if low > MARGIN:
        return "better"
    if high < -MARGIN:
        return "worse"
    return "equivalent" if low > -MARGIN else "undecided"


def two_sided_outcome(low: float, high: float) -> str:
    """C7's reading of an interval against the margin on both sides."""
    if low > MARGIN:
        return "better"
    if high < -MARGIN:
        return "worse"
    return "equivalent" if -MARGIN < low and high < MARGIN else "undecided"


# ======================================
# Seed spread (Q1)
# ======================================


def predicted_seed_sd(counts: np.ndarray, rng: np.random.Generator) -> float:
    """The spread of one seed's F1 that independent draws per entity predict.

    Under independent draws, two seeds differ only by noise that is independent
    across sentences, so resampling sentences gives the spread of their difference;
    one seed's spread is that over the square root of two, averaged over seed pairs.
    """
    sentences = counts.shape[1]
    index = rng.integers(0, sentences, size=(SPREAD_RESAMPLES, sentences))
    sds = []
    for k in range(len(counts)):
        for m in range(k + 1, len(counts)):
            pair = counts[[k, m]][:, index].sum(axis=2)
            f1 = 2 * pair[..., 0] / (2 * pair[..., 0] + pair[..., 1] + pair[..., 2])
            sds.append(np.std(f1[0] - f1[1], ddof=1) / np.sqrt(2))
    return float(np.mean(sds))


def seed_spread_rows() -> list:
    """Per variant, the range and standard deviation of exact F1 over seeds on each dataset, beside the
    deviation independent draws predict; a last row pools every variant and tests the observed spread
    against the prediction with a chi-square test, per dataset."""
    rng = np.random.default_rng(RESAMPLING_SEED)
    rows = {variant: {"variant": variant} for variant in tracked_variants()}
    pooled = {"variant": "pooled"}
    for dataset in DATASETS:
        key = dataset.replace("-", "_")
        observed, predicted = [], []
        for variant in tracked_variants():
            counts = exact_counts(dataset, variant)
            f1 = f1_by_seed(counts)
            observed.append(float(np.std(f1, ddof=1)))
            predicted.append(predicted_seed_sd(counts, rng))
            rows[variant].update({
                f"{key}_exact_f1_range": float(f1.max() - f1.min()),
                f"{key}_exact_f1_sd": observed[-1],
                f"{key}_predicted_sd": predicted[-1],
                f"{key}_chi_square_p": None,
            })

        # the sum of (seeds - 1) s^2 / sigma^2 over variants is chi-square under the prediction
        degrees = len(seeds()) - 1
        statistic = sum(degrees * s**2 / p**2 for s, p in zip(observed, predicted))
        pooled.update({
            f"{key}_exact_f1_range": None,
            f"{key}_exact_f1_sd": float(np.sqrt(np.mean(np.square(observed)))),
            f"{key}_predicted_sd": float(np.sqrt(np.mean(np.square(predicted)))),
            f"{key}_chi_square_p": float(stats.chi2.sf(statistic, degrees * len(observed))),
        })
    return sorted(rows.values(), key=lambda r: -r["synthetic_pii_exact_f1_sd"]) + [pooled]


def spread_exceeds_prediction(spread: list, dataset: str) -> bool:
    """Whether the seeds spread more than independent draws predict, so D2 reads the two-level interval."""
    return spread[-1][f"{dataset.replace('-', '_')}_chi_square_p"] < SPREAD_LEVEL


# ======================================
# Substitutes and speed
# ======================================


def without_spaces(text: str) -> str:
    """A text with every whitespace character removed."""
    return "".join(text.split())


@lru_cache(maxsize=None)
def tokenizer(model: str):
    """The tokenizer of a model, for counting its reasoning tokens."""
    return AutoTokenizer.from_pretrained(model)


def substitute_shares(dataset: str, variant: str) -> dict:
    """Over all seeds, the shares of substitutes copied unchanged, spanning several lines (malformed),
    and given to only one distinct source text; and the reasoning tokens per call."""
    shares = defaultdict(list)
    model = run_map()["variants"][variant]["model"]
    for seed in seeds():
        records = saved_substitutes(dataset, variant, seed)
        sources = defaultdict(set)
        for r in records:
            sources[without_spaces(r["generated_text"])].add(without_spaces(r["original_text"]))
        shares["copied_share"].append(
            np.mean([without_spaces(r["generated_text"]) == without_spaces(r["original_text"]) for r in records]))
        shares["malformed_replies"].append(sum("\n" in r["generated_text"].strip() for r in records))
        shares["distinct_substitute_share"].append(
            np.mean([len(sources[without_spaces(r["generated_text"])]) == 1 for r in records]))
        reasoning = [r["reasoning"] for r in records]
        shares["reasoning_tokens_per_call"].append(
            np.mean([len(tokenizer(model).encode(text, add_special_tokens=False)) for text in reasoning])
            if any(reasoning) else 0.0)
    return {
        "copied_share": float(np.mean(shares["copied_share"])),
        "distinct_substitute_share": float(np.mean(shares["distinct_substitute_share"])),
        "malformed_replies": int(sum(shares["malformed_replies"])),
        "reasoning_tokens_per_call": float(np.mean(shares["reasoning_tokens_per_call"])),
    }


def generation_summary(dataset: str, variant: str) -> dict:
    """Speed and failed replies of a variant's three generations: rates averaged, counts summed."""
    runs = [tracked_runs()[0][(variant, dataset, seed)] for seed in seeds()]
    return {
        "seconds_per_substitute": float(np.mean([r["metrics.seconds_per_substitute"] for r in runs])),
        "seconds_per_substitute_min": float(min(r["metrics.seconds_per_substitute"] for r in runs)),
        "seconds_per_substitute_max": float(max(r["metrics.seconds_per_substitute"] for r in runs)),
        "generated_tokens_per_substitute": float(np.mean([r["metrics.generated_tokens_per_substitute"] for r in runs])),
        "weight_gigabytes": float(runs[0]["params.weight_gigabytes"]),
        "schema_breaking_replies": int(sum(r["metrics.schema_breaking_replies"] for r in runs)),
        "cut_off_replies": int(sum(r["metrics.cut_off_replies"] for r in runs)),
        "empty_replies": int(sum(r["metrics.empty_replies"] for r in runs)),
    }


# ======================================
# Tables
# ======================================


def comparisons(dataset: str) -> list:
    """The comparisons of one dataset as (clause, variant, against, level, reading rule)."""
    clause = {"synthetic-pii": None, "conll2003": "Q2"}[dataset]
    rows = [(clause or c, v, REFERENCE, DECISIVE_LEVEL, non_inferiority_outcome) for c, v in NEWER_MODELS.items()]
    rows.append((clause, CHEAPER_REFERENCE, REFERENCE, DECISIVE_LEVEL, non_inferiority_outcome))
    if dataset == "synthetic-pii":
        rows.append(("C7", THINKING, THINKING_OFF, DIAGNOSTIC_LEVEL, two_sided_outcome))
    return rows


def difference_rows(dataset: str, two_level: bool, reference_holds: bool) -> list:
    """Per variant, its exact F1 and difference from its comparison model with both intervals, the reading
    on the interval D2 picks, and the speed, failure and substitute counts read beside the clauses."""
    rows = []
    for clause, variant, against, level, outcome in comparisons(dataset):
        row = {"variant": variant, "clause": clause, "against": against, "level": level}
        if variant in NOT_RUN:
            rows.append({**row, **({"outcome": "undecided"} if dataset == "synthetic-pii" else {})})
            continue
        comparison = compare(dataset, variant, against, level)
        low, high = (comparison["two_level_ci_low"], comparison["two_level_ci_high"]) if two_level else (
            comparison["ci_low"], comparison["ci_high"])
        # a measured question (Q2) carries no verdict word; no clause is read when the reference fails (D3)
        reading = {} if dataset != "synthetic-pii" else {
            "interval_read": "two-level" if two_level else "sentence",
            "outcome": outcome(low, high) if reference_holds else "undecided",
        }
        rows.append({
            **row, "exact_f1": float(f1_by_seed(exact_counts(dataset, variant)).mean()), **comparison, **reading,
            **generation_summary(dataset, variant), **substitute_shares(dataset, variant),
        })
    rows.append({
        "variant": REFERENCE, "clause": None, "against": None, "level": None,
        "exact_f1": float(f1_by_seed(exact_counts(dataset, REFERENCE)).mean()),
        **generation_summary(dataset, REFERENCE), **substitute_shares(dataset, REFERENCE),
    })
    return rows


def reference_holds() -> bool:
    """Whether the regenerated reference passes D3: no more than 0.03 below the paper set on Synthetic PII."""
    f1 = f1_by_seed(exact_counts("synthetic-pii", REFERENCE)).mean()
    return f1 >= PAPER_REFERENCE_F1 - REFERENCE_DROP


def clause_reading_rows(synthetic: list, conll: list, spread: list) -> list:
    """One reading per clause and qualifier, for the record's predictions block."""
    rows = []
    for r in synthetic:
        if r["clause"] in NEWER_MODELS or r["clause"] == "C7":
            low, high = ("two_level_ci_low", "two_level_ci_high") if r.get("interval_read") == "two-level" else (
                "ci_low", "ci_high")
            rows.append({
                "clause": r["clause"],
                "qualifier": f"{r['variant']} minus {r['against']}, {r['level']:.1%} interval"
                + (", not run on the generation path (D7)" if r["variant"] in NOT_RUN else ""),
                "value": r.get("exact_f1_difference"), "ci_low": r.get(low), "ci_high": r.get(high),
                "bar": None, "margin": MARGIN, "outcome": r["outcome"],
            })

    # q1: the pooled seed spread per dataset
    for dataset in DATASETS:
        rows.append({
            "clause": "Q1", "qualifier": f"pooled standard deviation of exact F1 over seeds, {dataset}",
            "value": spread[-1][f"{dataset.replace('-', '_')}_exact_f1_sd"], "ci_low": None, "ci_high": None, "bar": None, "margin": None,
            "outcome": "answered",
        })

    # q2: each newer model against the reference on CoNLL-2003
    for r in conll:
        if r["clause"] == "Q2" and r["variant"] in NEWER_MODELS.values() and r["variant"] not in NOT_RUN:
            rows.append({
                "clause": "Q2", "qualifier": f"{r['variant']} minus {r['against']}, {r['level']:.1%} interval",
                "value": r["exact_f1_difference"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                "bar": None, "margin": None, "outcome": "answered",
            })
    return rows


def verdict_rows(synthetic: list) -> list:
    """The verdict rule of D4 per variant: a better model first, the fastest if several; else the fastest
    equivalent model faster than the reference; else the reference stays."""
    reference = next(r for r in synthetic if r["variant"] == REFERENCE)
    newer = [r for r in synthetic if r["clause"] in NEWER_MODELS]
    better = [r for r in newer if r["outcome"] == "better"]
    faster = [r for r in newer if r["outcome"] == "equivalent"
              and r["seconds_per_substitute"] < reference["seconds_per_substitute"]]
    pick = min(better or faster, key=lambda r: r["seconds_per_substitute"], default=reference)

    rows = []
    for r in [*newer, reference]:
        rows.append({
            "variant": r["variant"], "clause": r["clause"],
            "role": "baseline" if r is reference else "variant",
            "adopted": "yes" if r is pick else "no",
            "exact_f1_difference": r.get("exact_f1_difference"), "ci_low": r.get("ci_low"),
            "ci_high": r.get("ci_high"), "outcome": r.get("outcome"),
            "seconds_per_substitute": r.get("seconds_per_substitute"),
        })
    return rows


def audit_rows() -> list:
    """The counts the clause critique checks for leakage, thin cells and seeds (tables.md, audit table)."""
    generation, prediction = tracked_runs()
    expected = len(tracked_variants()) * len(DATASETS) * len(seeds())
    return [
        {"check": "rows shared between splits", "count": None, "expected": 0,
         "note": "no training: the checkpoints' training splits stayed with the first author"},
        {"check": "timing sentences inside a test set", "count": 0, "expected": 0,
         "note": "asserted by the sampling script, which drops every text of the original test set"},
        {"check": "fewest seeds per configuration", "count": min(
            sum((v, d, s) in prediction for s in seeds()) for v in tracked_variants() for d in DATASETS),
         "expected": len(seeds()), "note": "prediction runs per variant and dataset"},
        {"check": "tracked generation runs", "count": len(generation), "expected": expected,
         "note": "one per variant, dataset and seed"},
        {"check": "tracked prediction runs", "count": len(prediction), "expected": expected,
         "note": "one per variant, dataset and seed"},
        {"check": "fewest sentences per dataset", "count": min(len(original_test_set(d)) for d in DATASETS),
         "expected": None, "note": "Synthetic PII; every comparison resamples whole sentences"},
    ]


# ======================================
# Figure
# ======================================


def signed(value: float) -> str:
    """A difference with its sign and a true minus, to four decimals where three would round onto the margin."""
    digits = 4 if abs(round(abs(value), 3) - MARGIN) < 1e-9 else 3
    return f"{value:+.{digits}f}".replace("-", "\u2212")


def draw_difference_figure(synthetic: list) -> None:
    """Each model's difference in exact F1 on Synthetic PII from its comparison model, with the margin band."""
    groups = {DECISIVE_LEVEL: "newer models, 98.3% CI", DIAGNOSTIC_LEVEL: "thinking on vs off, 95% CI"}
    records = []
    for r in synthetic:
        if r["clause"] is None and r["variant"] == REFERENCE:
            continue
        group = groups[r["level"]] if r["clause"] else "smaller Gemma3, 98.3% CI"
        if r["variant"] in NOT_RUN:
            records.append({"label": r["variant"], "group": group, "estimate": None, "low": None, "high": None,
                            "text": "not run, undecided"})
            continue
        records.append({
            "label": r["variant"], "group": group, "estimate": r["exact_f1_difference"],
            "low": r["ci_low"], "high": r["ci_high"],
            "text": f"{signed(r['exact_f1_difference'])} [{signed(r['ci_low'])}, {signed(r['ci_high'])}], "
                    f"{r['outcome']}",
        })

    def build():
        return ForestChart(
            data=records,
            title="Exact F1 difference from reference",
            xlabel="model minus reference, exact F1 on Synthetic PII",
            ylabel="model",
            vspans={"xmin": -MARGIN, "xmax": MARGIN, "label": "margin \u00b10.02"},
            # the bound C1-C6 read against, dashed and dark; zero thin and solid
            vlines=[
                {"x": -MARGIN, "label": "non-inferiority bound \u22120.02",
                 "style": {"plot_vline_style": "dashed", "plot_vline_width": 1.4, "plot_vline_color": "#1f252f",
                           "plot_vline_alpha": 1.0}},
                {"x": 0, "style": {"plot_vline_style": "solid", "plot_vline_width": 0.6}},
            ],
            show_legend=True,
            legend={"location": LEGEND_LOCATION.OUTSIDE_BOTTOM},
            show_values=True,
            values_title="Difference [CI], reading",
            sort=SORT.DESCENDING,
            figsize=FULL_WIDTH,
        )

    save_figure(build, FIGURES_DIR / "synthetic-pii-f1-difference-by-variant.svg",
                claim=Claim("C1", "exact F1 difference", threshold=-MARGIN), width="full-width")


# ======================================
# Main function
# ======================================


def main():

    # describe the test sets the runs consume
    TABLES_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    for dataset in DATASETS:
        examples = original_test_set(dataset)
        for kind, rows in [
            ("statistics", dataset_statistics_rows(examples, dataset)),
            ("summary", dataset_summary_rows(examples, dataset)),
            ("fields", dataset_fields_rows(examples)),
        ]:
            save_table(rows, TABLES_DIR / f"dataset-{dataset}-{kind}.csv")

    # the spread between seeds decides which interval D2 reads (Q1)
    spread = seed_spread_rows()
    save_table(spread, TABLES_DIR / "seed-spread-by-variant.csv")

    # the reference check (D3), then every comparison
    holds = reference_holds()
    print(f"reference check (D3): {'holds' if holds else 'fails, no clause is read'}")
    synthetic = difference_rows("synthetic-pii", spread_exceeds_prediction(spread, "synthetic-pii"), holds)
    conll = difference_rows("conll2003", spread_exceeds_prediction(spread, "conll2003"), holds)
    save_table(synthetic, TABLES_DIR / "synthetic-pii-f1-difference-by-variant.csv")
    save_table(conll, TABLES_DIR / "conll2003-f1-difference-by-variant.csv")

    # the standard tables
    save_table(clause_reading_rows(synthetic, conll, spread), TABLES_DIR / "clause-readings.csv")
    save_table(verdict_rows(synthetic), TABLES_DIR / "verdict-by-variant.csv")
    save_table(audit_rows(), TABLES_DIR / "audit-count-by-check.csv")

    # the figure the comparisons rest on
    draw_difference_figure(synthetic)
    print("tables and figure written")


if __name__ == "__main__":
    main()
