"""Analysis of the paper-table-copy-charge experiment.

Re-scores the paper's 18 substituted test sets per dataset from GLiNER's saved
predictions with copied substitutes charged as misses, tests Gemma3-12B's lead
on Synthetic PII, scores each language of Synthetic PII on the original and the
substituted sets, and sorts the source entities left in place by cause. It also
regenerates the paper's Table 1 under fixed scoring and describes its inputs.
The scoping tables were counted once, at planning.

Args:
    none; paths are fixed relative to the repository root

Example:
    PYTHONPATH=. .venv/bin/python experiments/programmes/substitution-evaluation/paper-table-copy-charge/analysis.py
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

EXPERIMENTS = next(p for p in Path(__file__).resolve().parents if p.name == "experiments")
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENTS / "tools"))
sys.path.insert(0, str(EXPERIMENT_DIR))

from analysis_helpers import (  # noqa: E402
    PAPER_COLUMNS,
    REPO_DIR,
    dataset_fields_rows,
    dataset_statistics_rows,
    dataset_summary_rows,
    fixed_exact_counts,
    flat_scores,
    load_runs,
    load_test_set,
    saved_predictions,
    single_sentence_texts,
    stored_scores,
    substituted_statistics_rows,
    without_spaces,
)
from create_assets import FULL_WIDTH, Claim, save_figure  # noqa: E402
from datachart.charts import DumbbellChart, ForestChart  # noqa: E402
from table_rules import save_table  # noqa: E402
from trace_substitutes import UNTRACED, left_in_place_cause, trace_substitutes  # noqa: E402

from src.utils.ner_evaluation import (  # noqa: E402
    bootstrap_f1,
    f1_from_counts,
    holm,
    paired_bootstrap,
    permutation_test,
)
from src.utils.substitute_metrics import CLEAN, CONTAINED, COPIED, NEAR_COPIED, copy_class, protected_counts  # noqa: E402


# ======================================
# Constants
# ======================================


TABLES_DIR = EXPERIMENT_DIR / "tables"
FIGURES_DIR = EXPERIMENT_DIR / "figures"
DATASETS = ["synthetic-pii", "conll2003"]

# the fixed scores keep every gold label on both datasets ([fixed-scoring-significance:D7])
FIXED_LABEL_FILTER = "none"

# the fixed reference of H1 and the models left out of its family (D1)
REFERENCE = "gemma3-12b"
GEMMA3 = {"gemma3-4b", "gemma3-12b"}
# the 18 models less the two Gemma3 ones; a smaller family leaves H1 inconclusive
FAMILY_SIZE = 16

# the run id of an original test set in the run map
ORIGINAL = "original"

# resampling settings (D1, D5); one seed draws the same sentences for every set
RESAMPLES = 10000
PERMUTATIONS = 10000
SEED = 0
SIGNIFICANCE_LEVEL = 0.05

# a set with fewer gold entities traced to a source leaves H1 and Q1 (D3)
MIN_TRACED_SHARE = 0.95

# the unrounded stored scores a re-scored set must match (D4)
STORED_TOLERANCE = 0.005 + 1e-9

# the language whose gap Q2 reads (D5), and the three gaps it reports
SLOVENE = "Slovene"
SLOVENE_GAP = "Slovene gap"
SUBSTITUTED_MEAN = "mean of the substituted sets"
GAP_DIFFERENCE = "mean of the substituted sets minus original"
Q2_READINGS = {f"synthetic-pii/{ORIGINAL}", SUBSTITUTED_MEAN, GAP_DIFFERENCE}

# the populations of Q3 (D6)
STANDING = "every entity left in place"
UNFOUND = "unfound single-sentence entities"
NOT_IN_PLACE = "not left in place"


# ======================================
# Scoring one substituted set
# ======================================


def load_set_with_predictions(run: dict) -> dict:
    """A test set's examples, its saved predictions and, for a substituted set, its replacement file."""
    replacements = None
    if run["id"] != ORIGINAL:
        with open(REPO_DIR / run["replacements"], "r", encoding="utf8") as f:
            replacements = json.load(f)
    return {
        "run": run,
        "examples": load_test_set(run["dataset"], run["id"]),
        "sentences": saved_predictions(run["dataset"], FIXED_LABEL_FILTER, run["id"]),
        "replacements": replacements,
    }


def span_text(example: dict, span: tuple) -> str:
    """The text of a span, its tokens joined by spaces."""
    return " ".join(example["tokenized_text"][span[0]:span[1] + 1])


def left_in_place(original: list, substituted: list, records: list) -> list:
    """Every source span whose text still stands in its substituted sentence, with its cause (M4).

    Returns:
        One (sentence index, source text, cause) tuple per standing span.
    """
    standing = []
    for r in records:
        if r["traced_by"] == UNTRACED:
            continue
        index, span = r["sentence_index"], (r["start_index"], r["end_index"])
        cause = left_in_place_cause(original[index], substituted[index], span, r["generated_text"])
        if cause is not None:
            standing.append((index, r["original_text"], cause))
    return standing


def left_in_place_counts(counts: np.ndarray, sentences: list, standing: list) -> np.ndarray:
    """Protected (tp, fp, fn) with each standing source that is no gold entity counted as a miss.

    A standing source whose text is a gold entity of its sentence is already scored
    there. Any other is one more false negative, and each prediction of its text,
    which matched no gold, is dropped from the false positives.
    """
    # group the standing texts by sentence
    texts = defaultdict(set)
    for index, text, _ in standing:
        texts[index].add(without_spaces(text))

    # count each one no gold entity holds as a miss
    adjusted = counts[:, :3].copy()
    for index, standing_texts in texts.items():
        gold = {without_spaces(e["text"]) for e in sentences[index]["gold"]}
        missing = standing_texts - gold
        # false positives are distinct (text, label) pairs, so a repeat drops once
        dropped = {(p["text"], p["label"]) for p in sentences[index]["pred"] if without_spaces(p["text"]) in missing}
        adjusted[index, 1] -= len(dropped)
        adjusted[index, 2] += len(missing)
    return adjusted


def traced_share(sentences: list, records: list) -> float:
    """The share of gold entities whose text a traced substitute of their sentence explains."""
    traced = defaultdict(set)
    for r in records:
        if r["traced_by"] != UNTRACED:
            traced[r["sentence_index"]].add(without_spaces(r["generated_text"]))
    gold = [(i, without_spaces(e["text"])) for i, s in enumerate(sentences) for e in s["gold"]]
    return sum(text in traced[i] for i, text in gold) / len(gold)


def score_set(original: dict, substituted: dict) -> dict:
    """Plain and protected exact counts of one substituted set, and what the record reads beside them.

    Returns:
        "plain" and "protected" (sentences, 3) counts, the protected counts with every
        untraced gold charged and with standing sources as misses, the traced share,
        the substitute counts per copy class, the standing spans with their causes,
        and the substitute traced for each source span.
    """
    examples, sentences = substituted["examples"], substituted["sentences"]
    records = trace_substitutes(original["examples"], examples, substituted["replacements"])

    # charge copies, then also every gold entity traced to no source
    protected = protected_counts(examples, sentences, records)
    all_charged = [{**r, "original_text": r["generated_text"]} if r["traced_by"] == UNTRACED else r for r in records]
    untraced_charged = protected_counts(examples, sentences, all_charged)

    # the source entities left in place
    standing = left_in_place(original["examples"], examples, records)
    substitutes = {(r["sentence_index"], r["start_index"], r["end_index"]): r["generated_text"]
                   for r in records if r["traced_by"] != UNTRACED}

    classes = Counter(copy_class(r["original_text"], r["generated_text"]) for r in records if r["traced_by"] != UNTRACED)
    return {
        "plain": fixed_exact_counts(sentences),
        "protected": protected[:, :3],
        "charged": int(protected[:, 3].sum()),
        "untraced_charged": untraced_charged[:, :3],
        "left_in_place_misses": left_in_place_counts(protected, sentences, standing),
        "traced_share": traced_share(sentences, records),
        "untraced": sum(r["traced_by"] == UNTRACED for r in records),
        "classes": classes,
        "standing": standing,
        "substitutes": substitutes,
    }


def f1(counts: np.ndarray) -> float:
    """Exact F1 of per-sentence (tp, fp, fn) counts."""
    return float(f1_from_counts(counts))


# ======================================
# Copy-charged Table 1 (H1, Q1)
# ======================================


def protected_rows(dataset: str, scores: dict) -> list:
    """Per substituted set: protected exact F1, its drop from plain, its gap to the highest set and both ranks (Q1).

    Args:
        dataset: The dataset the sets belong to.
        scores: The `score_set` output per test-set id.

    Returns:
        One row per set, highest protected exact F1 first; a set under the traced-share
        floor keeps its row with no rank and "no" in `in_clauses` (D3).
    """
    eligible = [i for i, s in scores.items() if s["traced_share"] >= MIN_TRACED_SHARE]
    top = max(eligible, key=lambda i: f1(scores[i]["protected"]))
    rank_plain = {i: r + 1 for r, i in enumerate(sorted(eligible, key=lambda i: -f1(scores[i]["plain"])))}
    rank_protected = {i: r + 1 for r, i in enumerate(sorted(eligible, key=lambda i: -f1(scores[i]["protected"])))}

    rows = []
    for run_id, s in tqdm(scores.items(), desc=f"protected F1 {dataset}"):
        value, low, high = bootstrap_f1(s["protected"], n=RESAMPLES, seed=SEED)
        drop, drop_low, drop_high = paired_bootstrap(s["plain"], s["protected"], n=RESAMPLES, seed=SEED)
        gap, gap_low, gap_high = paired_bootstrap(s["protected"], scores[top]["protected"], n=RESAMPLES, seed=SEED)
        rows.append({
            "test_set": f"{dataset}/{run_id}",
            "dataset": dataset,
            "protected_f1": value,
            "ci_low": low,
            "ci_high": high,
            "plain_f1": f1(s["plain"]),
            "drop": drop,
            "drop_low": drop_low,
            "drop_high": drop_high,
            "gap_to_highest": gap,
            "gap_to_highest_low": gap_low,
            "gap_to_highest_high": gap_high,
            "rank_plain": rank_plain.get(run_id),
            "rank_protected": rank_protected.get(run_id),
            "in_clauses": "yes" if run_id in eligible else "no",
            "traced_share": s["traced_share"],
            "untraced_gold": s["untraced"],
            "charged_entities": s["charged"],
            "copied_substitutes": s["classes"][COPIED],
            "near_copied_substitutes": s["classes"][NEAR_COPIED],
            "contained_substitutes": s["classes"][CONTAINED],
            "clean_substitutes": s["classes"][CLEAN],
            "protected_f1_untraced_charged": f1(s["untraced_charged"]),
            "protected_f1_left_in_place_misses": f1(s["left_in_place_misses"]),
        })
    return sorted(rows, key=lambda row: -row["protected_f1"])


def reference_rows(scores: dict) -> list:
    """Gemma3-12B's protected exact F1 minus each other Synthetic PII set's, with its interval and p-values (H1).

    The Holm correction runs over the 16 non-Gemma sets above the traced-share
    floor; Gemma3-4B is compared beside them, outside the family (D1).
    """
    reference = scores[REFERENCE]["protected"]
    rows = []
    for run_id, s in tqdm(scores.items(), desc="H1 tests"):
        if run_id == REFERENCE:
            continue
        difference, low, high = paired_bootstrap(reference, s["protected"], n=RESAMPLES, seed=SEED)
        rows.append({
            "model": run_id,
            "difference": difference,
            "ci_low": low,
            "ci_high": high,
            "p_value": permutation_test(reference, s["protected"], n=PERMUTATIONS, seed=SEED),
            "in_family": "yes" if run_id not in GEMMA3 and s["traced_share"] >= MIN_TRACED_SHARE else "no",
        })

    # correct the family's p-values
    family = [row for row in rows if row["in_family"] == "yes"]
    for row, adjusted in zip(family, holm([row["p_value"] for row in family])):
        row["p_holm"] = adjusted
    for row in rows:
        row.setdefault("p_holm", None)
    return sorted(rows, key=lambda row: row["difference"])


def h1_outcome(rows: list) -> str:
    """The H1 word: confirmed when Gemma3-12B leads all 16, refuted when any of them leads it (D1)."""
    family = [row for row in rows if row["in_family"] == "yes"]
    if len(family) < FAMILY_SIZE:
        return "inconclusive"
    if any(row["difference"] < 0 and row["p_holm"] < SIGNIFICANCE_LEVEL for row in family):
        return "refuted"
    if all(row["difference"] > 0 and row["p_holm"] < SIGNIFICANCE_LEVEL for row in family):
        return "confirmed"
    return "inconclusive"


# ======================================
# Per-language scores (Q2)
# ======================================


def language_draws(sentences: list) -> dict:
    """Sentence indices per language of Synthetic PII, and one shared resample of each (D5)."""
    # group the sentences by language
    indices = defaultdict(list)
    for i, s in enumerate(sentences):
        indices[s["language"]].append(i)

    # draw each language's resamples from one generator
    rng = np.random.default_rng(SEED)
    draws = {}
    for language in sorted(indices):
        index = np.array(indices[language])
        draws[language] = (index, index[rng.integers(0, len(index), (RESAMPLES, len(index)))])
    return draws


def language_f1(counts: np.ndarray, draws: dict) -> dict:
    """Per language: plain exact F1 on all its sentences and on each shared resample."""
    return {
        language: (f1(counts[index]), f1_from_counts(counts[resample]))
        for language, (index, resample) in draws.items()
    }


def slovene_gap(by_language: dict) -> tuple:
    """Slovene F1 minus the unweighted mean of the other six, on all sentences and per resample."""
    others = [language for language in by_language if language != SLOVENE]
    point = by_language[SLOVENE][0] - np.mean([by_language[language][0] for language in others])
    draws = by_language[SLOVENE][1] - np.mean([by_language[language][1] for language in others], axis=0)
    return float(point), draws


def interval(draws: np.ndarray) -> tuple:
    """The percentile 95% interval of a statistic's resamples."""
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def language_rows(original: dict, scores: dict) -> list:
    """Plain exact F1 per language on the original and each substituted set, and the Slovene gaps (Q2).

    Returns:
        One row per (test set, language) with exact F1 and its interval, then one
        "Slovene gap" row per test set, for the mean over the substituted sets,
        and for that mean minus the original's, each with the F1 difference and its interval.
    """
    draws = language_draws(original["sentences"])
    counts_by_set = {ORIGINAL: fixed_exact_counts(original["sentences"]), **{i: s["plain"] for i, s in scores.items()}}
    by_set = {run_id: language_f1(counts, draws) for run_id, counts in counts_by_set.items()}

    rows = []
    for run_id, by_language in by_set.items():
        for language, (value, resamples) in by_language.items():
            low, high = interval(resamples)
            rows.append({"test_set": f"synthetic-pii/{run_id}", "language": language, "exact_f1": value,
                         "f1_difference": None, "ci_low": low, "ci_high": high})

    # the mean over the substituted sets, per language
    substituted = [by_set[i] for i in scores]
    mean_by_language = {
        language: (float(np.mean([s[language][0] for s in substituted])),
                   np.mean([s[language][1] for s in substituted], axis=0))
        for language in draws
    }
    for language, (value, resamples) in mean_by_language.items():
        low, high = interval(resamples)
        rows.append({"test_set": SUBSTITUTED_MEAN, "language": language, "exact_f1": value,
                     "f1_difference": None, "ci_low": low, "ci_high": high})

    # the slovene gap per set, on the mean, and the mean's minus the original's
    gaps = {run_id: slovene_gap(by_language) for run_id, by_language in by_set.items()}
    gaps[SUBSTITUTED_MEAN] = slovene_gap(mean_by_language)
    original_gap = gaps[ORIGINAL]
    mean_gap = gaps[SUBSTITUTED_MEAN]
    gaps[GAP_DIFFERENCE] = (mean_gap[0] - original_gap[0], mean_gap[1] - original_gap[1])
    for name, (value, resamples) in gaps.items():
        low, high = interval(resamples)
        test_set = f"synthetic-pii/{name}" if name in by_set else name
        rows.append({"test_set": test_set, "language": SLOVENE_GAP, "exact_f1": None,
                     "f1_difference": value, "ci_low": low, "ci_high": high})
    return rows


# ======================================
# Entities left in place (Q3)
# ======================================


def unfound_single_sentence(original: dict, substituted: dict, substitutes: dict) -> list:
    """The single-sentence source entities whose substitute is missing from the substituted gold, with a cause.

    The population of [fixed-scoring-significance:F5]: a source text met in one
    sentence only, mapped by the replacement file, whose substitute and label are
    not a gold pair of its substituted sentence.

    Returns:
        One cause per unfound entity, NOT_IN_PLACE when its text no longer stands.
    """
    single_texts = single_sentence_texts([s["gold"] for s in original["sentences"]])
    file_map = {without_spaces(k): v for k, v in substituted["replacements"].items()}

    causes = []
    for index, (example, new, sentence) in enumerate(
        zip(original["examples"], substituted["examples"], substituted["sentences"])
    ):
        pairs = {(without_spaces(e["text"]), e["label"]) for e in sentence["gold"]}
        spans = {}
        for start, end, label in example["ner"]:
            spans.setdefault((span_text(example, (start, end)), label), (start, end))
        for (text, label), span in spans.items():
            if text not in single_texts or without_spaces(text) not in file_map:
                continue
            if (without_spaces(file_map[without_spaces(text)]), label) in pairs:
                continue
            cause = left_in_place_cause(example, new, span, substitutes[(index, *span)])
            causes.append(cause or NOT_IN_PLACE)
    return causes


def cause_rows(dataset: str, original: dict, substituted_sets: dict, scores: dict) -> list:
    """Per cause and population: entities over the 18 models, pooled share, and the range over models (Q3)."""
    # count each cause per model, in both populations
    per_model = {
        STANDING: {i: Counter(cause for *_, cause in s["standing"]) for i, s in scores.items()},
        UNFOUND: {i: Counter(unfound_single_sentence(original, substituted_sets[i], s["substitutes"]))
                  for i, s in scores.items()},
    }

    # pool each cause over the models and keep its range
    rows = []
    for population, models in per_model.items():
        pooled = sum(models.values(), Counter())
        for cause, count in pooled.most_common():
            shares = [m[cause] / sum(m.values()) for m in models.values() if sum(m.values())]
            rows.append({
                "cause": cause,
                "dataset": dataset,
                "population": population,
                "entities": count,
                "share": count / sum(pooled.values()),
                "min_entities": min(m[cause] for m in models.values()),
                "max_entities": max(m[cause] for m in models.values()),
                "min_share": min(shares),
                "max_share": max(shares),
            })
    return rows


# ======================================
# Regenerated Table 1
# ======================================


def table1_rows(sets: dict) -> list:
    """Fixed exact and relaxed scores of every test set, checked against the unrounded stored scores (D4).

    The stored scores were computed with the paper's scoring, so the check
    re-scores the same predictions that way: the largest gap over the six values.
    """
    rows = []
    for (dataset, run_id), data in sets.items():
        scores = flat_scores(data["sentences"], "fixed-scoring")
        paper = flat_scores(data["sentences"], "paper-scoring")
        stored = stored_scores(data["run"])
        gap = max(abs(paper[c] - stored[c]) for c in PAPER_COLUMNS)
        rows.append({
            "test_set": f"{dataset}/{run_id}",
            "dataset": dataset,
            **{c: scores[c] for c in PAPER_COLUMNS},
            "max_gap_to_stored": gap,
            "matches_stored": "yes" if gap <= STORED_TOLERANCE else "no",
        })
    return sorted(rows, key=lambda row: (row["dataset"], -row["exact_f1"]))


# ======================================
# Standard tables
# ======================================


def clause_reading_rows(h1: list, q1: dict, q2: list, q3: dict) -> list:
    """One row per reading of each clause, with the H1 word and answered or unanswered for the rest."""
    outcome = h1_outcome(h1)
    rows = [
        {"clause": "H1", "qualifier": f"Gemma3-12B minus {row['model']}, protected exact F1, Synthetic PII",
         "value": row["difference"], "ci_low": row["ci_low"], "ci_high": row["ci_high"],
         "bar": 0.0, "margin": None, "outcome": outcome}
        for row in h1 if row["in_family"] == "yes"
    ]
    for dataset, q1_rows in q1.items():
        in_clauses = [row for row in q1_rows if row["in_clauses"] == "yes"]
        answered = "answered" if len(in_clauses) == len(q1_rows) else "unanswered"
        rows.extend(
            {"clause": "Q1", "qualifier": f"{row['test_set']}, protected exact F1",
             "value": row["protected_f1"], "ci_low": row["ci_low"], "ci_high": row["ci_high"],
             "bar": None, "margin": None, "outcome": answered}
            for row in in_clauses
        )
    rows.extend(
        {"clause": "Q2", "qualifier": f"Slovene gap, {row['test_set']}",
         "value": row["f1_difference"], "ci_low": row["ci_low"], "ci_high": row["ci_high"],
         "bar": None, "margin": None, "outcome": "answered"}
        for row in q2 if row["language"] == SLOVENE_GAP and row["test_set"] in Q2_READINGS
    )
    for dataset, q3_rows in q3.items():
        rows.extend(
            {"clause": "Q3", "qualifier": f"{dataset}, {row['population']}, {row['cause']}",
             "value": row["share"], "ci_low": None, "ci_high": None,
             "bar": None, "margin": None, "outcome": "answered"}
            for row in q3_rows
        )
    return rows


def audit_rows(original: dict) -> list:
    """The counts the critique checks; an analysis-only pass reads no run."""
    languages = Counter(s["language"] for s in original["sentences"])
    language, fewest = min(languages.items(), key=lambda item: item[1])
    return [
        {"check": "rows shared between splits", "count": None, "expected": 0,
         "note": "the checkpoints' training splits stayed with the first author, so overlap was not counted"},
        {"check": "fewest rows per cell", "count": fewest, "expected": None,
         "note": f"the smallest language cell of Synthetic PII, {language}"},
        {"check": "fewest seeds per configuration", "count": None, "expected": None, "note": "analysis-only"},
        {"check": "tracked runs", "count": None, "expected": None, "note": "analysis-only"},
        {"check": "scratch runs", "count": None, "expected": None, "note": "analysis-only"},
    ]


# ======================================
# Dataset statistics
# ======================================


def input_statistics_rows(sets: dict) -> list:
    """Per test set: its saved predictions and the source texts of its replacement file."""
    rows = []
    for (dataset, run_id), data in sets.items():
        sentences, replacements = data["sentences"], data["replacements"]
        rows.append({
            "test_set": f"{dataset}/{run_id}",
            "dataset": dataset,
            "sentences": len(sentences),
            "gold_entities": sum(len(s["gold"]) for s in sentences),
            "predicted_entities": sum(len(s["pred"]) for s in sentences),
            "replacement_sources": len(replacements) if replacements is not None else None,
            "blank_substitutes": sum(not str(v).strip() for v in replacements.values()) if replacements else None,
        })
    return sorted(rows, key=lambda row: (row["dataset"], -row["gold_entities"]))


# ======================================
# Figures
# ======================================


def draw_reference_figure(rows: list) -> None:
    """Gemma3-12B's protected exact F1 lead over each other Synthetic PII set, with Holm p (H1)."""
    records = []
    for r in sorted(rows, key=lambda r: (r["in_family"] != "yes", r["difference"])):
        interval_text = f"{r['difference']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
        in_family = r["in_family"] == "yes"
        records.append({
            "label": r["model"], "estimate": r["difference"], "low": r["ci_low"], "high": r["ci_high"],
            "group": f"tested, {FAMILY_SIZE} non-Gemma sets" if in_family else "Gemma3-4B, not tested",
            "text": f"{interval_text}, p {r['p_holm']:.3f}" if in_family else interval_text,
        })

    def build():
        return ForestChart(
            data=records,
            title="Gemma3-12B lead, copies charged",
            xlabel="Gemma3-12B minus model, protected exact F1, Synthetic PII",
            ylabel="model",
            xmin=-0.05,
            # clip the axis so the small gaps stay readable; the value column keeps the rest
            xmax=0.30,
            vlines={"x": 0},
            show_values=True,
            values_title="Difference [95% CI], Holm p",
            figsize=FULL_WIDTH,
        )

    save_figure(build, FIGURES_DIR / "protected-f1-difference-by-model.svg",
                claim=Claim("H1", "protected exact F1 difference", threshold=0.0), width="full-width")


def draw_drop_figure(rows: list) -> None:
    """Each substituted set's plain and protected exact F1, per dataset, rank changes highlighted (Q1)."""
    names = {"synthetic-pii": "Synthetic PII", "conll2003": "CoNLL-2003"}
    panels, bands = [], []
    for dataset in DATASETS:
        panel, top = [], 0
        for r in sorted((r for r in rows if r["dataset"] == dataset), key=lambda r: -r["protected_f1"]):
            moved = r["rank_plain"] != r["rank_protected"]
            model = r["test_set"].split("/")[1]
            panel.append({
                "label": f"{model}, rank {r['rank_plain']} to {r['rank_protected']}" if moved else model,
                "start": r["plain_f1"], "end": r["protected_f1"],
                "emphasis": "highlight" if moved else None,
            })
            top += r["gap_to_highest_high"] >= 0
        panels.append(panel)
        bands.append([{"ymin": -0.5, "ymax": top - 0.5, "label": "top group"}])

    def build():
        return DumbbellChart(
            data=panels,
            subplots=True,
            max_cols=2,
            sharex=True,
            subtitle=[names[dataset] for dataset in DATASETS],
            title="Table 1 with copies charged",
            xlabel="exact F1",
            ylabel="model, rank change",
            start_name="plain exact F1",
            end_name="protected exact F1",
            show_direction=True,
            hspans=bands,
            xmin=-0.03,
            xmax=1.0,
            figsize=FULL_WIDTH,
        )

    save_figure(build, FIGURES_DIR / "protected-f1-by-test-set.svg",
                claim=Claim("Q1", "protected exact F1"), width="full-width")


def draw_language_figure(rows: list) -> None:
    """The Slovene gap on the original set, on each substituted set, their mean and the difference (Q2)."""
    gaps = {r["test_set"]: r for r in rows if r["language"] == SLOVENE_GAP}
    original = gaps.pop(f"synthetic-pii/{ORIGINAL}")
    mean_row, change_row = gaps.pop(SUBSTITUTED_MEAN), gaps.pop(GAP_DIFFERENCE)

    def record(r, label, group, emphasis=None):
        return {"label": label, "estimate": r["f1_difference"], "low": r["ci_low"], "high": r["ci_high"],
                "group": group, "emphasis": emphasis}

    records = [record(original, "original", "original test set", "highlight")]
    records += [record(r, name.split("/")[1], "each substituted set") for name, r in gaps.items()]
    records += [record(mean_row, f"mean of {len(gaps)} sets", "mean of the substituted sets"),
                record(change_row, f"mean of {len(gaps)} minus original", "change in the gap")]
    pooled = {"plot_forest_marker": "D"}

    def build():
        return ForestChart(
            data=records,
            title="Slovene gap by test set",
            xlabel="Slovene minus mean of other six, exact F1",
            ylabel="test set",
            vlines=[{"x": 0}, {"x": original["f1_difference"], "label": "original set",
                                "style": {"plot_vline_style": "dotted"}}],
            group_style={"mean of the substituted sets": pooled, "change in the gap": pooled},
            sort="ascending",
            show_values=True,
            values_title="Gap [95% CI]",
            value_format="{x:.3f}",
            figsize=FULL_WIDTH,
        )

    save_figure(build, FIGURES_DIR / "f1-by-language.svg",
                claim=Claim("Q2", "Slovene gap", threshold=0.0), width="full-width")


# ======================================
# Main function
# ======================================


def main():
    runs = load_runs()
    sets = {(run["dataset"], run["id"]): load_set_with_predictions(run) for run in tqdm(runs, desc="load test sets")}

    # describe the test sets, the saved predictions and the replacement files
    for dataset in DATASETS:
        examples = load_test_set(dataset, ORIGINAL)
        save_table(dataset_statistics_rows(examples, dataset), TABLES_DIR / f"dataset-{dataset}-statistics.csv")
        save_table(dataset_summary_rows(examples, dataset), TABLES_DIR / f"dataset-{dataset}-summary.csv")
        save_table(dataset_fields_rows(examples), TABLES_DIR / f"dataset-{dataset}-fields.csv")
    save_table(substituted_statistics_rows(runs), TABLES_DIR / "dataset-substituted-test-sets-statistics.csv")
    save_table(input_statistics_rows(sets), TABLES_DIR / "dataset-saved-predictions-statistics.csv")

    # regenerate table 1 under fixed scoring (D4)
    save_table(table1_rows(sets), TABLES_DIR / "fixed-scores-by-test-set.csv")

    # score each substituted set with copies charged (M2)
    q1, q3, scores = {}, {}, {}
    for dataset in DATASETS:
        original = sets[(dataset, ORIGINAL)]
        scores[dataset] = {
            run_id: score_set(original, data)
            for (d, run_id), data in tqdm(sets.items(), desc=f"trace and charge {dataset}")
            if d == dataset and run_id != ORIGINAL
        }
        q1[dataset] = protected_rows(dataset, scores[dataset])

        # sort the entities left in place by cause (M4)
        dataset_sets = {run_id: data for (d, run_id), data in sets.items() if d == dataset}
        q3[dataset] = cause_rows(dataset, original, dataset_sets, scores[dataset])
    save_table([row for rows in q1.values() for row in rows], TABLES_DIR / "protected-f1-by-test-set.csv")
    save_table([row for rows in q3.values() for row in rows], TABLES_DIR / "unreplaced-entities-by-cause.csv")

    # test gemma3-12b's lead on synthetic pii (H1)
    h1 = reference_rows(scores["synthetic-pii"])
    save_table(h1, TABLES_DIR / "protected-f1-difference-by-model.csv")

    # score each language of synthetic pii (M3)
    q2 = language_rows(sets[("synthetic-pii", ORIGINAL)], scores["synthetic-pii"])
    save_table(q2, TABLES_DIR / "f1-by-language.csv")

    # the standard tables
    save_table(clause_reading_rows(h1, q1, q2, q3), TABLES_DIR / "clause-readings.csv")
    save_table(audit_rows(sets[("synthetic-pii", ORIGINAL)]), TABLES_DIR / "audit-count-by-check.csv")

    # the figures the findings rest on
    FIGURES_DIR.mkdir(exist_ok=True)
    draw_reference_figure(h1)
    draw_drop_figure([row for rows in q1.values() for row in rows])
    draw_language_figure(q2)
    print(f"H1: {h1_outcome(h1)}")


if __name__ == "__main__":
    main()
