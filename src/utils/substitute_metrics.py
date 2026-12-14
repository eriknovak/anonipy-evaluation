"""Protected exact F1 and the near-copy test of a substitute against its source entity.

A substitute is a near-copy of its source entity ([D2] of the
substitute-quality-metrics record) when,
ignoring case and whitespace runs, it equals its source, has an edit
similarity of NEAR_COPY_SIMILARITY or more to it, or contains or sits inside
it with the shorter text MIN_CONTAINED_CHARS characters or longer. A source
that is mostly digits, such as a date, skips the similarity test, so a date
moved by days stays a fair substitute.

The edit similarity is the normalized Levenshtein similarity of Pissarra et
al. 2024: 1 - distance / max(len(a), len(b)), where the distance counts the
single-character insertions, deletions and substitutions that turn one text
into the other. It is written here because no installed package computes it.

Protected exact F1 is the exact F1 of `src.utils.ner_evaluation` with every
near-copied gold entity counted as a miss and its matching prediction dropped.

Public functions:
    copy_class(source, substitute)  the class of one substitute
    edit_similarity(a, b)  the normalized Levenshtein similarity of two texts
    protected_counts(rebuilt, predictions, substitutes)  the protected exact counts per unit
    protected_scores(rebuilt, predictions, substitutes)  the protected exact scores of one rebuilt set
    substitute_statistics(substitutes)  copy, repetition, length and reply statistics of one substitutes file
    substitute_rows(substitutes), aggregate_rows(rows)  the same, per row so the analysis can group by label
    source_text_share(rebuilt, substitutes)  the share of source entities still in their rebuilt unit

Example:
    from src.utils.substitute_metrics import protected_scores
    scores = protected_scores(rebuilt, predictions, substitutes)
"""

from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np

from src.utils.helpers import get_true_entities
from src.utils.ner_evaluation import Scoring, _exact_ner_evaluation, compute_metrics


# ======================================
# Constants
# ======================================


# the classes of a substitute against its source
COPIED = "copied"
NEAR_COPIED = "near-copied"
CONTAINED = "contained"
CLEAN = "clean"

# an edit similarity at or above this is a near-copy (Pissarra et al. 2024)
NEAR_COPY_SIMILARITY = 0.85
# the shorter text of a containment must have at least this many characters
MIN_CONTAINED_CHARS = 4
# a source with at least this share of digits among its non-space characters skips the similarity test
MOSTLY_DIGIT_SHARE = 0.5
# the most frequent substitutes whose share of all substitutes is the top-five share
TOP_COUNT = 5


# ======================================
# Near-copy test
# ======================================


def _normalize(text: str) -> str:
    """Lowercase the text and collapse every whitespace run to one space."""
    return " ".join(text.casefold().split())


def _is_mostly_digits(text: str) -> bool:
    """Whether digits are at least MOSTLY_DIGIT_SHARE of the non-space characters."""
    characters = [c for c in text if not c.isspace()]
    return bool(characters) and sum(c.isdigit() for c in characters) / len(characters) >= MOSTLY_DIGIT_SHARE


def _levenshtein(a: str, b: str) -> int:
    """The edit distance of two texts: single-character insertions, deletions and substitutions."""
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current

    return previous[-1]


def edit_similarity(a: str, b: str) -> float:
    """The normalized Levenshtein similarity, 1 - distance / max(len(a), len(b)); 1.0 for two empty texts."""
    longest = max(len(a), len(b))

    return 1.0 if longest == 0 else 1 - _levenshtein(a, b) / longest


def copy_class(source: str, substitute: str) -> str:
    """Class one substitute against its source entity, ignoring case.

    Args:
        source: The original entity text.
        substitute: The text that replaced it.

    Returns:
        COPIED when the two texts are equal; NEAR_COPIED when their edit
        similarity is NEAR_COPY_SIMILARITY or more (not tested for a mostly-digit
        source); CONTAINED when one holds the other and the shorter has
        MIN_CONTAINED_CHARS characters or more; CLEAN otherwise.
    """
    a, b = _normalize(source), _normalize(substitute)
    if a == b:
        return COPIED

    if not _is_mostly_digits(a) and edit_similarity(a, b) >= NEAR_COPY_SIMILARITY:
        return NEAR_COPIED

    shorter, longer = sorted((a, b), key=len)
    if len(shorter) >= MIN_CONTAINED_CHARS and shorter in longer:
        return CONTAINED

    return CLEAN


# ======================================
# Protected scores
# ======================================


def without_spaces(text: str) -> str:
    """The text without whitespace, to match a tokenized gold text to its substitute."""
    return "".join(text.split())


def protected_counts(
    rebuilt: List[dict], predictions: List[dict], substitutes: List[dict], scoring: Scoring = "fixed-scoring"
) -> np.ndarray:
    """Count protected exact matches per unit of one rebuilt test set.

    A gold entity is charged when any substitute that produced its text is not
    CLEAN against its source. A charged gold entity is a false negative and
    every prediction with its text and label is dropped, not a false positive.
    A unit with gold or predictions before the charge never counts as an
    empty-unit hit afterwards.

    Args:
        rebuilt: The rebuilt GLiNER examples, in test-set order.
        predictions: One record per rebuilt example, in the same order, with the
            prompted "labels" and the "pred" entities (as `predict_sentences` writes them).
        substitutes: One record per substituted span with "sentence_index",
            "original_text" and "generated_text".
        scoring: How a unit without gold and predictions counts, as in `score_sentences`.

    Returns:
        An integer array of shape (units, 4): tp, fp and fn, charged gold included
        in fn, and the number of distinct charged gold entities.

    Raises:
        ValueError: when the lists differ in length, or a gold text has no substitute.
    """
    if len(rebuilt) != len(predictions):
        raise ValueError(f"{len(rebuilt)} rebuilt examples but {len(predictions)} prediction records")

    # index each unit's substitutes by their whitespace-free text
    sources: Dict[int, Dict[str, List[Tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for record in substitutes:
        sources[record["sentence_index"]][without_spaces(record["generated_text"])].append(
            (record["original_text"], record["generated_text"])
        )

    counts = []
    for index, (example, prediction) in enumerate(zip(rebuilt, predictions)):
        # the gold the detector was prompted for
        ner = [ent for ent in example["ner"] if ent[2] in prediction["labels"]]
        gold = get_true_entities(ner, example["tokenized_text"])

        # charge the gold with a near-copied source
        charged_keys = set()
        for entity in gold:
            pairs = sources[index][without_spaces(entity["text"])]
            if not pairs:
                raise ValueError(f"sentence {index}: gold text {entity['text']!r} has no substitute record")
            if any(copy_class(source, substitute) != CLEAN for source, substitute in pairs):
                charged_keys.add((entity["text"], entity["label"]))

        # score what is left, with each charged gold a miss
        kept_gold = [ent for ent in gold if (ent["text"], ent["label"]) not in charged_keys]
        kept_pred = [ent for ent in prediction["pred"] if (ent["text"], ent["label"]) not in charged_keys]
        rule = scoring if not gold and not prediction["pred"] else "fixed-scoring"
        tp, fp, fn = _exact_ner_evaluation(kept_gold, kept_pred, rule)
        counts.append((tp, fp, fn + len(charged_keys), len(charged_keys)))

    return np.array(counts, dtype=int).reshape(-1, 4)


def protected_scores(
    rebuilt: List[dict], predictions: List[dict], substitutes: List[dict], scoring: Scoring = "fixed-scoring"
) -> Dict[str, float]:
    """Score protected exact F1 of one rebuilt test set: `protected_counts` summed over units.

    Returns:
        The "tp", "fp" and "fn" counts, "precision", "recall" and "f1", and
        "charged", the number of distinct charged gold entities.
    """
    totals = protected_counts(rebuilt, predictions, substitutes, scoring).sum(axis=0)
    tp, fp, fn, charged = (int(total) for total in totals)
    precision, recall, f1 = compute_metrics(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "charged": charged}


# ======================================
# Substitute statistics
# ======================================


def substitute_rows(substitutes: List[dict]) -> List[dict]:
    """One row per substitute, for grouping by label before `aggregate_rows`.

    Args:
        substitutes: Substitute records with "label", "original_text", "generated_text",
            "schema_ok" and "cut_off".

    Returns:
        Rows with the "label", the lowercased and trimmed "source" and "substitute",
        its "class" (see `copy_class`), the "length_ratio" of the substitute over
        its source in characters (None for an empty source), and the flags "empty",
        "schema_broken" and "cut_off".
    """
    rows = []
    for record in substitutes:
        source, substitute = _normalize(record["original_text"]), _normalize(record["generated_text"])
        rows.append({
            "label": record["label"],
            "source": source,
            "substitute": substitute,
            "class": copy_class(source, substitute),
            "length_ratio": len(substitute) / len(source) if source else None,
            "empty": substitute == "",
            "schema_broken": not record["schema_ok"],
            "cut_off": bool(record["cut_off"]),
        })

    return rows


def aggregate_rows(rows: List[dict]) -> Dict[str, float]:
    """Aggregate substitute rows into the leakage and repetition statistics.

    Args:
        rows: Rows from `substitute_rows`, of one file or one label of it.

    Returns:
        "n" substitutes; the "copied", "near_copied" and "contained" shares of
        them (disjoint classes) and their sum "charged"; "distinct_per_source",
        the distinct substitutes over the distinct sources; "top_five_share", the
        share of all substitutes the five most frequent take; "mean_length_ratio"
        over the rows with a source; and the counts "empty", "schema_broken" and "cut_off".
    """
    n = len(rows)
    if n == 0:
        raise ValueError("no substitute rows to aggregate")

    classes = Counter(row["class"] for row in rows)
    substitutes = Counter(row["substitute"] for row in rows)
    ratios = [row["length_ratio"] for row in rows if row["length_ratio"] is not None]
    shares = {
        "copied": classes[COPIED] / n,
        "near_copied": classes[NEAR_COPIED] / n,
        "contained": classes[CONTAINED] / n,
    }

    return {
        "n": n,
        **shares,
        "charged": sum(shares.values()),
        "distinct_per_source": len(substitutes) / len({row["source"] for row in rows}),
        "top_five_share": sum(count for _, count in substitutes.most_common(TOP_COUNT)) / n,
        "mean_length_ratio": sum(ratios) / len(ratios) if ratios else float("nan"),
        "empty": sum(row["empty"] for row in rows),
        "schema_broken": sum(row["schema_broken"] for row in rows),
        "cut_off": sum(row["cut_off"] for row in rows),
    }


def substitute_statistics(substitutes: List[dict]) -> Dict[str, float]:
    """The statistics of one substitutes file (one model, dataset and seed); see `aggregate_rows`."""
    return aggregate_rows(substitute_rows(substitutes))


def source_text_share(rebuilt: List[dict], substitutes: List[dict]) -> float:
    """The share of source entities whose text still occurs in their rebuilt unit.

    Args:
        rebuilt: The rebuilt GLiNER examples, in test-set order, each with its "text".
        substitutes: Substitute records with "sentence_index" and "original_text".

    Returns:
        The share, ignoring case and whitespace, of the sources of MIN_CONTAINED_CHARS characters
        or more found in the text of their rebuilt unit; 0.0 when no source is that long.
    """
    sources = [(record["sentence_index"], _normalize(record["original_text"])) for record in substitutes]
    eligible = [(index, source) for index, source in sources if len(source) >= MIN_CONTAINED_CHARS]
    # without whitespace: a source is its tokens joined by spaces, the text keeps its own spacing
    found = sum(without_spaces(source) in without_spaces(_normalize(rebuilt[index]["text"])) for index, source in eligible)

    return found / len(eligible) if eligible else 0.0
