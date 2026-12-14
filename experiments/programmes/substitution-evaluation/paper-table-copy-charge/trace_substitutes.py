"""Trace each substitute of the paper's substituted test sets to its source entity.

The paper's replacement files keep one substitute per source text, so a name
that occurs in several sentences keeps only its last substitute ([D3] of the
paper-table-copy-charge record). Each sentence's own substitutes are read
instead from the substituted sentence, aligned with its original: the paper's
rebuild replaced each source span's text, its tokens joined by spaces, at its
first occurrence, and left the rest of the sentence unchanged.

Public functions:
    trace_substitutes(original, substituted, replacements)  the substitute records of one test set
    left_in_place_cause(original, substituted, span, substitute)  why a source entity still stands

Example:
    records = trace_substitutes(original, substituted, replacements)
    counts = protected_counts(substituted, predictions, records)
"""

import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from src.utils.substitute_metrics import CLEAN, copy_class


# ======================================
# Constants
# ======================================


# how a substitute record was found
BY_ALIGNMENT = "alignment"
BY_FILE = "replacement file"
UNTRACED = "untraced"

# why a source entity still stands in its substituted sentence, in the order they are tried (D6)
SPACING = "spacing mismatch"
EMPTY_REPLY = "empty reply"
COPIED = "copied or contained"
REPEATED = "repeated in sentence"
OTHER = "other"

# marks a replaced span in the template of a sentence; never occurs in a test set's text
SLOT = "\x00{}\x01"
SLOT_PATTERN = re.compile("\x00(\\d+)\x01")

Span = Tuple[int, int]


# ======================================
# Helpers
# ======================================


def _compact(text: str) -> str:
    """The text without whitespace; a gold text is its tokens joined by spaces, a substitute is raw."""
    return "".join(text.split())


def _span_text(example: dict, span: Span) -> str:
    """The text of a span, its tokens joined by spaces, as the paper's rebuild searched for it."""
    return " ".join(example["tokenized_text"][span[0]:span[1] + 1])


def _spans(example: dict) -> List[Span]:
    """The distinct gold spans of an example, in the order the rebuild replaced them."""
    return list(dict.fromkeys((start, end) for start, end, _ in example["ner"]))


def _template(example: dict) -> Tuple[List[str], List[Span]]:
    """The sentence cut at each replaced span, and the spans placed, in text order of the cuts.

    Returns:
        The literal parts of the text around the placed spans, alternating with
        their slot numbers as strings, and the placed spans by slot number.
    """
    text, placed = example["text"], []
    for span in _spans(example):
        source = _span_text(example, span)
        if source in text:
            text = text.replace(source, SLOT.format(len(placed)), 1)
            placed.append(span)
    return SLOT_PATTERN.split(text), placed


def _flexible(text: str) -> str:
    """A pattern for the text with any whitespace between its characters."""
    return r"\s*".join(re.escape(char) for char in _compact(text))


def _align(parts: List[str], choices: Optional[List[List[str]]], substituted_text: str) -> Optional[List[str]]:
    """Match the substituted text to the template, each slot one of its choices or any text.

    Returns:
        The text of each slot in the leftmost shortest match, or None when the text does not fit.
    """
    pattern = ""
    for k, part in enumerate(parts):
        if k % 2 == 0:
            pattern += re.escape(part)
            continue
        slot = int(part)
        group = "|".join(_flexible(text) for text in choices[slot]) if choices else ".*?"
        pattern += f"(?P<s{slot}>{group or '(?!)'})"
    match = re.fullmatch(pattern, substituted_text, re.S)
    return None if match is None else [match.group(f"s{slot}") for slot in range(len(parts) // 2)]


def _gold_texts(example: dict) -> Dict[str, List[str]]:
    """The gold texts of an example per label, longest first, so a longer substitute wins a tie."""
    texts = defaultdict(set)
    for start, end, label in example["ner"]:
        texts[label].add(_span_text(example, (start, end)))
    return {label: sorted(values, key=len, reverse=True) for label, values in texts.items()}


def _trace_sentence(original: dict, substituted: dict) -> Dict[Span, str]:
    """The substitute of each placed span of one sentence, by alignment.

    Each slot first matches only a gold text of the substituted sentence under
    one of its span's labels; a sentence that does not fit so is aligned again
    with any text in each slot. An empty map means neither fits.
    """
    parts, placed = _template(original)
    labels = defaultdict(set)
    for start, end, label in original["ner"]:
        labels[(start, end)].add(label)
    gold = _gold_texts(substituted)
    choices = [sorted({t for label in labels[span] for t in gold.get(label, [])}, key=len, reverse=True) for span in placed]

    texts = _align(parts, choices, substituted["text"]) or _align(parts, None, substituted["text"])
    return dict(zip(placed, texts)) if texts is not None else {}


# ======================================
# Public functions
# ======================================


def trace_substitutes(original: List[dict], substituted: List[dict], replacements: Dict[str, str]) -> List[dict]:
    """The substitute of every source span of one substituted test set, and the gold no span explains.

    Args:
        original: The original GLiNER examples, in test-set order.
        substituted: The substituted examples of one model, in the same order.
        replacements: The model's replacement file, source text to its one kept substitute.

    Returns:
        One record per source span, with its "sentence_index", "start_index",
        "end_index", "label" (its first), "original_text", "generated_text" and
        "traced_by": BY_ALIGNMENT, else BY_FILE when alignment cannot place the
        span. Then one UNTRACED record per gold text of a substituted sentence
        that no substitute of that sentence matches, with an empty
        "original_text", so the copy test never charges it.

    Raises:
        ValueError: when the two test sets differ in length, or a span is
            neither aligned nor in the replacement file.
    """
    if len(original) != len(substituted):
        raise ValueError(f"{len(original)} original examples but {len(substituted)} substituted ones")
    file_map = {_compact(source): substitute for source, substitute in replacements.items()}

    records = []
    for index, (example, new) in enumerate(zip(original, substituted)):
        # the sentence's own substitutes, then the file for the spans alignment left out
        aligned = _trace_sentence(example, new)
        labels = {(start, end): label for start, end, label in reversed(example["ner"])}
        sentence_records = []
        for span in _spans(example):
            source = _span_text(example, span)
            if span in aligned:
                substitute, traced_by = aligned[span], BY_ALIGNMENT
            elif _compact(source) in file_map:
                substitute, traced_by = file_map[_compact(source)], BY_FILE
            else:
                raise ValueError(f"sentence {index}: span {span} {source!r} is neither aligned nor in the file")
            sentence_records.append({
                "sentence_index": index, "start_index": span[0], "end_index": span[1], "label": labels[span],
                "original_text": source, "generated_text": substitute, "traced_by": traced_by,
            })

        # the gold no substitute of the sentence explains
        explained = {_compact(record["generated_text"]) for record in sentence_records}
        for text in sorted({_span_text(new, (start, end)) for start, end, _ in new["ner"]}):
            if _compact(text) not in explained:
                sentence_records.append({
                    "sentence_index": index, "start_index": None, "end_index": None, "label": None,
                    "original_text": "", "generated_text": text, "traced_by": UNTRACED,
                })
        records.extend(sentence_records)

    return records


def left_in_place_cause(original: dict, substituted: dict, span: Span, substitute: str) -> Optional[str]:
    """Why a source entity still stands in its substituted sentence, or None when it does not.

    A source stands when its text, whitespace ignored, still occurs in the
    substituted sentence. Its cause is the first that fits (D6): SPACING when its
    tokens joined by spaces do not occur in the original text, so the rebuild
    never found it; EMPTY_REPLY when the substitute is blank; COPIED when the
    substitute copies, nearly copies or contains it; REPEATED when its text
    occurs more than once in the original; OTHER otherwise.

    Args:
        original: The original example.
        substituted: The same example after substitution.
        span: The source span, (start, end) token indices of the original.
        substitute: The substitute traced for the span.
    """
    source = _span_text(original, span)
    if _compact(source) not in _compact(substituted["text"]):
        return None

    if source not in original["text"]:
        return SPACING
    if not substitute.strip():
        return EMPTY_REPLY
    if copy_class(source, substitute) != CLEAN:
        return COPIED
    if _compact(original["text"]).count(_compact(source)) > 1:
        return REPEATED
    return OTHER
