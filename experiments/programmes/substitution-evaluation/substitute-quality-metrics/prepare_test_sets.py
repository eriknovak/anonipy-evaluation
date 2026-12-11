"""Convert the MAPA, TAB and SSJ500k splits to the paper's test-set format.

Reads each dataset's raw split from the experiment's raw/ folder, keeps the
entities whose labels configs/datasets.yaml maps (D6), splits each TAB
document into chunks the multilingual GLiNER reads whole (D3), tokenizes each unit
with the spaCy tokenizer of its language, as the rebuild of a substituted test
set does, and keeps the units with at least one entity. Writes each split to
final/<dataset>-<split>/original.json with a conversion.json beside it that
counts what the conversion dropped or moved.

Args:
    --datasets  the converted datasets to prepare (default: mapa tab ssj500k)
    --splits    the splits to prepare (default: test validation); validation
                feeds the smoke runs only
    --config    the dataset config (default: configs/datasets.yaml)

Example:
    PYTHONPATH=. .venv/bin/python \
        experiments/programmes/substitution-evaluation/substitute-quality-metrics/prepare_test_sets.py
"""

import io
import json
import re
import zipfile
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
import yaml
from tqdm import tqdm

from src.utils.helpers import language_tokenizer


# ======================================
# Constants
# ======================================


EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_DIR = EXPERIMENT_DIR.parents[3]
CONFIG_PATH = EXPERIMENT_DIR / "configs" / "datasets.yaml"
CONVERTED_SOURCES = ["mapa", "tab", "ssj500k"]
# the SSJ500k file of each split inside its archive
SSJ_FILES = {"test": "data_ner/test_ner.conllu", "validation": "data_ner/dev_ner.conllu"}
# the word pattern GLiNER splits a text with before it reads it
GLINER_WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")

# TAB's identifier types, the most protective first
IDENTIFIER_ORDER = ["DIRECT", "QUASI", "NO_MASK"]

Span = Tuple[int, int, str]


# ======================================
# Span helpers
# ======================================


def bio_spans(tags: List[str]) -> List[Tuple[int, int, str]]:
    """The entity spans of a BIO tag sequence as inclusive (first, last, label) token indices.

    An I- tag that does not continue an entity of its label opens a new one.
    """
    spans, start, label = [], None, None
    for index, tag in enumerate([*tags, "O"]):
        continues = tag.startswith("I-") and tag[2:] == label
        if start is not None and not continues:
            spans.append((start, index - 1, label))
            start, label = None, None
        if tag != "O" and not continues:
            start, label = index, tag[2:]
    return spans


def collapse_whitespace(text: str, spans: List[Span]) -> Tuple[str, List[Span]]:
    """The text with every whitespace run made one space and the ends stripped, spans moved to match.

    A span's own leading and trailing whitespace is trimmed first.
    """
    # map each character to its offset in the collapsed text
    chars, offsets = [], []
    for char in text:
        offsets.append(len(chars))
        if not char.isspace():
            chars.append(char)
        elif chars and chars[-1] != " ":
            chars.append(" ")

    # trim each span to its first and last non-space character
    moved = []
    for start, end, label in spans:
        start += len(text[start:end]) - len(text[start:end].lstrip())
        end -= len(text[start:end]) - len(text[start:end].rstrip())
        moved.append((offsets[start], offsets[end - 1] + 1, label))
    return "".join(chars).rstrip(), moved


def align_spans(text: str, language: str, spans: List[Span]) -> Tuple[dict, Counter, List[list]]:
    """Tokenize a unit and turn its character spans into the paper's token spans.

    Args:
        text: The unit's text.
        language: The language name, which picks the spaCy tokenizer.
        spans: The entities as (start, end, label) character offsets, end exclusive.

    Returns:
        The example with "text", "language", "tokenized_text" and "ner" as
        inclusive token spans, and the counts of entities whose bounds fell
        inside a token ("expanded") and whose joined tokens differ from their
        text ("text_changed"), and each input span's [first, last, label] in "ner".
    """
    tokens = list(language_tokenizer(language)(text))
    counts = Counter()
    ner, token_spans = [], []
    for start, end, label in spans:
        first = next(i for i, token in enumerate(tokens) if token[2] > start)
        last = max(i for i, token in enumerate(tokens) if token[1] < end)
        counts["expanded"] += tokens[first][1] != start or tokens[last][2] != end
        counts["text_changed"] += " ".join(t[0] for t in tokens[first:last + 1]) != text[start:end]
        token_spans.append([first, last, label])
        if [first, last, label] not in ner:
            ner.append([first, last, label])

    example = {"text": text, "language": language, "tokenized_text": [t[0] for t in tokens], "ner": sorted(ner)}
    return example, counts, token_spans


# ======================================
# Source readers
# ======================================


def mapa_units(frame: pd.DataFrame, languages: Dict[str, str]) -> Iterable[dict]:
    """One unit per MAPA sentence: its tokens joined by spaces and its coarse-grained entities."""
    for row in frame.itertuples():
        tokens = list(row.tokens)
        starts = [sum(len(t) + 1 for t in tokens[:i]) for i in range(len(tokens))]
        spans = [
            (starts[first], starts[last] + len(tokens[last]), label)
            for first, last, label in bio_spans(list(row.coarse_grained))
        ]
        yield {
            "text": " ".join(tokens),
            "language": languages[row.language],
            "spans": spans,
            "fields": {"document": row.file_name, "sentence_number": int(row.sentence_number)},
        }


def tab_annotator_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per TAB document: the first quality-checked annotator's (D9).

    Raises:
        ValueError: If a document has no row by its first quality-checked annotator.
    """
    rows = []
    for doc_id, group in frame.groupby("doc_id", sort=True):
        checked = list(group.iloc[0]["quality_checked"])
        chosen = group[group["annotator_id"].isin(checked[:1])]
        if not len(chosen):
            raise ValueError(f"TAB document {doc_id} has no row by its quality-checked annotators {checked}")
        rows.append(chosen.iloc[0])
    return pd.DataFrame(rows)


def tab_units(frame: pd.DataFrame) -> Iterable[dict]:
    """One unit per TAB document, its mentions by the annotator `tab_annotator_rows` picks.

    Each span keeps its mention's identifier type (direct, quasi or no mask) in
    "span_types", in the order of "spans".
    """
    for row in tab_annotator_rows(frame).itertuples():
        mentions = sorted(
            (m["start_offset"], m["end_offset"], m["entity_type"], m["identifier_type"]) for m in row.entity_mentions
        )
        yield {
            "text": row.text,
            "language": "English",
            "spans": [mention[:3] for mention in mentions],
            "span_types": [mention[3] for mention in mentions],
            "fields": {"document": row.doc_id, "annotator": row.annotator_id},
        }


def chunk_bounds(text: str, sentence_starts: List[int], spans: List[Span], max_words: int) -> List[Tuple[int, int]]:
    """Cut a text into chunks of at most `max_words` GLiNER words, never inside a span.

    Each chunk ends at the last sentence start that fits and falls outside
    every span, else at the last such word start.

    Returns:
        The (start, end) character offsets of each chunk, in order.
    """
    words = [match.start() for match in GLINER_WORD.finditer(text)]
    starts = set(sentence_starts)

    def is_free(offset):
        return not any(start < offset < end for start, end, _ in spans)

    bounds, first = [], 0
    while len(words) - first > max_words:
        # cut before word `index`, so the chunk holds words first..index-1
        window = range(first + 1, first + max_words + 1)
        cuts = [i for i in window if words[i] in starts and is_free(words[i])]
        cuts = cuts or [i for i in window if is_free(words[i])]
        if not cuts:
            raise ValueError(f"no cut outside a span within {max_words} words from offset {words[first]}")
        bounds.append((words[first], words[max(cuts)]))
        first = max(cuts)
    bounds.append((words[first] if words else 0, len(text)))
    return bounds


def chunk_units(units: Iterable[dict], max_words: int) -> Iterable[dict]:
    """Split each unit into chunks of at most `max_words` GLiNER words, between sentences when it can.

    Each chunk keeps the unit's fields, adds its chunk number, and carries the
    spans that lie in it, moved to its own offsets.
    """
    for unit in units:
        nlp = language_tokenizer(unit["language"]).nlp
        sentence_starts = [sentence.start_char for sentence in nlp(unit["text"]).sents]
        bounds = chunk_bounds(unit["text"], sentence_starts, unit["spans"], max_words)
        for number, (start, end) in enumerate(bounds):
            inside = [i for i, (s, e, _) in enumerate(unit["spans"]) if start <= s and e <= end]
            chunk = {
                "text": unit["text"][start:end],
                "language": unit["language"],
                "spans": [(unit["spans"][i][0] - start, unit["spans"][i][1] - start, unit["spans"][i][2]) for i in inside],
                "fields": {**unit["fields"], "chunk": number},
            }
            if "span_types" in unit:
                chunk["span_types"] = [unit["span_types"][i] for i in inside]
            yield chunk


def ssj_units(conllu: str) -> Iterable[dict]:
    """One unit per SSJ500k sentence: its `# text` line and the entities of its last column."""
    for block in conllu.strip().split("\n\n"):
        lines = block.splitlines()
        meta = dict(line[2:].split(" = ", 1) for line in lines if line.startswith("# ") and " = " in line)
        rows = [line.split("\t") for line in lines if line and not line.startswith("#")]
        text = meta["text"]

        # place each token in the text, left to right
        starts, cursor = [], 0
        for row in rows:
            cursor = text.index(row[1], cursor)
            starts.append(cursor)
            cursor += len(row[1])

        spans = [
            (starts[first], starts[last] + len(rows[last][1]), label)
            for first, last, label in bio_spans([row[-1] for row in rows])
        ]
        yield {"text": text, "language": "Slovene", "spans": spans, "fields": {"sentence_id": meta["sent_id"]}}


# ======================================
# Conversion
# ======================================


def identifier_types(ner: List[list], token_spans: List[list], span_types: List[str]) -> List[str]:
    """The identifier type of each entry of "ner": the most protective of the mentions it merges (D9)."""
    by_entry: Dict[tuple, List[str]] = {}
    for token_span, span_type in zip(token_spans, span_types):
        by_entry.setdefault(tuple(token_span), []).append(span_type)
    return [min(by_entry[tuple(entry)], key=IDENTIFIER_ORDER.index) for entry in ner]


def convert_units(units: Iterable[dict], labels: Dict[str, str]) -> Tuple[List[dict], dict]:
    """Map labels, tokenize and align each unit, keeping the units with an entity left.

    Args:
        units: Dictionaries with "text", "language", "spans" as character
            offsets with source labels, "fields" to copy onto the example and,
            for TAB, "span_types", each span's identifier type.
        labels: Each kept source label and the word it maps to.

    Returns:
        The examples in the paper's format, and the conversion counts.
    """
    examples, counts = [], Counter()
    for unit in tqdm(list(units), desc="convert"):
        counts["units"] += 1
        counts.update(f"dropped_{label}" for _, _, label in unit["spans"] if label not in labels)
        kept_index = [i for i, (_, _, label) in enumerate(unit["spans"]) if label in labels]
        kept = [(unit["spans"][i][0], unit["spans"][i][1], labels[unit["spans"][i][2]]) for i in kept_index]
        if not kept:
            continue

        text, kept = collapse_whitespace(unit["text"], kept)
        example, aligned, token_spans = align_spans(text, unit["language"], kept)
        counts.update(aligned)
        counts["entities"] += len(kept)
        if "span_types" in unit:
            example["identifier_types"] = identifier_types(example["ner"], token_spans, [unit["span_types"][i] for i in kept_index])
        examples.append({**example, **unit["fields"]})

    counts["units_kept"] = len(examples)
    return examples, dict(sorted(counts.items()))


def prepare_test_set(name: str, split: str, config: dict) -> Tuple[List[dict], dict]:
    """The split of one converted dataset in the paper's format, with its conversion counts.

    Args:
        name: mapa, tab or ssj500k.
        split: test or validation.
        config: The dataset config, as configs/datasets.yaml holds it.

    Returns:
        The examples and the conversion counts `convert_units` returns.
    """
    spec = config["datasets"][name]
    raw_path = REPO_DIR / config["data_dir"] / "raw" / spec["raw"][split]

    if spec["source"] == "mapa":
        units = mapa_units(pd.read_parquet(raw_path), spec["languages"])
    elif spec["source"] == "tab":
        units = chunk_units(tab_units(pd.read_parquet(raw_path)), config["tab"]["max_words"])
    elif spec["source"] == "ssj500k":
        with zipfile.ZipFile(raw_path) as archive:
            conllu = io.TextIOWrapper(archive.open(SSJ_FILES[split]), encoding="utf8").read()
        units = ssj_units(conllu)
    else:
        raise ValueError(f"dataset {name} has source {spec['source']}, not one of {CONVERTED_SOURCES}")

    return convert_units(units, spec["labels"])


# ======================================
# Main function
# ======================================


def get_args():
    parser = ArgumentParser(description="Convert MAPA, TAB and SSJ500k to the paper's test-set format")
    parser.add_argument("--datasets", nargs="+", choices=CONVERTED_SOURCES, default=CONVERTED_SOURCES)
    parser.add_argument("--splits", nargs="+", choices=["test", "validation"], default=["test", "validation"])
    parser.add_argument("--config", type=str, default=str(CONFIG_PATH), help="the dataset config")
    return parser.parse_args()


def main(args):
    with open(args.config, "r", encoding="utf8") as f:
        config = yaml.safe_load(f)

    for name in args.datasets:
        for split in args.splits:
            examples, counts = prepare_test_set(name, split, config)

            # save the test set and its conversion counts
            folder = REPO_DIR / config["data_dir"] / "final" / f"{name}-{split}"
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / "original.json", "w", encoding="utf8") as f:
                json.dump(examples, f, indent=4, ensure_ascii=False)
            with open(folder / "conversion.json", "w", encoding="utf8") as f:
                json.dump(counts, f, indent=4)
            print(f"{name}-{split}: {json.dumps(counts)}")


if __name__ == "__main__":
    main(get_args())
