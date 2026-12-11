"""Helpers the scripts of several experiments share: run lineage, file digests
and test-set statistics.

Imported flat, as `create_assets` and `table_rules` are, with this folder on
the import path.
"""

import hashlib
import re
import subprocess
from collections import Counter
from pathlib import Path


# ======================================
# Constants
# ======================================


REPO_DIR = Path(__file__).resolve().parents[2]


# ======================================
# Lineage
# ======================================


def git_value(*args: str) -> str:
    """The output of a git command run in the repository."""
    return subprocess.run(["git", *args], cwd=REPO_DIR, capture_output=True, text=True, check=True).stdout.strip()


def file_sha256(path: Path) -> str:
    """The SHA-256 digest of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def without_spaces(text: str) -> str:
    """The text with all whitespace removed; gold texts are tokens joined by spaces, replacement texts are raw."""
    return "".join(text.split())


def record_branch(experiment_dir: Path) -> str:
    """The experiment's branch, from its record; a snapshot checkout is detached."""
    record = experiment_dir / "README.md"
    match = re.search(r"^branch: (\S+)$", record.read_text(encoding="utf8"), re.MULTILINE)
    if not match:
        raise ValueError(f"no branch: line in {record}")
    return match.group(1)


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
