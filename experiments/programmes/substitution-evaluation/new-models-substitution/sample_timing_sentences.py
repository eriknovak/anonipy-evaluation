"""Sample Synthetic PII sentences outside the test set, for timing the models.

Downloads the Synthetic PII dataset from Hugging Face, keeps its raw copy,
drops every sentence whose text is in the copied original test set and every
sentence with overlapping entity spans, shuffles the rest, and keeps sentences
until they hold the requested number of substitution calls, one per distinct
entity span. The result has the test set's shape, so the generation script
reads it with --test_set.

Args:
    --calls     the number of substitution calls the sentences hold (default 200)
    --seed      the shuffling seed (default 0)

Example:
    PYTHONPATH=. .venv/bin/python \
        experiments/programmes/substitution-evaluation/new-models-substitution/sample_timing_sentences.py
"""

import json
import random
import sys
from argparse import ArgumentParser
from pathlib import Path

from datasets import load_dataset

EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR.parents[2] / "tools"))

from analysis_helpers import REPO_DIR, file_sha256  # noqa: E402

from src.utils.vllm_label_generator import substitute_requests  # noqa: E402


# ======================================
# Constants
# ======================================


SOURCE_DATASET = "E3-JSI/synthetic-multi-pii-ner-v1"
DATA_DIR = REPO_DIR / "data" / "experiments" / "new-models-substitution"
RAW_PATH = DATA_DIR / "raw" / "synthetic-multi-pii-ner-v1" / "train.json"
TIMING_PATH = DATA_DIR / "final" / "synthetic-pii-timing" / "timing-sentences.json"
TEST_SET_PATH = REPO_DIR / "data" / "experiments" / "fixed-scoring-significance" / "raw" / "synthetic-pii-test-sets" / "original.json"


# ======================================
# Helpers
# ======================================


def to_test_set_shape(row: dict) -> dict:
    """One dataset row in the test set's shape: text, tokens, entity spans and language."""
    return {
        "text": row["text"],
        "language": row["language"],
        "domain": row["domain"],
        "tokenized_text": row["gliner_tokenized_text"],
        "ner": json.loads(row["gliner_entities"] or "[]"),
    }


def has_overlapping_spans(sentence: dict) -> bool:
    """True when two different entity spans of the sentence share a token."""
    spans = sorted({(start, end) for start, end, _ in sentence["ner"]})
    return any(next_start <= end for (_, end), (next_start, _) in zip(spans, spans[1:]))


def sample_sentences(sentences: list, calls: int, seed: int) -> list:
    """Shuffled sentences, kept in order until they hold exactly the given number of calls."""
    shuffled = random.Random(seed).sample(sentences, len(sentences))
    sample, held = [], 0
    for sentence in shuffled:
        sentence_calls = len(substitute_requests([sentence], run_seed=0))
        if sentence_calls == 0 or held + sentence_calls > calls:
            continue
        sample.append(sentence)
        held += sentence_calls
        if held == calls:
            return sample

    raise ValueError(f"the sentences hold {held} calls, fewer than the {calls} requested")


# ======================================
# Main function
# ======================================


def get_args():
    parser = ArgumentParser(description="Sample Synthetic PII sentences outside the test set, for timing")
    parser.add_argument("--calls", type=int, default=200, help="the number of substitution calls")
    parser.add_argument("--seed", type=int, default=0, help="the shuffling seed")
    return parser.parse_args()


def main(args):

    # download the dataset once and keep its raw copy, never replaced
    if not RAW_PATH.exists():
        rows = [dict(row) for row in load_dataset(SOURCE_DATASET, split="train")]
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(RAW_PATH, "w", encoding="utf8") as f:
            json.dump(rows, f, ensure_ascii=False)
    with open(RAW_PATH, "r", encoding="utf8") as f:
        rows = json.load(f)

    # keep sentences outside the test set, without overlapping spans
    with open(TEST_SET_PATH, "r", encoding="utf8") as f:
        test_texts = {sentence["text"] for sentence in json.load(f)}
    sentences = [to_test_set_shape(row) for row in rows]
    outside = [s for s in sentences if s["text"] not in test_texts and not has_overlapping_spans(s)]

    # sample and save the timing sentences
    sample = sample_sentences(outside, args.calls, args.seed)
    TIMING_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TIMING_PATH, "w", encoding="utf8") as f:
        json.dump(sample, f, indent=4, ensure_ascii=False)
    print(
        f"rows={len(rows)} outside_test_set={len(outside)} timing_sentences={len(sample)} calls={args.calls} "
        f"raw_sha256={file_sha256(RAW_PATH)} timing_sha256={file_sha256(TIMING_PATH)}"
    )


if __name__ == "__main__":
    main(get_args())
