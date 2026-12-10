import json
from pathlib import Path
from typing import List, Literal, Optional, Tuple

from tqdm import tqdm

from src.utils.constants import ALL_LABELS
from src.utils.ner_evaluation import Scoring, evaluate_ner_performance


# ======================================
# Constants
# ======================================


# the gold labels each label filter keeps; None keeps every label
LABEL_FILTERS = {"synthetic-pii": ALL_LABELS, "none": None}


# ======================================
# Gold entity functions
# ======================================


def get_true_entities(ner_ents: List[List], tokenized_text: List[str]) -> List[dict]:
    """Returns a list of true entities for a given example."""
    example_true_ents = []
    for start, end, label in ner_ents:
        text = " ".join(tokenized_text[start:end + 1])
        example_true_ents.append({"text": text, "label": label, "start_index": start, "end_index": end})

    return example_true_ents


def get_labels(entities: List[List]) -> List[str]:
    """Returns the sorted labels of a given example."""
    # sorted, so the prompt does not follow python's random set order
    return sorted({ent[2] for ent in entities})


# ======================================
# Sentence record files
# ======================================


def save_sentences(sentences: List[dict], path: Path) -> None:
    """Write sentence records as JSON lines, one per sentence, creating the folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        for sentence in sentences:
            f.write(json.dumps(sentence, ensure_ascii=False) + "\n")


def load_sentences(path: Path) -> List[dict]:
    """Read sentence records written by `save_sentences`, in test-set order."""
    with open(path, "r", encoding="utf8") as f:
        return [json.loads(line) for line in f]


# ======================================
# Evaluation functions
# ======================================


def predict_sentences(
    trained_model, test_dataset: List[dict], threshold: float = 0.5, selected_labels: Optional[list] = None
) -> List[dict]:
    """Predict the entities of every test sentence with a GLiNER model.

    GLiNER is prompted with the labels of the sentence's own gold entities.

    Args:
        trained_model: The GLiNER model to evaluate.
        test_dataset: The test examples, each with "text", "tokenized_text" and "ner".
        threshold: The threshold to use for entity prediction.
        selected_labels: The labels to keep in the gold and the prompt. If None, all labels are kept.

    Returns:
        One record per sentence, in test-set order, with its "index", "language"
        (None when the example has none), prompted "labels", "gold" and "pred" entities.
    """
    sentences = []
    for index, example in enumerate(tqdm(test_dataset, desc="predict")):
        # keep only the selected labels
        ner = example["ner"]
        if selected_labels:
            ner = [ent for ent in ner if ent[2] in selected_labels]

        labels = get_labels(ner)
        gold = get_true_entities(ner, example["tokenized_text"])
        pred = trained_model.predict_entities(example["text"], labels, threshold=threshold)

        sentences.append({
            "index": index,
            "language": example.get("language"),
            "labels": labels,
            "gold": [{"text": ent["text"], "label": ent["label"]} for ent in gold],
            "pred": [{"text": ent["text"], "label": ent["label"], "score": float(ent["score"])} for ent in pred],
        })

    return sentences


def score_sentences(sentences: List[dict], scoring: Scoring = "paper-scoring") -> dict:
    """Score predicted against gold entities with exact and relaxed matching.

    Args:
        sentences: Sentence records as `predict_sentences` returns them.
        scoring: How an example without entities counts in exact matching.

    Returns:
        A dictionary with the precision, recall and F1 score of each matching.
    """
    gold = [sentence["gold"] for sentence in sentences]
    pred = [sentence["pred"] for sentence in sentences]

    performances = {}
    match_types: List[Literal["exact", "relaxed"]] = ["exact", "relaxed"]
    for match_type in match_types:
        p, r, f1 = evaluate_ner_performance(gold, pred, match_type, scoring)
        performances[match_type] = {"p": p, "r": r, "f1": f1}

    return performances


def evaluate(
    trained_model,
    test_dataset: List[dict],
    threshold: float = 0.5,
    selected_labels: Optional[list] = None,
    scoring: Scoring = "paper-scoring",
) -> Tuple[dict, List[dict]]:
    """Evaluate the performance of a GLiNER model on a test dataset.

    Args:
        trained_model: The GLiNER model to evaluate.
        test_dataset: The test dataset to evaluate the model on.
        threshold: The threshold to use for entity prediction.
        selected_labels: The specific labels to evaluate. If None, all labels are evaluated.
        scoring: How an example without entities counts in exact matching.

    Returns:
        The precision, recall and F1 score of each matching, and the sentence
        records with their gold and predicted entities, in test-set order.
    """
    sentences = predict_sentences(trained_model, test_dataset, threshold, selected_labels)
    return score_sentences(sentences, scoring), sentences
