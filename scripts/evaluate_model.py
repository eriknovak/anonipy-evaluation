"""Evaluate a GLiNER model on a test dataset, such as one modified with an LLM.

Writes the precision, recall and F1 of exact and relaxed matching, and,
when asked, every sentence's gold and predicted entities as JSON lines.

Args:
    --data_test_file     the test dataset (a JSON list of GLiNER examples)
    --model_path         the GLiNER model
    --output_file        where the scores are written
    --predictions_file   where each sentence's gold and predicted entities are written
    --threshold          the GLiNER prediction threshold (default 0.5)
    --label_filter       which gold labels are kept and prompted: "paper" keeps the
                         Synthetic PII labels overall and every label per language,
                         as the paper's script did; "synthetic-pii" or "none" force one
    --scoring            "paper-scoring" or "fixed-scoring", see src/utils/ner_evaluation.py
    --use_cpu            run on the CPU
    --per_language_eval  also score each language

Example:
    python scripts/evaluate_model.py --data_test_file data/NEW_test.json \
        --model_path models/E3-JSI/checkpoint-265 --output_file results/RES.json \
        --predictions_file results/RES.predictions.jsonl --per_language_eval
"""

import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import torch
from gliner import GLiNER

from src.utils.evaluate import LABEL_FILTERS, evaluate, save_sentences, score_sentences


# ======================================
# Main function
# ======================================


def get_args():
    parser = ArgumentParser(description="Evaluate a GLiNER model on a test dataset")
    parser.add_argument("--data_test_file", type=str, required=True, help="path to the test data file")
    parser.add_argument("--model_path", type=str, required=True, help="path to the pre-trained model")
    parser.add_argument("--output_file", type=str, required=True, help="path to the output file")
    parser.add_argument(
        "--predictions_file", type=str, default=None, help="path to write each sentence's entities (JSON lines)"
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="threshold for the prediction")
    parser.add_argument(
        "--label_filter",
        choices=["paper", *LABEL_FILTERS],
        default="paper",
        help="which gold labels to keep and prompt (default: the paper's script)",
    )
    parser.add_argument(
        "--scoring",
        choices=["paper-scoring", "fixed-scoring"],
        default="paper-scoring",
        help="how an example without entities counts in exact matching",
    )
    parser.add_argument("--use_cpu", action="store_true", help="whether to use CPU (default is GPU)")
    parser.add_argument("--per_language_eval", action="store_true", help="whether to also evaluate per language")
    return parser.parse_args()


def main(args):
    if not Path(args.data_test_file).exists():
        raise FileNotFoundError(f"Test data file {args.data_test_file} does not exist")

    with open(args.data_test_file, "r") as f:
        test_dataset = json.load(f)

    # load the model on the device (GPU or CPU)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.use_cpu else "cpu")
    model = GLiNER.from_pretrained(args.model_path, load_tokenizer=True)
    model.to(device)

    # the paper's script filtered labels only on the overall path
    label_filter = args.label_filter
    if label_filter == "paper":
        label_filter = "none" if args.per_language_eval else "synthetic-pii"
    selected_labels = LABEL_FILTERS[label_filter]
    performances, sentences = evaluate(model, test_dataset, args.threshold, selected_labels, args.scoring)

    # score each language from the same predictions
    if args.per_language_eval:
        language_sentences = defaultdict(list)
        for sentence in sentences:
            language_sentences[sentence["language"]].append(sentence)

        performances = [{**performances, "language": "All"}]
        for language, lang_sentences in language_sentences.items():
            performances.append({**score_sentences(lang_sentences, args.scoring), "language": language})

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_file, "w", encoding="utf8") as f:
        json.dump(performances, f, ensure_ascii=False, indent=4)

    if args.predictions_file:
        save_sentences(sentences, Path(args.predictions_file))


if __name__ == "__main__":
    main(get_args())
