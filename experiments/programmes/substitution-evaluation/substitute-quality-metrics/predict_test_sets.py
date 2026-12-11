"""Predict the entities of each dataset's original or rebuilt test sets with the multilingual GLiNER.

Loads the detector configs/detector.yaml pins once, then for each dataset
predicts every unit of its original test split, or of each model's rebuilt
test set at each seed, prompted with the unit's own kept gold labels (D6),
saves each unit's gold and predicted entities as JSON lines and logs the exact
scores to MLflow, one nested run per test set. `analysis.py` reads the saved
predictions for the detector gate (D3) and the comparisons (M6).

Args:
    --datasets  the datasets to predict (default: all five of configs/datasets.yaml)
    --variants  predict these models' rebuilt test sets instead of the originals; the
                reused datasets read the earlier experiment's tracked ones (D5)
    --seeds     the seeds of the rebuilt test sets (default: configs/generation.yaml's)
    --limit     predict only the first N units of each test set (scratch runs only)
    --tier      scratch or tracked, the run's tier tag, its predictions folder and the
                generations folder its rebuilt test sets come from
    --use_cpu   run on the CPU

MLFLOW_TRACKING_URI must be set, by ~/.claude/skills/exp/scripts/tracking-env.sh.

Example:
    PYTHONPATH=. .venv/bin/python \
        experiments/programmes/substitution-evaluation/substitute-quality-metrics/predict_test_sets.py --tier scratch
    PYTHONPATH=. .venv/bin/python \
        experiments/programmes/substitution-evaluation/substitute-quality-metrics/predict_test_sets.py \
        --tier tracked --datasets mapa --variants gemma3-12b-vllm qwen3-8b
"""

import json
import os
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path

import mlflow
import torch
from gliner import GLiNER

from analysis import (
    DATASETS,
    EXPERIMENT_DIR,
    SCORING,
    declared_variants,
    detector_config,
    generation_path,
    kept_labels,
    original_test_set_path,
    predictions_path,
    seeds,
)
# analysis puts the shared tools folder on the import path
from analysis_helpers import file_sha256, git_value, record_branch  # noqa: E402
from src.utils.evaluate import predict_sentences, save_sentences, score_sentences


# ======================================
# Constants
# ======================================


MLFLOW_EXPERIMENT = "anonipy-evaluation/substitute-quality-metrics"
# the libraries whose versions can move the scores
LOGGED_LIBRARIES = ["gliner", "transformers", "torch"]
# the round the originals' runs belong to; a rebuilt set's comes from its variant
ROUND = "R1"


# ======================================
# Helpers
# ======================================


def named_test_sets(dataset: str, tier: str, variants: list, run_seeds: list) -> list:
    """The (name, path, variant, seed) of each test set: the original, or each model's rebuilt set per seed."""
    if not variants:
        return [("original", original_test_set_path(dataset), None, None)]
    return [
        (f"{variant}-seed{seed}", generation_path("test_set", tier, dataset, variant, seed), variant, seed)
        for variant in variants
        for seed in run_seeds
    ]


# ======================================
# Main function
# ======================================


def get_args():
    parser = ArgumentParser(description="Predict each dataset's original or rebuilt test sets with the multilingual GLiNER")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS, help="the datasets")
    parser.add_argument("--variants", nargs="+", default=[], help="predict these models' rebuilt test sets")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="the seeds of the rebuilt test sets")
    parser.add_argument("--limit", type=int, default=None, help="predict only the first N units")
    parser.add_argument("--tier", choices=["scratch", "tracked"], required=True, help="the run's tier tag")
    parser.add_argument("--use_cpu", action="store_true", help="whether to use CPU (default is GPU)")
    return parser.parse_args()


def main(args):
    # a truncated tracked run would pass for a finished one
    if args.limit and args.tier == "tracked":
        raise ValueError(f"--limit {args.limit} is for scratch runs; a tracked run predicts every unit")

    undeclared = sorted(set(args.variants) - set(declared_variants()))
    if undeclared:
        raise ValueError(f"variants {undeclared} are not declared in variants.yaml")

    # every test set exists before the detector loads
    run_seeds = args.seeds or seeds()
    test_sets = {d: named_test_sets(d, args.tier, args.variants, run_seeds) for d in args.datasets}
    missing = [str(path) for named in test_sets.values() for _, path, _, _ in named if not path.exists()]
    if missing:
        raise FileNotFoundError(f"test sets missing: {missing}")

    # load the pinned detector on the device (GPU or CPU)
    detector = detector_config()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.use_cpu else "cpu")
    model = GLiNER.from_pretrained(detector["model"], revision=detector["revision"], load_tokenizer=True)
    model.to(device)

    # tag the parent run as launch.md asks
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    tags = {
        "tier": args.tier,
        "branch": record_branch(EXPERIMENT_DIR),
        "base_commit": git_value("rev-parse", "HEAD"),
        "type": "metric-validity",
        "round": ROUND,
        "model_type": "gliner",
        "model_version": detector["model"],
        "run_type": "sweep",
        "dirty_tree": str(bool(git_value("status", "--porcelain"))),
        "device": str(device),
    }
    params = {
        "model": detector["model"],
        "model_revision": detector["revision"],
        "threshold": detector["threshold"],
        "limit": args.limit,
        **{f"{library}_version": version(library) for library in LOGGED_LIBRARIES},
    }

    parent = "gliner-multi-rebuilt" if args.variants else "gliner-multi-originals"
    with mlflow.start_run(run_name=parent, tags=tags):
        mlflow.log_params(params)

        for dataset, named in test_sets.items():
            labels = kept_labels(dataset)
            for name, test_set_path, variant, seed in named:
                # a rebuilt set's run carries its variant and that variant's round
                run_tags = {**tags, "variant": variant, "round": declared_variants()[variant]["round"]} if variant else tags
                with mlflow.start_run(run_name=f"gliner-multi-{dataset}-{name}", nested=True, tags=run_tags):
                    with open(test_set_path, "r", encoding="utf8") as f:
                        test_set = json.load(f)[: args.limit]
                    sentences = predict_sentences(model, test_set, detector["threshold"], labels)

                    # save the predictions
                    path = predictions_path(args.tier, dataset, name)
                    save_sentences(sentences, path)

                    # log the exact scores and the lineage
                    mlflow.log_params({
                        **params,
                        "dataset": dataset,
                        "test_set": name,
                        "seed": seed,
                        "kept_labels": ",".join(labels) if labels else "all",
                        "test_set_sha256": file_sha256(Path(test_set_path)),
                        "units": len(sentences),
                    })
                    exact = score_sentences(sentences, SCORING)["exact"]
                    mlflow.log_metrics({f"exact_{metric}": value for metric, value in exact.items()})
                    mlflow.log_artifact(str(path), artifact_path="predictions")
                    print(f"[predict] {dataset} {name}: exact F1 {exact['f1']:.4f} over {len(sentences)} units")


if __name__ == "__main__":
    main(get_args())
