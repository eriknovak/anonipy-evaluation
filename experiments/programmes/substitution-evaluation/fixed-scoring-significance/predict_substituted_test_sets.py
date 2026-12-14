"""Predict the entities of every test set of one dataset with the paper's GLiNER checkpoint.

Loads the evaluator once, then for each test set in configs/runs.yaml and each
label filter of its dataset, saves every sentence's gold and predicted entities
as JSON lines and logs both scorings to MLflow, one nested run per test set.
With --run_map it predicts the test sets another experiment's run map names
instead, and logs to that experiment.

Args:
    --dataset        synthetic-pii or conll2003, a dataset of configs/runs.yaml
    --run_map        another experiment's run map, configs/<name>.yaml in its folder: its
                     `paths` templates place each variant and seed's test set and predictions,
                     its `prediction` names each dataset's evaluator and label filters
                     (default: this experiment's configs/runs.yaml)
    --test_sets_dir  folder holding each test set as <id>.json, the ids of configs/runs.yaml
                     (default: the experiment's raw/<dataset>-test-sets; not with --run_map)
    --ids            only these test sets (default: every row of the dataset; with
                     --run_map, ids are <variant>-seed<seed>)
    --model_path     the GLiNER checkpoint (default: the dataset's evaluator in configs/runs.yaml)
    --threshold      the GLiNER prediction threshold (default 0.5)
    --limit          predict only the first N sentences of each test set (scratch runs only)
    --tier           scratch or tracked, the run's tier tag and its predictions folder
    --use_cpu        run on the CPU

MLFLOW_TRACKING_URI must be set, by ~/.claude/skills/exp/scripts/tracking-env.sh.

Example:
    PYTHONPATH=. .venv/bin/python \
        experiments/programmes/substitution-evaluation/fixed-scoring-significance/predict_substituted_test_sets.py \
        --dataset conll2003 --tier tracked
"""

import json
import os
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
from typing import List, Optional

import mlflow
import torch
import yaml
from gliner import GLiNER

from analysis import EXPERIMENT_DIR, REPO_DIR
# analysis puts the shared tools folder on the import path
from analysis_helpers import (  # noqa: E402
    PAPER_RAW_DIR,
    copied_digests,
    file_sha256,
    flat_scores,
    git_value,
    load_runs,
    predictions_path,
    record_branch,
)
from src.utils.evaluate import LABEL_FILTERS, predict_sentences, save_sentences
from src.utils.ner_evaluation import Scoring


# ======================================
# Constants
# ======================================


MLFLOW_PROJECT = "anonipy-evaluation"
SCORINGS: List[Scoring] = ["paper-scoring", "fixed-scoring"]
# the libraries whose versions can move the scores (D6)
LOGGED_LIBRARIES = ["gliner", "transformers", "torch"]


# ======================================
# Helpers
# ======================================


def copied_runs(dataset: str, tier: str, test_sets_dir: Optional[str]) -> list:
    """This experiment's test sets of one dataset, the rows of configs/runs.yaml.

    Returns:
        One dictionary per row: its run map fields, the test set path, the
        predictions path per label filter, its variant and round tags, and the
        key of the copied file's SHA-256 a tracked run must match.
    """
    folder = Path(test_sets_dir or PAPER_RAW_DIR / f"{dataset}-test-sets")
    return [
        {
            **run,
            "test_set_path": folder / f"{run['id']}.json",
            "predictions": {lf: predictions_path(dataset, lf, run["id"], tier) for lf in run["label_filters"]},
            # both scorings are logged; the fixed one is the variant under test
            "variant": "fixed-scoring",
            "round": "R1",
            "copied": f"{dataset}-test-sets/{run['id']}.json",
        }
        for run in load_runs()
        if run["dataset"] == dataset
    ]


def run_map_runs(run_map: Path, dataset: str, tier: str) -> list:
    """The test sets of one dataset another experiment's run map names, one per variant and seed.

    Args:
        run_map: The run map, configs/<name>.yaml in the experiment's folder.
        dataset: The dataset whose test sets to list.
        tier: The tier whose generated test sets to read and whose predictions folder to write.

    Returns:
        One dictionary per variant and seed, shaped as `copied_runs` returns them,
        its round read from the experiment's variants.yaml and no copied file.
    """
    config = yaml.safe_load(run_map.read_text(encoding="utf8"))
    variants = yaml.safe_load((run_map.resolve().parents[1] / "variants.yaml").read_text(encoding="utf8"))["variants"]
    spec, paths = config["prediction"][dataset], config["paths"]

    runs = []
    for variant in config["variants"]:
        for seed in config["generation"]["seeds"]:
            fields = {"tier": tier, "dataset": dataset, "variant": variant, "seed": seed}
            runs.append({
                "id": f"{variant}-seed{seed}",
                "dataset": dataset,
                "evaluator": spec["evaluator"],
                "label_filters": spec["label_filters"],
                "test_set_path": REPO_DIR / paths["test_set"].format(**fields),
                "predictions": {
                    lf: REPO_DIR / paths["predictions"].format(**fields, label_filter=lf) for lf in spec["label_filters"]
                },
                "variant": variant,
                "round": variants[variant]["round"],
                "copied": None,
            })
    return runs


# ======================================
# Main function
# ======================================


def get_args():
    parser = ArgumentParser(description="Predict every test set of one dataset with GLiNER")
    parser.add_argument("--dataset", choices=["synthetic-pii", "conll2003"], required=True, help="the dataset")
    parser.add_argument("--run_map", type=str, default=None, help="another experiment's run map")
    parser.add_argument("--test_sets_dir", type=str, default=None, help="folder holding <id>.json test sets")
    parser.add_argument("--ids", nargs="+", default=None, help="only these test set ids")
    parser.add_argument("--model_path", type=str, default=None, help="the GLiNER checkpoint")
    parser.add_argument("--threshold", type=float, default=0.5, help="threshold for the prediction")
    parser.add_argument("--limit", type=int, default=None, help="predict only the first N sentences")
    parser.add_argument("--tier", choices=["scratch", "tracked"], required=True, help="the run's tier tag")
    parser.add_argument("--use_cpu", action="store_true", help="whether to use CPU (default is GPU)")
    return parser.parse_args()


def main(args):
    if args.run_map and args.test_sets_dir:
        raise ValueError("--test_sets_dir is for configs/runs.yaml; a run map places its own test sets")

    # list the test sets and the experiment they belong to
    if args.run_map:
        experiment_dir = Path(args.run_map).resolve().parents[1]
        runs = run_map_runs(Path(args.run_map), args.dataset, args.tier)
    else:
        experiment_dir = EXPERIMENT_DIR
        runs = copied_runs(args.dataset, args.tier, args.test_sets_dir)
    if args.ids:
        unknown = set(args.ids) - {run["id"] for run in runs}
        if unknown:
            raise ValueError(f"ids not in the run map for {args.dataset}: {sorted(unknown)}")
        runs = [run for run in runs if run["id"] in args.ids]

    # a truncated tracked run would pass for a finished one
    if args.limit and args.tier == "tracked":
        raise ValueError(f"--limit {args.limit} is for scratch runs; a tracked run predicts every sentence")

    missing = [str(run["test_set_path"]) for run in runs if not run["test_set_path"].exists()]
    if missing:
        raise FileNotFoundError(f"test sets missing: {missing}")

    # load the model on the device (GPU or CPU)
    model_path = args.model_path or str(REPO_DIR / runs[0]["evaluator"])
    device = torch.device("cuda" if torch.cuda.is_available() and not args.use_cpu else "cpu")
    model = GLiNER.from_pretrained(model_path, load_tokenizer=True)
    model.to(device)

    # tag the parent run as launch.md asks
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(f"{MLFLOW_PROJECT}/{experiment_dir.name}")
    tags = {
        "tier": args.tier,
        "branch": record_branch(experiment_dir),
        "base_commit": git_value("rev-parse", "HEAD"),
        "type": "baseline",
        # the parent run carries the variant and round its test sets share
        **{key: runs[0][key] for key in ("variant", "round") if len({run[key] for run in runs}) == 1},
        "model_type": "gliner",
        "model_version": Path(model_path).name,
        "run_type": "sweep",
        "dirty_tree": str(bool(git_value("status", "--porcelain"))),
        "device": str(device),
    }
    params = {
        "dataset": args.dataset,
        "model_path": model_path,
        "threshold": args.threshold,
        "limit": args.limit,
        "label_filters": ",".join(runs[0]["label_filters"]),
        **{f"{library}_version": version(library) for library in LOGGED_LIBRARIES},
    }
    digests = copied_digests(PAPER_RAW_DIR)

    with mlflow.start_run(run_name=f"gliner-{args.dataset}", tags=tags):
        mlflow.log_params(params)

        for run in runs:
            test_set_path = run["test_set_path"]
            test_set_sha256 = file_sha256(test_set_path)

            # a tracked run reads a copied test set exactly as copied
            copied = digests.get(run["copied"])
            if args.tier == "tracked" and run["copied"] and test_set_sha256 != copied:
                raise ValueError(f"{test_set_path} has SHA-256 {test_set_sha256}, the copied file {copied}")

            with open(test_set_path, "r", encoding="utf8") as f:
                test_set = json.load(f)[: args.limit]

            run_tags = {**tags, "variant": run["variant"], "round": run["round"]}
            for label_filter in run["label_filters"]:
                with mlflow.start_run(run_name=f"gliner-{run['id']}-{label_filter}", nested=True, tags=run_tags):
                    sentences = predict_sentences(model, test_set, args.threshold, LABEL_FILTERS[label_filter])

                    # save the predictions
                    path = run["predictions"][label_filter]
                    save_sentences(sentences, path)

                    # log the scores of both scorings and the lineage
                    mlflow.log_params({
                        **params,
                        "id": run["id"],
                        "label_filter": label_filter,
                        "test_set_sha256": test_set_sha256,
                        "sentences": len(sentences),
                    })
                    for scoring in SCORINGS:
                        scores = flat_scores(sentences, scoring)
                        mlflow.log_metrics({f"{scoring}/{name}": value for name, value in scores.items()})
                    mlflow.log_artifact(str(path), artifact_path="predictions")
                    mlflow.log_artifact(str(test_set_path), artifact_path="test_sets")


if __name__ == "__main__":
    main(get_args())
