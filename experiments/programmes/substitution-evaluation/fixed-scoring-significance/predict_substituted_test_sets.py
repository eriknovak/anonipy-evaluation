"""Predict the entities of every test set of one dataset with the paper's GLiNER checkpoint.

Loads the evaluator once, then for each test set in configs/runs.yaml and each
label filter of its dataset, saves every sentence's gold and predicted entities
as JSON lines and logs both scorings to MLflow, one nested run per test set.

Args:
    --dataset        synthetic-pii or conll2003, a dataset of configs/runs.yaml
    --test_sets_dir  folder holding each test set as <id>.json, the ids of configs/runs.yaml
                     (default: the experiment's raw/<dataset>-test-sets)
    --ids            only these test sets (default: every row of the dataset)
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

import hashlib
import json
import os
import re
import subprocess
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
from typing import List

import mlflow
import torch
from gliner import GLiNER

from analysis import EXPERIMENT_DIR, RAW_DIR, REPO_DIR, flat_scores, load_runs, predictions_path
from src.utils.evaluate import LABEL_FILTERS, predict_sentences, save_sentences
from src.utils.ner_evaluation import Scoring


# ======================================
# Constants
# ======================================


MLFLOW_EXPERIMENT = "anonipy-evaluation/fixed-scoring-significance"
SCORINGS: List[Scoring] = ["paper-scoring", "fixed-scoring"]
# the libraries whose versions can move the scores (D6)
LOGGED_LIBRARIES = ["gliner", "transformers", "torch"]


# ======================================
# Helpers
# ======================================


def git_value(*args: str) -> str:
    """The output of a git command run in the repository."""
    return subprocess.run(["git", *args], cwd=REPO_DIR, capture_output=True, text=True, check=True).stdout.strip()


def file_sha256(path: Path) -> str:
    """The SHA-256 digest of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_branch() -> str:
    """The experiment's branch, from its record; a snapshot checkout is detached."""
    match = re.search(r"^branch: (\S+)$", (EXPERIMENT_DIR / "README.md").read_text(encoding="utf8"), re.MULTILINE)
    if not match:
        raise ValueError(f"no branch: line in {EXPERIMENT_DIR / 'README.md'}")
    return match.group(1)


def copied_digests() -> dict:
    """The SHA-256 of each test set as copied from the first author, keyed by <dataset>-test-sets/<id>.json."""
    digests = {}
    for line in (RAW_DIR / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, path = line.split(maxsplit=1)
        digests["/".join(Path(path).parts[-2:])] = digest
    return digests


# ======================================
# Main function
# ======================================


def get_args():
    parser = ArgumentParser(description="Predict every test set of one dataset with GLiNER")
    parser.add_argument("--dataset", choices=["synthetic-pii", "conll2003"], required=True, help="the dataset")
    parser.add_argument("--test_sets_dir", type=str, default=None, help="folder holding <id>.json test sets")
    parser.add_argument("--ids", nargs="+", default=None, help="only these test set ids")
    parser.add_argument("--model_path", type=str, default=None, help="the GLiNER checkpoint")
    parser.add_argument("--threshold", type=float, default=0.5, help="threshold for the prediction")
    parser.add_argument("--limit", type=int, default=None, help="predict only the first N sentences")
    parser.add_argument("--tier", choices=["scratch", "tracked"], required=True, help="the run's tier tag")
    parser.add_argument("--use_cpu", action="store_true", help="whether to use CPU (default is GPU)")
    return parser.parse_args()


def main(args):
    runs = [run for run in load_runs() if run["dataset"] == args.dataset]
    if args.ids:
        unknown = set(args.ids) - {run["id"] for run in runs}
        if unknown:
            raise ValueError(f"ids not in configs/runs.yaml for {args.dataset}: {sorted(unknown)}")
        runs = [run for run in runs if run["id"] in args.ids]

    # a truncated tracked run would pass for a finished one
    if args.limit and args.tier == "tracked":
        raise ValueError(f"--limit {args.limit} is for scratch runs; a tracked run predicts every sentence")

    test_sets_dir = Path(args.test_sets_dir or RAW_DIR / f"{args.dataset}-test-sets")
    missing = [run["id"] for run in runs if not (test_sets_dir / f"{run['id']}.json").exists()]
    if missing:
        raise FileNotFoundError(f"test sets missing in {test_sets_dir}: {missing}")

    # load the model on the device (GPU or CPU)
    model_path = args.model_path or str(REPO_DIR / runs[0]["evaluator"])
    device = torch.device("cuda" if torch.cuda.is_available() and not args.use_cpu else "cpu")
    model = GLiNER.from_pretrained(model_path, load_tokenizer=True)
    model.to(device)

    # tag the parent run as launch.md asks
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    tags = {
        "tier": args.tier,
        "branch": record_branch(),
        "base_commit": git_value("rev-parse", "HEAD"),
        "type": "baseline",
        # both scorings are logged; the fixed one is the variant under test
        "variant": "fixed-scoring",
        "round": "R1",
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
    digests = copied_digests()

    with mlflow.start_run(run_name=f"gliner-{args.dataset}", tags=tags):
        mlflow.log_params(params)

        for run in runs:
            test_set_path = test_sets_dir / f"{run['id']}.json"
            test_set_sha256 = file_sha256(test_set_path)

            # a tracked run reads the test sets exactly as copied
            copied = digests.get(f"{args.dataset}-test-sets/{run['id']}.json")
            if args.tier == "tracked" and test_set_sha256 != copied:
                raise ValueError(f"{test_set_path} has SHA-256 {test_set_sha256}, the copied file {copied}")

            with open(test_set_path, "r", encoding="utf8") as f:
                test_set = json.load(f)[: args.limit]

            for label_filter in run["label_filters"]:
                with mlflow.start_run(run_name=f"gliner-{run['id']}-{label_filter}", nested=True, tags=tags):
                    sentences = predict_sentences(model, test_set, args.threshold, LABEL_FILTERS[label_filter])

                    # save the predictions
                    path = predictions_path(args.dataset, label_filter, run["id"], args.tier)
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
