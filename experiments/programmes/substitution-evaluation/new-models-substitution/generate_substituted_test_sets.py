"""Generate substituted test sets with one model on one dataset, once per seed.

Loads one variant's model in vLLM once, then for each seed generates one
substitute per entity of the original test set, rebuilds the test set from
them, saves both, and logs the run's speed, weight size and failed replies to
MLflow, one nested run per seed.

The config names the experiment the runs belong to: it sits in that
experiment's configs/ folder, the variants come from the variants.yaml beside
it, and the runs go to the MLflow experiment named after its folder.

Args:
    --dataset   a dataset the config lists under `originals`
    --variant   a variant of the experiment's variants.yaml that has an entry in the config
    --config    the run map (default configs/baseline-model.yaml): `type` is the
                runs' MLflow type tag; `originals` holds each dataset's original
                test set, checked against the SHA256SUMS two folders above it in a
                tracked run; `paths` holds the output file templates; `generation`
                holds temperature, top_p, seeds and engine_kwargs, shared by every
                variant; `variants` holds each variant's model and the other
                arguments of vllm_engine (max_tokens, thinking_token_budget,
                chat_template_kwargs, and engine_kwargs, which win over the
                shared ones)
    --seeds     the run seeds (default: the config's seeds)
    --test_set  another test set in the same format (scratch runs only)
    --limit     generate only for the first N sentences (scratch runs only)
    --tier      scratch or tracked, the run's tier tag and its output folder

Runs on one GPU: set CUDA_VISIBLE_DEVICES to a free one.
MLFLOW_TRACKING_URI must be set, by ~/.claude/skills/exp/scripts/tracking-env.sh.

Example:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv-vllm/bin/python \
        experiments/programmes/substitution-evaluation/new-models-substitution/generate_substituted_test_sets.py \
        --dataset synthetic-pii --variant gemma3-12b-vllm --tier tracked
"""

import json
import os
import socket
import sys
import time
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path

import mlflow
import yaml
from huggingface_hub import snapshot_download

EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR.parents[2] / "tools"))

from analysis_helpers import REPO_DIR, copied_digests, file_sha256, git_value, record_branch  # noqa: E402

from src.utils.evaluate import save_sentences  # noqa: E402
from src.utils.helpers import rebuild_test_set  # noqa: E402
from src.utils.vllm_label_generator import generate_substitutes, generation_summary, vllm_engine  # noqa: E402


# ======================================
# Constants
# ======================================


MLFLOW_PROJECT = "anonipy-evaluation"
CONFIG_PATH = EXPERIMENT_DIR / "configs" / "baseline-model.yaml"
# the libraries whose versions can move the substitutes (D5)
LOGGED_LIBRARIES = ["vllm", "transformers", "torch"]
BYTES_PER_GIGABYTE = 1024**3


# ======================================
# Helpers
# ======================================


def config_experiment(config_path: Path) -> tuple:
    """The folder, MLflow experiment and variants file of the experiment a config belongs to."""
    experiment_dir = Path(config_path).resolve().parents[1]
    return experiment_dir, f"{MLFLOW_PROJECT}/{experiment_dir.name}", experiment_dir / "variants.yaml"


def model_weights(model: str) -> tuple:
    """The local snapshot revision of a model and the size of its weight files in GiB.

    vLLM fills the free GPU memory with its cache, so the weight files, not the
    GPU's peak use, tell models apart by the memory they need (D4).
    """
    # find the snapshot by its config: a repo may hold weight copies left undownloaded
    snapshot = Path(snapshot_download(model, local_files_only=True, allow_patterns=["config.json"]))
    size = sum(path.stat().st_size for path in snapshot.glob("*.safetensors"))
    return snapshot.name, size / BYTES_PER_GIGABYTE


# ======================================
# Main function
# ======================================


def get_args():
    parser = ArgumentParser(description="Generate substituted test sets with one model, once per seed")
    parser.add_argument("--dataset", type=str, required=True, help="a dataset of the config's originals")
    parser.add_argument("--variant", type=str, required=True, help="a variant of variants.yaml")
    parser.add_argument("--config", type=str, default=str(CONFIG_PATH), help="the run map")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="the run seeds")
    parser.add_argument("--test_set", type=str, default=None, help="another test set in the same format")
    parser.add_argument("--limit", type=int, default=None, help="generate only for the first N sentences")
    parser.add_argument("--tier", choices=["scratch", "tracked"], required=True, help="the run's tier tag")
    return parser.parse_args()


def main(args):
    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    with open(args.config, "r", encoding="utf8") as f:
        config = yaml.safe_load(f)
    experiment_dir, mlflow_experiment, variants_path = config_experiment(args.config)
    with open(variants_path, "r", encoding="utf8") as f:
        declared = yaml.safe_load(f)["variants"]
    if args.variant not in declared:
        raise ValueError(f"variant {args.variant} is not declared in {variants_path}")
    if args.variant not in config["variants"]:
        raise ValueError(f"variant {args.variant} has no settings in {args.config}")
    if args.dataset not in config["originals"]:
        raise ValueError(f"dataset {args.dataset} has no original test set in {args.config}")

    # a tracked run generates for every sentence of the listed original
    if args.tier == "tracked" and (args.limit or args.test_set):
        raise ValueError("--limit and --test_set are for scratch runs; a tracked run reads the whole listed original")

    # load the original test set
    original_path = REPO_DIR / config["originals"][args.dataset]
    test_set_path = Path(args.test_set or original_path)
    test_set_sha256 = file_sha256(test_set_path)
    if args.tier == "tracked":
        expected = copied_digests(original_path.parents[1]).get("/".join(original_path.parts[-2:]))
        if test_set_sha256 != expected:
            raise ValueError(f"{test_set_path} has SHA-256 {test_set_sha256}, its SHA256SUMS entry {expected}")
    with open(test_set_path, "r", encoding="utf8") as f:
        test_set = json.load(f)[: args.limit]
    if not any(example["ner"] for example in test_set):
        raise ValueError(f"no entity to substitute in {test_set_path} with --limit {args.limit}")

    # load the model in vLLM
    generation = config["generation"]
    variant = config["variants"][args.variant]
    # the shared engine arguments, under the variant's own
    settings = {**variant, "engine_kwargs": {**generation["engine_kwargs"], **variant.get("engine_kwargs", {})}}
    seeds = args.seeds or generation["seeds"]
    model_revision, weight_gigabytes = model_weights(settings["model"])
    engine = vllm_engine(temperature=generation["temperature"], top_p=generation["top_p"], **settings)

    # tag the parent run as launch.md asks
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(mlflow_experiment)
    tags = {
        "tier": args.tier,
        "branch": record_branch(experiment_dir),
        "base_commit": git_value("rev-parse", "HEAD"),
        "type": config["type"],
        "variant": args.variant,
        "round": declared[args.variant]["round"],
        "model_type": "llm",
        "model_version": settings["model"],
        "run_type": "sweep",
        "dirty_tree": str(bool(git_value("status", "--porcelain"))),
    }
    params = {
        "dataset": args.dataset,
        "model": settings["model"],
        "model_revision": model_revision,
        "weight_gigabytes": round(weight_gigabytes, 2),
        "temperature": generation["temperature"],
        "top_p": generation["top_p"],
        "variant_settings": json.dumps(settings, sort_keys=True),
        "test_set_sha256": test_set_sha256,
        "sentences": len(test_set),
        "limit": args.limit,
        # the speed rule compares models on the same GPU (D4)
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        **{f"{library}_version": version(library) for library in LOGGED_LIBRARIES},
    }

    with mlflow.start_run(run_name=f"generate-{args.variant}-{args.dataset}", tags=tags):
        mlflow.log_params(params)

        for seed in seeds:
            with mlflow.start_run(run_name=f"generate-{args.variant}-{args.dataset}-seed{seed}", nested=True, tags=tags):

                # generate the substitutes, timing the engine alone
                start = time.perf_counter()
                substitutes = generate_substitutes(test_set, engine, run_seed=seed)
                seconds = time.perf_counter() - start

                # rebuild and save the substituted test set
                fields = {"tier": args.tier, "dataset": args.dataset, "variant": args.variant, "seed": seed}
                substitutes_path, rebuilt_path = (
                    REPO_DIR / config["paths"][name].format(**fields) for name in ("substitutes", "test_set")
                )
                save_sentences(substitutes, substitutes_path)
                with open(rebuilt_path, "w", encoding="utf8") as f:
                    json.dump(rebuild_test_set(test_set, substitutes), f, indent=4, ensure_ascii=False)

                # log the speed, the failed replies and the outputs
                mlflow.log_params({**params, "seed": seed})
                mlflow.log_metrics({"seconds": seconds, **generation_summary(substitutes, seconds)})
                mlflow.log_artifact(str(substitutes_path), artifact_path="substitutes")
                mlflow.log_artifact(str(rebuilt_path), artifact_path="test_sets")


if __name__ == "__main__":
    main(get_args())
