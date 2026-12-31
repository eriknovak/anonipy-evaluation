#!/usr/bin/env bash
# Runs of prompt-language-paper-models on the lab server, on one GPU, one after
# another. GPU 5 is never used. MLflow is reached through the reverse tunnel the
# launching ssh opens on port 5050.
#
# Args:
#   $1  download: fetch the weights of the 16 models into the model cache
#       smoke: each model answers 20 validation sentences of SSJ500k under both
#       prompts, and two rebuilt sets are predicted, all scratch runs
#       tracked: generate every variant at seeds 0, 1 and 2 on both test sets,
#       then predict every rebuilt set; a rerun skips the finished ones
#   $2  the pushed commit to check out from ~/code/anonipy-runs/prompt-language-paper-models.bundle
#
# Example, after copying the commit and this script to the server:
#   git bundle create /tmp/prompt-language-paper-models.bundle exp/prompt-language-paper-models
#   scp /tmp/prompt-language-paper-models.bundle ijs-black:code/anonipy-runs/
#   scp run_on_server.sh ijs-black:code/anonipy-runs/prompt-language-paper-models-run.sh
#   ssh -R 5050:localhost:5050 ijs-black bash code/anonipy-runs/prompt-language-paper-models-run.sh smoke abc1234
set -euo pipefail
mode=$1
commit=$2
slug=prompt-language-paper-models
runs=~/code/anonipy-runs
main=~/code/anonipy-evaluation
snapshot=$runs/$slug-$commit

# check out the snapshot beside the shared environments and data
if [ ! -d "$snapshot" ]; then
  git clone -q "$runs/$slug.bundle" "$snapshot"
fi
git -C "$snapshot" checkout -q --detach "$commit"
[ -e "$snapshot/.venv-vllm" ] || ln -s $main/.venv-vllm "$snapshot/.venv-vllm"
[ -e "$snapshot/data/experiments" ] || ln -s $main/data/experiments "$snapshot/data/experiments"
cd "$snapshot"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "[run] snapshot is dirty"; exit 1; }

# the prediction script imports a plotting package the shared environment lacks
plotting=$runs/prompt-language-effect-plotting
[ -d "$plotting" ] || uv pip install -q --python $main/.venv-vllm/bin/python --target "$plotting" --no-deps datachart==1.2.0 pypalettes
export MLFLOW_TRACKING_URI=http://localhost:5050 PYTHONPATH=.:$plotting
python=.venv-vllm/bin/python
programme=experiments/programmes/substitution-evaluation
config=$programme/$slug/configs/ablation-translated-prompt.yaml
generate="$programme/new-models-substitution/generate_substituted_test_sets.py --config $config"
predict="$programme/substitute-quality-metrics/predict_test_sets.py --config $config"
variants=$($python -c "import yaml; print(*yaml.safe_load(open('$config'))['variants'])")

if [ "$mode" = download ]; then
  # fetch one copy of the weights: the safetensors files, or the older .bin ones
  $python - "$config" <<'EOF'
import sys
import yaml
from huggingface_hub import list_repo_files, snapshot_download
models = list(dict.fromkeys(v["model"] for v in yaml.safe_load(open(sys.argv[1]))["variants"].values()))
for step, model in enumerate(models, start=1):
    print(f"[run] step {step}/{len(models)} download {model}", flush=True)
    has_safetensors = any(name.endswith(".safetensors") for name in list_repo_files(model))
    weights = "*.safetensors" if has_safetensors else "pytorch_model*.bin"
    snapshot_download(
        model,
        allow_patterns=["*.json", weights, "*.jinja", "*.model", "*.txt"],
        ignore_patterns=["original/*", "consolidated*"],
    )
EOF
  echo "[run] done"
  exit 0
fi

# the first GPU but 5 with under 4 GB in use: vLLM takes 95% of its 96 GB
gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1 != 5 && $2 < 4096 && gpu == "" {gpu = $1} END {print gpu}')
[ -n "$gpu" ] || { echo "[run] no free GPU"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu
echo "[run] $mode on GPU $gpu at $(git rev-parse --short HEAD)"

step=0
if [ "$mode" = smoke ]; then
  steps=$(($(wc -w <<<"$variants") + 1))
  for variant in $variants; do
    step=$((step + 1))
    echo "[run] step $step/$steps answer 20 validation sentences with $variant"
    $python $generate --dataset ssj500k --variant $variant --seeds 0 --tier scratch \
      --test_set data/experiments/substitute-quality-metrics/final/ssj500k-validation/original.json --limit 20
  done
  # an answer without reasoning, or one cut off, means the reasoning limit does not work (D4)
  $python - data/experiments/$slug/generations/scratch/ssj500k/deepseek-r1-8b-{named,native}/seed0-substitutes.jsonl <<'EOF'
import json
import sys
for path in sys.argv[1:]:
    records = [json.loads(line) for line in open(path, encoding="utf8")]
    silent = sum(not (record.get("reasoning") or "").strip() for record in records)
    cut_off = sum(bool(record.get("cut_off")) for record in records)
    print(f"[run] {path}: {len(records)} answers, {silent} without reasoning, {cut_off} cut off")
    if silent > len(records) / 2 or cut_off > len(records) / 2:
        raise SystemExit("[run] DeepSeek-R1 does not reason within its limit")
EOF
  echo "[run] step $steps/$steps predict two rebuilt sets"
  $python $predict --tier scratch --datasets ssj500k --variants llama3-8b-named deepseek-r1-8b-native --seeds 0
elif [ "$mode" = tracked ]; then
  steps=$(($(wc -w <<<"$variants") * 2 + 2))
  for variant in $variants; do
    for dataset in synthetic-pii ssj500k; do
      step=$((step + 1))
      echo "[run] step $step/$steps generate $variant on $dataset"
      # seed 2 is the last one written
      [ ! -e data/experiments/$slug/generations/tracked/$dataset/$variant/seed2-test-set.json ] || continue
      $python $generate --dataset $dataset --variant $variant --tier tracked
    done
  done
  for dataset in synthetic-pii ssj500k; do
    step=$((step + 1))
    echo "[run] step $step/$steps predict every rebuilt set of $dataset"
    $python $predict --tier tracked --datasets $dataset --variants $variants
  done
else
  echo "[run] unknown mode $mode, use download, smoke or tracked"
  exit 1
fi
echo "[run] done"
