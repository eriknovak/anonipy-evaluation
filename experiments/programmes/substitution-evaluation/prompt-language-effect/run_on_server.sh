#!/usr/bin/env bash
# Runs of prompt-language-effect on the lab server, on one GPU, one after another.
# GPU 5 is never used. MLflow is reached through the reverse tunnel the
# launching ssh opens on port 5050.
#
# Args:
#   $1  smoke: repeat the stored English-prompt substitutes of Gemma3-12B at
#       seed 0, failing when under 99% come out identical, then substitute 20
#       validation sentences of SSJ500k per prompt and model and predict two
#       sets, all scratch runs
#       tracked: generate every new variant at seeds 0, 1 and 2 on both test
#       sets, then predict every rebuilt set; a rerun skips the finished ones
#   $2  the pushed commit to check out from ~/code/anonipy-runs/prompt-language-effect.bundle
#
# Example, after copying the commit and this script to the server:
#   git bundle create /tmp/prompt-language-effect.bundle exp/prompt-language-effect
#   scp /tmp/prompt-language-effect.bundle ijs-black:code/anonipy-runs/
#   scp run_on_server.sh ijs-black:code/anonipy-runs/prompt-language-effect-run.sh
#   ssh -R 5050:localhost:5050 ijs-black bash ~/code/anonipy-runs/prompt-language-effect-run.sh smoke abc1234
set -euo pipefail
mode=$1
commit=$2
runs=~/code/anonipy-runs
main=~/code/anonipy-evaluation
snapshot=$runs/prompt-language-effect-$commit

# check out the snapshot beside the shared environments and data
if [ ! -d "$snapshot" ]; then
  git clone -q "$runs/prompt-language-effect.bundle" "$snapshot"
fi
git -C "$snapshot" checkout -q --detach "$commit"
[ -e "$snapshot/.venv-vllm" ] || ln -s $main/.venv-vllm "$snapshot/.venv-vllm"
[ -e "$snapshot/data/experiments" ] || ln -s $main/data/experiments "$snapshot/data/experiments"

# the prediction script imports a plotting package the shared environment
# lacks: it goes beside the snapshots, so that environment keeps its versions
plotting=$runs/prompt-language-effect-plotting
[ -d "$plotting" ] || uv pip install -q --python $main/.venv-vllm/bin/python --target "$plotting" --no-deps datachart==1.2.0 pypalettes
cd "$snapshot"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "[run] snapshot is dirty"; exit 1; }
export MLFLOW_TRACKING_URI=http://localhost:5050 PYTHONPATH=.:$plotting
programme=experiments/programmes/substitution-evaluation
config=$programme/prompt-language-effect/configs/ablation-prompt-language.yaml
generate="$programme/new-models-substitution/generate_substituted_test_sets.py --config $config"
predict="$programme/substitute-quality-metrics/predict_test_sets.py --config $config"

# the first GPU but 5 with under 4 GB in use: vLLM takes 95% of its 96 GB
gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1 != 5 && $2 < 4096 && gpu == "" {gpu = $1} END {print gpu}')
[ -n "$gpu" ] || { echo "[run] no free GPU"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu
echo "[run] $mode on GPU $gpu at $(git rev-parse --short HEAD)"

if [ "$mode" = smoke ]; then
  echo "[run] step 1/3 regenerate Synthetic PII at seed 0 with the English prompt"
  .venv-vllm/bin/python $generate --dataset synthetic-pii --variant gemma3-12b-english --seeds 0 --tier scratch
  .venv-vllm/bin/python - <<'EOF'
import json
def read(path):
    return {(r["sentence_index"], r["entity_index"]): r["generated_text"] for r in map(json.loads, open(path))}
stored = read("data/experiments/new-models-substitution/generations/tracked/synthetic-pii/gemma3-12b-vllm/seed0-substitutes.jsonl")
again = read("data/experiments/prompt-language-effect/generations/scratch/synthetic-pii/gemma3-12b-english/seed0-substitutes.jsonl")
same = sum(stored[key] == again.get(key) for key in stored)
print(f"[run] repeat check: {same} of {len(stored)} substitutes identical")
assert same >= 0.99 * len(stored), "the engine no longer repeats the stored substitutes"
EOF

  echo "[run] step 2/3 substitute 20 validation sentences of SSJ500k"
  for variant in gemma3-12b-english gemma3-12b-named gemma3-12b-native gemma3-12b-english-request gemma3-4b-native qwen3-8b-native olmo2-13b-native; do
    .venv-vllm/bin/python $generate --dataset ssj500k --variant $variant --seeds 0 --tier scratch \
      --test_set data/experiments/substitute-quality-metrics/final/ssj500k-validation/original.json --limit 20
  done

  echo "[run] step 3/3 predict the regenerated set and one rebuilt set"
  .venv-vllm/bin/python $predict --tier scratch --datasets synthetic-pii --variants gemma3-12b-english --seeds 0
  .venv-vllm/bin/python $predict --tier scratch --datasets ssj500k --variants gemma3-12b-native --seeds 0
elif [ "$mode" = tracked ]; then
  variants="gemma3-12b-named gemma3-12b-native gemma3-12b-english-request gemma3-4b-named gemma3-4b-native qwen3-8b-named qwen3-8b-native olmo2-13b-named olmo2-13b-native"
  steps=$(($(wc -w <<<"$variants") * 2 + 2))
  step=0
  for variant in $variants; do
    for dataset in synthetic-pii ssj500k; do
      step=$((step + 1))
      echo "[run] step $step/$steps generate $variant on $dataset"
      # seed 2 is the last one written
      [ ! -e data/experiments/prompt-language-effect/generations/tracked/$dataset/$variant/seed2-test-set.json ] || continue
      .venv-vllm/bin/python $generate --dataset $dataset --variant $variant --tier tracked
    done
  done
  for dataset in synthetic-pii ssj500k; do
    step=$((step + 1))
    echo "[run] step $step/$steps predict every rebuilt set of $dataset"
    .venv-vllm/bin/python $predict --tier tracked --datasets $dataset --variants $variants
  done
else
  echo "[run] unknown mode $mode, use smoke or tracked"
  exit 1
fi
echo "[run] done"
