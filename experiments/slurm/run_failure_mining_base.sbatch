#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-failure-mine
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/glossaryrag-failure-mine-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${MODEL_KEY:?Set MODEL_KEY to qwen3-30b-a3b or gemma4-31b}"

PYTHON="${PYTHON:-$PROJECT_DIR/.gpu-venv/bin/python}"
MODEL_CONFIG="$PROJECT_DIR/experiments/contextual_dora/models.json"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_plan.json"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined"
INPUT="$ROOT/mining/input.jsonl"
INPUT_MANIFEST="$ROOT/mining/manifest.json"
RUN_DIR="$ROOT/mining/$MODEL_KEY"
PREDICTIONS="$RUN_DIR/base.predictions.jsonl"
PREDICTION_MANIFEST="$RUN_DIR/base.predictions.manifest.json"
LOCAL_CACHE="${LOCAL_CACHE:-/tmp/$USER/glossaryrag-failure-mine-$SLURM_JOB_ID/huggingface}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Slurm did not allocate a GPU" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before the run" >&2
  exit 2
fi
for path in "$MODEL_CONFIG" "$PLAN" "$INPUT" "$INPUT_MANIFEST"; do
  test -s "$path" || { echo "Missing failure-mining input: $path" >&2; exit 2; }
done

"$PYTHON" - "$INPUT" "$INPUT_MANIFEST" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

data = Path(sys.argv[1])
manifest = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
digest = hashlib.sha256(data.read_bytes()).hexdigest()
assert digest == manifest["output"]["sha256"], (digest, manifest["output"]["sha256"])
assert manifest["selection_role"] == "base_failure_mining_only_never_training"
assert manifest["pair_evidence"]["min_pair_documents"] == 3
assert manifest["pair_evidence"]["rows"] > 0
print("FAILURE_MINING_INPUT_PASS", manifest["pair_evidence"]["rows"])
PY

GPU_MEMORY_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)"
if (( GPU_MEMORY_MIB < 90000 )); then
  echo "The declared BF16 mining run requires an approximately 96 GiB GPU" >&2
  exit 2
fi

export HF_HOME="$LOCAL_CACHE"
export HUGGINGFACE_HUB_CACHE="$LOCAL_CACHE/hub"
export HF_TOKEN_PATH="$LOCAL_CACHE/token"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
mkdir -p "$RUN_DIR" "$LOCAL_CACHE" "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$PYTHON" -m experiments.contextual_dora.predict_base_failures \
  --model-config "$MODEL_CONFIG" \
  --model-key "$MODEL_KEY" \
  --plan "$PLAN" \
  --input "$INPUT" \
  --output "$PREDICTIONS" \
  --manifest "$PREDICTION_MANIFEST" \
  --cache-dir "$HUGGINGFACE_HUB_CACHE" \
  --max-new-tokens 512 \
  --max-context-tokens 32768 \
  --seed 17

echo "FAILURE_MINING_BASE_PREDICTIONS=PASS MODEL_KEY=$MODEL_KEY"
