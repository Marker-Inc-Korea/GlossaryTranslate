#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-failure-mine-v2
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/glossaryrag-failure-mine-v2-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${MODEL_KEY:?Set MODEL_KEY to qwen3-30b-a3b or gemma4-31b}"

PYTHON="${PYTHON:-$PROJECT_DIR/.gpu-venv/bin/python}"
MODEL_CONFIG="$PROJECT_DIR/experiments/contextual_dora/models.json"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_plan_v2.json"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v2"
INPUT="$ROOT/mining/input.jsonl"
INPUT_MANIFEST="$ROOT/mining/manifest.json"
INPUT_AGGREGATE="$PROJECT_DIR/experiments/contextual_dora/failure_mining_input_v2.json"
RUN_DIR="$ROOT/mining/$MODEL_KEY"
PREDICTIONS="$RUN_DIR/base.predictions.jsonl"
PREDICTION_MANIFEST="$RUN_DIR/base.predictions.manifest.json"
LOCAL_CACHE="${LOCAL_CACHE:-/tmp/$USER/glossaryrag-failure-mine-v2-$SLURM_JOB_ID/huggingface}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Slurm did not allocate a GPU" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before the run" >&2
  exit 2
fi
for path in "$MODEL_CONFIG" "$PLAN" "$INPUT" "$INPUT_MANIFEST" "$INPUT_AGGREGATE"; do
  test -s "$path" || { echo "Missing failure-mining v2 input: $path" >&2; exit 2; }
done

"$PYTHON" - "$INPUT" "$INPUT_MANIFEST" "$INPUT_AGGREGATE" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

data = Path(sys.argv[1])
manifest = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
aggregate = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
digest = hashlib.sha256(data.read_bytes()).hexdigest()
assert digest == manifest["output"]["sha256"], (digest, manifest["output"]["sha256"])
assert digest == aggregate["ignored_outputs"]["input_sha256"]
assert manifest["schema_version"] == 2
assert manifest["selection_role"] == "base_failure_mining_only_never_training"
assert manifest["source_pair_coverage"]["minimum_documents"] == 30
assert manifest["pair_evidence"]["min_pair_documents"] == 5
assert manifest["pair_evidence"]["max_probe_documents_per_pair"] == 10
assert manifest["pair_evidence"]["one_representative_row_per_pair_document"] is True
assert manifest["pair_evidence"]["rows"] > 0
assert manifest["pair_evidence"]["rows"] == aggregate["pair_evidence"]["inference_rows"]
assert manifest["pair_evidence"]["eligible_pairs"] == aggregate["pair_evidence"]["eligible_pairs"]
print("FAILURE_MINING_V2_INPUT_PASS", manifest["pair_evidence"]["rows"])
PY

"$PYTHON" - <<'PY'
import torch

free_bytes, total_bytes = torch.cuda.mem_get_info()
free_gib = free_bytes / 1024**3
total_gib = total_bytes / 1024**3
print(
    "SLURM_GPU_MEMORY_PREFLIGHT",
    {"free_gib": round(free_gib, 2), "total_gib": round(total_gib, 2)},
    flush=True,
)
if total_gib < 90:
    raise SystemExit("the declared BF16 run requires an approximately 96 GiB GPU")
if free_gib < 88:
    raise SystemExit("less than 88 GiB is free on the Slurm-assigned GPU")
PY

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
  --batch-size 4 \
  --seed 17

echo "FAILURE_MINING_V2_BASE_PREDICTIONS=PASS MODEL_KEY=$MODEL_KEY"
