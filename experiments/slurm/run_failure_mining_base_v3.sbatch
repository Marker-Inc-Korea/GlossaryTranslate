#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-failure-mine-v3
#SBATCH --partition=batch
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/glossaryrag-failure-mine-v3-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${MODEL_KEY:?Set MODEL_KEY to qwen3-30b-a3b or gemma4-31b}"
: "${REQUIRED_GPU_UUID:?Set REQUIRED_GPU_UUID to the scheduler GPU that is safe to use}"

PYTHON="${PYTHON:-$PROJECT_DIR/.gpu-venv/bin/python}"
MODEL_CONFIG="$PROJECT_DIR/experiments/contextual_dora/models.json"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_plan_v3.json"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v3"
INPUT="$ROOT/mining/input.jsonl"
INPUT_MANIFEST="$ROOT/mining/manifest.json"
INPUT_AGGREGATE="$PROJECT_DIR/experiments/contextual_dora/failure_mining_input_v3.json"
RUN_DIR="$ROOT/mining/$MODEL_KEY"
PREDICTIONS="$RUN_DIR/base.predictions.jsonl"
PREDICTION_MANIFEST="$RUN_DIR/base.predictions.manifest.json"
LOCAL_CACHE="${LOCAL_CACHE:-/tmp/$USER/glossaryrag-failure-mine-v3-$SLURM_JOB_ID/huggingface}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Slurm did not allocate a GPU" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before the run" >&2
  exit 2
fi
for path in "$MODEL_CONFIG" "$PLAN" "$INPUT" "$INPUT_MANIFEST" "$INPUT_AGGREGATE"; do
  test -s "$path" || { echo "Missing failure-mining v3 input: $path" >&2; exit 2; }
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
assert digest == manifest["outputs"]["input"]["sha256"]
assert digest == aggregate["ignored_outputs"]["input_sha256"]
assert manifest["selection_role"] == "base_failure_mining_only_never_training"
assert manifest["semantic_difficulty_used"] is False
assert manifest["coverage_filter"]["minimum_reference_documents"] == 75
assert manifest["coverage_filter"]["eligible_pairs"] == 1385
assert manifest["probes"]["required_documents_per_pair"] == 10
assert manifest["probes"]["pair_document_probes"] == 13850
assert manifest["probes"]["rows"] == 13825
assert manifest["probes"]["documents"] == 4874
print("FAILURE_MINING_V3_INPUT_PASS", manifest["probes"]["rows"])
PY

"$PYTHON" - "$REQUIRED_GPU_UUID" <<'PY'
import sys
import torch

required_uuid = sys.argv[1].removeprefix("GPU-").casefold()
properties = torch.cuda.get_device_properties(0)
assigned_uuid = str(properties.uuid).removeprefix("GPU-").casefold()
free_bytes, total_bytes = torch.cuda.mem_get_info()
free_gib = free_bytes / 1024**3
total_gib = total_bytes / 1024**3
print(
    "SLURM_GPU_PREFLIGHT",
    {
        "name": properties.name,
        "uuid": f"GPU-{assigned_uuid}",
        "free_gib": round(free_gib, 2),
        "total_gib": round(total_gib, 2),
    },
    flush=True,
)
if assigned_uuid != required_uuid:
    raise SystemExit(
        f"assigned GPU GPU-{assigned_uuid} is not required GPU GPU-{required_uuid}"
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

echo "FAILURE_MINING_V3_BASE_PREDICTIONS=PASS MODEL_KEY=$MODEL_KEY"
