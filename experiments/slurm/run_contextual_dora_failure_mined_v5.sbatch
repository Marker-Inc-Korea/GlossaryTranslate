#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-failure-dora-v5
#SBATCH --partition=batch
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/glossaryrag-failure-dora-v5-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${MODEL_KEY:?Set MODEL_KEY to qwen3-30b-a3b or gemma4-31b}"
: "${REQUIRED_GPU_UUID:?Set REQUIRED_GPU_UUID to the approved scheduler GPU}"

PYTHON="${PYTHON:-$PROJECT_DIR/.gpu-venv/bin/python}"
RUN_TAG="${RUN_TAG:-contextual-dora-failure-v5-tier256-$SLURM_JOB_ID}"
MODEL_CONFIG="$PROJECT_DIR/experiments/contextual_dora/models.json"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_contextual_pilot_plan_v5.json"
FIXED_TEST_CONFIG="$PROJECT_DIR/experiments/tokenizer_embedding/studies.json"
RESULT_ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v5-joint"
DATA_MANIFEST="$RESULT_ROOT/data/$MODEL_KEY/manifest.json"
DATA_PREFLIGHT="$RESULT_ROOT/data/$MODEL_KEY/preflight.json"
CANDIDATE_DIR="$RESULT_ROOT/candidates/$MODEL_KEY"
TIER="$CANDIDATE_DIR/tier-256.jsonl"
SFT_DIR="$RESULT_ROOT/sft/$MODEL_KEY"
SFT="$SFT_DIR/tier-256.jsonl"
SFT_MANIFEST="$SFT_DIR/tier-256.manifest.json"
TOKENIZATION_PREFLIGHT="$SFT_DIR/tier-256.tokenization.json"
VALIDATION_CONFIG="$SFT_DIR/validation/studies.json"
HELDOUT_CONFIG="$SFT_DIR/heldout/studies.json"
RUN_DIR="$RESULT_ROOT/runs/$MODEL_KEY/$RUN_TAG"
LOCAL_CACHE="${LOCAL_CACHE:-/tmp/$USER/glossaryrag-failure-dora-v5-$SLURM_JOB_ID/huggingface}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Slurm did not allocate a GPU" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before the run" >&2
  exit 2
fi
for path in "$MODEL_CONFIG" "$PLAN" "$FIXED_TEST_CONFIG" "$DATA_MANIFEST" \
  "$DATA_PREFLIGHT" "$TIER" "$SFT" "$SFT_MANIFEST" \
  "$TOKENIZATION_PREFLIGHT" "$VALIDATION_CONFIG" "$HELDOUT_CONFIG"; do
  test -s "$path" || { echo "Missing declared v5 input: $path" >&2; exit 2; }
done
test "$(wc -l < "$TIER")" -eq 256 || {
  echo "The v5 training tier must contain exactly 256 tokens" >&2
  exit 2
}

"$PYTHON" -m experiments.contextual_dora.check_failure_inputs \
  --data-manifest "$DATA_MANIFEST" \
  --data-preflight "$DATA_PREFLIGHT" \
  --tier "$TIER" \
  --sft "$SFT" \
  --sft-manifest "$SFT_MANIFEST" \
  --tokenization-preflight "$TOKENIZATION_PREFLIGHT" \
  --validation-config "$VALIDATION_CONFIG" \
  --heldout-config "$HELDOUT_CONFIG" \
  --expected-tier-size 256 \
  --expected-stage1-rows 302774 \
  --expected-stage2-rows 128106 \
  --expected-validation-rows 4500 \
  --expected-pilot-stage1-rows 8000 \
  --expected-min-stage1-contexts-per-token 20 \
  --expected-semantic-pairs 340 \
  --expected-min-pilot-contexts-per-pair 5

# Resolve Slurm's device-minor allocation without creating a CUDA context. NVML's
# display order differs from /dev/nvidia* order on this host, so nvidia-smi -i N
# is not a safe way to interpret CUDA_VISIBLE_DEVICES=N.
"$PYTHON" - "$CUDA_VISIBLE_DEVICES" "$REQUIRED_GPU_UUID" <<'PY'
import sys
from pathlib import Path

visible, required = sys.argv[1:]
parts = [value.strip() for value in visible.split(",") if value.strip()]
if len(parts) != 1:
    raise SystemExit(f"expected one Slurm device, got CUDA_VISIBLE_DEVICES={visible!r}")
assigned = parts[0]
if assigned.isdigit():
    by_minor = {}
    for path in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        fields = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                fields[key.strip()] = value.strip()
        by_minor[fields.get("Device Minor", "")] = fields.get("GPU UUID", "")
    assigned = by_minor.get(assigned, "")
if assigned.casefold() != required.casefold():
    raise SystemExit(
        "Slurm assigned an unapproved GPU; aborting before CUDA initialization"
    )
print("SLURM_GPU_UUID_PRECHECK", assigned, flush=True)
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
    raise SystemExit("torch sees a GPU other than the approved scheduler GPU")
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

nvidia-smi -i "$REQUIRED_GPU_UUID" \
  --query-gpu=uuid,name,memory.total,memory.free,driver_version --format=csv

for variant in base expanded_init; do
  "$PYTHON" experiments/contextual_dora/evaluate.py \
    --model-config "$MODEL_CONFIG" \
    --model-key "$MODEL_KEY" \
    --study-config "$VALIDATION_CONFIG" \
    --tier "$TIER" \
    --output "$RUN_DIR/validation-evaluation" \
    --variant "$variant" \
    --cache-dir "$HUGGINGFACE_HUB_CACHE" \
    --limit-key pilot_limit
done

"$PYTHON" experiments/contextual_dora/check_gate.py \
  --results "$RUN_DIR/validation-evaluation" \
  --stage pretrain \
  --max-term-drop-pp 35 \
  --max-chrf-drop 10 \
  --diagnostic-only \
  --output "$RUN_DIR/validation-evaluation/pretrain-diagnostic.json"

"$PYTHON" experiments/contextual_dora/train.py \
  --model-config "$MODEL_CONFIG" \
  --model-key "$MODEL_KEY" \
  --tier "$TIER" \
  --sft "$SFT" \
  --sft-manifest "$SFT_MANIFEST" \
  --output "$RUN_DIR/training" \
  --cache-dir "$HUGGINGFACE_HUB_CACHE" \
  --epochs 1 \
  --two-stage \
  --max-stage1-examples 8000 \
  --max-stage2-examples 2000 \
  --max-validation-examples 512 \
  --min-stage1-contexts-per-token 20 \
  --max-length 2048 \
  --gradient-accumulation 16 \
  --dora-rank 16 \
  --dora-alpha 32 \
  --dora-dropout 0.05 \
  --dora-learning-rate 0.00006 \
  --embedding-learning-rate 0.00003

"$PYTHON" experiments/contextual_dora/evaluate.py \
  --model-config "$MODEL_CONFIG" \
  --model-key "$MODEL_KEY" \
  --study-config "$VALIDATION_CONFIG" \
  --tier "$TIER" \
  --training-output "$RUN_DIR/training" \
  --output "$RUN_DIR/validation-evaluation" \
  --variant contextual_trained \
  --cache-dir "$HUGGINGFACE_HUB_CACHE" \
  --limit-key pilot_limit

"$PYTHON" experiments/contextual_dora/summarize.py \
  --results "$RUN_DIR/validation-evaluation" \
  --output "$RUN_DIR/validation-evaluation/summary.json"

"$PYTHON" experiments/contextual_dora/check_gate.py \
  --results "$RUN_DIR/validation-evaluation" \
  --stage posttrain \
  --max-term-drop-pp 10 \
  --max-chrf-drop 3 \
  --output "$RUN_DIR/validation-evaluation/posttrain-gate.json"

# Held-out and fixed tests remain closed unless the validation gate passes.
for study_name in heldout fixed-test; do
  if [[ "$study_name" == "heldout" ]]; then
    study_config="$HELDOUT_CONFIG"
  else
    study_config="$FIXED_TEST_CONFIG"
  fi
  for variant in base expanded_init contextual_trained; do
    training_args=()
    if [[ "$variant" == "contextual_trained" ]]; then
      training_args=(--training-output "$RUN_DIR/training")
    fi
    "$PYTHON" experiments/contextual_dora/evaluate.py \
      --model-config "$MODEL_CONFIG" \
      --model-key "$MODEL_KEY" \
      --study-config "$study_config" \
      --tier "$TIER" \
      "${training_args[@]}" \
      --output "$RUN_DIR/$study_name-evaluation" \
      --variant "$variant" \
      --cache-dir "$HUGGINGFACE_HUB_CACHE" \
      --limit-key pilot_limit
  done
  "$PYTHON" experiments/contextual_dora/summarize.py \
    --results "$RUN_DIR/$study_name-evaluation" \
    --output "$RUN_DIR/$study_name-evaluation/summary.json"
done

echo "CONTEXTUAL_DORA_FAILURE_MINED_V5_TIER256=PASS MODEL_KEY=$MODEL_KEY"
