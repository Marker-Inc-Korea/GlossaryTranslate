#!/usr/bin/env bash

set -euo pipefail

MODEL_KEY="${1:?Pass qwen4-35b-a3b, gemma4-31b, or gemma4-31b-2gpu}"
PHASE="${2:?Pass stage1 or stage2}"
: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${CACHE_ROOT:?Set CACHE_ROOT to the shared Hugging Face cache root}"
: "${CHAIN_ID:?Set the immutable ordered-run chain ID}"

case "$MODEL_KEY" in
  qwen4-35b-a3b) EXPECTED_GPUS=2; DATA_KEY=qwen4-35b-a3b ;;
  gemma4-31b) EXPECTED_GPUS=1; DATA_KEY=gemma4-31b ;;
  gemma4-31b-2gpu) EXPECTED_GPUS=2; DATA_KEY=gemma4-31b ;;
  *) echo "Unsupported v7 model key: $MODEL_KEY" >&2; exit 2 ;;
esac
case "$PHASE" in
  stage1|stage2) ;;
  *) echo "Unsupported ordered training phase: $PHASE" >&2; exit 2 ;;
esac
[[ "$CHAIN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || {
  echo "CHAIN_ID contains unsupported characters" >&2
  exit 2
}

PYTHON="${PYTHON:-$PROJECT_DIR/.gpu-venv/bin/python}"
MODEL_CONFIG="$PROJECT_DIR/experiments/contextual_dora/models.json"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_ordered_training_plan_v21.json"
BPE_PREFLIGHT="$PROJECT_DIR/experiments/contextual_dora/failure_mined_bpe_merge_preflight_v13.json"
INPUT_RESULT="$PROJECT_DIR/experiments/contextual_dora/failure_mined_exact_input_result_v7.json"
FIXED_TEST_CONFIG="$PROJECT_DIR/experiments/tokenizer_embedding/studies.json"
SOURCE_ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v6"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v7-exact"
SELECTION="$SOURCE_ROOT/selection/shared-500-pairs.jsonl"
TIER="$ROOT/candidates/$DATA_KEY/exact-missing.jsonl"
SFT_DIR="$ROOT/sft/$DATA_KEY"
SFT="$SFT_DIR/exact-missing.jsonl"
SFT_MANIFEST="$SFT_DIR/exact-missing.manifest.json"
TOKENIZATION_PREFLIGHT="$SFT_DIR/exact-missing.tokenization.json"
VALIDATION_CONFIG="$SFT_DIR/validation/studies.json"
HELDOUT_CONFIG="$SFT_DIR/heldout/studies.json"
DATA_MANIFEST="$SOURCE_ROOT/data/$DATA_KEY/manifest.json"
DATA_PREFLIGHT="$SOURCE_ROOT/data/$DATA_KEY/preflight.json"
TIER_SIZE="$(wc -l < "$TIER")"
CHAIN_ROOT="$ROOT/ordered-full/$CHAIN_ID"
RUN_DIR="$CHAIN_ROOT/$MODEL_KEY/$PHASE"
TRAINING_OUTPUT="$RUN_DIR/training"
STAGE1_OUTPUT="$CHAIN_ROOT/$MODEL_KEY/stage1/training"
VALIDATION_EXAMPLES=512

if [[ -z "${SLURM_JOB_ID:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "The ordered v7 phase requires a Slurm GPU allocation" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before training" >&2
  exit 2
fi
for path in "$MODEL_CONFIG" "$PLAN" "$BPE_PREFLIGHT" "$INPUT_RESULT" "$FIXED_TEST_CONFIG" \
  "$SELECTION" "$TIER" "$SFT" "$SFT_MANIFEST" "$TOKENIZATION_PREFLIGHT" \
  "$VALIDATION_CONFIG" "$HELDOUT_CONFIG" "$DATA_MANIFEST" "$DATA_PREFLIGHT"; do
  test -s "$path" || { echo "Missing declared v7 training input: $path" >&2; exit 2; }
done
test ! -e "$RUN_DIR" || { echo "Refusing to overwrite ordered v7 run: $RUN_DIR" >&2; exit 2; }
if [[ "$PHASE" == "stage2" ]]; then
  test -s "$STAGE1_OUTPUT/run_manifest.json" || {
    echo "Missing completed stage-1 manifest: $STAGE1_OUTPUT" >&2
    exit 2
  }
fi

"$PYTHON" -m experiments.contextual_dora.check_failure_inputs \
  --data-manifest "$DATA_MANIFEST" \
  --data-preflight "$DATA_PREFLIGHT" \
  --tier "$TIER" \
  --sft "$SFT" \
  --sft-manifest "$SFT_MANIFEST" \
  --tokenization-preflight "$TOKENIZATION_PREFLIGHT" \
  --validation-config "$VALIDATION_CONFIG" \
  --heldout-config "$HELDOUT_CONFIG" \
  --expected-tier-size "$TIER_SIZE" \
  --expected-stage1-rows 302774 \
  --expected-stage2-rows 128106 \
  --expected-validation-rows 4500 \
  --expected-pilot-stage1-rows 50000 \
  --expected-min-stage1-contexts-per-token 20 \
  --expected-semantic-pairs 500 \
  --expected-min-pilot-contexts-per-pair 20

export HF_HOME="$CACHE_ROOT"
export HUGGINGFACE_HUB_CACHE="$CACHE_ROOT/hub"
export HF_TOKEN_PATH="${TMPDIR:-/tmp}/$USER/glossaryrag-hf-token-$SLURM_JOB_ID"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
mkdir -p "$RUN_DIR" "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

"$PYTHON" - "$EXPECTED_GPUS" "${GPU_FREE_MEMORY_WAIT_SECONDS:-43200}" \
  "${GPU_MIN_FREE_GIB:-80}" "${GPU_CLEAN_STREAK_CHECKS:-5}" \
  "${GPU_MAX_FOREIGN_COMPUTE_PROCESSES:-1}" <<'PY'
import os
import subprocess
import time
import sys
import torch

expected = int(sys.argv[1])
wait_seconds = int(sys.argv[2])
minimum_free_gib = float(sys.argv[3])
required_clean_checks = int(sys.argv[4])
maximum_foreign_processes = int(sys.argv[5])
if required_clean_checks < 1:
    raise SystemExit("GPU_CLEAN_STREAK_CHECKS must be positive")
if maximum_foreign_processes < 0:
    raise SystemExit("GPU_MAX_FOREIGN_COMPUTE_PROCESSES must be non-negative")
if torch.cuda.device_count() != expected:
    raise SystemExit(f"expected {expected} Slurm GPU(s), found {torch.cuda.device_count()}")
assigned_uuids = {
    str(torch.cuda.get_device_properties(index).uuid).removeprefix("GPU-").lower()
    for index in range(expected)
}


def foreign_compute_process_count():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = set()
    for raw_line in output.splitlines():
        if not raw_line.strip():
            continue
        gpu_uuid, raw_pid = (part.strip() for part in raw_line.split(",", 1))
        normalized_uuid = gpu_uuid.removeprefix("GPU-").lower()
        pid = int(raw_pid)
        if normalized_uuid in assigned_uuids and pid != os.getpid():
            foreign.add((normalized_uuid, pid))
    return len(foreign)


deadline = time.monotonic() + wait_seconds
clean_streak = 0
while True:
    ready = True
    for index in range(expected):
        properties = torch.cuda.get_device_properties(index)
        with torch.cuda.device(index):
            free_bytes, total_bytes = torch.cuda.mem_get_info()
        free_gib = free_bytes / 1024**3
        total_gib = total_bytes / 1024**3
        print("SLURM_GPU", index, properties.name, properties.uuid, free_gib, flush=True)
        if total_gib < 90:
            raise SystemExit("assigned GPU is not an RTX PRO 6000 class device")
        ready = ready and free_gib >= minimum_free_gib
    foreign_count = foreign_compute_process_count()
    if ready and foreign_count <= maximum_foreign_processes:
        clean_streak += 1
    else:
        clean_streak = 0
    print(
        "SLURM_GPU_CLEAN_STREAK",
        f"{clean_streak}/{required_clean_checks}",
        "FOREIGN_COMPUTE_PROCESSES",
        foreign_count,
        flush=True,
    )
    if clean_streak >= required_clean_checks:
        break
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise SystemExit(
            f"assigned GPUs did not reach {minimum_free_gib:g} GiB free before the wait timeout"
        )
    print("SLURM_GPU_MEMORY_WAIT", min(60, round(remaining)), flush=True)
    time.sleep(min(60, remaining))
PY

training_phase_args=(--two-stage)
if [[ "$PHASE" == "stage1" ]]; then
  training_phase_args+=(--stop-after-stage1 --checkpoint-every 100)
  if [[ "$MODEL_KEY" == "gemma4-31b-2gpu" && -n "${GEMMA_STAGE1_RESUME_CHECKPOINT:-}" ]]; then
    test -s "$GEMMA_STAGE1_RESUME_CHECKPOINT/checkpoint_manifest.json" || {
      echo "Missing declared Gemma stage-1 resume checkpoint" >&2
      exit 2
    }
    training_phase_args+=(--resume-checkpoint "$GEMMA_STAGE1_RESUME_CHECKPOINT" --keep-checkpoints 1)
  else
    training_phase_args+=(--keep-checkpoints 2)
  fi
else
  training_phase_args+=(--resume-stage1-output "$STAGE1_OUTPUT")
fi

echo "ORDERED_BPE_V21_START CHAIN=$CHAIN_ID MODEL=$MODEL_KEY PHASE=$PHASE SURFACES=$TIER_SIZE"
"$PYTHON" experiments/contextual_dora/train.py \
  --model-config "$MODEL_CONFIG" \
  --model-key "$MODEL_KEY" \
  --tier "$TIER" \
  --selected-pairs "$SELECTION" \
  --sft "$SFT" \
  --sft-manifest "$SFT_MANIFEST" \
  --output "$TRAINING_OUTPUT" \
  --cache-dir "$HUGGINGFACE_HUB_CACHE" \
  --epochs 1 \
  "${training_phase_args[@]}" \
  --max-validation-examples "$VALIDATION_EXAMPLES" \
  --min-stage1-contexts-per-token 20 \
  --max-length 2048 \
  --gradient-accumulation 16 \
  --dora-rank 16 \
  --dora-alpha 32 \
  --dora-dropout 0.05 \
  --dora-learning-rate 0.00006 \
  --embedding-learning-rate 0.00003

for suite in validation heldout fixed-test; do
  case "$suite" in
    validation) study_config="$VALIDATION_CONFIG" ;;
    heldout) study_config="$HELDOUT_CONFIG" ;;
    fixed-test) study_config="$FIXED_TEST_CONFIG" ;;
  esac
  evaluation_dir="$RUN_DIR/$suite-evaluation"
  mkdir -p "$evaluation_dir"
  if [[ "$PHASE" == "stage1" ]]; then
    variants=(base expanded_init contextual_trained)
  else
    stage1_evaluation="$CHAIN_ROOT/$MODEL_KEY/stage1/$suite-evaluation"
    for variant in base expanded_init; do
      source_runtime="$stage1_evaluation/evaluation-$variant.json"
      test -s "$source_runtime" || {
        echo "Missing stage-1 $suite $variant evaluation" >&2
        exit 2
      }
      cp "$source_runtime" "$evaluation_dir/evaluation-$variant.json"
    done
    variants=(contextual_trained)
  fi
  for variant in "${variants[@]}"; do
    training_args=()
    if [[ "$variant" == "contextual_trained" ]]; then
      training_args=(--training-output "$TRAINING_OUTPUT")
    fi
    "$PYTHON" experiments/contextual_dora/evaluate.py \
      --model-config "$MODEL_CONFIG" \
      --model-key "$MODEL_KEY" \
      --study-config "$study_config" \
      --tier "$TIER" \
      --selected-pairs "$SELECTION" \
      "${training_args[@]}" \
      --output "$evaluation_dir" \
      --variant "$variant" \
      --cache-dir "$HUGGINGFACE_HUB_CACHE" \
      --limit-key pilot_limit
  done
  "$PYTHON" experiments/contextual_dora/summarize.py \
    --results "$evaluation_dir" \
    --output "$evaluation_dir/summary.json"
done

echo "ORDERED_BPE_V21_COMPLETE CHAIN=$CHAIN_ID MODEL=$MODEL_KEY PHASE=$PHASE SURFACES=$TIER_SIZE"
