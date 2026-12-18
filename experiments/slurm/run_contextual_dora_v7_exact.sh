#!/usr/bin/env bash

set -euo pipefail

MODEL_KEY="${1:?Pass qwen4-35b-a3b or gemma4-31b}"
: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${CACHE_ROOT:?Set CACHE_ROOT to the shared Hugging Face cache root}"

case "$MODEL_KEY" in
  qwen4-35b-a3b) EXPECTED_GPUS=2 ;;
  gemma4-31b) EXPECTED_GPUS=1 ;;
  *) echo "Unsupported v7 model key: $MODEL_KEY" >&2; exit 2 ;;
esac

PYTHON="${PYTHON:-$PROJECT_DIR/.gpu-venv/bin/python}"
MODEL_CONFIG="$PROJECT_DIR/experiments/contextual_dora/models.json"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_plan_v7_exact.json"
INPUT_RESULT="$PROJECT_DIR/experiments/contextual_dora/failure_mined_exact_input_result_v7.json"
FIXED_TEST_CONFIG="$PROJECT_DIR/experiments/tokenizer_embedding/studies.json"
SOURCE_ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v6"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v7-exact"
SELECTION="$SOURCE_ROOT/selection/shared-500-pairs.jsonl"
TIER="$ROOT/candidates/$MODEL_KEY/exact-missing.jsonl"
SFT_DIR="$ROOT/sft/$MODEL_KEY"
SFT="$SFT_DIR/exact-missing.jsonl"
SFT_MANIFEST="$SFT_DIR/exact-missing.manifest.json"
TOKENIZATION_PREFLIGHT="$SFT_DIR/exact-missing.tokenization.json"
VALIDATION_CONFIG="$SFT_DIR/validation/studies.json"
HELDOUT_CONFIG="$SFT_DIR/heldout/studies.json"
DATA_MANIFEST="$SOURCE_ROOT/data/$MODEL_KEY/manifest.json"
DATA_PREFLIGHT="$SOURCE_ROOT/data/$MODEL_KEY/preflight.json"
TIER_SIZE="$(wc -l < "$TIER")"
STAGE1_EXAMPLES="${STAGE1_EXAMPLES:-50000}"
STAGE2_EXAMPLES="${STAGE2_EXAMPLES:-10000}"
VALIDATION_EXAMPLES="${VALIDATION_EXAMPLES:-512}"
if [[ "${FASTEST_COVERAGE_PREFIX:-0}" == "1" ]]; then
  STAGE1_EXAMPLES="$($PYTHON -m experiments.contextual_dora.select_training_prefix \
    --sft "$SFT" \
    --tier "$TIER" \
    --selected-pairs "$SELECTION" \
    --minimum-contexts 20 \
    --minimum-rows 10000 \
    --maximum-rows 50000)"
fi
for value in "$TIER_SIZE" "$STAGE1_EXAMPLES" "$STAGE2_EXAMPLES" "$VALIDATION_EXAMPLES"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || {
    echo "Tier and training limits must be positive integers" >&2
    exit 2
  }
done
RUN_TAG="${RUN_TAG:-contextual-dora-v7-exact${TIER_SIZE}-${STAGE1_EXAMPLES}-${STAGE2_EXAMPLES}-$SLURM_JOB_ID}"
RUN_DIR="$ROOT/runs/$MODEL_KEY/$RUN_TAG"

if [[ -z "${SLURM_JOB_ID:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "The v7 exact-term training run requires a Slurm GPU allocation" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before training" >&2
  exit 2
fi
for path in "$MODEL_CONFIG" "$PLAN" "$INPUT_RESULT" "$FIXED_TEST_CONFIG" \
  "$SELECTION" "$TIER" "$SFT" "$SFT_MANIFEST" "$TOKENIZATION_PREFLIGHT" \
  "$VALIDATION_CONFIG" "$HELDOUT_CONFIG" "$DATA_MANIFEST" "$DATA_PREFLIGHT"; do
  test -s "$path" || { echo "Missing declared v7 training input: $path" >&2; exit 2; }
done
test ! -e "$RUN_DIR" || { echo "Refusing to overwrite v7 run: $RUN_DIR" >&2; exit 2; }
echo "CONTEXTUAL_DORA_V7_EXACT_SCALE MODEL=$MODEL_KEY TOKENS=$TIER_SIZE STAGE1=$STAGE1_EXAMPLES STAGE2=$STAGE2_EXAMPLES VALIDATION=$VALIDATION_EXAMPLES"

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

"$PYTHON" - "$EXPECTED_GPUS" <<'PY'
import sys
import torch

expected = int(sys.argv[1])
if torch.cuda.device_count() != expected:
    raise SystemExit(f"expected {expected} Slurm GPU(s), found {torch.cuda.device_count()}")
for index in range(expected):
    properties = torch.cuda.get_device_properties(index)
    free_bytes, total_bytes = torch.cuda.mem_get_info(index)
    free_gib = free_bytes / 1024**3
    total_gib = total_bytes / 1024**3
    print("SLURM_GPU", index, properties.name, properties.uuid, free_gib, flush=True)
    if total_gib < 90 or free_gib < 88:
        raise SystemExit("insufficient memory on a Slurm-assigned RTX PRO 6000 GPU")
PY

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
  --max-stage1-examples "$STAGE1_EXAMPLES" \
  --max-stage2-examples "$STAGE2_EXAMPLES" \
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
      --selected-pairs "$SELECTION" \
      "${training_args[@]}" \
      --output "$RUN_DIR/$suite-evaluation" \
      --variant "$variant" \
      --cache-dir "$HUGGINGFACE_HUB_CACHE" \
      --limit-key pilot_limit
  done
  "$PYTHON" experiments/contextual_dora/summarize.py \
    --results "$RUN_DIR/$suite-evaluation" \
    --output "$RUN_DIR/$suite-evaluation/summary.json"
done

echo "CONTEXTUAL_DORA_V7_EXACT_COMPLETE MODEL_KEY=$MODEL_KEY TOKENS=$TIER_SIZE"
