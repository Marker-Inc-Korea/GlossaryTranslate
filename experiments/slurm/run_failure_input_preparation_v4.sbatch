#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-failure-input-v4
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/glossaryrag-failure-input-v4-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"

PYTHON="${PYTHON:-$PROJECT_DIR/.gpu-venv/bin/python}"
CACHE_DIR="${CACHE_DIR:-$PROJECT_DIR/results/contextual-dora/hf-home}"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_contextual_pilot_plan_v4.json"
MODEL_CONFIG="$PROJECT_DIR/experiments/contextual_dora/models.json"
EVALUATION_CONFIG="$PROJECT_DIR/experiments/tokenizer_embedding/studies.json"
RESULT_ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v4-expanded"
DATA_ROOT="$RESULT_ROOT/data"
CANDIDATE_ROOT="$RESULT_ROOT/candidates"
SFT_ROOT="$RESULT_ROOT/sft"
REPLAY="$PROJECT_DIR/data/processed/contextual-dora-scaled/unpc-v1-contexts.jsonl"

if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before input preparation" >&2
  exit 2
fi
for path in "$PLAN" "$MODEL_CONFIG" "$EVALUATION_CONFIG" "$REPLAY"; do
  test -s "$path" || { echo "Missing declared preparation input: $path" >&2; exit 2; }
done
for model_key in qwen3-30b-a3b gemma4-31b; do
  for path in \
    "$DATA_ROOT/$model_key/train.jsonl" \
    "$DATA_ROOT/$model_key/validation.jsonl" \
    "$DATA_ROOT/$model_key/test.jsonl" \
    "$DATA_ROOT/$model_key/manifest.json" \
    "$DATA_ROOT/$model_key/preflight.json"; do
    test -s "$path" || { echo "Missing validated v4 data input: $path" >&2; exit 2; }
  done
  test ! -e "$CANDIDATE_ROOT/$model_key" || {
    echo "Refusing to overwrite candidates for $model_key" >&2
    exit 2
  }
  test ! -e "$SFT_ROOT/$model_key" || {
    echo "Refusing to overwrite SFT for $model_key" >&2
    exit 2
  }
done

export CUDA_VISIBLE_DEVICES=""
export HF_HOME="$CACHE_DIR"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
mkdir -p "$PROJECT_DIR/logs" "$CANDIDATE_ROOT" "$SFT_ROOT"
cd "$PROJECT_DIR"

prepare_model() {
  local model_key="$1"
  local model_id="$2"
  local revision="$3"
  local data_dir="$DATA_ROOT/$model_key"
  local candidate_dir="$CANDIDATE_ROOT/$model_key"
  local sft_dir="$SFT_ROOT/$model_key"
  local tier="$candidate_dir/tier-256.jsonl"
  local sft="$sft_dir/tier-256.jsonl"
  local sft_manifest="$sft_dir/tier-256.manifest.json"
  local tokenization="$sft_dir/tier-256.tokenization.json"
  local validation_dir="$sft_dir/validation"
  local heldout_dir="$sft_dir/heldout"

  "$PYTHON" -m experiments.contextual_dora.candidate_analysis \
    --model "$model_id" \
    --revision "$revision" \
    --cache-dir "$CACHE_DIR" \
    --input "$data_dir/train.jsonl" \
    --support-input "$data_dir/validation.jsonl" \
    --min-support-doc-frequency 5 \
    --annotations-only \
    --min-frequency 10 \
    --min-doc-frequency 10 \
    --tier-min-doc-frequency 64:50 \
    --tier-min-doc-frequency 128:30 \
    --tier-min-doc-frequency 256:20 \
    --tier-min-doc-frequency 512:10 \
    --output "$candidate_dir"

  test "$(wc -l < "$tier")" -eq 256 || {
    echo "$model_key does not have a complete 256-token tier" >&2
    exit 2
  }

  "$PYTHON" -m experiments.contextual_dora.build_failure_sft \
    --focused-train "$data_dir/train.jsonl" \
    --focused-validation "$data_dir/validation.jsonl" \
    --focused-test "$data_dir/test.jsonl" \
    --focused-manifest "$data_dir/manifest.json" \
    --replay "$REPLAY" \
    --tier "$tier" \
    --candidate-summary "$candidate_dir/candidate_summary.json" \
    --evaluation-config "$EVALUATION_CONFIG" \
    --output "$sft" \
    --manifest "$sft_manifest" \
    --validation-eval-dir "$validation_dir/studies" \
    --validation-config "$validation_dir/studies.json" \
    --heldout-eval-dir "$heldout_dir/studies" \
    --heldout-config "$heldout_dir/studies.json" \
    --stage1-rows 302774 \
    --stage2-rows 128106 \
    --validation-rows 4500 \
    --eval-per-direction 100 \
    --pilot-prefix-rows 8000 \
    --pilot-min-contexts-per-token 20 \
    --seed 17

  "$PYTHON" -m experiments.contextual_dora.validate_scaled_inputs \
    --model "$model_id" \
    --revision "$revision" \
    --cache-dir "$CACHE_DIR" \
    --tier "$tier" \
    --sft "$sft" \
    --output "$tokenization" \
    --max-length 2048 \
    --stage1-examples 8000 \
    --stage2-examples 2000 \
    --validation-examples 512 \
    --min-stage1-contexts-per-token 20

  "$PYTHON" -m experiments.contextual_dora.check_failure_inputs \
    --data-manifest "$data_dir/manifest.json" \
    --data-preflight "$data_dir/preflight.json" \
    --tier "$tier" \
    --sft "$sft" \
    --sft-manifest "$sft_manifest" \
    --tokenization-preflight "$tokenization" \
    --validation-config "$validation_dir/studies.json" \
    --heldout-config "$heldout_dir/studies.json" \
    --expected-tier-size 256 \
    --expected-stage1-rows 302774 \
    --expected-stage2-rows 128106 \
    --expected-validation-rows 4500 \
    --expected-pilot-stage1-rows 8000 \
    --expected-min-stage1-contexts-per-token 20
}

prepare_model \
  qwen3-30b-a3b \
  Qwen/Qwen3-30B-A3B \
  ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
prepare_model \
  gemma4-31b \
  google/gemma-4-31B-it \
  842da3794eaa0b77d5f08bae87a17459d91ff475

echo "FAILURE_INPUT_PREPARATION_V4=PASS"
