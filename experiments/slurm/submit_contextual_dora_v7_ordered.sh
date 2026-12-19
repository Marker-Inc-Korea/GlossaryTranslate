#!/usr/bin/env bash

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${CACHE_ROOT:?Set CACHE_ROOT to the shared Hugging Face cache root}"

cd "$PROJECT_DIR"
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "Tracked Git changes must be committed before submission" >&2
  exit 2
fi
commit="$(git rev-parse HEAD)"
CHAIN_ID="${CHAIN_ID:-ordered-full-${commit:0:12}}"
export PROJECT_DIR CACHE_ROOT CHAIN_ID

submit() {
  local dependency="$1"
  local script="$2"
  local args=(--parsable --export=ALL)
  if [[ -n "${TARGET_NODE:-}" ]]; then
    args+=(--nodelist="$TARGET_NODE")
  fi
  if [[ -n "$dependency" ]]; then
    args+=(--dependency="afterok:$dependency")
  fi
  sbatch "${args[@]}" "$script"
}

gemma_stage1="$(submit "" experiments/slurm/run_contextual_dora_v7_ordered_gemma_stage1.sbatch)"
qwen_stage1="$(submit "$gemma_stage1" experiments/slurm/run_contextual_dora_v7_ordered_qwen4_stage1.sbatch)"
gemma_stage2="$(submit "$qwen_stage1" experiments/slurm/run_contextual_dora_v7_ordered_gemma_stage2.sbatch)"
qwen_stage2="$(submit "$gemma_stage2" experiments/slurm/run_contextual_dora_v7_ordered_qwen4_stage2.sbatch)"

cat <<EOF
ORDERED_BPE_V20_SUBMITTED
CHAIN_ID=$CHAIN_ID
GIT_COMMIT=$commit
GEMMA4_STAGE1=$gemma_stage1
QWEN4_STAGE1=$qwen_stage1
GEMMA4_STAGE2=$gemma_stage2
QWEN4_STAGE2=$qwen_stage2
EOF
