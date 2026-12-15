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
  if [[ -n "$dependency" ]]; then
    args+=(--dependency="afterok:$dependency")
  fi
  sbatch "${args[@]}" "$script"
}

a_stage1="$(submit "" experiments/slurm/run_contextual_dora_v7_ordered_qwen4_stage1.sbatch)"
b_stage1="$(submit "$a_stage1" experiments/slurm/run_contextual_dora_v7_ordered_gemma_stage1.sbatch)"
a_stage2="$(submit "$b_stage1" experiments/slurm/run_contextual_dora_v7_ordered_qwen4_stage2.sbatch)"
b_stage2="$(submit "$a_stage2" experiments/slurm/run_contextual_dora_v7_ordered_gemma_stage2.sbatch)"

cat <<EOF
ORDERED_V7_SUBMITTED
CHAIN_ID=$CHAIN_ID
GIT_COMMIT=$commit
A_STAGE1_QWEN4=$a_stage1
B_STAGE1_GEMMA4=$b_stage1
A_STAGE2_QWEN4=$a_stage2
B_STAGE2_GEMMA4=$b_stage2
EOF
