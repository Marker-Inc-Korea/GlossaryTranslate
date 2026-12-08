#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-failure-dora
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/glossaryrag-failure-dora-%j.log

set -euxo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${MODEL_KEY:?Set MODEL_KEY to qwen3-30b-a3b or gemma4-31b}"

PYTHON="${PYTHON:-$PROJECT_DIR/.gpu-venv/bin/python}"
RUN_TAG="${RUN_TAG:-contextual-dora-failure-tier64-$SLURM_JOB_ID}"
MODEL_CONFIG="$PROJECT_DIR/experiments/contextual_dora/models.json"
FIXED_TEST_CONFIG="$PROJECT_DIR/experiments/tokenizer_embedding/studies.json"
RESULT_ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v2-expanded"
DATA_MANIFEST="$RESULT_ROOT/data/$MODEL_KEY/manifest.json"
DATA_PREFLIGHT="$RESULT_ROOT/data/$MODEL_KEY/preflight.json"
CANDIDATE_DIR="$RESULT_ROOT/candidates/$MODEL_KEY"
TIER="$CANDIDATE_DIR/tier-64.jsonl"
SFT_DIR="$RESULT_ROOT/sft/$MODEL_KEY"
SFT="$SFT_DIR/tier-64.jsonl"
SFT_MANIFEST="$SFT_DIR/tier-64.manifest.json"
TOKENIZATION_PREFLIGHT="$SFT_DIR/tier-64.tokenization.json"
VALIDATION_CONFIG="$SFT_DIR/validation/studies.json"
HELDOUT_CONFIG="$SFT_DIR/heldout/studies.json"
RUN_DIR="$RESULT_ROOT/runs/$MODEL_KEY/$RUN_TAG"
LOCAL_CACHE="${LOCAL_CACHE:-/tmp/$USER/glossaryrag-failure-dora-$SLURM_JOB_ID/huggingface}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Slurm did not allocate a GPU" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before the run" >&2
  exit 2
fi
for path in "$MODEL_CONFIG" "$FIXED_TEST_CONFIG" "$DATA_MANIFEST" "$DATA_PREFLIGHT" "$TIER" \
  "$SFT" "$SFT_MANIFEST" "$TOKENIZATION_PREFLIGHT" "$VALIDATION_CONFIG" \
  "$HELDOUT_CONFIG"; do
  test -f "$path" || { echo "Missing declared input: $path" >&2; exit 2; }
done
test "$(wc -l < "$TIER")" -eq 64 || {
  echo "The first validation tier must contain exactly 64 tokens" >&2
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
  --heldout-config "$HELDOUT_CONFIG"

GPU_MEMORY_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)"
if (( GPU_MEMORY_MIB < 90000 )); then
  echo "The declared BF16 pilot requires an approximately 96 GiB GPU" >&2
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
  --max-stage1-examples 50000 \
  --max-stage2-examples 10000 \
  --max-validation-examples 512 \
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

# Held-out and fixed tests stay closed unless the document-disjoint validation gate passes.
for study_name in heldout fixed-test; do
  if [[ "$study_name" == "heldout" ]]; then
    study_config="$HELDOUT_CONFIG"
  else
    study_config="$FIXED_TEST_CONFIG"
  fi
  for variant in base expanded_init contextual_trained; do
    training_args=()
    if [[ "$variant" == contextual_trained ]]; then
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

echo "CONTEXTUAL_DORA_FAILURE_MINED_TIER64=PASS"
