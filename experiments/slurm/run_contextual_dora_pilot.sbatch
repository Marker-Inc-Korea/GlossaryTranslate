#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-context-dora
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/glossaryrag-context-dora-%j.log

set -euxo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${MODEL_KEY:?Set MODEL_KEY to qwen3-30b-a3b or gemma4-31b}"

PYTHON="${PYTHON:-$PROJECT_DIR/.gpu-venv/bin/python}"
RUN_TAG="${RUN_TAG:-contextual-dora-tier64-$SLURM_JOB_ID}"
MODEL_CONFIG="$PROJECT_DIR/experiments/contextual_dora/models.json"
STUDY_CONFIG="$PROJECT_DIR/experiments/tokenizer_embedding/studies.json"
CANDIDATE_DIR="$PROJECT_DIR/results/contextual-dora/candidates/$MODEL_KEY"
TIER="$CANDIDATE_DIR/tier-64.jsonl"
SFT="$PROJECT_DIR/results/contextual-dora/sft/$MODEL_KEY/tier-64.jsonl"
SFT_MANIFEST="$PROJECT_DIR/results/contextual-dora/sft/$MODEL_KEY/tier-64.manifest.json"
RUN_DIR="$PROJECT_DIR/results/contextual-dora/runs/$MODEL_KEY/$RUN_TAG"
LOCAL_CACHE="${LOCAL_CACHE:-/tmp/$USER/glossaryrag-context-dora-$SLURM_JOB_ID/huggingface}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Slurm did not allocate a GPU" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before the run" >&2
  exit 2
fi
for path in "$MODEL_CONFIG" "$STUDY_CONFIG" "$TIER" "$SFT" "$SFT_MANIFEST"; do
  test -f "$path" || { echo "Missing staged input: $path" >&2; exit 2; }
done
test "$(wc -l < "$TIER")" -eq 64 || { echo "Pilot tier must contain 64 tokens" >&2; exit 2; }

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
    --study-config "$STUDY_CONFIG" \
    --tier "$TIER" \
    --output "$RUN_DIR/evaluation" \
    --variant "$variant" \
    --cache-dir "$HUGGINGFACE_HUB_CACHE" \
    --limit-key pilot_limit
done

"$PYTHON" experiments/contextual_dora/check_gate.py \
  --results "$RUN_DIR/evaluation" \
  --stage pretrain \
  --max-term-drop-pp 10 \
  --max-chrf-drop 3 \
  --output "$RUN_DIR/evaluation/pretrain-gate.json"

"$PYTHON" experiments/contextual_dora/train.py \
  --model-config "$MODEL_CONFIG" \
  --model-key "$MODEL_KEY" \
  --tier "$TIER" \
  --sft "$SFT" \
  --sft-manifest "$SFT_MANIFEST" \
  --output "$RUN_DIR/training" \
  --cache-dir "$HUGGINGFACE_HUB_CACHE" \
  --epochs 1 \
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
  --study-config "$STUDY_CONFIG" \
  --tier "$TIER" \
  --training-output "$RUN_DIR/training" \
  --output "$RUN_DIR/evaluation" \
  --variant contextual_trained \
  --cache-dir "$HUGGINGFACE_HUB_CACHE" \
  --limit-key pilot_limit

"$PYTHON" experiments/contextual_dora/summarize.py \
  --results "$RUN_DIR/evaluation" \
  --output "$RUN_DIR/evaluation/summary.json"

"$PYTHON" experiments/contextual_dora/check_gate.py \
  --results "$RUN_DIR/evaluation" \
  --stage posttrain \
  --max-term-drop-pp 10 \
  --max-chrf-drop 3 \
  --output "$RUN_DIR/evaluation/posttrain-gate.json"

echo "CONTEXTUAL_DORA_TIER64=PASS"
