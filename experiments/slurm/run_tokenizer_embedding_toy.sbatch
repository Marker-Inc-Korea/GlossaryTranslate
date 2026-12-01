#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-emb-toy
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/glossaryrag-emb-toy-%j.log

set -euxo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the repository root}"
: "${MODEL_REVISION:?Pin the exact public model revision}"
PYTHON="${PYTHON:-$PROJECT_DIR/.gpu-venv/bin/python}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-0.6B}"
RUN_TAG="${RUN_TAG:-tokenizer-embedding-toy-$SLURM_JOB_ID}"
RUN_DIR="$PROJECT_DIR/results/tokenizer-embedding/$RUN_TAG"
STUDY_CONFIG="$PROJECT_DIR/experiments/tokenizer_embedding/studies.json"
LOCAL_CACHE="${LOCAL_CACHE:-/tmp/$USER/glossaryrag-$SLURM_JOB_ID/huggingface}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Slurm did not allocate a GPU" >&2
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
"$PYTHON" experiments/tokenizer_embedding/train_embeddings.py \
  --model "$MODEL_NAME" \
  --revision "$MODEL_REVISION" \
  --study-config "$STUDY_CONFIG" \
  --output "$RUN_DIR/adapter" \
  --cache-dir "$HUGGINGFACE_HUB_CACHE" \
  --epochs 1 \
  --learning-rate 0.05 \
  --gradient-accumulation 4 \
  --max-length 96 \
  --max-pairs 256 \
  --max-original-tokens 16 \
  --max-examples 128 \
  --log-every 16

for variant in base expanded_init expanded_trained; do
  "$PYTHON" experiments/tokenizer_embedding/evaluate.py \
    --model "$MODEL_NAME" \
    --revision "$MODEL_REVISION" \
    --study-config "$STUDY_CONFIG" \
    --output "$RUN_DIR" \
    --variant "$variant" \
    --adapter "$RUN_DIR/adapter" \
    --cache-dir "$HUGGINGFACE_HUB_CACHE" \
    --limit-key toy_limit
done

"$PYTHON" experiments/tokenizer_embedding/build_report.py \
  --results "$RUN_DIR" \
  --adapter "$RUN_DIR/adapter" \
  --study-config "$STUDY_CONFIG" \
  --output "$RUN_DIR/report.md" \
  --json-output "$RUN_DIR/report.json" \
  --scope-label "Toy pipeline check (Qwen3-0.6B)" \
  --bootstrap-samples 1000

echo "TOKENIZER_EMBEDDING_TOY=PASS"
