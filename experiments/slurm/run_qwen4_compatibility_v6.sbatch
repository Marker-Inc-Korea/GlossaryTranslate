#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-qwen4-compat-v6
#SBATCH --partition=batch
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=04:00:00
#SBATCH --output=logs/glossaryrag-qwen4-compat-v6-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${CACHE_ROOT:?Set CACHE_ROOT to a shared Hugging Face cache with at least 120 GiB free}"

PYTHON="${PYTHON:-$PROJECT_DIR/.gpu-venv/bin/python}"
MODEL_CONFIG="$PROJECT_DIR/experiments/contextual_dora/models.json"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_plan_v6.json"
OUTPUT="$PROJECT_DIR/results/contextual-dora-failure-mined-v6/compatibility/qwen4-35b-a3b.json"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Slurm did not allocate GPUs" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before the compatibility run" >&2
  exit 2
fi
for path in "$MODEL_CONFIG" "$PLAN"; do
  test -s "$path" || { echo "Missing Qwen4 compatibility input: $path" >&2; exit 2; }
done
test ! -e "$OUTPUT" || { echo "Refusing to overwrite $OUTPUT" >&2; exit 2; }

export HF_HOME="$CACHE_ROOT"
export HUGGINGFACE_HUB_CACHE="$CACHE_ROOT/hub"
export HF_TOKEN_PATH="${TMPDIR:-/tmp}/$USER/glossaryrag-hf-token-$SLURM_JOB_ID"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
mkdir -p "$(dirname "$OUTPUT")" "$PROJECT_DIR/logs" "$HUGGINGFACE_HUB_CACHE"
cd "$PROJECT_DIR"

"$PYTHON" - <<'PY'
import torch

if torch.cuda.device_count() != 2:
    raise SystemExit(f"expected two Slurm GPUs, found {torch.cuda.device_count()}")
for index in range(2):
    properties = torch.cuda.get_device_properties(index)
    free_bytes, total_bytes = torch.cuda.mem_get_info(index)
    print("SLURM_GPU", index, properties.name, properties.uuid, free_bytes / 1024**3, flush=True)
    if total_bytes / 1024**3 < 90 or free_bytes / 1024**3 < 80:
        raise SystemExit("Qwen4 compatibility needs two free approximately 96 GiB GPUs")
PY

"$PYTHON" -m experiments.contextual_dora.check_model_compatibility \
  --model-config "$MODEL_CONFIG" \
  --model-key qwen4-35b-a3b \
  --cache-dir "$HUGGINGFACE_HUB_CACHE" \
  --output "$OUTPUT"

echo "QWEN4_COMPATIBILITY_V6=PASS"
