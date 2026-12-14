#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-failure-input-v6
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/glossaryrag-failure-input-v6-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${CACHE_ROOT:?Set CACHE_ROOT to the shared Hugging Face cache root}"

PYTHON="${PYTHON:-$PROJECT_DIR/.gpu-venv/bin/python}"
MODEL_CONFIG="$PROJECT_DIR/experiments/contextual_dora/models.json"
EVALUATION_CONFIG="$PROJECT_DIR/experiments/tokenizer_embedding/studies.json"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v6"
DATA_ROOT="$ROOT/data"
ANALYSIS_ROOT="$ROOT/candidate-analysis"
CANDIDATE_ROOT="$ROOT/candidates"
JOINT_MANIFEST="$ROOT/joint-candidate-manifest.json"
TIER_SELECTION="$ROOT/training-tier.json"
SFT_ROOT="$ROOT/sft"
REPLAY="$PROJECT_DIR/data/processed/contextual-dora-scaled/unpc-v1-contexts.jsonl"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Input preparation must run without a GPU allocation" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before input preparation" >&2
  exit 2
fi
for path in "$MODEL_CONFIG" "$EVALUATION_CONFIG" "$REPLAY"; do
  test -s "$path" || { echo "Missing v6 preparation input: $path" >&2; exit 2; }
done
for model_key in qwen4-35b-a3b gemma4-31b; do
  for name in train.jsonl validation.jsonl test.jsonl manifest.json preflight.json; do
    test -s "$DATA_ROOT/$model_key/$name" || {
      echo "Missing validated v6 data input: $DATA_ROOT/$model_key/$name" >&2
      exit 2
    }
  done
done
for path in "$ANALYSIS_ROOT" "$CANDIDATE_ROOT" "$JOINT_MANIFEST" \
  "$TIER_SELECTION" "$SFT_ROOT"; do
  test ! -e "$path" || { echo "Refusing to overwrite v6 input output: $path" >&2; exit 2; }
done

export CUDA_VISIBLE_DEVICES=""
export HF_HOME="$CACHE_ROOT"
export HUGGINGFACE_HUB_CACHE="$CACHE_ROOT/hub"
export HF_TOKEN_PATH="${TMPDIR:-/tmp}/$USER/glossaryrag-hf-token-$SLURM_JOB_ID"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
mkdir -p "$PROJECT_DIR/logs" "$ANALYSIS_ROOT" "$CANDIDATE_ROOT" "$SFT_ROOT"
cd "$PROJECT_DIR"

analyze_model() {
  local model_key="$1"
  local model_id="$2"
  local revision="$3"
  shift 3
  "$PYTHON" -m experiments.contextual_dora.candidate_analysis \
    --model "$model_id" \
    --revision "$revision" \
    --cache-dir "$CACHE_ROOT" \
    "$@" \
    --input "$DATA_ROOT/$model_key/train.jsonl" \
    --support-input "$DATA_ROOT/$model_key/validation.jsonl" \
    --min-support-doc-frequency 5 \
    --annotations-only \
    --min-frequency 10 \
    --min-doc-frequency 10 \
    --tier-min-doc-frequency 64:50 \
    --tier-min-doc-frequency 128:30 \
    --tier-min-doc-frequency 256:20 \
    --tier-min-doc-frequency 512:10 \
    --output "$ANALYSIS_ROOT/$model_key"
}

analyze_model \
  qwen4-35b-a3b \
  Qwen/Qwen4-35B-A3B \
  c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  --tokenizer-subfolder tokenizer-compat
analyze_model \
  gemma4-31b \
  google/gemma-4-31B-it \
  842da3794eaa0b77d5f08bae87a17459d91ff475

"$PYTHON" -m experiments.contextual_dora.build_joint_candidate_tiers \
  --model-key qwen4-35b-a3b \
  --model-key gemma4-31b \
  --qwen4-35b-a3b-candidates "$ANALYSIS_ROOT/qwen4-35b-a3b/all_candidates.jsonl" \
  --qwen4-35b-a3b-summary "$ANALYSIS_ROOT/qwen4-35b-a3b/candidate_summary.json" \
  --qwen4-35b-a3b-output "$CANDIDATE_ROOT/qwen4-35b-a3b" \
  --gemma4-31b-candidates "$ANALYSIS_ROOT/gemma4-31b/all_candidates.jsonl" \
  --gemma4-31b-summary "$ANALYSIS_ROOT/gemma4-31b/candidate_summary.json" \
  --gemma4-31b-output "$CANDIDATE_ROOT/gemma4-31b" \
  --manifest "$JOINT_MANIFEST"

"$PYTHON" -m experiments.contextual_dora.select_training_tier \
  --manifest "$JOINT_MANIFEST" \
  --model-key qwen4-35b-a3b \
  --model-key gemma4-31b \
  --output "$TIER_SELECTION"

TIER_SIZE="$($PYTHON - "$TIER_SELECTION" <<'PY'
import json
import sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["selected_tier_size"])
PY
)"

prepare_model() {
  local model_key="$1"
  local model_id="$2"
  local revision="$3"
  shift 3
  local tier="$CANDIDATE_ROOT/$model_key/tier-$TIER_SIZE.jsonl"
  local sft_dir="$SFT_ROOT/$model_key"
  local sft="$sft_dir/tier-$TIER_SIZE.jsonl"
  local manifest="$sft_dir/tier-$TIER_SIZE.manifest.json"
  local tokenization="$sft_dir/tier-$TIER_SIZE.tokenization.json"

  test "$(wc -l < "$tier")" -eq "$TIER_SIZE" || {
    echo "$model_key lacks the selected complete tier-$TIER_SIZE" >&2
    exit 2
  }
  mkdir -p "$sft_dir"
  "$PYTHON" -m experiments.contextual_dora.build_failure_sft \
    --focused-train "$DATA_ROOT/$model_key/train.jsonl" \
    --focused-validation "$DATA_ROOT/$model_key/validation.jsonl" \
    --focused-test "$DATA_ROOT/$model_key/test.jsonl" \
    --focused-manifest "$DATA_ROOT/$model_key/manifest.json" \
    --replay "$REPLAY" \
    --tier "$tier" \
    --candidate-summary "$CANDIDATE_ROOT/$model_key/candidate_summary.json" \
    --evaluation-config "$EVALUATION_CONFIG" \
    --output "$sft" \
    --manifest "$manifest" \
    --validation-eval-dir "$sft_dir/validation/studies" \
    --validation-config "$sft_dir/validation/studies.json" \
    --heldout-eval-dir "$sft_dir/heldout/studies" \
    --heldout-config "$sft_dir/heldout/studies.json" \
    --stage1-rows 302774 \
    --stage2-rows 128106 \
    --validation-rows 4500 \
    --eval-per-direction 100 \
    --pilot-prefix-rows 50000 \
    --pilot-min-contexts-per-token 20 \
    --pilot-min-contexts-per-pair 20 \
    --include-all-focused-contexts \
    --max-combined-characters 1200 \
    --seed 17

  "$PYTHON" -m experiments.contextual_dora.validate_scaled_inputs \
    --model "$model_id" \
    --revision "$revision" \
    --cache-dir "$CACHE_ROOT" \
    "$@" \
    --tier "$tier" \
    --sft "$sft" \
    --output "$tokenization" \
    --max-length 2048 \
    --stage1-examples 50000 \
    --stage2-examples 10000 \
    --validation-examples 512 \
    --min-stage1-contexts-per-token 20

  "$PYTHON" -m experiments.contextual_dora.check_failure_inputs \
    --data-manifest "$DATA_ROOT/$model_key/manifest.json" \
    --data-preflight "$DATA_ROOT/$model_key/preflight.json" \
    --tier "$tier" \
    --sft "$sft" \
    --sft-manifest "$manifest" \
    --tokenization-preflight "$tokenization" \
    --validation-config "$sft_dir/validation/studies.json" \
    --heldout-config "$sft_dir/heldout/studies.json" \
    --expected-tier-size "$TIER_SIZE" \
    --expected-stage1-rows 302774 \
    --expected-stage2-rows 128106 \
    --expected-validation-rows 4500 \
    --expected-pilot-stage1-rows 50000 \
    --expected-min-stage1-contexts-per-token 20 \
    --expected-semantic-pairs 500 \
    --expected-min-pilot-contexts-per-pair 20
}

prepare_model \
  qwen4-35b-a3b \
  Qwen/Qwen4-35B-A3B \
  c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  --tokenizer-subfolder tokenizer-compat \
  --base-vocab-size 248320
prepare_model \
  gemma4-31b \
  google/gemma-4-31B-it \
  842da3794eaa0b77d5f08bae87a17459d91ff475

"$PYTHON" - "$ROOT" "$TIER_SIZE" <<'PY'
import json
import sys
from pathlib import Path

from experiments.contextual_dora.common import read_jsonl, sha256_file

root = Path(sys.argv[1])
tier_size = int(sys.argv[2])
models = ("qwen4-35b-a3b", "gemma4-31b")
token_orders = [
    [str(row["token"]) for row in read_jsonl(root / "candidates" / model / f"tier-{tier_size}.jsonl")]
    for model in models
]
assert token_orders[0] == token_orders[1]
assert len(token_orders[0]) == tier_size
for filename in ("train.jsonl", "validation.jsonl", "test.jsonl"):
    hashes = [sha256_file(root / "data" / model / filename) for model in models]
    assert hashes[0] == hashes[1]
sft_hashes = [
    sha256_file(root / "sft" / model / f"tier-{tier_size}.jsonl")
    for model in models
]
assert sft_hashes[0] == sft_hashes[1]
print(
    "FAILURE_INPUT_PREPARATION_V6=PASS",
    json.dumps(
        {
            "shared_semantic_pairs": 500,
            "shared_token_surfaces": tier_size,
            "training_stage1_rows": 50000,
            "training_stage2_rows": 10000,
            "shared_sft_sha256": sft_hashes[0],
        },
        sort_keys=True,
    ),
    flush=True,
)
PY
