#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-exact-input-v7
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/glossaryrag-exact-input-v7-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${CACHE_ROOT:?Set CACHE_ROOT to the shared Hugging Face cache root}"

PYTHON="${PYTHON:-$PROJECT_DIR/.gpu-venv/bin/python}"
MODEL_CONFIG="$PROJECT_DIR/experiments/contextual_dora/models.json"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_plan_v7_exact.json"
EVALUATION_CONFIG="$PROJECT_DIR/experiments/tokenizer_embedding/studies.json"
SOURCE_ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v6"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v7-exact"
SELECTION="$SOURCE_ROOT/selection/shared-500-pairs.jsonl"
DATA_ROOT="$SOURCE_ROOT/data"
CANDIDATE_ROOT="$ROOT/candidates"
SFT_ROOT="$ROOT/sft"
REPLAY="$PROJECT_DIR/data/processed/contextual-dora-scaled/unpc-v1-contexts.jsonl"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Exact-term input preparation must run without a GPU allocation" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before input preparation" >&2
  exit 2
fi
for path in "$MODEL_CONFIG" "$PLAN" "$EVALUATION_CONFIG" "$SELECTION" "$REPLAY"; do
  test -s "$path" || { echo "Missing v7 preparation input: $path" >&2; exit 2; }
done
test ! -e "$ROOT" || { echo "Refusing to overwrite v7 exact input root: $ROOT" >&2; exit 2; }
for model_key in qwen4-35b-a3b gemma4-31b; do
  for name in train.jsonl validation.jsonl test.jsonl manifest.json preflight.json; do
    test -s "$DATA_ROOT/$model_key/$name" || {
      echo "Missing validated v6 data input: $DATA_ROOT/$model_key/$name" >&2
      exit 2
    }
  done
done

export CUDA_VISIBLE_DEVICES=""
export HF_HOME="$CACHE_ROOT"
export HUGGINGFACE_HUB_CACHE="$CACHE_ROOT/hub"
export HF_TOKEN_PATH="${TMPDIR:-/tmp}/$USER/glossaryrag-hf-token-$SLURM_JOB_ID"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
mkdir -p "$PROJECT_DIR/logs" "$CANDIDATE_ROOT" "$SFT_ROOT"
cd "$PROJECT_DIR"

prepare_model() {
  local model_key="$1"
  local model_id="$2"
  local revision="$3"
  shift 3
  local candidate_dir="$CANDIDATE_ROOT/$model_key"
  local tier="$candidate_dir/exact-missing.jsonl"
  local summary="$candidate_dir/summary.json"
  local sft_dir="$SFT_ROOT/$model_key"
  local sft="$sft_dir/exact-missing.jsonl"
  local manifest="$sft_dir/exact-missing.manifest.json"
  local tokenization="$sft_dir/exact-missing.tokenization.json"
  local validate_extra=()
  if [[ "$model_key" == "qwen4-35b-a3b" ]]; then
    validate_extra=(--base-vocab-size 248320)
  fi
  mkdir -p "$candidate_dir" "$sft_dir"

  "$PYTHON" -m experiments.contextual_dora.exact_term_inventory \
    --selected-pairs "$SELECTION" \
    --train "$DATA_ROOT/$model_key/train.jsonl" \
    --validation "$DATA_ROOT/$model_key/validation.jsonl" \
    --model "$model_id" \
    --revision "$revision" \
    --cache-dir "$CACHE_ROOT" \
    "$@" \
    --output "$tier" \
    --summary "$summary" \
    --minimum-train-contexts 20 \
    --minimum-validation-contexts 1

  local tier_size
  tier_size="$(wc -l < "$tier")"
  test "$tier_size" -gt 0 || { echo "$model_key has no missing exact terms" >&2; exit 2; }

  "$PYTHON" -m experiments.contextual_dora.build_failure_sft \
    --focused-train "$DATA_ROOT/$model_key/train.jsonl" \
    --focused-validation "$DATA_ROOT/$model_key/validation.jsonl" \
    --focused-test "$DATA_ROOT/$model_key/test.jsonl" \
    --focused-manifest "$DATA_ROOT/$model_key/manifest.json" \
    --replay "$REPLAY" \
    --tier "$tier" \
    --candidate-summary "$summary" \
    --canonical-pairs "$SELECTION" \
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
    --allow-tier-tokens-in-replay \
    --max-combined-characters 1200 \
    --seed 17

  "$PYTHON" -m experiments.contextual_dora.validate_scaled_inputs \
    --model "$model_id" \
    --revision "$revision" \
    --cache-dir "$CACHE_ROOT" \
    "${validate_extra[@]}" \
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
    --expected-tier-size "$tier_size" \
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
  --tokenizer-subfolder tokenizer-compat
prepare_model \
  gemma4-31b \
  google/gemma-4-31B-it \
  842da3794eaa0b77d5f08bae87a17459d91ff475

"$PYTHON" - "$ROOT" "$SOURCE_ROOT" <<'PY'
import json
import sys
from pathlib import Path

from experiments.contextual_dora.common import read_json, sha256_file, write_json

root = Path(sys.argv[1])
source_root = Path(sys.argv[2])
models = {}
for model_key in ("qwen4-35b-a3b", "gemma4-31b"):
    candidate = read_json(root / "candidates" / model_key / "summary.json")
    sft_dir = root / "sft" / model_key
    sft = read_json(sft_dir / "exact-missing.manifest.json")
    tokenization = read_json(sft_dir / "exact-missing.tokenization.json")
    models[model_key] = {
        "unique_canonical_surfaces": candidate["unique_canonical_surfaces"],
        "exact_existing_surfaces": candidate["exact_existing_surfaces"],
        "missing_exact_surfaces": candidate["missing_exact_surfaces"],
        "surfaces_without_natural_train_spelling": candidate[
            "surfaces_without_natural_train_spelling"
        ],
        "tier_sha256": candidate["tiers"]["all_missing_exact"]["sha256"],
        "sft_sha256": sft["output"]["sha256"],
        "minimum_pilot_token_contexts": sft["pilot_prefix"][
            "observed_min_contexts_per_token"
        ],
        "minimum_pilot_pair_contexts": sft["pilot_prefix"][
            "observed_min_contexts_per_semantic_pair"
        ],
        "tokenizer_round_trip": tokenization["tokenizer_round_trip"],
        "maximum_tokenized_length": max(
            values["max"] for values in tokenization["lengths"].values()
        ),
    }
payload = {
    "schema_version": 1,
    "status": "PASS",
    "source_selection_sha256": sha256_file(
        source_root / "selection" / "shared-500-pairs.jsonl"
    ),
    "selected_semantic_pairs": 500,
    "canonicalized_contextual_sft": True,
    "full_stages": {
        "contextual": 302774,
        "general_replay": 128106,
        "validation": 4500,
    },
    "pilot_prefix_rows": 50000,
    "models": models,
}
write_json(root / "input-preparation-result.json", payload)
print("FAILURE_EXACT_INPUT_PREPARATION_V7=PASS", json.dumps(payload, sort_keys=True))
PY
