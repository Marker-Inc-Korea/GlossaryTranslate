#!/usr/bin/env bash

set -euo pipefail

MODEL_KEY="${1:?Pass qwen4-35b-a3b or gemma4-31b}"
: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${CACHE_ROOT:?Set CACHE_ROOT to a shared Hugging Face cache}"

case "$MODEL_KEY" in
  qwen4-35b-a3b) EXPECTED_GPUS=2; MIN_FREE_GIB=80 ;;
  gemma4-31b) EXPECTED_GPUS=1; MIN_FREE_GIB=88 ;;
  *) echo "Unsupported v6 model key: $MODEL_KEY" >&2; exit 2 ;;
esac

PYTHON="${PYTHON:-$PROJECT_DIR/.gpu-venv/bin/python}"
MODEL_CONFIG="$PROJECT_DIR/experiments/contextual_dora/models.json"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_plan_v6.json"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v6"
INPUT="$ROOT/mining-floor300/input.jsonl"
INPUT_MANIFEST="$ROOT/mining-floor300/manifest.json"
MODEL_DIR="$ROOT/mining-floor300/models/$MODEL_KEY"
PREDICTIONS="$MODEL_DIR/base.predictions.jsonl"
PREDICTION_MANIFEST="$MODEL_DIR/base.predictions.manifest.json"
ALL_PAIRS="$MODEL_DIR/all_pairs.jsonl"
SELECTED_PAIRS="$MODEL_DIR/selected_pairs.jsonl"
SELECTION_MANIFEST="$MODEL_DIR/selection_manifest.json"

if [[ -z "${SLURM_JOB_ID:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "The v6 mining run requires a Slurm GPU allocation" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before base mining" >&2
  exit 2
fi
for path in "$MODEL_CONFIG" "$PLAN" "$INPUT" "$INPUT_MANIFEST"; do
  test -s "$path" || { echo "Missing v6 mining input: $path" >&2; exit 2; }
done
if [[ -e "$PREDICTION_MANIFEST" || -e "$ALL_PAIRS" || -e "$SELECTED_PAIRS" || -e "$SELECTION_MANIFEST" ]]; then
  echo "A completed or scored v6 mining artifact already exists for $MODEL_KEY" >&2
  exit 2
fi

"$PYTHON" - "$PLAN" "$INPUT" "$INPUT_MANIFEST" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
manifest = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
digest = hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
assert digest == manifest["outputs"]["input"]["sha256"]
assert manifest["semantic_difficulty_used"] is False
assert manifest["coverage_filter"]["minimum_reference_documents"] == plan["corpus_audit"]["base_mining_minimum_reference_documents"]
assert manifest["probes"]["required_documents_per_pair"] == plan["corpus_audit"]["probe_documents_per_pair"]
assert manifest["probes"]["pair_document_probes"] == 10 * manifest["coverage_filter"]["eligible_pairs"]
print("FAILURE_MINING_V6_INPUT=PASS", manifest["coverage_filter"]["eligible_pairs"], flush=True)
PY

export HF_HOME="$CACHE_ROOT"
export HUGGINGFACE_HUB_CACHE="$CACHE_ROOT/hub"
export HF_TOKEN_PATH="${TMPDIR:-/tmp}/$USER/glossaryrag-hf-token-$SLURM_JOB_ID"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
mkdir -p "$MODEL_DIR" "$PROJECT_DIR/logs" "$HUGGINGFACE_HUB_CACHE"
cd "$PROJECT_DIR"

"$PYTHON" - "$EXPECTED_GPUS" "$MIN_FREE_GIB" <<'PY'
import sys
import torch

expected = int(sys.argv[1])
minimum_free = float(sys.argv[2])
if torch.cuda.device_count() != expected:
    raise SystemExit(f"expected {expected} Slurm GPU(s), found {torch.cuda.device_count()}")
for index in range(expected):
    properties = torch.cuda.get_device_properties(index)
    free_bytes, total_bytes = torch.cuda.mem_get_info(index)
    free_gib = free_bytes / 1024**3
    total_gib = total_bytes / 1024**3
    print("SLURM_GPU", index, properties.name, properties.uuid, free_gib, flush=True)
    if total_gib < 90 or free_gib < minimum_free:
        raise SystemExit("insufficient memory on a Slurm-assigned RTX PRO 6000 GPU")
PY

"$PYTHON" -m experiments.contextual_dora.predict_base_failures \
  --model-config "$MODEL_CONFIG" \
  --model-key "$MODEL_KEY" \
  --plan "$PLAN" \
  --input "$INPUT" \
  --output "$PREDICTIONS" \
  --manifest "$PREDICTION_MANIFEST" \
  --cache-dir "$HUGGINGFACE_HUB_CACHE" \
  --max-new-tokens 512 \
  --max-context-tokens 32768 \
  --batch-size 4 \
  --seed 17

"$PYTHON" -m experiments.contextual_dora.failure_mining score \
  --predictions "$PREDICTIONS" \
  --all-pairs "$ALL_PAIRS" \
  --selected-pairs "$SELECTED_PAIRS" \
  --manifest "$SELECTION_MANIFEST" \
  --min-scorable-documents 10 \
  --min-failure-rate 0.4

"$PYTHON" - "$MODEL_KEY" "$PLAN" "$INPUT_MANIFEST" "$PREDICTION_MANIFEST" "$SELECTION_MANIFEST" <<'PY'
import json
import sys
from pathlib import Path

model_key, plan_path, input_path, prediction_path, selection_path = sys.argv[1:]
plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
inputs = json.loads(Path(input_path).read_text(encoding="utf-8"))
prediction = json.loads(Path(prediction_path).read_text(encoding="utf-8"))
selection = json.loads(Path(selection_path).read_text(encoding="utf-8"))
assert prediction["model"]["key"] == model_key
assert prediction["decoding"]["do_sample"] is False
assert prediction["decoding"]["mode"] == "no_term"
assert selection["min_scorable_documents"] == 10
assert selection["min_document_failure_rate"] == plan["semantic_selection"]["minimum_failure_rate_per_model"]
assert selection["counts"]["scored_pairs"] == inputs["coverage_filter"]["eligible_pairs"]
print(
    "FAILURE_MINING_V6_COMPLETE",
    json.dumps({"model": model_key, **selection["counts"]}, sort_keys=True),
    flush=True,
)
PY
