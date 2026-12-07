#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-failure-data-v2
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/glossaryrag-failure-data-v2-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${MODEL_KEY:?Set MODEL_KEY to qwen3-30b-a3b or gemma4-31b}"

PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_plan_v2.json"
CONTEXTS="$PROJECT_DIR/data/processed/contextual-dora-scaled/unpc-v1-contexts.jsonl"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v2"
MINING_DOCUMENTS="$ROOT/mining/documents.txt"
MODEL_DIR="$ROOT/mining/$MODEL_KEY"
PREDICTIONS="$MODEL_DIR/base.predictions.jsonl"
PREDICTION_MANIFEST="$MODEL_DIR/base.predictions.manifest.json"
ALL_PAIRS="$MODEL_DIR/all_pairs.jsonl"
SELECTED_PAIRS="$MODEL_DIR/selected_pairs.jsonl"
SELECTION_MANIFEST="$MODEL_DIR/selection_manifest.json"
DATA_DIR="$ROOT/data/$MODEL_KEY"

if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before finalizing failure data" >&2
  exit 2
fi
for path in "$PLAN" "$CONTEXTS" "$MINING_DOCUMENTS" "$PREDICTIONS" \
  "$PREDICTION_MANIFEST"; do
  test -s "$path" || { echo "Missing failure-mining v2 artifact: $path" >&2; exit 2; }
done

"$PYTHON" - "$MODEL_KEY" "$PLAN" "$PREDICTIONS" "$PREDICTION_MANIFEST" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

model_key, plan_path, predictions_path, manifest_path = sys.argv[1:]
manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
predictions_hash = hashlib.sha256(Path(predictions_path).read_bytes()).hexdigest()
plan_hash = hashlib.sha256(Path(plan_path).read_bytes()).hexdigest()
assert manifest["model"]["key"] == model_key
assert manifest["plan"]["sha256"] == plan_hash
assert manifest["output"]["sha256"] == predictions_hash
assert manifest["decoding"]["mode"] == "no_term"
assert manifest["decoding"]["do_sample"] is False
assert manifest["decoding"]["batch_size"] == 4
expected_eos = {
    "qwen3-30b-a3b": [151645, 151643],
    "gemma4-31b": [1, 106, 50],
}
assert manifest["decoding"]["eos_token_ids"] == expected_eos[model_key]
print("FAILURE_MINING_V2_PREDICTIONS_PASS", manifest["rows"])
PY

export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
mkdir -p "$MODEL_DIR" "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

"$PYTHON" -m experiments.contextual_dora.failure_mining score \
  --predictions "$PREDICTIONS" \
  --all-pairs "$ALL_PAIRS" \
  --selected-pairs "$SELECTED_PAIRS" \
  --manifest "$SELECTION_MANIFEST" \
  --min-scorable-documents 5 \
  --min-failure-rate 0.4

"$PYTHON" -m experiments.contextual_dora.failure_mining build \
  --input "$CONTEXTS" \
  --selected-pairs "$SELECTED_PAIRS" \
  --mining-documents "$MINING_DOCUMENTS" \
  --output-dir "$DATA_DIR" \
  --validation-ratio 0.1 \
  --test-ratio 0.1 \
  --seed failure-selected-data-v2

"$PYTHON" - "$MODEL_KEY" "$SELECTION_MANIFEST" "$DATA_DIR/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

model_key, selection_path, data_path = sys.argv[1:]
selection = json.loads(Path(selection_path).read_text(encoding="utf-8"))
data = json.loads(Path(data_path).read_text(encoding="utf-8"))
print(
    "FAILURE_MINED_V2_DATA_COMPLETE",
    json.dumps(
        {
            "model_key": model_key,
            "selected_pairs": selection["counts"]["selected_pairs"],
            "rows": data["rows"],
            "documents": data["documents"],
            "train_ready_pairs": data["train_ready_pairs"],
            "data_sufficiency": data["data_sufficiency"],
        },
        ensure_ascii=False,
    ),
)
PY
