#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-failure-score-v3
#SBATCH --partition=batch
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/glossaryrag-failure-score-v3-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${MODEL_KEY:?Set MODEL_KEY to qwen3-30b-a3b or gemma4-31b}"

PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_plan_v3.json"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v3"
INPUT="$ROOT/mining/input.jsonl"
MODEL_DIR="$ROOT/mining/$MODEL_KEY"
PREDICTIONS="$MODEL_DIR/base.predictions.jsonl"
PREDICTION_MANIFEST="$MODEL_DIR/base.predictions.manifest.json"
ALL_PAIRS="$MODEL_DIR/all_pairs.jsonl"
SELECTED_PAIRS="$MODEL_DIR/selected_pairs.jsonl"
SELECTION_MANIFEST="$MODEL_DIR/selection_manifest.json"

if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before scoring" >&2
  exit 2
fi
for path in "$PLAN" "$INPUT" "$PREDICTIONS" "$PREDICTION_MANIFEST"; do
  test -s "$path" || { echo "Missing failure-mining v3 artifact: $path" >&2; exit 2; }
done

"$PYTHON" - "$MODEL_KEY" "$PLAN" "$INPUT" "$PREDICTIONS" "$PREDICTION_MANIFEST" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

model_key, plan_path, input_path, predictions_path, manifest_path = sys.argv[1:]
manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
assert manifest["model"]["key"] == model_key
assert manifest["plan"]["sha256"] == hashlib.sha256(Path(plan_path).read_bytes()).hexdigest()
assert manifest["input"]["sha256"] == hashlib.sha256(Path(input_path).read_bytes()).hexdigest()
assert manifest["output"]["sha256"] == hashlib.sha256(Path(predictions_path).read_bytes()).hexdigest()
assert manifest["rows"] == 13825
assert manifest["decoding"]["mode"] == "no_term"
assert manifest["decoding"]["do_sample"] is False
assert manifest["decoding"]["batch_size"] == 4
expected_eos = {
    "qwen3-30b-a3b": [151645, 151643],
    "gemma4-31b": [1, 106, 50],
}
assert manifest["decoding"]["eos_token_ids"] == expected_eos[model_key]
print("FAILURE_MINING_V3_PREDICTIONS_PASS", manifest["rows"])
PY

export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
mkdir -p "$MODEL_DIR" "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

"$PYTHON" -m experiments.contextual_dora.failure_mining score \
  --predictions "$PREDICTIONS" \
  --all-pairs "$ALL_PAIRS" \
  --selected-pairs "$SELECTED_PAIRS" \
  --manifest "$SELECTION_MANIFEST" \
  --min-scorable-documents 10 \
  --min-failure-rate 0.6

"$PYTHON" - "$MODEL_KEY" "$SELECTION_MANIFEST" <<'PY'
import json
import sys
from pathlib import Path

model_key, selection_path = sys.argv[1:]
selection = json.loads(Path(selection_path).read_text(encoding="utf-8"))
assert selection["min_scorable_documents"] == 10
assert selection["min_document_failure_rate"] == 0.6
assert selection["counts"]["scored_pairs"] == 1385
print(
    "FAILURE_MINED_V3_SELECTION_COMPLETE",
    json.dumps({
        "model_key": model_key,
        "scored_pairs": selection["counts"]["scored_pairs"],
        "selected_pairs": selection["counts"]["selected_pairs"],
        "selected_document_failure_rates": selection["selected_document_failure_rates"],
    }, sort_keys=True),
)
PY
