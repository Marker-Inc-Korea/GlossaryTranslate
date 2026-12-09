#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-failure-expand-v5
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/glossaryrag-failure-expand-v5-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"

PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_data_expansion_plan_v5.json"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v5-joint"
DATA_ROOT="$ROOT/data"
SELECTION_ROOT="$ROOT/selection"
SELECTED="$SELECTION_ROOT/selected_pairs.jsonl"
SELECTION_RESULT="$PROJECT_DIR/experiments/contextual_dora/failure_mined_joint_selection_result_v5.json"
MINING_ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v3/mining"
MINING_DOCUMENTS="$MINING_ROOT/documents.txt"
MINING_ROWS="$MINING_ROOT/input.jsonl"
EVALUATION_CONFIG="$PROJECT_DIR/experiments/tokenizer_embedding/studies.json"

if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before context expansion" >&2
  exit 2
fi
for path in "$PLAN" "$SELECTED" "$SELECTION_RESULT" "$MINING_DOCUMENTS" \
  "$MINING_ROWS" "$EVALUATION_CONFIG"; do
  test -s "$path" || { echo "Missing declared v5 expansion input: $path" >&2; exit 2; }
done
test "$(wc -l < "$SELECTED")" -eq 340 || {
  echo "The joint v5 selection must contain exactly 340 pairs" >&2
  exit 2
}
test ! -e "$DATA_ROOT" || {
  echo "Refusing to overwrite expanded v5 data: $DATA_ROOT" >&2
  exit 2
}

export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
mkdir -p "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

"$PYTHON" -m experiments.contextual_dora.expand_failure_contexts --plan "$PLAN"

for model_key in qwen3-30b-a3b gemma4-31b; do
  "$PYTHON" -m experiments.contextual_dora.validate_failure_data \
    --manifest "$DATA_ROOT/$model_key/manifest.json" \
    --selected-pairs "$SELECTED" \
    --mining-documents "$MINING_DOCUMENTS" \
    --mining-rows "$MINING_ROWS" \
    --evaluation-config "$EVALUATION_CONFIG" \
    --output "$DATA_ROOT/$model_key/preflight.json"
done

"$PYTHON" - "$DATA_ROOT" <<'PY'
import json
import sys
from pathlib import Path

from experiments.contextual_dora.common import sha256_file

root = Path(sys.argv[1])
aggregate = json.loads((root / "aggregate.json").read_text(encoding="utf-8"))
models = ("qwen3-30b-a3b", "gemma4-31b")
summary = {}
for model_key in models:
    model = aggregate["models"][model_key]
    preflight = json.loads(
        (root / model_key / "preflight.json").read_text(encoding="utf-8")
    )
    assert model["selected_pairs"] == 340
    assert model["data_sufficiency"]["status"] == "PASS"
    assert model["rows"]["train"] >= 430_880
    assert model["train_ready_pairs"] >= 64
    assert preflight["passed"] is True
    assert preflight["document_overlap_count"] == 0
    assert preflight["fixed_evaluation_overlap_count"] == 0
    assert preflight["mining_document_overlap_count"] == 0
    assert preflight["mining_source_overlap_count"] == 0
    assert preflight["exact_bilingual_duplicate_count"] == 0
    summary[model_key] = {
        "selected_pairs": 340,
        "rows": model["rows"],
        "documents": model["documents"],
        "train_ready_pairs": model["train_ready_pairs"],
        "data_sufficiency": model["data_sufficiency"]["status"],
    }

for filename in ("train.jsonl", "validation.jsonl", "test.jsonl", "pair_coverage.jsonl"):
    hashes = [sha256_file(root / model / filename) for model in models]
    assert hashes[0] == hashes[1], f"model data differs for {filename}"
assert aggregate["models"][models[0]]["rows"] == aggregate["models"][models[1]]["rows"]
assert aggregate["models"][models[0]]["documents"] == aggregate["models"][models[1]]["documents"]

print("FAILURE_CONTEXT_EXPANSION_V5=PASS", json.dumps(summary, sort_keys=True))
PY
