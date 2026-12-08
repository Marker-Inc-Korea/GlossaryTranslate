#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-failure-expand-v4
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/glossaryrag-failure-expand-v4-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"

PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_data_expansion_plan_v4.json"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v4-expanded"
DATA_ROOT="$ROOT/data"
MINING_ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v3/mining"
MINING_DOCUMENTS="$MINING_ROOT/documents.txt"
MINING_ROWS="$MINING_ROOT/input.jsonl"
EVALUATION_CONFIG="$PROJECT_DIR/experiments/tokenizer_embedding/studies.json"

if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before context expansion" >&2
  exit 2
fi
for path in "$PLAN" "$MINING_DOCUMENTS" "$MINING_ROWS" "$EVALUATION_CONFIG"; do
  test -s "$path" || { echo "Missing declared expansion input: $path" >&2; exit 2; }
done
for model_key in qwen3-30b-a3b gemma4-31b; do
  test -s "$MINING_ROOT/$model_key/selected_pairs.jsonl" || {
    echo "Missing selected pairs for $model_key" >&2
    exit 2
  }
  test -s "$MINING_ROOT/$model_key/selection_manifest.json" || {
    echo "Missing selection manifest for $model_key" >&2
    exit 2
  }
done
test ! -e "$DATA_ROOT" || {
  echo "Refusing to overwrite expanded v4 data: $DATA_ROOT" >&2
  exit 2
}

export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
mkdir -p "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

"$PYTHON" -m experiments.contextual_dora.expand_failure_contexts --plan "$PLAN"

for model_key in qwen3-30b-a3b gemma4-31b; do
  "$PYTHON" -m experiments.contextual_dora.validate_failure_data \
    --manifest "$DATA_ROOT/$model_key/manifest.json" \
    --selected-pairs "$MINING_ROOT/$model_key/selected_pairs.jsonl" \
    --mining-documents "$MINING_DOCUMENTS" \
    --mining-rows "$MINING_ROWS" \
    --evaluation-config "$EVALUATION_CONFIG" \
    --output "$DATA_ROOT/$model_key/preflight.json"
done

"$PYTHON" - "$DATA_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
aggregate = json.loads((root / "aggregate.json").read_text(encoding="utf-8"))
expected_pairs = {"qwen3-30b-a3b": 315, "gemma4-31b": 289}
summary = {}
for model_key, selected_pairs in expected_pairs.items():
    model = aggregate["models"][model_key]
    preflight = json.loads(
        (root / model_key / "preflight.json").read_text(encoding="utf-8")
    )
    assert model["selected_pairs"] == selected_pairs
    assert model["data_sufficiency"]["status"] == "PASS"
    assert model["rows"]["train"] >= 430_880
    assert model["train_ready_pairs"] >= 64
    assert sum(
        split_rows.get("opus-dgt-v2021-en-es", 0)
        for split_rows in model["source_rows"].values()
    ) > 0
    assert sum(
        split_rows.get("opus-unpc-v1.0-en-es-pairwise", 0)
        for split_rows in model["source_rows"].values()
    ) > 0
    assert preflight["passed"] is True
    assert preflight["document_overlap_count"] == 0
    assert preflight["fixed_evaluation_overlap_count"] == 0
    assert preflight["mining_document_overlap_count"] == 0
    assert preflight["mining_source_overlap_count"] == 0
    assert preflight["exact_bilingual_duplicate_count"] == 0
    summary[model_key] = {
        "selected_pairs": selected_pairs,
        "rows": model["rows"],
        "documents": model["documents"],
        "train_ready_pairs": model["train_ready_pairs"],
        "data_sufficiency": model["data_sufficiency"]["status"],
    }
print("FAILURE_CONTEXT_EXPANSION_V4=PASS", json.dumps(summary, sort_keys=True))
PY
