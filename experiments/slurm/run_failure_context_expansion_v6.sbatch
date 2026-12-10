#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-failure-expand-v6
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/glossaryrag-failure-expand-v6-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"

PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v6"
SELECTION="$ROOT/selection/shared-500-pairs.jsonl"
SELECTION_MANIFEST="$ROOT/selection/shared-500-pairs.manifest.json"
MINING_ROOT="$ROOT/mining-floor300"
MINING_DOCUMENTS="$MINING_ROOT/document-ids.txt"
MINING_ROWS="$MINING_ROOT/input.jsonl"
SOURCE_TEMPLATE="$PROJECT_DIR/experiments/contextual_dora/failure_mined_data_expansion_plan_v4.json"
PLAN="$ROOT/plans/data-expansion-plan.json"
DATA_ROOT="$ROOT/data"
EVALUATION_CONFIG="$PROJECT_DIR/experiments/tokenizer_embedding/studies.json"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Context expansion must run without a GPU allocation" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before context expansion" >&2
  exit 2
fi
for path in "$SELECTION" "$SELECTION_MANIFEST" "$MINING_DOCUMENTS" \
  "$MINING_ROWS" "$SOURCE_TEMPLATE" "$EVALUATION_CONFIG"; do
  test -s "$path" || { echo "Missing declared v6 expansion input: $path" >&2; exit 2; }
done
test "$(wc -l < "$SELECTION")" -eq 500 || {
  echo "The v6 selection must contain exactly 500 pairs" >&2
  exit 2
}
if [[ -e "$PLAN" || -e "$DATA_ROOT" ]]; then
  echo "Refusing to overwrite v6 expansion outputs" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
mkdir -p "$(dirname "$PLAN")" "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

"$PYTHON" -m experiments.contextual_dora.build_joint_expansion_plan \
  --source-template "$SOURCE_TEMPLATE" \
  --selection "$SELECTION" \
  --selection-manifest "$SELECTION_MANIFEST" \
  --model-key qwen4-35b-a3b \
  --model-key gemma4-31b \
  --expected-pairs 500 \
  --minimum-failed-documents 4 \
  --selection-source joint_base_failure_mining_v6 \
  --mining-documents "$MINING_DOCUMENTS" \
  --mining-rows "$MINING_ROWS" \
  --output-root results/contextual-dora-failure-mined-v6/data \
  --output "$PLAN"

"$PYTHON" -m experiments.contextual_dora.expand_failure_contexts --plan "$PLAN"

for model_key in qwen4-35b-a3b gemma4-31b; do
  "$PYTHON" -m experiments.contextual_dora.validate_failure_data \
    --manifest "$DATA_ROOT/$model_key/manifest.json" \
    --selected-pairs "$SELECTION" \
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
models = ("qwen4-35b-a3b", "gemma4-31b")
aggregate = json.loads((root / "aggregate.json").read_text(encoding="utf-8"))
for model_key in models:
    model = aggregate["models"][model_key]
    preflight = json.loads(
        (root / model_key / "preflight.json").read_text(encoding="utf-8")
    )
    assert model["selected_pairs"] == 500
    assert model["data_sufficiency"]["status"] == "PASS"
    assert model["rows"]["train"] >= 430_880
    assert model["train_ready_pairs"] >= 64
    assert preflight["passed"] is True
    assert preflight["document_overlap_count"] == 0
    assert preflight["fixed_evaluation_overlap_count"] == 0
    assert preflight["mining_document_overlap_count"] == 0
    assert preflight["mining_source_overlap_count"] == 0
    assert preflight["exact_bilingual_duplicate_count"] == 0
for filename in ("train.jsonl", "validation.jsonl", "test.jsonl", "pair_coverage.jsonl"):
    hashes = [sha256_file(root / model / filename) for model in models]
    assert hashes[0] == hashes[1], f"model data differs for {filename}"
print("FAILURE_CONTEXT_EXPANSION_V6=PASS", flush=True)
PY
