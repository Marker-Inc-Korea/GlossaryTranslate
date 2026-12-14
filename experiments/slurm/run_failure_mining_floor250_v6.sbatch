#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-floor250-v6
#SBATCH --partition=batch
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/glossaryrag-floor250-v6-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"

PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
AUDIT_ROOT="$PROJECT_DIR/results/contextual-dora-term-scale-audit-v6"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v6"
OLD_ROOT="$ROOT/mining-floor300"
OUTPUT_ROOT="$ROOT/mining-floor250"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "The evidence-floor job must run without a GPU allocation" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before deriving the input" >&2
  exit 2
fi
if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "Refusing to overwrite $OUTPUT_ROOT" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
mkdir -p "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

"$PYTHON" -m experiments.contextual_dora.build_full_failure_mining_input \
  --inventory "$AUDIT_ROOT/all-pairs.jsonl" \
  --coverage "$AUDIT_ROOT/full-un-pair-coverage.jsonl" \
  --probe-candidates "$AUDIT_ROOT/probe-candidates.jsonl" \
  --output "$OUTPUT_ROOT/input.jsonl" \
  --eligible-pairs "$OUTPUT_ROOT/eligible-pairs.jsonl" \
  --mining-documents "$OUTPUT_ROOT/document-ids.txt" \
  --manifest "$OUTPUT_ROOT/manifest.json" \
  --minimum-reference-documents 250 \
  --required-probe-documents 10

"$PYTHON" -m experiments.contextual_dora.incremental_failure_mining input \
  --old-input "$OLD_ROOT/input.jsonl" \
  --old-manifest "$OLD_ROOT/manifest.json" \
  --new-input "$OUTPUT_ROOT/input.jsonl" \
  --new-manifest "$OUTPUT_ROOT/manifest.json" \
  --output "$OUTPUT_ROOT/incremental-input.jsonl" \
  --manifest "$OUTPUT_ROOT/incremental-input.manifest.json"

"$PYTHON" - "$OUTPUT_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
full = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
incremental = json.loads(
    (root / "incremental-input.manifest.json").read_text(encoding="utf-8")
)
assert full["coverage_filter"]["minimum_reference_documents"] == 250
assert full["coverage_filter"]["eligible_pairs"] == 4429
assert full["probes"]["rows"] == 43971
assert incremental["counts"] == {
    "old_rows": 39867,
    "relaxed_floor_rows": 43971,
    "reused_rows": 39867,
    "new_rows": 4104,
}
print("FAILURE_MINING_FLOOR250_V6=PASS", flush=True)
PY
