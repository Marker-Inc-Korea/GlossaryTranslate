#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-floor300-v6
#SBATCH --partition=batch
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/glossaryrag-floor300-v6-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"

PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
AUDIT_ROOT="$PROJECT_DIR/results/contextual-dora-term-scale-audit-v6"
OUTPUT_ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v6/mining-floor300"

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
  --minimum-reference-documents 300 \
  --required-probe-documents 10

echo "FAILURE_MINING_FLOOR300_V6=PASS"
