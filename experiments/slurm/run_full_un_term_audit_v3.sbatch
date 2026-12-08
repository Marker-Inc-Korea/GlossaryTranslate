#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-term-audit-v3
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/glossaryrag-term-audit-v3-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${UN_ROOT:?Set UN_ROOT to the extracted UN Parallel Corpus six-way directory}"
: "${UN_THESAURUS:?Set UN_THESAURUS to the downloaded UN Thesaurus TTL file}"

PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
PLAN="$PROJECT_DIR/experiments/contextual_dora/term_scale_audit_plan_v3.json"
EVALUATION_CONFIG="$PROJECT_DIR/experiments/tokenizer_embedding/studies.json"
OUTPUT_ROOT="$PROJECT_DIR/results/contextual-dora-term-scale-audit-v3"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "The term audit must be submitted without a GPU allocation" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before the audit" >&2
  exit 2
fi
for path in \
  "$PLAN" \
  "$EVALUATION_CONFIG" \
  "$UN_THESAURUS" \
  "$UN_ROOT/UNv1.0.6way.ids" \
  "$UN_ROOT/UNv1.0.6way.en" \
  "$UN_ROOT/UNv1.0.6way.es" \
  "$UN_ROOT/UNv1.0.6way.ru" \
  "$UN_ROOT/UNv1.0.6way.zh"; do
  test -s "$path" || { echo "Missing term-audit input: $path" >&2; exit 2; }
done
if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "Refusing to overwrite term-audit output: $OUTPUT_ROOT" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
mkdir -p "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

"$PYTHON" -m experiments.contextual_dora.audit_full_un_terms \
  --ids "$UN_ROOT/UNv1.0.6way.ids" \
  --en "$UN_ROOT/UNv1.0.6way.en" \
  --es "$UN_ROOT/UNv1.0.6way.es" \
  --ru "$UN_ROOT/UNv1.0.6way.ru" \
  --zh "$UN_ROOT/UNv1.0.6way.zh" \
  --termbase "$UN_THESAURUS" \
  --evaluation-config "$EVALUATION_CONFIG" \
  --output-root "$OUTPUT_ROOT" \
  --probe-documents 10 \
  --probe-seed full-un-failure-mining-v3 \
  --progress-rows 100000

"$PYTHON" - "$PLAN" "$OUTPUT_ROOT/full-un-coverage-summary.json" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
summary = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
assert summary["aligned_rows"] == plan["corpus"]["expected_aligned_rows"]
assert summary["pair_inventory"] == plan["inventory"]["expected_pair_count"]
assert summary["probe_documents_per_pair_cap"] == 10
assert summary["matching"]["frequency_or_token_saving_used_for_selection"] is False
print("FULL_UN_TERM_AUDIT_V3=PASS", json.dumps({
    "pairs": summary["pair_inventory"],
    "matched_pairs": summary["pairs_with_reference_matches"],
    "document_threshold_counts": summary["document_threshold_counts"],
    "unique_probe_rows": summary["unique_probe_rows"],
}, sort_keys=True))
PY
