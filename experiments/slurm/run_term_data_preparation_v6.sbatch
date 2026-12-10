#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-term-data-v6
#SBATCH --partition=batch
#SBATCH --cpus-per-task=2
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/glossaryrag-term-data-v6-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"
: "${UN_ROOT:?Set UN_ROOT to the extracted UN Parallel Corpus six-way directory}"
: "${UN_THESAURUS:?Set UN_THESAURUS to the downloaded UN Thesaurus TTL file}"
: "${AGROVOC:?Set AGROVOC to the official AGROVOC core N-Triples ZIP}"

PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
PLAN="$PROJECT_DIR/experiments/contextual_dora/failure_mined_plan_v6.json"
EVALUATION_CONFIG="$PROJECT_DIR/experiments/tokenizer_embedding/studies.json"
AUDIT_ROOT="$PROJECT_DIR/results/contextual-dora-term-scale-audit-v6"
RUN_ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v6"
MINING_ROOT="$RUN_ROOT/mining"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "The v6 term data job must run without a GPU allocation" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before the data job" >&2
  exit 2
fi
for path in \
  "$PLAN" \
  "$EVALUATION_CONFIG" \
  "$UN_THESAURUS" \
  "$AGROVOC" \
  "$UN_ROOT/UNv1.0.6way.ids" \
  "$UN_ROOT/UNv1.0.6way.en" \
  "$UN_ROOT/UNv1.0.6way.es" \
  "$UN_ROOT/UNv1.0.6way.ru" \
  "$UN_ROOT/UNv1.0.6way.zh"; do
  test -s "$path" || { echo "Missing v6 term-data input: $path" >&2; exit 2; }
done
if [[ -e "$AUDIT_ROOT" || -e "$MINING_ROOT" ]]; then
  echo "Refusing to overwrite v6 term-data outputs" >&2
  exit 2
fi

"$PYTHON" - "$PLAN" "$UN_THESAURUS" "$AGROVOC" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = {row["name"]: row["sha256"] for row in plan["term_inventory"]["sources"]}
actual_un = hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
actual_agrovoc = hashlib.sha256(Path(sys.argv[3]).read_bytes()).hexdigest()
assert actual_un == expected["United Nations Thesaurus 2026-10-15"]
assert actual_agrovoc == expected["AGROVOC Core"]
print("TERMBASE_HASHES_V6=PASS", flush=True)
PY

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
mkdir -p "$PROJECT_DIR/logs" "$RUN_ROOT"
cd "$PROJECT_DIR"

"$PYTHON" -m experiments.contextual_dora.audit_full_un_terms \
  --ids "$UN_ROOT/UNv1.0.6way.ids" \
  --en "$UN_ROOT/UNv1.0.6way.en" \
  --es "$UN_ROOT/UNv1.0.6way.es" \
  --ru "$UN_ROOT/UNv1.0.6way.ru" \
  --zh "$UN_ROOT/UNv1.0.6way.zh" \
  --termbase "$UN_THESAURUS" \
  --agrovoc "$AGROVOC" \
  --evaluation-config "$EVALUATION_CONFIG" \
  --output-root "$AUDIT_ROOT" \
  --probe-documents 10 \
  --probe-seed full-un-failure-mining-v6-qwen4-gemma4 \
  --progress-rows 100000

"$PYTHON" -m experiments.contextual_dora.build_full_failure_mining_input \
  --inventory "$AUDIT_ROOT/all-pairs.jsonl" \
  --coverage "$AUDIT_ROOT/full-un-pair-coverage.jsonl" \
  --probe-candidates "$AUDIT_ROOT/probe-candidates.jsonl" \
  --output "$MINING_ROOT/input.jsonl" \
  --eligible-pairs "$MINING_ROOT/eligible-pairs.jsonl" \
  --mining-documents "$MINING_ROOT/document-ids.txt" \
  --manifest "$MINING_ROOT/manifest.json" \
  --minimum-reference-documents 75 \
  --required-probe-documents 10

"$PYTHON" - "$PLAN" "$AUDIT_ROOT/full-un-coverage-summary.json" "$MINING_ROOT/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
audit = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
mining = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
assert audit["aligned_rows"] == plan["corpus_audit"]["expected_aligned_rows"]
assert audit["pair_inventory"] == plan["term_inventory"]["exact_merged_directional_pairs"]
assert mining["coverage_filter"]["minimum_reference_documents"] == 75
assert mining["probes"]["required_documents_per_pair"] == 10
assert mining["probes"]["pair_document_probes"] == 10 * mining["coverage_filter"]["eligible_pairs"]
print(
    "TERM_DATA_PREPARATION_V6=PASS",
    json.dumps(
        {
            "inventory": audit["pair_inventory"],
            "matched_pairs": audit["pairs_with_reference_matches"],
            "eligible_pairs": mining["coverage_filter"]["eligible_pairs"],
            "probe_rows": mining["probes"]["rows"],
            "probe_documents": mining["probes"]["documents"],
        },
        sort_keys=True,
    ),
    flush=True,
)
PY
