#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-select-v6
#SBATCH --partition=batch
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/glossaryrag-select-v6-%j.log

set -euo pipefail

: "${PROJECT_DIR:?Set PROJECT_DIR to the committed repository root}"

PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
ROOT="$PROJECT_DIR/results/contextual-dora-failure-mined-v6"
QWEN="$ROOT/mining-floor250/models/qwen4-35b-a3b"
GEMMA="$ROOT/mining-floor250/models/gemma4-31b"
SELECTION="$ROOT/selection/shared-500-pairs.jsonl"
MANIFEST="$ROOT/selection/shared-500-pairs.manifest.json"
GRID="$ROOT/selection/joint-criterion-grid-floor250.json"
ELIGIBLE="$ROOT/selection/eligible-pairs-at-selected-evidence-floor.jsonl"
COVERAGE="$PROJECT_DIR/results/contextual-dora-term-scale-audit-v6/full-un-pair-coverage.jsonl"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Joint selection must run without a GPU allocation" >&2
  exit 2
fi
if ! git -C "$PROJECT_DIR" diff --quiet || ! git -C "$PROJECT_DIR" diff --cached --quiet; then
  echo "Tracked Git changes must be committed before joint selection" >&2
  exit 2
fi
for model_root in "$QWEN" "$GEMMA"; do
  for name in all_pairs.jsonl selection_manifest.json; do
    test -s "$model_root/$name" || { echo "Missing v6 model result: $model_root/$name" >&2; exit 2; }
  done
done
test -s "$COVERAGE" || { echo "Missing v6 pair coverage: $COVERAGE" >&2; exit 2; }
if [[ -e "$SELECTION" || -e "$MANIFEST" || -e "$GRID" || -e "$ELIGIBLE" ]]; then
  echo "Refusing to overwrite v6 joint-selection outputs" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
mkdir -p "$(dirname "$SELECTION")" "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

"$PYTHON" - "$QWEN/all_pairs.jsonl" "$GEMMA/all_pairs.jsonl" \
  "$COVERAGE" "$GRID" "$ELIGIBLE" <<'PY'
import json
import sys
from pathlib import Path

from experiments.contextual_dora.common import read_jsonl, write_json, write_jsonl

paths = [Path(sys.argv[1]), Path(sys.argv[2])]
coverage_path = Path(sys.argv[3])
grid_path = Path(sys.argv[4])
eligible_path = Path(sys.argv[5])
models = [
    {str(row["pair_id"]): int(row["failed_documents"]) for row in read_jsonl(path)}
    for path in paths
]
if set(models[0]) != set(models[1]):
    raise SystemExit("Qwen4 and Gemma4 scored pair inventories differ")
coverage = {
    str(row["pair_id"]): int(row["reference_documents"])
    for row in read_jsonl(coverage_path)
}
if not set(models[0]) <= set(coverage):
    raise SystemExit("model results contain pairs missing from corpus coverage")
grid = {
    str(threshold): sum(
        min(models[0][pair_id], models[1][pair_id]) >= threshold
        for pair_id in models[0]
    )
    for threshold in range(1, 11)
}
hard_pairs = {
    pair_id
    for pair_id in models[0]
    if min(models[0][pair_id], models[1][pair_id]) >= 4
}
evidence_grid = {
    str(floor): sum(coverage[pair_id] >= floor for pair_id in hard_pairs)
    for floor in range(300, 249, -5)
}
selected_floor = next(
    (floor for floor in range(300, 249, -5) if evidence_grid[str(floor)] >= 500),
    None,
)
write_json(
    grid_path,
    {
        "schema_version": 1,
        "criterion": "joint minimum expected-target omissions across ten documents",
        "jointly_eligible_pairs": grid,
        "target_pairs": 500,
        "declared_threshold": 4,
        "candidate_evidence_floor_documents": 250,
        "evidence_floor_selection_rule": (
            "highest five-document-step reference-document floor from 300 down to 250 that "
            "retains at least 500 joint 4-of-10 pairs"
        ),
        "joint_4_of_10_pairs_by_evidence_floor": evidence_grid,
        "selected_evidence_floor_documents": selected_floor,
        "status": "PASS" if selected_floor is not None else "INSUFFICIENT_AT_250",
    },
)
if selected_floor is not None:
    write_jsonl(
        eligible_path,
        (
            {"pair_id": pair_id, "reference_documents": coverage[pair_id]}
            for pair_id in sorted(models[0])
            if coverage[pair_id] >= selected_floor
        ),
    )
print("JOINT_CRITERION_GRID_V6", json.dumps(grid, sort_keys=True), flush=True)
print(
    "JOINT_EVIDENCE_FLOOR_V6",
    json.dumps({"selected_floor": selected_floor, "hard_pairs": evidence_grid.get(str(selected_floor))}),
    flush=True,
)
PY

"$PYTHON" - "$GRID" <<'PY'
import json
import sys
from pathlib import Path

grid = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if grid["status"] != "PASS":
    raise SystemExit("fewer than 500 pairs satisfy the unchanged 4-of-10 rule")
PY

"$PYTHON" -m experiments.contextual_dora.select_joint_failures \
  --model-key qwen4-35b-a3b \
  --model-key gemma4-31b \
  --qwen4-35b-a3b-all-pairs "$QWEN/all_pairs.jsonl" \
  --qwen4-35b-a3b-selection-manifest "$QWEN/selection_manifest.json" \
  --gemma4-31b-all-pairs "$GEMMA/all_pairs.jsonl" \
  --gemma4-31b-selection-manifest "$GEMMA/selection_manifest.json" \
  --eligible-pairs "$ELIGIBLE" \
  --minimum-failed-documents 4 \
  --selected-pairs 500 \
  --output "$SELECTION" \
  --manifest "$MANIFEST"

echo "JOINT_SELECTION_V6=PASS"
