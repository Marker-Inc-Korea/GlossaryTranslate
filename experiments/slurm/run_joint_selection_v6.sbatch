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
if [[ -e "$SELECTION" || -e "$MANIFEST" || -e "$GRID" ]]; then
  echo "Refusing to overwrite v6 joint-selection outputs" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR"
mkdir -p "$(dirname "$SELECTION")" "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

"$PYTHON" - "$QWEN/all_pairs.jsonl" "$GEMMA/all_pairs.jsonl" "$GRID" <<'PY'
import json
import sys
from pathlib import Path

from experiments.contextual_dora.common import read_jsonl, write_json

paths = [Path(sys.argv[1]), Path(sys.argv[2])]
models = [
    {str(row["pair_id"]): int(row["failed_documents"]) for row in read_jsonl(path)}
    for path in paths
]
if set(models[0]) != set(models[1]):
    raise SystemExit("Qwen4 and Gemma4 scored pair inventories differ")
grid = {
    str(threshold): sum(
        min(models[0][pair_id], models[1][pair_id]) >= threshold
        for pair_id in models[0]
    )
    for threshold in range(1, 11)
}
write_json(
    Path(sys.argv[3]),
    {
        "schema_version": 1,
        "criterion": "joint minimum expected-target omissions across ten documents",
        "jointly_eligible_pairs": grid,
        "target_pairs": 500,
        "declared_threshold": 4,
        "candidate_evidence_floor_documents": 250,
        "status": "PASS" if grid["4"] >= 500 else "INSUFFICIENT_AT_DECLARED_THRESHOLD",
    },
)
print("JOINT_CRITERION_GRID_V6", json.dumps(grid, sort_keys=True), flush=True)
PY

"$PYTHON" - "$GRID" <<'PY'
import json
import sys
from pathlib import Path

grid = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))[
    "jointly_eligible_pairs"
]
if grid["4"] < 500:
    raise SystemExit("fewer than 500 pairs satisfy the unchanged 4-of-10 rule")
PY

"$PYTHON" -m experiments.contextual_dora.select_joint_failures \
  --model-key qwen4-35b-a3b \
  --model-key gemma4-31b \
  --qwen4-35b-a3b-all-pairs "$QWEN/all_pairs.jsonl" \
  --qwen4-35b-a3b-selection-manifest "$QWEN/selection_manifest.json" \
  --gemma4-31b-all-pairs "$GEMMA/all_pairs.jsonl" \
  --gemma4-31b-selection-manifest "$GEMMA/selection_manifest.json" \
  --minimum-failed-documents 4 \
  --selected-pairs 500 \
  --output "$SELECTION" \
  --manifest "$MANIFEST"

echo "JOINT_SELECTION_V6=PASS"
