from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import (
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
)
from experiments.contextual_dora.select_joint_failures import MODEL_KEYS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Freeze the shared 340-pair v5 context-expansion plan"
    )
    parser.add_argument("--source-template", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def build_joint_expansion_plan(
    *,
    source_template_path: Path,
    selection_path: Path,
    selection_manifest_path: Path,
    output_root: str,
) -> dict[str, Any]:
    template = read_json(source_template_path)
    selection_manifest = read_json(selection_manifest_path)
    if selection_manifest.get("difficulty_uses_frequency_or_token_saving") is not False:
        raise ValueError("joint selection uses an ineligible difficulty score")
    if selection_manifest.get("models") != list(MODEL_KEYS):
        raise ValueError("joint selection does not declare both models")
    if selection_manifest.get("documents_per_pair_per_model") != 10:
        raise ValueError("joint selection does not use ten documents per model")
    if selection_manifest.get("minimum_failed_documents_per_model") != 4:
        raise ValueError("joint selection is not the declared 4-of-10 rule")
    if selection_manifest.get("counts", {}).get("selected_pairs") != 340:
        raise ValueError("joint selection does not contain exactly 340 pairs")
    if selection_manifest.get("output", {}).get("sha256") != sha256_file(
        selection_path
    ):
        raise ValueError("joint selected-pair hash differs from its manifest")

    rows = list(read_jsonl(selection_path))
    if len(rows) != 340 or len({str(row.get("pair_id") or "") for row in rows}) != 340:
        raise ValueError("joint selection requires 340 unique pair IDs")
    for expected_rank, row in enumerate(rows, 1):
        failures = row.get("model_failed_documents") or {}
        if set(failures) != set(MODEL_KEYS) or min(map(int, failures.values())) < 4:
            raise ValueError("joint selected pair is below the per-model omission floor")
        if row.get("joint_rank") != expected_rank or row.get("selected") is not True:
            raise ValueError("joint selected pairs are not in declared rank order")

    inputs = copy.deepcopy(template["inputs"])
    selection_spec = {
        "path": str(selection_path),
        "sha256": sha256_file(selection_path),
        "pairs": len(rows),
        "selection_manifest": {
            "path": str(selection_manifest_path),
            "sha256": sha256_file(selection_manifest_path),
        },
    }
    inputs["selected_pairs"] = {
        model_key: copy.deepcopy(selection_spec) for model_key in MODEL_KEYS
    }
    inputs["selection_plan"] = {
        "path": str(selection_manifest_path),
        "sha256": sha256_file(selection_manifest_path),
    }

    stop_conditions = [
        "joint selected-pair or manifest SHA-256 mismatch",
        "fewer or more than 340 shared semantic pairs",
        "any pair with fewer than four expected-target omissions in either model's ten documents",
        "any frequency or token-saving semantic difficulty score",
        "any output split or row difference between Qwen and Gemma",
        *[
            value
            for value in template.get("stop_conditions", [])
            if "selected-pair" not in value
            and "6-of-10" not in value
            and "model-specific" not in value
        ],
    ]
    return {
        "schema_version": 1,
        "scope": (
            "one shared 340-pair full-corpus context expansion selected only "
            "from expected-target omissions by both deterministic base models"
        ),
        "predecessor": {
            "path": str(source_template_path),
            "sha256": sha256_file(source_template_path),
            "preservation": "the completed model-specific v4 data remains unchanged",
        },
        "selection_source": "joint_base_failure_mining_v5",
        "selection": {
            "shared_across_models": True,
            "pairs": 340,
            "expected_target_present_in_reference": True,
            "base_no_term_output_omission": {
                "documents_per_pair_per_model": 10,
                "minimum_omissions_per_model": 4,
                "minimum_rate_per_model": 0.4,
            },
            "frequency_or_token_saving_difficulty_score": False,
            "ranking": selection_manifest["ranking"],
        },
        "inputs": inputs,
        "quality_filters": copy.deepcopy(template["quality_filters"]),
        "split": copy.deepcopy(template["split"]),
        "data_sufficiency_gate": copy.deepcopy(template["data_sufficiency_gate"]),
        "output_identity_gate": {
            "models": list(MODEL_KEYS),
            "exact_same_train_validation_test_rows": True,
            "exact_same_pair_coverage": True,
        },
        "output_root": output_root,
        "stop_conditions": stop_conditions,
        "gpu_work": False,
        "raw_text_redistributed": False,
    }


def main() -> int:
    args = _parser().parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite expansion plan: {args.output}")
    plan = build_joint_expansion_plan(
        source_template_path=args.source_template,
        selection_path=args.selection,
        selection_manifest_path=args.selection_manifest,
        output_root=args.output_root,
    )
    write_json(args.output, plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
