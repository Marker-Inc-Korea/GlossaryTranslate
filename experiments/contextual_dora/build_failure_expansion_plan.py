from __future__ import annotations

import argparse
import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import (
    read_json,
    read_jsonl,
    resolve_path,
    sha256_file,
    write_json,
)

MODEL_KEYS = ("qwen3-30b-a3b", "gemma4-31b")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Freeze a v3 full-corpus failure-mined data-expansion plan"
    )
    parser.add_argument("--source-template", type=Path, required=True)
    parser.add_argument("--selection-plan", type=Path, required=True)
    parser.add_argument("--mining-root", type=Path, required=True)
    parser.add_argument("--mining-documents", type=Path, required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _validated_selection(
    selected_path: Path,
    manifest_path: Path,
    *,
    expected_scored_pairs: int,
    minimum_scorable_documents: int,
    minimum_document_failure_rate: float,
) -> tuple[int, str, str]:
    manifest = read_json(manifest_path)
    selected_sha256 = sha256_file(selected_path)
    if manifest.get("uses_frequency_or_token_saving_score") is not False:
        raise ValueError("selection manifest uses an ineligible difficulty score")
    if manifest.get("min_scorable_documents") != minimum_scorable_documents:
        raise ValueError("selection manifest has the wrong document evidence floor")
    if manifest.get("min_document_failure_rate") != minimum_document_failure_rate:
        raise ValueError("selection manifest has the wrong omission-rate threshold")
    if manifest.get("counts", {}).get("scored_pairs") != expected_scored_pairs:
        raise ValueError("selection manifest has the wrong scored-pair count")
    if (
        manifest.get("outputs", {}).get("selected_pairs", {}).get("sha256")
        != selected_sha256
    ):
        raise ValueError("selected-pair hash differs from its selection manifest")

    rows = list(read_jsonl(selected_path))
    if len(rows) != manifest.get("counts", {}).get("selected_pairs"):
        raise ValueError("selected-pair row count differs from its manifest")
    pair_ids = {str(row.get("pair_id") or "") for row in rows}
    if "" in pair_ids or len(pair_ids) != len(rows):
        raise ValueError("selected pairs require unique non-empty pair IDs")
    for row in rows:
        if row.get("selected") is not True:
            raise ValueError("selected-pair file contains an unselected row")
        if row.get("scored_documents") != minimum_scorable_documents:
            raise ValueError("selected pair does not have exact document evidence")
        minimum_failed = int(
            minimum_scorable_documents * minimum_document_failure_rate
        )
        if int(row.get("failed_documents", -1)) < minimum_failed:
            raise ValueError("selected pair has too few failed documents")
        if float(row.get("document_failure_rate", -1)) < minimum_document_failure_rate:
            raise ValueError("selected pair is below the omission-rate threshold")
        if (
            row.get("selection_reason")
            != "base_expected_target_omission_rate_meets_threshold"
        ):
            raise ValueError("selected pair has an unexpected selection reason")
    return len(rows), selected_sha256, sha256_file(manifest_path)


def build_expansion_plan(
    *,
    source_template_path: Path,
    selection_plan_path: Path,
    selected_paths: Mapping[str, Path],
    selection_manifest_paths: Mapping[str, Path],
    mining_documents_path: Path,
    output_root: str,
    root: Path,
    expected_scored_pairs: int = 1_385,
) -> dict[str, Any]:
    source_template = read_json(source_template_path)
    selection_plan = read_json(selection_plan_path)
    selection = selection_plan.get("selection", {})
    minimum_scorable_documents = int(selection.get("minimum_scorable_documents", 0))
    minimum_failed_documents = int(selection.get("minimum_failed_documents", 0))
    minimum_document_failure_rate = float(
        selection.get("minimum_document_failure_rate", -1)
    )
    if (
        minimum_scorable_documents != 10
        or minimum_failed_documents != 6
        or minimum_document_failure_rate != 0.6
    ):
        raise ValueError("selection plan is not the declared ten-document 6-of-10 rule")
    if selection.get("frequency_score") is not False:
        raise ValueError("selection plan permits frequency as a difficulty score")
    if set(selected_paths) != set(MODEL_KEYS) or set(selection_manifest_paths) != set(
        MODEL_KEYS
    ):
        raise ValueError("both declared model-specific selections are required")

    selected_inputs = {}
    selected_counts = {}
    for model_key in MODEL_KEYS:
        selected_path = resolve_path(str(selected_paths[model_key]), root=root)
        manifest_path = resolve_path(
            str(selection_manifest_paths[model_key]), root=root
        )
        count, selected_sha256, manifest_sha256 = _validated_selection(
            selected_path,
            manifest_path,
            expected_scored_pairs=expected_scored_pairs,
            minimum_scorable_documents=minimum_scorable_documents,
            minimum_document_failure_rate=minimum_document_failure_rate,
        )
        selected_counts[model_key] = count
        selected_inputs[model_key] = {
            "path": str(selected_paths[model_key]),
            "sha256": selected_sha256,
            "pairs": count,
            "selection_manifest": {
                "path": str(selection_manifest_paths[model_key]),
                "sha256": manifest_sha256,
            },
        }

    mining_path = resolve_path(str(mining_documents_path), root=root)
    mining_documents = {
        line.strip()
        for line in mining_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if not mining_documents:
        raise ValueError("failure-mining document exclusion set is empty")

    source_inputs = source_template["inputs"]
    return {
        "schema_version": 1,
        "scope": (
            "full-corpus context expansion for model-specific v3 term pairs selected "
            "only by deterministic base expected-target omissions"
        ),
        "selection_source": "frozen_model_specific_base_failure_mining_v3",
        "selection": {
            "frozen": True,
            "model_specific_pairs": selected_counts,
            "expected_target_present_in_reference": True,
            "base_no_term_output_omission": {
                "documents_per_pair": minimum_scorable_documents,
                "minimum_omissions": minimum_failed_documents,
                "minimum_rate": minimum_document_failure_rate,
            },
            "frequency_or_token_saving_difficulty_score": False,
            "semantic_backfill": False,
        },
        "inputs": {
            "selection_plan": {
                "path": str(selection_plan_path),
                "sha256": sha256_file(
                    resolve_path(str(selection_plan_path), root=root)
                ),
            },
            "selected_pairs": selected_inputs,
            "mining_documents": {
                "path": str(mining_documents_path),
                "sha256": sha256_file(mining_path),
                "count": len(mining_documents),
            },
            "evaluation_config": copy.deepcopy(source_inputs["evaluation_config"]),
            "unpc": copy.deepcopy(source_inputs["unpc"]),
            "wikimedia": copy.deepcopy(source_inputs["wikimedia"]),
        },
        "quality_filters": copy.deepcopy(source_template["quality_filters"]),
        "split": {
            "method": "document SHA-256",
            "seed": "failure-selected-data-v3",
            "train_ratio": 0.8,
            "validation_ratio": 0.1,
            "test_ratio": 0.1,
        },
        "data_sufficiency_gate": {
            "minimum_train_rows": 430_880,
            "minimum_train_ready_pairs": 64,
            "train_ready_pair": {
                "minimum_train_rows": 50,
                "minimum_train_documents": 30,
                "minimum_validation_documents": 5,
                "minimum_test_documents": 5,
            },
            "reason": (
                "match the 430,880-row aggregate reference-method scale and retain "
                "at least 64 independently document-supported hard pairs"
            ),
        },
        "output_root": output_root,
        "stop_conditions": [
            "any selected-pair or selection-manifest SHA-256 mismatch",
            "any pair selected by a score other than the ten-document 6-of-10 base omission rule",
            "any failure-mining document in an expanded UN split",
            "any fixed TICO/WMT source fingerprint in output",
            "any document overlap across train, validation, and test",
            "fewer than 430880 training rows or fewer than 64 train-ready pairs",
        ],
        "gpu_work": False,
        "raw_text_redistributed": False,
    }


def main() -> int:
    args = _parser().parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite expansion plan: {args.output}")
    selected_paths = {
        model_key: args.mining_root / model_key / "selected_pairs.jsonl"
        for model_key in MODEL_KEYS
    }
    selection_manifest_paths = {
        model_key: args.mining_root / model_key / "selection_manifest.json"
        for model_key in MODEL_KEYS
    }
    plan = build_expansion_plan(
        source_template_path=args.source_template,
        selection_plan_path=args.selection_plan,
        selected_paths=selected_paths,
        selection_manifest_paths=selection_manifest_paths,
        mining_documents_path=args.mining_documents,
        output_root=args.output_root,
        root=Path.cwd(),
    )
    write_json(args.output, plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
