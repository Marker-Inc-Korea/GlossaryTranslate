from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import (
    read_json,
    read_jsonl,
    sha256_file,
    text_fingerprint,
    write_json,
)
from experiments.contextual_dora.select_joint_failures import (
    MODEL_KEYS,
    SUPPORTED_MODEL_KEYS,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Freeze one shared context-expansion plan"
    )
    parser.add_argument("--source-template", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument(
        "--model-key",
        action="append",
        choices=SUPPORTED_MODEL_KEYS,
        help="Two model keys; defaults to the preserved Qwen3/Gemma v5 pair",
    )
    parser.add_argument("--expected-pairs", type=int, default=340)
    parser.add_argument("--minimum-failed-documents", type=int, default=4)
    parser.add_argument(
        "--selection-source", default="joint_base_failure_mining_v5"
    )
    parser.add_argument(
        "--mining-documents",
        type=Path,
        help="Override the source template's excluded mining-document list",
    )
    parser.add_argument(
        "--mining-rows",
        type=Path,
        help="Override the source template's excluded mining rows",
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def build_joint_expansion_plan(
    *,
    source_template_path: Path,
    selection_path: Path,
    selection_manifest_path: Path,
    output_root: str,
    model_keys: tuple[str, str] = MODEL_KEYS,
    expected_pairs: int = 340,
    minimum_failed_documents: int = 4,
    selection_source: str = "joint_base_failure_mining_v5",
    mining_documents_path: Path | None = None,
    mining_rows_path: Path | None = None,
) -> dict[str, Any]:
    if len(model_keys) != 2 or len(set(model_keys)) != 2:
        raise ValueError("exactly two distinct model keys are required")
    if not set(model_keys) <= set(SUPPORTED_MODEL_KEYS):
        raise ValueError("unsupported model key in joint expansion plan")
    if expected_pairs < 1:
        raise ValueError("expected pair count must be positive")
    if not 1 <= minimum_failed_documents <= 10:
        raise ValueError("minimum failed documents must be between one and ten")
    if not selection_source:
        raise ValueError("selection source must not be empty")
    if (mining_documents_path is None) != (mining_rows_path is None):
        raise ValueError("mining document and row overrides must be provided together")

    template = read_json(source_template_path)
    selection_manifest = read_json(selection_manifest_path)
    if selection_manifest.get("difficulty_uses_frequency_or_token_saving") is not False:
        raise ValueError("joint selection uses an ineligible difficulty score")
    if selection_manifest.get("models") != list(model_keys):
        raise ValueError("joint selection does not declare both models")
    if selection_manifest.get("documents_per_pair_per_model") != 10:
        raise ValueError("joint selection does not use ten documents per model")
    if (
        selection_manifest.get("minimum_failed_documents_per_model")
        != minimum_failed_documents
    ):
        raise ValueError("joint selection uses a different omission floor")
    if (
        selection_manifest.get("counts", {}).get("selected_pairs")
        != expected_pairs
    ):
        raise ValueError("joint selection contains the wrong number of pairs")
    if selection_manifest.get("output", {}).get("sha256") != sha256_file(
        selection_path
    ):
        raise ValueError("joint selected-pair hash differs from its manifest")

    rows = list(read_jsonl(selection_path))
    if len(rows) != expected_pairs or len(
        {str(row.get("pair_id") or "") for row in rows}
    ) != expected_pairs:
        raise ValueError("joint selection requires the declared unique pair IDs")
    for expected_rank, row in enumerate(rows, 1):
        failures = row.get("model_failed_documents") or {}
        if set(failures) != set(model_keys) or min(
            map(int, failures.values())
        ) < minimum_failed_documents:
            raise ValueError("joint selected pair is below the per-model omission floor")
        if row.get("joint_rank") != expected_rank or row.get("selected") is not True:
            raise ValueError("joint selected pairs are not in declared rank order")

    inputs = copy.deepcopy(template["inputs"])
    selection_spec = {
        "path": str(selection_path),
        "sha256": sha256_file(selection_path),
        "pairs": expected_pairs,
        "selection_manifest": {
            "path": str(selection_manifest_path),
            "sha256": sha256_file(selection_manifest_path),
        },
    }
    inputs["selected_pairs"] = {
        model_key: copy.deepcopy(selection_spec) for model_key in model_keys
    }
    inputs["selection_plan"] = {
        "path": str(selection_manifest_path),
        "sha256": sha256_file(selection_manifest_path),
    }
    if mining_documents_path is not None and mining_rows_path is not None:
        document_ids = {
            line.strip()
            for line in mining_documents_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        mining_rows = list(read_jsonl(mining_rows_path))
        source_fingerprints = {
            text_fingerprint(str(row.get("source") or "")) for row in mining_rows
        }
        inputs["mining_documents"] = {
            "path": str(mining_documents_path),
            "sha256": sha256_file(mining_documents_path),
            "count": len(document_ids),
        }
        inputs["mining_rows"] = {
            "path": str(mining_rows_path),
            "sha256": sha256_file(mining_rows_path),
            "rows": len(mining_rows),
            "role": (
                "exclude every exact failure-mining source fingerprint across "
                "all supplemental corpora"
            ),
            "unique_source_fingerprints": len(source_fingerprints),
        }

    stop_conditions = [
        "joint selected-pair or manifest SHA-256 mismatch",
        f"fewer or more than {expected_pairs} shared semantic pairs",
        (
            "any pair with fewer than "
            f"{minimum_failed_documents} expected-target omissions in either "
            "model's ten documents"
        ),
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
            f"one shared {expected_pairs}-pair full-corpus context expansion selected only "
            "from expected-target omissions by both deterministic base models"
        ),
        "predecessor": {
            "path": str(source_template_path),
            "sha256": sha256_file(source_template_path),
            "preservation": "the completed model-specific v4 data remains unchanged",
        },
        "selection_source": selection_source,
        "selection": {
            "shared_across_models": True,
            "pairs": expected_pairs,
            "expected_target_present_in_reference": True,
            "base_no_term_output_omission": {
                "documents_per_pair_per_model": 10,
                "minimum_omissions_per_model": minimum_failed_documents,
                "minimum_rate_per_model": minimum_failed_documents / 10,
            },
            "frequency_or_token_saving_difficulty_score": False,
            "ranking": selection_manifest["ranking"],
        },
        "inputs": inputs,
        "quality_filters": copy.deepcopy(template["quality_filters"]),
        "split": copy.deepcopy(template["split"]),
        "data_sufficiency_gate": copy.deepcopy(template["data_sufficiency_gate"]),
        "output_identity_gate": {
            "models": list(model_keys),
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
        model_keys=tuple(args.model_key or MODEL_KEYS),
        expected_pairs=args.expected_pairs,
        minimum_failed_documents=args.minimum_failed_documents,
        selection_source=args.selection_source,
        mining_documents_path=args.mining_documents,
        mining_rows_path=args.mining_rows,
    )
    write_json(args.output, plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
