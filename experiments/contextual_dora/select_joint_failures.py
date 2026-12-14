from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import (
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)

MODEL_KEYS = ("qwen3-30b-a3b", "gemma4-31b")
SUPPORTED_MODEL_KEYS = ("qwen3-30b-a3b", "qwen4-35b-a3b", "gemma4-31b")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Select one shared term-pair set from deterministic base omissions "
            "observed for both declared models"
        )
    )
    parser.add_argument(
        "--model-key",
        action="append",
        choices=SUPPORTED_MODEL_KEYS,
        help="Two model keys; defaults to the preserved Qwen3/Gemma v5 pair",
    )
    for model_key in SUPPORTED_MODEL_KEYS:
        option = model_key.replace("-", "_")
        parser.add_argument(
            f"--{model_key}-all-pairs",
            dest=f"{option}_pairs",
            type=Path,
        )
        parser.add_argument(
            f"--{model_key}-selection-manifest",
            dest=f"{option}_manifest",
            type=Path,
        )
    parser.add_argument("--minimum-failed-documents", type=int, default=4)
    parser.add_argument("--selected-pairs", type=int, default=340)
    parser.add_argument(
        "--eligible-pairs",
        type=Path,
        help="Optional evidence-supported pair inventory applied before selection",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser


def _validated_rows(
    path: Path,
    manifest_path: Path,
    *,
    expected_documents: int,
) -> dict[str, dict[str, Any]]:
    manifest = read_json(manifest_path)
    declared = manifest.get("outputs", {}).get("all_pairs", {})
    if declared.get("sha256") != sha256_file(path):
        raise ValueError(f"all-pairs hash differs from {manifest_path}")
    if manifest.get("uses_frequency_or_token_saving_score") is not False:
        raise ValueError("source selection used an ineligible difficulty score")
    if manifest.get("min_scorable_documents") != expected_documents:
        raise ValueError("source selection used a different document evidence count")

    rows: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        pair_id = str(row.get("pair_id") or "")
        if not pair_id or pair_id in rows:
            raise ValueError("all-pairs input requires unique non-empty pair IDs")
        if row.get("scored_documents") != expected_documents:
            raise ValueError("all-pairs row lacks the exact document evidence count")
        failed = int(row.get("failed_documents", -1))
        if not 0 <= failed <= expected_documents:
            raise ValueError("failed document count is outside the declared range")
        rows[pair_id] = dict(row)
    if len(rows) != manifest.get("counts", {}).get("scored_pairs"):
        raise ValueError("all-pairs row count differs from its source manifest")
    return rows


def select_joint_failures(
    model_rows: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    minimum_failed_documents: int,
    selected_pairs: int,
    expected_documents: int = 10,
    model_keys: tuple[str, str] = MODEL_KEYS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(model_keys) != 2 or len(set(model_keys)) != 2:
        raise ValueError("exactly two distinct model keys are required")
    if set(model_rows) != set(model_keys):
        raise ValueError("both declared model results are required")
    if not 1 <= minimum_failed_documents <= expected_documents:
        raise ValueError("minimum failed documents is outside the declared range")
    if selected_pairs < 1:
        raise ValueError("selected pair count must be positive")

    pair_ids = set(model_rows[model_keys[0]])
    if pair_ids != set(model_rows[model_keys[1]]):
        raise ValueError("the two model results do not contain the same pair IDs")

    eligible: list[tuple[str, list[int]]] = []
    for pair_id in pair_ids:
        rows = [model_rows[model_key][pair_id] for model_key in model_keys]
        identity = {
            (
                str(row.get("source") or ""),
                str(row.get("target") or ""),
                str(row.get("source_lang") or ""),
                str(row.get("target_lang") or ""),
            )
            for row in rows
        }
        if len(identity) != 1 or any(not value for value in next(iter(identity))):
            raise ValueError(f"model results disagree on pair identity {pair_id}")
        failures = [int(row["failed_documents"]) for row in rows]
        if min(failures) >= minimum_failed_documents:
            eligible.append((pair_id, failures))

    eligible.sort(
        key=lambda item: (
            -min(item[1]),
            -sum(item[1]),
            -max(item[1]),
            item[0],
        )
    )
    if len(eligible) < selected_pairs:
        raise ValueError(
            f"only {len(eligible)} jointly eligible pairs; need {selected_pairs}"
        )

    output = []
    for rank, (pair_id, failures) in enumerate(eligible[:selected_pairs], 1):
        source = model_rows[model_keys[0]][pair_id]
        model_failures = dict(zip(model_keys, failures, strict=True))
        minimum = min(failures)
        output.append(
            {
                "pair_id": pair_id,
                "source": source["source"],
                "target": source["target"],
                "source_lang": source["source_lang"],
                "target_lang": source["target_lang"],
                "scored_documents_per_model": expected_documents,
                "model_failed_documents": model_failures,
                "joint_minimum_failed_documents": minimum,
                "joint_total_failed_documents": sum(failures),
                "joint_maximum_failed_documents": max(failures),
                "joint_rank": rank,
                "selected": True,
                "selection_reason": (
                    "expected_target_present_in_reference_and_absent_from_each_"
                    "base_no_term_output_at_joint_threshold"
                ),
            }
        )

    selected_minimums = Counter(
        int(row["joint_minimum_failed_documents"]) for row in output
    )
    selected_totals = Counter(
        int(row["joint_total_failed_documents"]) for row in output
    )
    directions = Counter(
        f'{row["source_lang"]}->{row["target_lang"]}' for row in output
    )
    boundary = eligible[selected_pairs - 1]
    first_excluded = eligible[selected_pairs] if len(eligible) > selected_pairs else None
    stats = {
        "scored_pairs": len(pair_ids),
        "jointly_eligible_pairs": len(eligible),
        "selected_pairs": len(output),
        "selected_joint_minimum_failure_distribution": {
            str(key): value for key, value in sorted(selected_minimums.items())
        },
        "selected_joint_total_failure_distribution": {
            str(key): value for key, value in sorted(selected_totals.items())
        },
        "selected_directions": dict(sorted(directions.items())),
        "last_selected_rank_key": {
            "minimum": min(boundary[1]),
            "total": sum(boundary[1]),
            "maximum": max(boundary[1]),
        },
        "first_excluded_rank_key": (
            {
                "minimum": min(first_excluded[1]),
                "total": sum(first_excluded[1]),
                "maximum": max(first_excluded[1]),
            }
            if first_excluded is not None
            else None
        ),
    }
    return output, stats


def main() -> int:
    args = _parser().parse_args()
    if args.output.exists() or args.manifest.exists():
        raise SystemExit("refusing to overwrite joint selection artifacts")

    model_keys = tuple(args.model_key or MODEL_KEYS)
    if len(model_keys) != 2 or len(set(model_keys)) != 2:
        raise SystemExit("exactly two distinct --model-key values are required")
    pair_paths = {
        model_key: getattr(args, f'{model_key.replace("-", "_")}_pairs')
        for model_key in model_keys
    }
    manifest_paths = {
        model_key: getattr(args, f'{model_key.replace("-", "_")}_manifest')
        for model_key in model_keys
    }
    missing = [
        model_key
        for model_key in model_keys
        if pair_paths[model_key] is None or manifest_paths[model_key] is None
    ]
    if missing:
        raise SystemExit(f"missing result paths for model keys: {missing}")
    model_rows = {
        model_key: _validated_rows(
            pair_paths[model_key], manifest_paths[model_key], expected_documents=10
        )
        for model_key in model_keys
    }
    eligibility_filter = None
    if args.eligible_pairs is not None:
        eligible_ids = [
            str(row.get("pair_id") or "") for row in read_jsonl(args.eligible_pairs)
        ]
        if not eligible_ids or any(not pair_id for pair_id in eligible_ids):
            raise SystemExit("eligible-pairs requires non-empty pair IDs")
        if len(eligible_ids) != len(set(eligible_ids)):
            raise SystemExit("eligible-pairs contains duplicate pair IDs")
        missing = {
            model_key: sorted(set(eligible_ids) - set(model_rows[model_key]))
            for model_key in model_keys
        }
        if any(missing.values()):
            raise SystemExit(f"eligible pairs are missing from model results: {missing}")
        model_rows = {
            model_key: {
                pair_id: rows[pair_id] for pair_id in eligible_ids
            }
            for model_key, rows in model_rows.items()
        }
        eligibility_filter = {
            "path": str(args.eligible_pairs),
            "sha256": sha256_file(args.eligible_pairs),
            "pairs": len(eligible_ids),
        }
    selected, stats = select_joint_failures(
        model_rows,
        minimum_failed_documents=args.minimum_failed_documents,
        selected_pairs=args.selected_pairs,
        model_keys=model_keys,
    )
    write_jsonl(args.output, selected)
    manifest = {
        "schema_version": 1,
        "selection_rule": (
            "expected target is present in the reference and absent from each "
            "model's deterministic base no-term output in at least the declared "
            "number of ten independent documents"
        ),
        "difficulty_uses_frequency_or_token_saving": False,
        "models": list(model_keys),
        "documents_per_pair_per_model": 10,
        "minimum_failed_documents_per_model": args.minimum_failed_documents,
        "ranking": [
            "joint minimum failed documents descending",
            "joint total failed documents descending",
            "joint maximum failed documents descending",
            "pair_id ascending",
        ],
        "inputs": {
            model_key: {
                "all_pairs": {
                    "path": str(pair_paths[model_key]),
                    "sha256": sha256_file(pair_paths[model_key]),
                },
                "selection_manifest": {
                    "path": str(manifest_paths[model_key]),
                    "sha256": sha256_file(manifest_paths[model_key]),
                },
            }
            for model_key in model_keys
        },
        "eligibility_filter": eligibility_filter,
        "counts": stats,
        "output": {
            "path": str(args.output),
            "sha256": sha256_file(args.output),
        },
    }
    write_json(args.manifest, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
