from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import (
    TIERS,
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
            "Build model-specific initialization rows for one shared ordered "
            "token-surface tier"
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
            f"--{model_key}-candidates",
            dest=f"{option}_candidates",
            type=Path,
        )
        parser.add_argument(
            f"--{model_key}-summary",
            dest=f"{option}_summary",
            type=Path,
        )
        parser.add_argument(
            f"--{model_key}-output",
            dest=f"{option}_output",
            type=Path,
        )
    parser.add_argument("--manifest", type=Path, required=True)
    return parser


def _support_minimum(row: Mapping[str, Any]) -> int:
    values = [
        int(value)
        for value in (row.get("support_document_frequencies") or {}).values()
    ]
    return min(values) if values else 0


def _base_eligible(row: Mapping[str, Any], summary: Mapping[str, Any]) -> bool:
    filters = summary["filters"]
    minimum_support = int(summary["support_filter"]["minimum_documents_per_input"])
    return (
        int(filters["char_length"][0])
        <= int(row["char_len"])
        <= int(filters["char_length"][1])
        and int(filters["old_subtoken_count"][0])
        <= int(row["old_subtoken_count"])
        <= int(filters["old_subtoken_count"][1])
        and int(row["count"]) >= int(filters["min_frequency"])
        and int(row["doc_count"]) >= int(filters["min_doc_frequency"])
        and _support_minimum(row) >= minimum_support
    )


def build_joint_tiers(
    model_candidates: Mapping[str, list[Mapping[str, Any]]],
    model_summaries: Mapping[str, Mapping[str, Any]],
    *,
    model_keys: tuple[str, str] = MODEL_KEYS,
) -> tuple[dict[int, list[str]], dict[str, dict[str, Mapping[str, Any]]]]:
    if len(model_keys) != 2 or len(set(model_keys)) != 2:
        raise ValueError("exactly two distinct model keys are required")
    if set(model_candidates) != set(model_keys) or set(model_summaries) != set(
        model_keys
    ):
        raise ValueError("both declared model candidate analyses are required")

    by_model = {
        model_key: {str(row["token"]): row for row in rows}
        for model_key, rows in model_candidates.items()
    }
    if any(len(by_model[key]) != len(model_candidates[key]) for key in model_keys):
        raise ValueError("candidate inventories contain duplicate token strings")
    eligible = set.intersection(
        *(
            {
                token
                for token, row in by_model[model_key].items()
                if _base_eligible(row, model_summaries[model_key])
            }
            for model_key in model_keys
        )
    )

    def rank_key(token: str) -> tuple[float, float, int, int, str]:
        rows = [by_model[model_key][token] for model_key in model_keys]
        scores = [float(row["score"]) for row in rows]
        return (
            -min(scores),
            -sum(scores),
            -min(int(row["doc_count"]) for row in rows),
            -min(int(row["count"]) for row in rows),
            token,
        )

    ranked = sorted(eligible, key=rank_key)
    tiers: dict[int, list[str]] = {}
    selected: list[str] = []
    selected_set: set[str] = set()
    for tier_size in TIERS:
        floors = [
            int(model_summaries[model_key]["filters"]["tier_min_doc_frequency"][str(tier_size)])
            for model_key in model_keys
        ]
        pool = [
            token
            for token in ranked
            if token not in selected_set
            and all(
                int(by_model[model_key][token]["doc_count"]) >= floor
                for model_key, floor in zip(model_keys, floors, strict=True)
            )
        ]
        selected.extend(pool[: max(tier_size - len(selected), 0)])
        selected_set.update(selected)
        tiers[tier_size] = selected[:tier_size]
    return tiers, by_model


def main() -> int:
    args = _parser().parse_args()
    model_keys = tuple(args.model_key or MODEL_KEYS)
    if len(model_keys) != 2 or len(set(model_keys)) != 2:
        raise SystemExit("exactly two distinct --model-key values are required")
    candidate_paths = {
        model_key: getattr(args, f'{model_key.replace("-", "_")}_candidates')
        for model_key in model_keys
    }
    summary_paths = {
        model_key: getattr(args, f'{model_key.replace("-", "_")}_summary')
        for model_key in model_keys
    }
    output_roots = {
        model_key: getattr(args, f'{model_key.replace("-", "_")}_output')
        for model_key in model_keys
    }
    missing = [
        model_key
        for model_key in model_keys
        if any(
            value is None
            for value in (
                candidate_paths[model_key],
                summary_paths[model_key],
                output_roots[model_key],
            )
        )
    ]
    if missing:
        raise SystemExit(f"missing candidate-tier paths for model keys: {missing}")
    if args.manifest.exists() or any(path.exists() for path in output_roots.values()):
        raise SystemExit("refusing to overwrite joint candidate-tier artifacts")

    summaries = {model_key: read_json(summary_paths[model_key]) for model_key in model_keys}
    for model_key, summary in summaries.items():
        if summary.get("eligible_for_training") is not True:
            raise SystemExit(f"{model_key} candidates are not training-eligible")
        if summary.get("counting_method") != "proper_terms annotations":
            raise SystemExit(f"{model_key} candidates use the wrong counting method")
    candidates = {
        model_key: list(read_jsonl(candidate_paths[model_key]))
        for model_key in model_keys
    }
    tiers, by_model = build_joint_tiers(
        candidates,
        summaries,
        model_keys=model_keys,
    )

    model_outputs: dict[str, Any] = {}
    for model_key in model_keys:
        output_root = output_roots[model_key]
        output_root.mkdir(parents=True)
        tier_outputs = {}
        for tier_size in TIERS:
            output = output_root / f"tier-{tier_size}.jsonl"
            rows = [by_model[model_key][token] for token in tiers[tier_size]]
            write_jsonl(output, rows)
            tier_outputs[str(tier_size)] = {
                "requested": tier_size,
                "count": len(rows),
                "complete": len(rows) == tier_size,
                "path": str(output),
                "sha256": sha256_file(output),
                "minimum_train_documents": min(
                    (int(row["doc_count"]) for row in rows), default=0
                ),
                "minimum_validation_documents": min(
                    (_support_minimum(row) for row in rows), default=0
                ),
            }
        summary = {
            "schema_version": 1,
            "method": "shared token surfaces with model-specific old-subtoken IDs",
            "eligible_for_training": True,
            "joint_rank": (
                "minimum model score, total model score, minimum document "
                "frequency, minimum occurrence count, token"
            ),
            "source_candidate_analysis": {
                "candidates": {
                    "path": str(candidate_paths[model_key]),
                    "sha256": sha256_file(candidate_paths[model_key]),
                },
                "summary": {
                    "path": str(summary_paths[model_key]),
                    "sha256": sha256_file(summary_paths[model_key]),
                },
            },
            "tiers": tier_outputs,
        }
        summary_path = output_root / "candidate_summary.json"
        write_json(summary_path, summary)
        model_outputs[model_key] = {
            "root": str(output_root),
            "summary": {
                "path": str(summary_path),
                "sha256": sha256_file(summary_path),
            },
            "tiers": tier_outputs,
        }

    for tier_size in TIERS:
        token_orders = [
            [str(row["token"]) for row in read_jsonl(output_roots[key] / f"tier-{tier_size}.jsonl")]
            for key in model_keys
        ]
        if token_orders[0] != token_orders[1]:
            raise RuntimeError("joint tier token order differs across models")

    write_json(
        args.manifest,
        {
            "schema_version": 1,
            "models": list(model_keys),
            "shared_surface_counts": {
                str(tier_size): len(tokens) for tier_size, tokens in tiers.items()
            },
            "shared_surface_order": True,
            "model_outputs": model_outputs,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
