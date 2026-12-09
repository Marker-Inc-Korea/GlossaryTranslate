from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import read_json, read_jsonl, sha256_file


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify failure-mined contextual data before Slurm GPU execution"
    )
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--data-preflight", type=Path, required=True)
    parser.add_argument("--tier", type=Path, required=True)
    parser.add_argument("--sft", type=Path, required=True)
    parser.add_argument("--sft-manifest", type=Path, required=True)
    parser.add_argument("--tokenization-preflight", type=Path, required=True)
    parser.add_argument("--validation-config", type=Path, required=True)
    parser.add_argument("--heldout-config", type=Path, required=True)
    parser.add_argument("--expected-tier-size", type=int, default=64)
    parser.add_argument("--expected-stage1-rows", type=int, default=302_774)
    parser.add_argument("--expected-stage2-rows", type=int, default=128_106)
    parser.add_argument("--expected-validation-rows", type=int, default=4_500)
    parser.add_argument("--expected-pilot-stage1-rows", type=int)
    parser.add_argument("--expected-min-stage1-contexts-per-token", type=int)
    parser.add_argument("--expected-semantic-pairs", type=int)
    parser.add_argument("--expected-min-pilot-contexts-per-pair", type=int)
    return parser


def check_failure_inputs(
    *,
    data_manifest_path: Path,
    data_preflight_path: Path,
    tier_path: Path,
    sft_path: Path,
    sft_manifest_path: Path,
    tokenization_preflight_path: Path,
    validation_config_path: Path,
    heldout_config_path: Path,
    expected_tier_size: int = 64,
    expected_stage1_rows: int = 302_774,
    expected_stage2_rows: int = 128_106,
    expected_validation_rows: int = 4_500,
    expected_pilot_stage1_rows: int | None = None,
    expected_min_stage1_contexts_per_token: int | None = None,
    expected_semantic_pairs: int | None = None,
    expected_min_pilot_contexts_per_pair: int | None = None,
) -> dict[str, Any]:
    if expected_tier_size not in {64, 128, 256, 512}:
        raise ValueError(f"unsupported expected tier size: {expected_tier_size}")
    if min(
        expected_stage1_rows,
        expected_stage2_rows,
        expected_validation_rows,
    ) < 1:
        raise ValueError("expected SFT stage sizes must be positive")
    data = read_json(data_manifest_path)
    data_preflight = read_json(data_preflight_path)
    sft = read_json(sft_manifest_path)
    tokenization = read_json(tokenization_preflight_path)
    expected_stages = {
        "contextual": expected_stage1_rows,
        "general_replay": expected_stage2_rows,
        "validation": expected_validation_rows,
    }
    actual_tier_size = sum(1 for _ in read_jsonl(tier_path))
    data_train = data.get("outputs", {}).get("train", {})
    checks = {
        "data_gate": data.get("data_sufficiency", {}).get("status") == "PASS",
        "data_preflight": data_preflight.get("passed") is True,
        "data_preflight_manifest_hash": data_preflight.get("manifest", {}).get(
            "sha256"
        )
        == sha256_file(data_manifest_path),
        "data_overlap_zero": data.get("fixed_evaluation_overlap_count") == 0,
        "data_document_overlap_zero": data.get("split", {}).get("document_overlap")
        == 0,
        "focused_train_hash": sft.get("focused_data", {})
        .get("train", {})
        .get("sha256")
        == data_train.get("sha256"),
        "tier_hash": sft.get("tier", {}).get("sha256") == sha256_file(tier_path),
        "tier_rows": actual_tier_size == expected_tier_size,
        "sft_tier_size": sft.get("tier_size") == expected_tier_size,
        "sft_hash": sft.get("output", {}).get("sha256") == sha256_file(sft_path),
        "sft_overlap_zero": sft.get("evaluation_overlap_count") == 0,
        "sft_document_overlap_zero": sft.get("document_overlap_count") == 0,
        "sft_stages": sft.get("stages") == expected_stages,
        "tokenization_passed": tokenization.get("passed") is True,
        "tokenization_tier_hash": tokenization.get("tier", {}).get("sha256")
        == sha256_file(tier_path),
        "tokenization_sft_hash": tokenization.get("sft", {}).get("sha256")
        == sha256_file(sft_path),
        "validation_config_hash": sft.get("validation_evaluation", {}).get(
            "config_sha256"
        )
        == sha256_file(validation_config_path),
        "heldout_config_hash": sft.get("heldout_evaluation", {}).get(
            "config_sha256"
        )
        == sha256_file(heldout_config_path),
        "new_token_count": tokenization.get("new_token_count")
        == expected_tier_size,
        "new_tokens_observed": tokenization.get("new_tokens_observed_in_stage1")
        == expected_tier_size,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if (expected_pilot_stage1_rows is None) != (
        expected_min_stage1_contexts_per_token is None
    ):
        raise ValueError("pilot row and per-token context expectations must be paired")
    if expected_pilot_stage1_rows is not None:
        if min(
            expected_pilot_stage1_rows,
            expected_min_stage1_contexts_per_token or 0,
        ) < 1:
            raise ValueError("pilot context expectations must be positive")
        sft_pilot = sft.get("pilot_prefix") or {}
        tokenization_coverage = tokenization.get("stage1_context_coverage") or {}
        observed_distribution = tokenization_coverage.get("observed") or {}
        pilot_checks = {
            "sft_pilot_rows": sft_pilot.get("rows")
            == expected_pilot_stage1_rows,
            "sft_pilot_required_contexts": sft_pilot.get(
                "required_min_contexts_per_token"
            )
            == expected_min_stage1_contexts_per_token,
            "sft_pilot_observed_contexts": int(
                sft_pilot.get("observed_min_contexts_per_token") or 0
            )
            >= int(expected_min_stage1_contexts_per_token or 0),
            "tokenization_pilot_rows": tokenization.get("selected", {}).get(
                "contextual"
            )
            == expected_pilot_stage1_rows,
            "tokenization_required_contexts": tokenization_coverage.get(
                "required_min_per_token"
            )
            == expected_min_stage1_contexts_per_token,
            "tokenization_observed_contexts": int(
                observed_distribution.get("min") or 0
            )
            >= int(expected_min_stage1_contexts_per_token or 0),
        }
        checks.update(pilot_checks)
        failed = sorted(name for name, passed in checks.items() if not passed)
    if (expected_semantic_pairs is None) != (
        expected_min_pilot_contexts_per_pair is None
    ):
        raise ValueError("semantic-pair count and context floor must be paired")
    if expected_semantic_pairs is not None:
        if min(
            expected_semantic_pairs,
            expected_min_pilot_contexts_per_pair or 0,
        ) < 1:
            raise ValueError("semantic-pair expectations must be positive")
        sft_pilot = sft.get("pilot_prefix") or {}
        pair_checks = {
            "sft_stage1_semantic_pairs": sft.get("semantic_pairs_in_stage1")
            == expected_semantic_pairs,
            "sft_pilot_semantic_pairs": sft_pilot.get("semantic_pairs")
            == expected_semantic_pairs,
            "sft_pilot_required_pair_contexts": sft_pilot.get(
                "required_min_contexts_per_semantic_pair"
            )
            == expected_min_pilot_contexts_per_pair,
            "sft_pilot_observed_pair_contexts": int(
                sft_pilot.get("observed_min_contexts_per_semantic_pair") or 0
            )
            >= int(expected_min_pilot_contexts_per_pair or 0),
        }
        checks.update(pair_checks)
        failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise ValueError(f"failure-mined input checks failed: {failed}")
    return {"passed": True, "checks": checks}


def main() -> int:
    args = _parser().parse_args()
    check_failure_inputs(
        data_manifest_path=args.data_manifest,
        data_preflight_path=args.data_preflight,
        tier_path=args.tier,
        sft_path=args.sft,
        sft_manifest_path=args.sft_manifest,
        tokenization_preflight_path=args.tokenization_preflight,
        validation_config_path=args.validation_config,
        heldout_config_path=args.heldout_config,
        expected_tier_size=args.expected_tier_size,
        expected_stage1_rows=args.expected_stage1_rows,
        expected_stage2_rows=args.expected_stage2_rows,
        expected_validation_rows=args.expected_validation_rows,
        expected_pilot_stage1_rows=args.expected_pilot_stage1_rows,
        expected_min_stage1_contexts_per_token=(
            args.expected_min_stage1_contexts_per_token
        ),
        expected_semantic_pairs=args.expected_semantic_pairs,
        expected_min_pilot_contexts_per_pair=(
            args.expected_min_pilot_contexts_per_pair
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
