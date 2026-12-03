from __future__ import annotations

import argparse
from pathlib import Path

from experiments.contextual_dora.common import read_json, sha256_file


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify all ignored scaled-data manifests before GPU execution"
    )
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--tier", type=Path, required=True)
    parser.add_argument("--sft", type=Path, required=True)
    parser.add_argument("--sft-manifest", type=Path, required=True)
    parser.add_argument("--tokenization-preflight", type=Path, required=True)
    parser.add_argument("--validation-config", type=Path, required=True)
    return parser


def check_scaled_inputs(
    *,
    data_manifest_path: Path,
    tier_path: Path,
    sft_path: Path,
    sft_manifest_path: Path,
    tokenization_preflight_path: Path,
    validation_config_path: Path,
) -> dict:
    data = read_json(data_manifest_path)
    sft = read_json(sft_manifest_path)
    tokenization = read_json(tokenization_preflight_path)
    expected_stages = {
        "contextual": 302_774,
        "general_replay": 128_106,
        "validation": 4_500,
    }
    checks = {
        "data_hash": data.get("output", {}).get("sha256")
        == sft.get("input", {}).get("sha256"),
        "data_overlap_zero": data.get("evaluation_overlap_count") == 0,
        "document_overlap_zero": data.get("document_overlap") == 0,
        "tier_hash": sft.get("tier", {}).get("sha256") == sha256_file(tier_path),
        "sft_hash": sft.get("output", {}).get("sha256") == sha256_file(sft_path),
        "sft_overlap_zero": sft.get("evaluation_overlap_count") == 0,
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
        "new_token_count": tokenization.get("new_token_count") == 64,
        "new_tokens_observed": tokenization.get("new_tokens_observed_in_stage1") == 64,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise ValueError(f"scaled input checks failed: {failed}")
    return {"passed": True, "checks": checks}


def main() -> int:
    args = _parser().parse_args()
    check_scaled_inputs(
        data_manifest_path=args.data_manifest,
        tier_path=args.tier,
        sft_path=args.sft,
        sft_manifest_path=args.sft_manifest,
        tokenization_preflight_path=args.tokenization_preflight,
        validation_config_path=args.validation_config,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
