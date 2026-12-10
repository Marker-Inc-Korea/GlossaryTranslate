from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import read_json, sha256_file, write_json

SUPPORTED_TIERS = (64, 128, 256, 512)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select the largest complete shared tokenizer tier"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-key", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def select_training_tier(
    manifest_path: Path,
    *,
    model_keys: tuple[str, str],
    root: Path | None = None,
) -> dict[str, Any]:
    if len(model_keys) != 2 or len(set(model_keys)) != 2:
        raise ValueError("exactly two distinct model keys are required")
    manifest = read_json(manifest_path)
    if manifest.get("models") != list(model_keys):
        raise ValueError("candidate manifest model order differs from the declaration")
    if manifest.get("shared_surface_order") is not True:
        raise ValueError("candidate manifest does not guarantee shared surface order")
    outputs = manifest.get("model_outputs") or {}
    if set(outputs) != set(model_keys):
        raise ValueError("candidate manifest lacks one of the declared models")

    selected_size = None
    selected_specs: dict[str, dict[str, Any]] = {}
    repository = (root or Path.cwd()).resolve()
    for tier_size in reversed(SUPPORTED_TIERS):
        specs = {
            model_key: outputs[model_key]["tiers"][str(tier_size)]
            for model_key in model_keys
        }
        if int(manifest["shared_surface_counts"][str(tier_size)]) != tier_size:
            continue
        if not all(
            spec.get("complete") is True and int(spec.get("count", -1)) == tier_size
            for spec in specs.values()
        ):
            continue
        paths = {
            model_key: Path(str(specs[model_key]["path"]))
            for model_key in model_keys
        }
        paths = {
            key: path if path.is_absolute() else repository / path
            for key, path in paths.items()
        }
        for model_key, path in paths.items():
            if not path.is_file():
                raise ValueError(f"missing tier file for {model_key}: {path}")
            if sha256_file(path) != specs[model_key]["sha256"]:
                raise ValueError(f"tier hash mismatch for {model_key}")
        selected_size = tier_size
        selected_specs = {
            model_key: {
                "path": str(specs[model_key]["path"]),
                "sha256": str(specs[model_key]["sha256"]),
                "minimum_train_documents": int(
                    specs[model_key]["minimum_train_documents"]
                ),
                "minimum_validation_documents": int(
                    specs[model_key]["minimum_validation_documents"]
                ),
            }
            for model_key in model_keys
        }
        break
    if selected_size is None:
        raise ValueError("no complete shared 64/128/256/512 tier is available")
    return {
        "schema_version": 1,
        "policy": "largest complete shared 64/128/256/512 token-surface tier",
        "candidate_manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
        },
        "models": list(model_keys),
        "selected_tier_size": selected_size,
        "tiers": selected_specs,
    }


def main() -> int:
    args = _parser().parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite tier selection: {args.output}")
    payload = select_training_tier(
        args.manifest,
        model_keys=tuple(args.model_key),
    )
    write_json(args.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
