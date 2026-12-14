from __future__ import annotations

import argparse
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

PROMPT_FIELDS = (
    "id",
    "document_id",
    "source_lang",
    "target_lang",
    "source",
    "reference",
    "domain",
)


def _unique_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for raw in read_jsonl(path):
        row = dict(raw)
        row_id = str(row.get("id") or "")
        if not row_id or row_id in rows:
            raise ValueError(f"{path} requires unique non-empty row IDs")
        rows[row_id] = row
    return rows


def _declared_output_hash(manifest_path: Path, path: Path, *keys: str) -> None:
    value: Any = read_json(manifest_path)
    for key in keys:
        value = value[key]
    if value != sha256_file(path):
        raise ValueError(f"{path} differs from its manifest {manifest_path}")


def _prompt_signature(row: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(str(row.get(field) or "") for field in PROMPT_FIELDS)


def build_incremental_input(
    *,
    old_input_path: Path,
    old_manifest_path: Path,
    new_input_path: Path,
    new_manifest_path: Path,
    output_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError("refusing to overwrite incremental mining input")
    _declared_output_hash(
        old_manifest_path, old_input_path, "outputs", "input", "sha256"
    )
    _declared_output_hash(
        new_manifest_path, new_input_path, "outputs", "input", "sha256"
    )
    old_rows = _unique_rows(old_input_path)
    new_rows = _unique_rows(new_input_path)
    if not set(old_rows) < set(new_rows):
        raise ValueError("the relaxed-floor input must be a strict superset")
    for row_id, old_row in old_rows.items():
        if _prompt_signature(old_row) != _prompt_signature(new_rows[row_id]):
            raise ValueError(f"reused prompt fields changed for {row_id}")

    incremental = [row for row_id, row in new_rows.items() if row_id not in old_rows]
    write_jsonl(output_path, incremental)
    manifest = {
        "schema_version": 1,
        "purpose": "incremental base/no-term rows after relaxing the evidence floor",
        "prompt_reuse_basis": (
            "base no-term prompts contain no glossary annotations; existing predictions "
            "are reusable only when every prompt-defining field is byte-equivalent"
        ),
        "counts": {
            "old_rows": len(old_rows),
            "relaxed_floor_rows": len(new_rows),
            "reused_rows": len(old_rows),
            "new_rows": len(incremental),
        },
        "inputs": {
            "old_input": {
                "path": str(old_input_path),
                "sha256": sha256_file(old_input_path),
            },
            "relaxed_floor_input": {
                "path": str(new_input_path),
                "sha256": sha256_file(new_input_path),
            },
        },
        "output": {"path": str(output_path), "sha256": sha256_file(output_path)},
    }
    write_json(manifest_path, manifest)
    return manifest


def merge_predictions(
    *,
    old_input_path: Path,
    old_predictions_path: Path,
    old_prediction_manifest_path: Path,
    new_input_path: Path,
    incremental_input_path: Path,
    incremental_input_manifest_path: Path,
    incremental_predictions_path: Path,
    incremental_prediction_manifest_path: Path,
    output_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError("refusing to overwrite merged failure predictions")
    _declared_output_hash(
        old_prediction_manifest_path,
        old_predictions_path,
        "output",
        "sha256",
    )
    _declared_output_hash(
        incremental_input_manifest_path,
        incremental_input_path,
        "output",
        "sha256",
    )
    _declared_output_hash(
        incremental_prediction_manifest_path,
        incremental_predictions_path,
        "output",
        "sha256",
    )

    old_manifest = read_json(old_prediction_manifest_path)
    incremental_manifest = read_json(incremental_prediction_manifest_path)
    for field in ("model_id", "revision", "key"):
        if old_manifest["model"][field] != incremental_manifest["model"][field]:
            raise ValueError(f"model {field} changed between mining runs")
    if old_manifest["decoding"] != incremental_manifest["decoding"]:
        raise ValueError("decoding settings changed between mining runs")

    old_inputs = _unique_rows(old_input_path)
    new_inputs = _unique_rows(new_input_path)
    incremental_inputs = _unique_rows(incremental_input_path)
    old_predictions = _unique_rows(old_predictions_path)
    incremental_predictions = _unique_rows(incremental_predictions_path)
    if set(old_predictions) != set(old_inputs):
        raise ValueError("old prediction coverage differs from its input")
    if set(incremental_predictions) != set(incremental_inputs):
        raise ValueError("incremental prediction coverage differs from its input")
    if set(old_predictions) & set(incremental_predictions):
        raise ValueError("old and incremental prediction IDs overlap")
    if set(old_predictions) | set(incremental_predictions) != set(new_inputs):
        raise ValueError("merged predictions do not cover the relaxed-floor input")

    merged = []
    for row_id, input_row in new_inputs.items():
        prediction = dict(
            old_predictions.get(row_id) or incremental_predictions[row_id]
        )
        source_input = old_inputs.get(row_id) or incremental_inputs[row_id]
        if _prompt_signature(source_input) != _prompt_signature(input_row):
            raise ValueError(f"prompt fields changed while merging {row_id}")
        for field in (
            "document_id",
            "source_lang",
            "target_lang",
            "source",
            "reference",
        ):
            if str(prediction.get(field) or "") != str(input_row.get(field) or ""):
                raise ValueError(f"prediction field {field} differs for {row_id}")
        prediction["proper_terms"] = input_row["proper_terms"]
        merged.append(prediction)
    write_jsonl(output_path, merged)

    manifest = {
        "schema_version": 1,
        "purpose": "complete relaxed-floor base no-term predictions",
        "model": incremental_manifest["model"],
        "decoding": incremental_manifest["decoding"],
        "counts": {
            "rows": len(merged),
            "reused_predictions": len(old_predictions),
            "new_predictions": len(incremental_predictions),
        },
        "reuse_validation": {
            "prompt_fields": list(PROMPT_FIELDS),
            "annotations_excluded_from_prompt": True,
            "all_prompt_signatures_equal": True,
        },
        "inputs": {
            "relaxed_floor_input": {
                "path": str(new_input_path),
                "sha256": sha256_file(new_input_path),
            },
            "old_predictions": {
                "path": str(old_predictions_path),
                "sha256": sha256_file(old_predictions_path),
                "manifest": str(old_prediction_manifest_path),
            },
            "incremental_predictions": {
                "path": str(incremental_predictions_path),
                "sha256": sha256_file(incremental_predictions_path),
                "manifest": str(incremental_prediction_manifest_path),
            },
        },
        "runtime": {
            "reused": old_manifest["runtime"],
            "incremental": incremental_manifest["runtime"],
        },
        "output": {"path": str(output_path), "sha256": sha256_file(output_path)},
    }
    write_json(manifest_path, manifest)
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reuse deterministic mining outputs")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("input")
    prepare.add_argument("--old-input", type=Path, required=True)
    prepare.add_argument("--old-manifest", type=Path, required=True)
    prepare.add_argument("--new-input", type=Path, required=True)
    prepare.add_argument("--new-manifest", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--manifest", type=Path, required=True)

    merge = commands.add_parser("merge")
    merge.add_argument("--old-input", type=Path, required=True)
    merge.add_argument("--old-predictions", type=Path, required=True)
    merge.add_argument("--old-prediction-manifest", type=Path, required=True)
    merge.add_argument("--new-input", type=Path, required=True)
    merge.add_argument("--incremental-input", type=Path, required=True)
    merge.add_argument("--incremental-input-manifest", type=Path, required=True)
    merge.add_argument("--incremental-predictions", type=Path, required=True)
    merge.add_argument("--incremental-prediction-manifest", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument("--manifest", type=Path, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "input":
        build_incremental_input(
            old_input_path=args.old_input,
            old_manifest_path=args.old_manifest,
            new_input_path=args.new_input,
            new_manifest_path=args.new_manifest,
            output_path=args.output,
            manifest_path=args.manifest,
        )
    else:
        merge_predictions(
            old_input_path=args.old_input,
            old_predictions_path=args.old_predictions,
            old_prediction_manifest_path=args.old_prediction_manifest,
            new_input_path=args.new_input,
            incremental_input_path=args.incremental_input,
            incremental_input_manifest_path=args.incremental_input_manifest,
            incremental_predictions_path=args.incremental_predictions,
            incremental_prediction_manifest_path=args.incremental_prediction_manifest,
            output_path=args.output,
            manifest_path=args.manifest,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
