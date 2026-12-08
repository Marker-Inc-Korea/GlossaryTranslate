from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import (
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze the document-supported subset of a full term audit as a "
            "base/no-term failure-mining input"
        )
    )
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--probe-candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eligible-pairs", type=Path, required=True)
    parser.add_argument("--mining-documents", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--minimum-reference-documents", type=int, default=75)
    parser.add_argument("--required-probe-documents", type=int, default=10)
    return parser


def build_failure_mining_input(
    *,
    inventory_path: Path,
    coverage_path: Path,
    probe_candidates_path: Path,
    output_path: Path,
    eligible_pairs_path: Path,
    mining_documents_path: Path,
    manifest_path: Path,
    minimum_reference_documents: int,
    required_probe_documents: int,
) -> dict[str, Any]:
    if minimum_reference_documents < required_probe_documents + 1:
        raise ValueError("the coverage floor must leave non-mining documents")
    if required_probe_documents < 1:
        raise ValueError("required probe documents must be positive")
    outputs = (
        output_path,
        eligible_pairs_path,
        mining_documents_path,
        manifest_path,
    )
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite mining inputs: {existing}")

    coverage = {str(row["pair_id"]): row for row in read_jsonl(coverage_path)}
    eligible_ids = {
        key
        for key, row in coverage.items()
        if int(row["reference_documents"]) >= minimum_reference_documents
    }
    if not eligible_ids:
        raise ValueError("the coverage floor produced no eligible pairs")

    inventory = {
        str(row["pair_id"]): row
        for row in read_jsonl(inventory_path)
        if str(row["pair_id"]) in eligible_ids
    }
    if set(inventory) != eligible_ids:
        missing = sorted(eligible_ids - set(inventory))
        raise ValueError(f"eligible pairs are missing from inventory: {missing[:3]}")

    rows: list[dict[str, Any]] = []
    pair_documents: dict[str, set[str]] = defaultdict(set)
    mining_documents: set[str] = set()
    direction_rows: Counter[str] = Counter()
    for raw in read_jsonl(probe_candidates_path):
        terms = [
            dict(term)
            for term in raw.get("proper_terms") or ()
            if str(term.get("pair_id") or "") in eligible_ids
        ]
        if not terms:
            continue
        terms.sort(key=lambda term: str(term["pair_id"]))
        document_id = str(raw.get("document_id") or "")
        if not document_id:
            raise ValueError("probe candidates require document_id")
        pair_ids = [str(term["pair_id"]) for term in terms]
        if len(pair_ids) != len(set(pair_ids)):
            raise ValueError(f"duplicate pair annotation in probe row {raw.get('id')}")
        for key in pair_ids:
            pair_documents[key].add(document_id)
        mining_documents.add(document_id)
        direction_rows[f'{raw["source_lang"]}->{raw["target_lang"]}'] += 1
        rows.append(
            {
                **dict(raw),
                "proper_terms": terms,
                "probe_pair_ids": pair_ids,
                "selection_role": "base_failure_mining_only_never_training",
            }
        )

    invalid = {
        key: len(pair_documents[key])
        for key in eligible_ids
        if len(pair_documents[key]) != required_probe_documents
    }
    if invalid:
        raise ValueError(
            "eligible pairs do not have the exact required probe-document count: "
            f"{dict(list(sorted(invalid.items()))[:3])}"
        )
    if len({str(row["id"]) for row in rows}) != len(rows):
        raise ValueError("probe input row IDs must be unique")

    write_jsonl(output_path, rows)
    write_jsonl(
        eligible_pairs_path,
        (inventory[key] for key in sorted(inventory)),
    )
    mining_documents_path.parent.mkdir(parents=True, exist_ok=True)
    mining_documents_path.write_text(
        "".join(f"{value}\n" for value in sorted(mining_documents)),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "selection_role": "base_failure_mining_only_never_training",
        "semantic_difficulty_used": False,
        "coverage_filter": {
            "minimum_reference_documents": minimum_reference_documents,
            "eligible_pairs": len(eligible_ids),
            "frequency_or_token_saving_score": False,
        },
        "probes": {
            "required_documents_per_pair": required_probe_documents,
            "pair_document_probes": sum(len(value) for value in pair_documents.values()),
            "rows": len(rows),
            "documents": len(mining_documents),
            "directions": dict(sorted(direction_rows.items())),
        },
        "inputs": {
            "inventory": {
                "path": str(inventory_path),
                "sha256": sha256_file(inventory_path),
            },
            "coverage": {
                "path": str(coverage_path),
                "sha256": sha256_file(coverage_path),
            },
            "probe_candidates": {
                "path": str(probe_candidates_path),
                "sha256": sha256_file(probe_candidates_path),
            },
        },
        "outputs": {
            "input": {"path": str(output_path), "sha256": sha256_file(output_path)},
            "eligible_pairs": {
                "path": str(eligible_pairs_path),
                "sha256": sha256_file(eligible_pairs_path),
            },
            "mining_documents": {
                "path": str(mining_documents_path),
                "sha256": sha256_file(mining_documents_path),
            },
        },
    }
    write_json(manifest_path, manifest)
    return manifest


def main() -> int:
    args = _parser().parse_args()
    manifest = build_failure_mining_input(
        inventory_path=args.inventory,
        coverage_path=args.coverage,
        probe_candidates_path=args.probe_candidates,
        output_path=args.output,
        eligible_pairs_path=args.eligible_pairs,
        mining_documents_path=args.mining_documents,
        manifest_path=args.manifest,
        minimum_reference_documents=args.minimum_reference_documents,
        required_probe_documents=args.required_probe_documents,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
