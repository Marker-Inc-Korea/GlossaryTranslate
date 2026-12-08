from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import (
    count_literal,
    read_json,
    read_jsonl,
    resolve_path,
    sha256_file,
    text_fingerprint,
    write_json,
)
from experiments.contextual_dora.failure_mining import normalized_term


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independently validate one frozen-pair expanded data manifest"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--selected-pairs", type=Path, required=True)
    parser.add_argument("--mining-documents", type=Path, required=True)
    parser.add_argument("--mining-rows", type=Path)
    parser.add_argument("--evaluation-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _evaluation_hashes(path: Path) -> set[str]:
    hashes = set()
    for study in read_json(path):
        study_path = resolve_path(str(study["path"]), root=path.resolve().parents[2])
        for row in read_jsonl(study_path):
            hashes.add(text_fingerprint(str(row.get("source") or "")))
    return hashes


def validate_failure_data(
    *,
    manifest_path: Path,
    selected_pairs_path: Path,
    mining_documents_path: Path,
    evaluation_config_path: Path,
    mining_rows_path: Path | None = None,
) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    if manifest.get("selected_pair_input", {}).get("sha256") != sha256_file(
        selected_pairs_path
    ):
        raise ValueError("selected-pair hash differs from the expanded manifest")
    if manifest.get("fixed_evaluation_overlap_count") != 0:
        raise ValueError("expanded manifest reports fixed-evaluation overlap")
    selected_ids = {
        str(normalized_term(row, row)["pair_id"])
        for row in read_jsonl(selected_pairs_path)
    }
    if len(selected_ids) != manifest.get("selected_pairs"):
        raise ValueError("selected-pair count differs from the expanded manifest")
    mining_documents = {
        line.strip()
        for line in mining_documents_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    mining_source_hashes = (
        {
            text_fingerprint(str(row.get("source") or ""))
            for row in read_jsonl(mining_rows_path)
        }
        if mining_rows_path is not None
        else set()
    )
    declared_mining_sources = manifest.get(
        "excluded_mining_source_fingerprints", {}
    )
    if mining_rows_path is not None:
        if declared_mining_sources.get("sha256") != sha256_file(mining_rows_path):
            raise ValueError("failure-mining row hash differs from expanded manifest")
        if int(declared_mining_sources.get("count", -1)) != len(
            mining_source_hashes
        ):
            raise ValueError("failure-mining source count differs from manifest")
    fixed_hashes = _evaluation_hashes(evaluation_config_path)

    rows = Counter()
    documents: dict[str, set[str]] = defaultdict(set)
    source_rows: dict[str, Counter[str]] = defaultdict(Counter)
    direction_rows: dict[str, Counter[str]] = defaultdict(Counter)
    pair_rows: dict[str, Counter[str]] = defaultdict(Counter)
    pair_documents: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    annotations = Counter()
    seen_bilingual = set()
    for split in ("train", "validation", "test"):
        output = manifest.get("outputs", {}).get(split, {})
        path = Path(str(output.get("path") or ""))
        if output.get("sha256") != sha256_file(path):
            raise ValueError(f"{split} output hash mismatch")
        for row in read_jsonl(path):
            if row.get("split") != split:
                raise ValueError(f"{split} file contains another split")
            document_id = str(row.get("document_id") or "")
            source = str(row.get("source") or "")
            target = str(row.get("target") or "")
            source_hash = text_fingerprint(source)
            target_hash = text_fingerprint(target)
            if not document_id or not source or not target:
                raise ValueError("expanded row lacks document/source/target")
            if row.get("source_sha256") != source_hash:
                raise ValueError("expanded source fingerprint mismatch")
            if row.get("target_sha256") != target_hash:
                raise ValueError("expanded target fingerprint mismatch")
            if source_hash in fixed_hashes:
                raise ValueError("expanded row overlaps fixed evaluation")
            if source_hash in mining_source_hashes:
                raise ValueError("expanded row overlaps failure-mining source text")
            metadata = row.get("metadata") or {}
            upstream = str(metadata.get("upstream") or "")
            if (
                upstream.startswith(("United Nations", "OPUS UNPC"))
                and document_id in mining_documents
            ):
                raise ValueError("expanded UN row belongs to a failure-mining document")
            duplicate_key = (
                str(row.get("source_lang") or ""),
                str(row.get("target_lang") or ""),
                source_hash,
                target_hash,
            )
            if duplicate_key in seen_bilingual:
                raise ValueError("expanded model data contains an exact bilingual duplicate")
            seen_bilingual.add(duplicate_key)
            terms = row.get("proper_terms") or []
            if not terms:
                raise ValueError("expanded row has no selected proper term")
            for term in terms:
                pair_id = str(term.get("pair_id") or "")
                term_source = str(term.get("source") or "")
                term_target = str(term.get("target") or "")
                if pair_id not in selected_ids:
                    raise ValueError("expanded row contains an unselected pair")
                if not count_literal(source, term_source) or not count_literal(
                    target, term_target
                ):
                    raise ValueError("expanded annotation is absent from its bilingual row")
                pair_rows[split][pair_id] += 1
                pair_documents[split][pair_id].add(document_id)
                annotations[split] += 1
            source_name = str(metadata.get("source_name") or "")
            if not source_name:
                source_name = (
                    "unpc-v1-full-six-way"
                    if upstream.startswith("United Nations")
                    else "wikimedia-contenttranslation-20261204"
                )
            source_rows[split][source_name] += 1
            direction_rows[split][
                f"{row.get('source_lang')}->{row.get('target_lang')}"
            ] += 1
            rows[split] += 1
            documents[split].add(document_id)

    if any(
        documents[left] & documents[right]
        for left, right in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        )
    ):
        raise ValueError("expanded document splits overlap")
    split_names = ("train", "validation", "test")
    actual_rows = {split: rows[split] for split in split_names}
    expected_rows = {
        split: int(manifest.get("rows", {}).get(split, 0)) for split in split_names
    }
    if actual_rows != expected_rows:
        raise ValueError("expanded row counts differ from manifest")
    actual_documents = {split: len(documents[split]) for split in split_names}
    if actual_documents != manifest.get("documents"):
        raise ValueError("expanded document counts differ from manifest")
    actual_sources = {
        split: dict(sorted(source_rows[split].items())) for split in split_names
    }
    if actual_sources != manifest.get("source_rows"):
        raise ValueError("expanded source counts differ from manifest")
    total_sources = sum(
        (counts for counts in source_rows.values()),
        start=Counter(),
    )
    if not (
        total_sources.get("unpc-v1-full-six-way", 0) > 0
        and total_sources.get("wikimedia-contenttranslation-20261204", 0) > 0
    ):
        raise ValueError("expanded data must retain both declared public sources")

    sufficiency = manifest.get("data_sufficiency", {})
    minimum_train_rows = int(sufficiency.get("minimum_train_rows", 25_000))
    minimum_train_ready_pairs = int(
        sufficiency.get("minimum_train_ready_pairs", 32)
    )
    train_ready_gate = sufficiency.get("train_ready_pair", {})
    minimum_pair_train_rows = int(train_ready_gate.get("minimum_train_rows", 50))
    minimum_pair_train_documents = int(
        train_ready_gate.get("minimum_train_documents", 30)
    )
    minimum_pair_validation_documents = int(
        train_ready_gate.get("minimum_validation_documents", 5)
    )
    minimum_pair_test_documents = int(
        train_ready_gate.get("minimum_test_documents", 5)
    )
    train_ready = 0
    for pair_id in selected_ids:
        if (
            pair_rows["train"][pair_id] >= minimum_pair_train_rows
            and len(pair_documents["train"][pair_id])
            >= minimum_pair_train_documents
            and len(pair_documents["validation"][pair_id])
            >= minimum_pair_validation_documents
            and len(pair_documents["test"][pair_id])
            >= minimum_pair_test_documents
        ):
            train_ready += 1
    status = (
        "PASS"
        if rows["train"] >= minimum_train_rows
        and train_ready >= minimum_train_ready_pairs
        else "FAIL"
    )
    if status != manifest.get("data_sufficiency", {}).get("status"):
        raise ValueError("recomputed data gate differs from manifest")
    return {
        "schema_version": 1,
        "passed": True,
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "rows": actual_rows,
        "documents": actual_documents,
        "source_rows": actual_sources,
        "direction_rows": {
            split: dict(sorted(direction_rows[split].items()))
            for split in split_names
        },
        "term_annotations": {split: annotations[split] for split in split_names},
        "selected_pairs": len(selected_ids),
        "train_ready_pairs": train_ready,
        "document_overlap_count": 0,
        "fixed_evaluation_overlap_count": 0,
        "mining_document_overlap_count": 0,
        "mining_source_overlap_count": 0,
        "exact_bilingual_duplicate_count": 0,
        "data_sufficiency": status,
    }


def main() -> int:
    args = _parser().parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite data validation: {args.output}")
    result = validate_failure_data(
        manifest_path=args.manifest,
        selected_pairs_path=args.selected_pairs,
        mining_documents_path=args.mining_documents,
        evaluation_config_path=args.evaluation_config,
        mining_rows_path=args.mining_rows,
    )
    write_json(args.output, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
