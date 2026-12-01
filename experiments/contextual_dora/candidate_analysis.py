from __future__ import annotations

import argparse
import os
import statistics
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import (
    TIERS,
    Candidate,
    assert_training_rows,
    candidate_is_eligible,
    literal_pattern,
    normalize_text,
    rank_candidates,
    read_json,
    read_jsonl,
    sha256_file,
    source_target_from_row,
    write_json,
    write_jsonl,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score tokenizer-expansion candidates and create nested tiers"
    )
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--legacy-manifest", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--min-doc-frequency", type=int, default=2)
    parser.add_argument(
        "--evaluation-audit-only",
        action="store_true",
        help=(
            "permit benchmark rows without split/document_id, but make tiers "
            "ineligible for training"
        ),
    )
    return parser


def _glossary_strings(rows: Iterable[Mapping[str, Any]]) -> set[str]:
    values: set[str] = set()
    for row in rows:
        for term in row.get("proper_terms") or ():
            if not isinstance(term, Mapping):
                continue
            for key in ("source", "target"):
                value = normalize_text(str(term.get(key) or ""))
                if value:
                    values.add(value)
    return values


def _legacy_inventory(path: Path) -> dict[str, tuple[int, ...]]:
    payload = read_json(path)
    inventory = {}
    for row in payload.get("added_tokens") or ():
        token = str(row.get("text") or row.get("token") or "")
        old_ids = row.get("old_token_ids") or row.get("old_subtoken_ids") or ()
        if token and old_ids:
            inventory[token] = tuple(int(value) for value in old_ids)
    if not inventory:
        raise ValueError(f"no candidates in legacy manifest: {path}")
    return inventory


def _tokenized_inventory(
    rows: Iterable[Mapping[str, Any]],
    *,
    model: str,
    revision: str,
    cache_dir: Path | None,
) -> dict[str, tuple[int, ...]]:
    if cache_dir:
        os.environ.setdefault("HF_HOME", str(cache_dir))
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_pretrained(
        model,
        revision=revision,
    )
    vocabulary = tokenizer.get_vocab()
    inventory = {}
    for token in sorted(_glossary_strings(rows)):
        old_ids = tokenizer.encode(token, add_special_tokens=False).ids
        if token not in vocabulary and len(old_ids) > 1:
            inventory[token] = tuple(int(value) for value in old_ids)
    return inventory


def analyze_candidates(
    inventory: Mapping[str, tuple[int, ...]],
    rows: Iterable[Mapping[str, Any]],
) -> list[Candidate]:
    contexts = []
    for index, row in enumerate(rows):
        source, target = source_target_from_row(row)
        contexts.append(
            (
                normalize_text(source).casefold(),
                normalize_text(target).casefold(),
                str(row.get("document_id") or row.get("id") or index),
            )
        )
    candidates = []
    for token, old_ids in inventory.items():
        pattern = literal_pattern(token)
        source_count = 0
        target_count = 0
        documents: set[str] = set()
        for source, target, document_id in contexts:
            source_hits = sum(1 for _match in pattern.finditer(source))
            target_hits = sum(1 for _match in pattern.finditer(target))
            source_count += source_hits
            target_count += target_hits
            if source_hits or target_hits:
                documents.add(document_id)
        sides = []
        if source_count:
            sides.append("src")
        if target_count:
            sides.append("trans")
        candidates.append(
            Candidate(
                token=token,
                old_subtoken_ids=tuple(old_ids),
                count=source_count + target_count,
                doc_count=len(documents),
                sides=tuple(sides),
                source_count=source_count,
                target_count=target_count,
            )
        )
    return rank_candidates(candidates)


def _tier_summary(rows: list[Candidate]) -> dict[str, Any]:
    def distribution(values: list[int]) -> dict[str, float | int]:
        if not values:
            return {"min": 0, "median": 0, "mean": 0.0, "max": 0}
        return {
            "min": min(values),
            "median": statistics.median(values),
            "mean": statistics.fmean(values),
            "max": max(values),
        }

    return {
        "count": len(rows),
        "total_occurrences": sum(row.count for row in rows),
        "distinct_documents_sum": sum(row.doc_count for row in rows),
        "weighted_token_saving": sum(row.count * row.token_saving for row in rows),
        "both_sides": sum(len(row.sides) == 2 for row in rows),
        "min_count": min((row.count for row in rows), default=0),
        "min_doc_count": min((row.doc_count for row in rows), default=0),
        "min_score": min((row.score for row in rows), default=0.0),
        "frequency_distribution": distribution([row.count for row in rows]),
        "document_frequency_distribution": distribution([row.doc_count for row in rows]),
        "old_subtoken_count_distribution": distribution(
            [row.old_subtoken_count for row in rows]
        ),
        "token_saving_distribution": distribution([row.token_saving for row in rows]),
    }


def main() -> int:
    args = _parser().parse_args()
    if args.legacy_manifest and not args.evaluation_audit_only:
        raise SystemExit(
            "--legacy-manifest is evaluation-derived and allowed only with "
            "--evaluation-audit-only"
        )
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"output directory is not empty: {args.output}")
    raw_rows = [row for path in args.input for row in read_jsonl(path)]
    if args.evaluation_audit_only:
        contexts = raw_rows
        eligible_for_training = False
    else:
        contexts = [row for row in assert_training_rows(raw_rows) if row["split"] == "train"]
        eligible_for_training = True
    if not contexts:
        raise SystemExit("no analysis contexts selected")

    if args.legacy_manifest:
        inventory = _legacy_inventory(args.legacy_manifest)
        inventory_source = str(args.legacy_manifest)
    else:
        if not args.model or not args.revision:
            raise SystemExit("--model and --revision are required without --legacy-manifest")
        inventory = _tokenized_inventory(
            contexts,
            model=args.model,
            revision=args.revision,
            cache_dir=args.cache_dir,
        )
        inventory_source = f"{args.model}@{args.revision}"

    ranked = analyze_candidates(inventory, contexts)
    eligible = [
        row
        for row in ranked
        if candidate_is_eligible(
            row,
            min_frequency=args.min_frequency,
            min_doc_frequency=args.min_doc_frequency,
        )
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "all_candidates.jsonl", (row.to_dict() for row in ranked))
    tier_summaries = {}
    for tier_size in TIERS:
        tier = eligible[:tier_size]
        tier_path = args.output / f"tier-{tier_size}.jsonl"
        write_jsonl(tier_path, (row.to_dict() for row in tier))
        tier_summaries[str(tier_size)] = {
            **_tier_summary(tier),
            "requested": tier_size,
            "complete": len(tier) == tier_size,
            "path": str(tier_path),
            "sha256": sha256_file(tier_path),
            "eligible_for_training": eligible_for_training,
        }
    summary = {
        "schema_version": 1,
        "inventory_source": inventory_source,
        "inventory_count": len(inventory),
        "context_rows": len(contexts),
        "input_files": [
            {"path": str(path), "sha256": sha256_file(path)} for path in args.input
        ],
        "score_formula": (
            "log1p(count) * (1 + token_saving) * sqrt(min(char_len, 12)) * side_bonus"
        ),
        "rank_tiebreakers": ["doc_count", "count", "token_saving", "token"],
        "filters": {
            "min_frequency": args.min_frequency,
            "min_doc_frequency": args.min_doc_frequency,
            "char_length": [2, 32],
            "old_subtoken_count": [2, 16],
        },
        "eligible_count": len(eligible),
        "eligible_for_training": eligible_for_training,
        "inventory_statistics": _tier_summary(ranked),
        "eligible_statistics": _tier_summary(eligible),
        "tiers": tier_summaries,
    }
    write_json(args.output / "candidate_summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
