from __future__ import annotations

import argparse
import os
import statistics
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import (
    count_exact_literal,
    normalize_text,
    read_jsonl,
    sha256_file,
    source_target_from_row,
    write_json,
    write_jsonl,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create an uncapped tokenizer tier from every canonical selected-term "
            "surface that is not already one exact base-model token"
        )
    )
    parser.add_argument("--selected-pairs", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--tokenizer-subfolder")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--minimum-train-contexts", type=int, default=20)
    parser.add_argument("--minimum-validation-contexts", type=int, default=1)
    return parser


def canonical_surfaces(
    selected_pairs: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return every exact source/target spelling without ranking or truncation."""
    pairs = sorted(
        (dict(row) for row in selected_pairs),
        key=lambda row: (int(row.get("joint_rank") or 0), str(row["pair_id"])),
    )
    surfaces: dict[str, dict[str, Any]] = {}
    normalized: dict[str, str] = {}
    for pair in pairs:
        pair_id = str(pair["pair_id"])
        for field, role in (("source", "src"), ("target", "trans")):
            token = str(pair.get(field) or "")
            if not token or token != normalize_text(token):
                raise ValueError(
                    f"selected pair {pair_id} has an empty or non-canonical {field}"
                )
            normalized_token = normalize_text(token)
            previous = normalized.get(normalized_token)
            if previous is not None and previous != token:
                raise ValueError("selected terms contain normalization-colliding surfaces")
            normalized[normalized_token] = token
            row = surfaces.setdefault(
                token,
                {
                    "token": token,
                    "pair_ids": [],
                    "canonical_roles": [],
                },
            )
            if pair_id not in row["pair_ids"]:
                row["pair_ids"].append(pair_id)
            if role not in row["canonical_roles"]:
                row["canonical_roles"].append(role)
    return list(surfaces.values())


def is_exact_existing_token(tokenizer: Any, token: str) -> tuple[bool, list[int]]:
    """Classify a surface by the model rows actually used for exact round-trip."""
    old_ids = [int(value) for value in tokenizer.encode(token, add_special_tokens=False)]
    if len(old_ids) != 1 or old_ids[0] in set(tokenizer.all_special_ids):
        return False, old_ids
    try:
        decoded = tokenizer.decode(
            old_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
    except TypeError:
        decoded = tokenizer.decode(old_ids, skip_special_tokens=False)
    return decoded == token, old_ids


def _pair_surface_lookup(
    selected_pairs: Iterable[Mapping[str, Any]],
) -> dict[str, tuple[str, str]]:
    lookup = {}
    for row in selected_pairs:
        pair_id = str(row["pair_id"])
        if pair_id in lookup:
            raise ValueError(f"duplicate selected pair_id: {pair_id}")
        lookup[pair_id] = (str(row["source"]), str(row["target"]))
    return lookup


def context_support(
    rows: Iterable[Mapping[str, Any]],
    *,
    pair_surfaces: Mapping[str, tuple[str, str]],
    tokens: set[str],
) -> dict[str, dict[str, Any]]:
    """Count canonical spellings in O(row annotations), not O(rows * tokens)."""
    stats: dict[str, dict[str, Any]] = {
        token: {
            "contexts": 0,
            "natural_contexts": 0,
            "occurrences": 0,
            "source_occurrences": 0,
            "target_occurrences": 0,
            "documents": set(),
        }
        for token in tokens
    }
    for index, row in enumerate(rows):
        source, target = source_target_from_row(row)
        document_id = str(row.get("document_id") or row.get("id") or index)
        pair_ids = {
            str(term.get("pair_id") or "")
            for term in row.get("proper_terms") or ()
            if isinstance(term, Mapping) and term.get("pair_id")
        }
        hits: dict[str, tuple[int, int]] = {}
        for pair_id in pair_ids:
            pair = pair_surfaces.get(pair_id)
            if pair is None:
                raise ValueError(f"context references an unselected pair_id: {pair_id}")
            for token, haystack, side in (
                (pair[0], source, "source"),
                (pair[1], target, "target"),
            ):
                if token not in tokens:
                    continue
                natural_count = count_exact_literal(haystack, token)
                count = max(natural_count, 1)
                source_count, target_count = hits.get(token, (0, 0))
                if side == "source":
                    source_count = max(source_count, count)
                else:
                    target_count = max(target_count, count)
                hits[token] = (source_count, target_count)
        for token, (source_count, target_count) in hits.items():
            token_stats = stats[token]
            token_stats["contexts"] += 1
            source_token, target_token = 0, 0
            for pair_id in pair_ids:
                pair = pair_surfaces[pair_id]
                if pair[0] == token:
                    source_token = max(source_token, count_exact_literal(source, token))
                if pair[1] == token:
                    target_token = max(target_token, count_exact_literal(target, token))
            if source_token or target_token:
                token_stats["natural_contexts"] += 1
            token_stats["occurrences"] += source_count + target_count
            token_stats["source_occurrences"] += source_count
            token_stats["target_occurrences"] += target_count
            token_stats["documents"].add(document_id)
    return stats


def _distribution(values: list[int]) -> dict[str, int | float]:
    if not values:
        return {"min": 0, "median": 0, "mean": 0.0, "max": 0}
    return {
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "max": max(values),
    }


def build_exact_inventory(
    *,
    selected_pairs: list[dict[str, Any]],
    train_rows: Iterable[Mapping[str, Any]],
    validation_rows: Iterable[Mapping[str, Any]],
    tokenizer: Any,
    minimum_train_contexts: int,
    minimum_validation_contexts: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if minimum_train_contexts < 1 or minimum_validation_contexts < 1:
        raise ValueError("context minimums must be positive")
    surfaces = canonical_surfaces(selected_pairs)
    missing = []
    existing = 0
    for surface in surfaces:
        exact_existing, old_ids = is_exact_existing_token(tokenizer, surface["token"])
        if exact_existing:
            existing += 1
            continue
        if not old_ids:
            raise ValueError("canonical surface has no base-tokenizer decomposition")
        missing.append({**surface, "old_subtoken_ids": old_ids})
    if not missing:
        raise ValueError("every selected canonical surface is already one exact token")

    pair_surfaces = _pair_surface_lookup(selected_pairs)
    missing_tokens = {str(row["token"]) for row in missing}
    train = context_support(
        train_rows,
        pair_surfaces=pair_surfaces,
        tokens=missing_tokens,
    )
    validation = context_support(
        validation_rows,
        pair_surfaces=pair_surfaces,
        tokens=missing_tokens,
    )
    output = []
    for row in missing:
        token = str(row["token"])
        train_stats = train[token]
        validation_stats = validation[token]
        old_ids = list(row["old_subtoken_ids"])
        output.append(
            {
                **row,
                "old_subtoken_count": len(old_ids),
                "token_saving": len(old_ids) - 1,
                "count": int(train_stats["occurrences"]),
                "doc_count": len(train_stats["documents"]),
                "source_count": int(train_stats["source_occurrences"]),
                "target_count": int(train_stats["target_occurrences"]),
                "train_contexts": int(train_stats["contexts"]),
                "natural_train_contexts": int(train_stats["natural_contexts"]),
                "validation_contexts": int(validation_stats["contexts"]),
                "natural_validation_contexts": int(
                    validation_stats["natural_contexts"]
                ),
                "validation_doc_count": len(validation_stats["documents"]),
                "selection_policy": "all_missing_exact_canonical_surfaces",
            }
        )
    under_train = [
        row for row in output if row["train_contexts"] < minimum_train_contexts
    ]
    under_validation = [
        row
        for row in output
        if row["validation_contexts"] < minimum_validation_contexts
    ]
    summary = {
        "selected_semantic_pairs": len(selected_pairs),
        "unique_canonical_surfaces": len(surfaces),
        "exact_existing_surfaces": existing,
        "missing_exact_surfaces": len(output),
        "selection_policy": (
            "every exact canonical source/target surface absent as a one-ID exact "
            "base-tokenizer round-trip; no score, rank, or tier cap; annotated "
            "context surfaces are canonicalized in the SFT"
        ),
        "minimum_train_contexts": minimum_train_contexts,
        "minimum_validation_contexts": minimum_validation_contexts,
        "under_minimum_train_contexts": len(under_train),
        "under_minimum_validation_contexts": len(under_validation),
        "complete": not under_train and not under_validation,
        "train_context_distribution": _distribution(
            [int(row["train_contexts"]) for row in output]
        ),
        "validation_context_distribution": _distribution(
            [int(row["validation_contexts"]) for row in output]
        ),
        "old_subtoken_count_distribution": _distribution(
            [int(row["old_subtoken_count"]) for row in output]
        ),
        "surfaces_without_natural_train_spelling": sum(
            int(row["natural_train_contexts"]) == 0 for row in output
        ),
        "surfaces_without_natural_validation_spelling": sum(
            int(row["natural_validation_contexts"]) == 0 for row in output
        ),
    }
    return output, summary


def main() -> int:
    args = _parser().parse_args()
    if args.output.exists() or args.summary.exists():
        raise SystemExit("refusing to overwrite exact-term inventory output")
    if args.cache_dir:
        os.environ.setdefault("HF_HOME", str(args.cache_dir))
    from transformers import AutoTokenizer

    tokenizer_kwargs: dict[str, Any] = {
        "revision": args.revision,
        "cache_dir": str(args.cache_dir / "hub") if args.cache_dir else None,
        "use_fast": True,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.tokenizer_subfolder:
        tokenizer_kwargs["subfolder"] = args.tokenizer_subfolder
    tokenizer = AutoTokenizer.from_pretrained(args.model, **tokenizer_kwargs)

    selected_pairs = list(read_jsonl(args.selected_pairs))
    output, aggregate = build_exact_inventory(
        selected_pairs=selected_pairs,
        train_rows=read_jsonl(args.train),
        validation_rows=read_jsonl(args.validation),
        tokenizer=tokenizer,
        minimum_train_contexts=args.minimum_train_contexts,
        minimum_validation_contexts=args.minimum_validation_contexts,
    )
    write_jsonl(args.output, output)
    aggregate.update(
        {
            "schema_version": 1,
            "eligible_for_training": aggregate["complete"],
            "model": {"id": args.model, "revision": args.revision},
            "selected_pairs": {
                "path": str(args.selected_pairs),
                "sha256": sha256_file(args.selected_pairs),
            },
            "inputs": {
                "train": {"path": str(args.train), "sha256": sha256_file(args.train)},
                "validation": {
                    "path": str(args.validation),
                    "sha256": sha256_file(args.validation),
                },
            },
            "tiers": {
                "all_missing_exact": {
                    "path": str(args.output),
                    "sha256": sha256_file(args.output),
                    "count": len(output),
                    "complete": aggregate["complete"],
                }
            },
        }
    )
    write_json(args.summary, aggregate)
    if not aggregate["complete"]:
        raise SystemExit(
            "not every missing exact canonical surface meets the declared context floor"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
