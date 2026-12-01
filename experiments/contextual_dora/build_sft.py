from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import (
    assert_training_rows,
    count_literal,
    read_json,
    read_jsonl,
    sha256_file,
    source_target_from_row,
    text_fingerprint,
    write_json,
    write_jsonl,
)

SYSTEM_TEMPLATE = (
    "Translate from {source_lang} to {target_lang}. Preserve the meaning and use "
    "domain-appropriate terminology. Return only the translation."
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build assistant-only-loss contextual translation SFT rows"
    )
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--tier", type=Path, required=True)
    parser.add_argument("--candidate-summary", type=Path, required=True)
    parser.add_argument("--evaluation-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--replay-ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=17)
    return parser


def _evaluation_source_hashes(config_path: Path) -> set[str]:
    config = read_json(config_path)
    root = config_path.resolve().parents[2]
    hashes: set[str] = set()
    for study in config:
        path = Path(str(study["path"]))
        if not path.is_absolute():
            path = root / path
        for row in read_jsonl(path):
            hashes.add(text_fingerprint(str(row.get("source") or "")))
    return hashes


def _matched_tokens(source: str, target: str, tokens: list[str]) -> list[str]:
    return [
        token
        for token in tokens
        if count_literal(source, token) or count_literal(target, token)
    ]


def build_sft_rows(
    contexts: list[dict[str, Any]],
    tokens: list[str],
    *,
    replay_ratio: float,
    seed: int,
) -> list[dict[str, Any]]:
    if not 0.0 <= replay_ratio <= 1.0:
        raise ValueError("replay_ratio must be between 0 and 1")
    focused = {"train": [], "validation": []}
    replay = {"train": [], "validation": []}
    for row in contexts:
        source, target = source_target_from_row(row)
        matched = _matched_tokens(source, target, tokens)
        payload = {
            "id": row["id"],
            "task": "translation",
            "split": row["split"],
            "document_id": row["document_id"],
            "source_sha256": row["source_sha256"],
            "target_sha256": row["target_sha256"],
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_TEMPLATE.format(
                        source_lang=row.get("source_lang") or "the source language",
                        target_lang=row.get("target_lang") or "the target language",
                    ),
                },
                {"role": "user", "content": source},
                {"role": "assistant", "content": target},
            ],
            "matched_new_tokens": matched,
            "is_replay": not bool(matched),
        }
        destination = focused if matched else replay
        destination[str(row["split"])].append(payload)

    rng = random.Random(seed)
    selected = []
    for split in ("train", "validation"):
        rng.shuffle(replay[split])
        desired_replay = round(len(focused[split]) * replay_ratio)
        selected.extend(focused[split])
        selected.extend(replay[split][:desired_replay])
    selected.sort(key=lambda row: (row["split"], row["document_id"], row["id"]))
    return selected


def main() -> int:
    args = _parser().parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite SFT data: {args.output}")
    candidate_summary = read_json(args.candidate_summary)
    if not candidate_summary.get("eligible_for_training"):
        raise SystemExit("candidate tiers from evaluation audits cannot be used for SFT")
    tier_sha256 = sha256_file(args.tier)
    declared_tier = next(
        (
            row
            for row in candidate_summary.get("tiers", {}).values()
            if row.get("sha256") == tier_sha256
        ),
        None,
    )
    if not declared_tier or not declared_tier.get("complete"):
        raise SystemExit("tier is not a complete artifact declared by candidate_summary")
    tier_rows = list(read_jsonl(args.tier))
    tokens = [str(row["token"]) for row in tier_rows]
    if len(tokens) not in {64, 128, 256, 512}:
        raise SystemExit(f"tier is incomplete or unsupported: {len(tokens)} tokens")
    contexts = assert_training_rows(
        row for path in args.input for row in read_jsonl(path)
    )
    evaluation_hashes = _evaluation_source_hashes(args.evaluation_config)
    overlap = sorted(
        row["id"] for row in contexts if row["source_sha256"] in evaluation_hashes
    )
    if overlap:
        raise SystemExit(
            f"training/evaluation source overlap detected ({len(overlap)} rows); first={overlap[0]}"
        )
    rows = build_sft_rows(
        contexts,
        tokens,
        replay_ratio=args.replay_ratio,
        seed=args.seed,
    )
    if not rows:
        raise SystemExit("no contextual SFT rows matched the selected tier")
    write_jsonl(args.output, rows)
    split_counts = Counter(str(row["split"]) for row in rows)
    train_token_contexts = Counter(
        token
        for row in rows
        if row["split"] == "train"
        for token in row["matched_new_tokens"]
    )
    missing = sorted(token for token in tokens if train_token_contexts[token] == 0)
    if missing:
        args.output.unlink(missing_ok=True)
        raise SystemExit(
            f"{len(missing)} selected tokens have no train context; rebuild candidate tiers"
        )
    manifest = {
        "schema_version": 1,
        "rows": len(rows),
        "splits": dict(sorted(split_counts.items())),
        "documents": len({row["document_id"] for row in rows}),
        "tier_size": len(tokens),
        "min_train_contexts_per_token": min(train_token_contexts.values()),
        "max_train_contexts_per_token": max(train_token_contexts.values()),
        "replay_rows": sum(bool(row["is_replay"]) for row in rows),
        "replay_splits": dict(
            sorted(
                Counter(str(row["split"]) for row in rows if row["is_replay"]).items()
            )
        ),
        "assistant_only_loss": True,
        "evaluation_overlap_count": 0,
        "input_files": [
            {"path": str(path), "sha256": sha256_file(path)} for path in args.input
        ],
        "tier": {"path": str(args.tier), "sha256": tier_sha256},
        "evaluation_config": {
            "path": str(args.evaluation_config),
            "sha256": sha256_file(args.evaluation_config),
        },
        "output": {"path": str(args.output), "sha256": sha256_file(args.output)},
        "seed": args.seed,
    }
    write_json(args.manifest, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
