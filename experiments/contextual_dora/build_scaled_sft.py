from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from experiments.contextual_dora.build_sft import SYSTEM_TEMPLATE
from experiments.contextual_dora.common import (
    assert_training_rows,
    normalize_text,
    read_json,
    read_jsonl,
    sha256_file,
    text_fingerprint,
    write_json,
    write_jsonl,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the fixed two-stage scaled contextual translation SFT"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tier", type=Path, required=True)
    parser.add_argument("--candidate-summary", type=Path, required=True)
    parser.add_argument("--evaluation-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--validation-eval-dir", type=Path, required=True)
    parser.add_argument("--validation-config", type=Path, required=True)
    parser.add_argument("--stage1-rows", type=int, default=302_774)
    parser.add_argument("--stage2-rows", type=int, default=128_106)
    parser.add_argument("--validation-rows", type=int, default=4_500)
    parser.add_argument("--validation-eval-per-direction", type=int, default=100)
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


def _patterns(tokens: Iterable[str]) -> dict[str, re.Pattern[str]]:
    compiled = {}
    for token in tokens:
        normalized = normalize_text(token)
        prefix = r"(?<![A-Za-z0-9])" if normalized[0].isascii() and normalized[0].isalnum() else ""
        suffix = r"(?![A-Za-z0-9])" if normalized[-1].isascii() and normalized[-1].isalnum() else ""
        escaped = re.escape(normalized).replace(r"\ ", r"\s+")
        compiled[token] = re.compile(prefix + escaped + suffix)
    return compiled


def _matched_tokens(
    source: str, target: str, patterns: dict[str, re.Pattern[str]]
) -> list[str]:
    return [
        token
        for token, pattern in patterns.items()
        if pattern.search(source) or pattern.search(target)
    ]


def _stable_score(seed: int, row_id: str, purpose: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{purpose}:{seed}:{row_id}".encode()).digest()[:16],
        "big",
    )


def _direction(row: dict[str, Any]) -> str:
    source = str(row.get("source_lang") or "unknown").replace(" ", "-").casefold()
    target = str(row.get("target_lang") or "unknown").replace(" ", "-").casefold()
    return f"{source}-to-{target}"


def _coverage_first(
    rows: list[dict[str, Any]], tokens: list[str], *, seed: int
) -> list[dict[str, Any]]:
    remaining = set(tokens)
    ordered = sorted(rows, key=lambda row: (_stable_score(seed, row["id"], "focus"), row["id"]))
    prefix = []
    rest = []
    for row in ordered:
        if remaining.intersection(row["matched_new_tokens"]):
            prefix.append(row)
            remaining.difference_update(row["matched_new_tokens"])
        else:
            rest.append(row)
    if remaining:
        raise ValueError(f"selected tier tokens lack train context: {len(remaining)}")
    return prefix + rest


def _sft_payload(row: dict[str, Any], matched: list[str], *, stage: str) -> dict[str, Any]:
    return {
        "id": row["id"],
        "task": "translation",
        "split": row["split"],
        "stage": stage,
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
            {"role": "user", "content": row["source"]},
            {"role": "assistant", "content": row["target"]},
        ],
        "matched_new_tokens": matched,
        "is_replay": not bool(matched),
    }


def _validation_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "domain": row.get("domain") or "United Nations and public policy",
        "source_lang": row.get("source_lang") or "",
        "target_lang": row.get("target_lang") or "",
        "source": row["source"],
        "reference": row["target"],
        "proper_terms": row.get("proper_terms") or [],
        "random_terms": [],
        "metadata": {
            "upstream": "United Nations Parallel Corpus v1.0 validation split",
            "document_id": row["document_id"],
        },
    }


def build_scaled_sft(
    contexts: list[dict[str, Any]],
    tokens: list[str],
    *,
    stage1_rows: int,
    stage2_rows: int,
    validation_rows: int | None = None,
    seed: int,
) -> list[dict[str, Any]]:
    patterns = _patterns(tokens)
    focused = []
    replay = []
    validation = []
    for row in contexts:
        matched = _matched_tokens(row["source"], row["target"], patterns)
        payload = _sft_payload(
            row,
            matched,
            stage="validation" if row["split"] == "validation" else "unassigned",
        )
        if row["split"] == "validation":
            validation.append(payload)
        elif matched:
            focused.append(payload)
        else:
            replay.append(payload)
    expected_train = stage1_rows + stage2_rows
    if len(focused) + len(replay) != expected_train:
        raise ValueError(
            f"scaled train rows must equal {expected_train}; got {len(focused) + len(replay)}"
        )
    if len(focused) > stage1_rows:
        raise ValueError(
            f"{len(focused)} focused rows exceed the fixed stage-1 size {stage1_rows}"
        )
    focused = _coverage_first(focused, tokens, seed=seed)
    replay.sort(key=lambda row: (_stable_score(seed, row["id"], "replay"), row["id"]))
    stage1_replay_count = stage1_rows - len(focused)
    stage1 = focused + replay[:stage1_replay_count]
    stage2 = replay[stage1_replay_count:]
    if len(stage1) != stage1_rows or len(stage2) != stage2_rows:
        raise AssertionError("fixed stage sizes were not satisfied")
    for row in stage1:
        row["stage"] = "contextual"
    for row in stage2:
        row["stage"] = "general_replay"
    validation.sort(
        key=lambda row: (
            not bool(row["matched_new_tokens"]),
            _stable_score(seed, row["id"], "validation"),
            row["id"],
        )
    )
    if validation_rows is not None:
        if len(validation) < validation_rows:
            raise ValueError(
                f"validation pool has {len(validation)} rows; requested {validation_rows}"
            )
        validation = validation[:validation_rows]
    return stage1 + stage2 + validation


def _write_validation_studies(
    contexts: list[dict[str, Any]],
    patterns: dict[str, re.Pattern[str]],
    output_dir: Path,
    config_path: Path,
    *,
    per_direction: int,
    seed: int,
) -> dict[str, int]:
    by_direction: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in contexts:
        if row["split"] != "validation" or not row.get("proper_terms"):
            continue
        if not _matched_tokens(row["source"], row["target"], patterns):
            continue
        by_direction[_direction(row)].append(row)
    output_dir.mkdir(parents=True, exist_ok=False)
    config = []
    counts = {}
    for direction, rows in sorted(by_direction.items()):
        rows.sort(key=lambda row: (_stable_score(seed, row["id"], "eval"), row["id"]))
        selected = rows[:per_direction]
        if len(selected) < min(25, per_direction):
            raise ValueError(
                f"validation direction {direction} has only {len(selected)} tier-bearing rows"
            )
        path = output_dir / f"{direction}.jsonl"
        write_jsonl(path, (_validation_record(row) for row in selected))
        counts[direction] = len(selected)
        config.append(
            {
                "label": f"UN validation {direction}",
                "path": str(path.resolve()),
                "modes": ["no_term", "proper"],
                "max_new_tokens": 512,
                "toy_limit": min(8, len(selected)),
                "pilot_limit": len(selected),
            }
        )
    if not config:
        raise ValueError("no tier-bearing validation studies were generated")
    write_json(config_path, config)
    return counts


def main() -> int:
    args = _parser().parse_args()
    for path in (args.output, args.manifest, args.validation_config):
        if path.exists():
            raise SystemExit(f"refusing to overwrite scaled artifact: {path}")
    if args.validation_eval_dir.exists():
        raise SystemExit(
            f"refusing to overwrite validation directory: {args.validation_eval_dir}"
        )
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
        raise SystemExit("tier is not complete in candidate_summary")
    tokens = [str(row["token"]) for row in read_jsonl(args.tier)]
    if len(tokens) not in {64, 128, 256, 512}:
        raise SystemExit(f"unsupported tier size: {len(tokens)}")

    contexts = assert_training_rows(read_jsonl(args.input))
    evaluation_hashes = _evaluation_source_hashes(args.evaluation_config)
    overlap = [row["id"] for row in contexts if row["source_sha256"] in evaluation_hashes]
    if overlap:
        raise SystemExit(
            f"training/evaluation source overlap detected ({len(overlap)} rows)"
        )
    rows = build_scaled_sft(
        contexts,
        tokens,
        stage1_rows=args.stage1_rows,
        stage2_rows=args.stage2_rows,
        validation_rows=args.validation_rows,
        seed=args.seed,
    )
    write_jsonl(args.output, rows)
    validation_counts = _write_validation_studies(
        contexts,
        _patterns(tokens),
        args.validation_eval_dir,
        args.validation_config,
        per_direction=args.validation_eval_per_direction,
        seed=args.seed,
    )

    train_token_contexts = Counter(
        token
        for row in rows
        if row["split"] == "train"
        for token in row["matched_new_tokens"]
    )
    train_token_documents: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["split"] != "train":
            continue
        for token in row["matched_new_tokens"]:
            train_token_documents[token].add(row["document_id"])
    missing = sorted(set(tokens) - set(train_token_contexts))
    if missing:
        args.output.unlink(missing_ok=True)
        raise SystemExit(f"{len(missing)} selected tokens have no train context")
    stage_counts = Counter(str(row["stage"]) for row in rows)
    split_counts = Counter(str(row["split"]) for row in rows)
    manifest = {
        "schema_version": 2,
        "rows": len(rows),
        "splits": dict(sorted(split_counts.items())),
        "stages": dict(sorted(stage_counts.items())),
        "documents": len({row["document_id"] for row in rows}),
        "tier_size": len(tokens),
        "min_train_contexts_per_token": min(train_token_contexts.values()),
        "median_train_contexts_per_token": sorted(train_token_contexts.values())[
            len(train_token_contexts) // 2
        ],
        "max_train_contexts_per_token": max(train_token_contexts.values()),
        "min_train_documents_per_token": min(
            len(value) for value in train_token_documents.values()
        ),
        "assistant_only_loss": True,
        "evaluation_overlap_count": 0,
        "input": {"path": str(args.input), "sha256": sha256_file(args.input)},
        "tier": {"path": str(args.tier), "sha256": tier_sha256},
        "evaluation_config": {
            "path": str(args.evaluation_config),
            "sha256": sha256_file(args.evaluation_config),
        },
        "validation_evaluation": {
            "config": str(args.validation_config),
            "config_sha256": sha256_file(args.validation_config),
            "counts": validation_counts,
        },
        "output": {"path": str(args.output), "sha256": sha256_file(args.output)},
        "seed": args.seed,
    }
    write_json(args.manifest, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
