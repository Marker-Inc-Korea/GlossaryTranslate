from __future__ import annotations

import argparse
import os
import statistics
from collections import Counter
from pathlib import Path

from experiments.contextual_dora.common import read_jsonl, sha256_file, write_json
from experiments.contextual_dora.modeling import expand_tokenizer
from experiments.contextual_dora.train import masked_sft_example


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CPU validation of scaled tokenizer round-trips and SFT lengths"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--tokenizer-subfolder")
    parser.add_argument("--base-vocab-size", type=int)
    parser.add_argument("--tier", type=Path, required=True)
    parser.add_argument("--sft", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--stage1-examples", type=int, default=50_000)
    parser.add_argument("--stage2-examples", type=int, default=10_000)
    parser.add_argument("--validation-examples", type=int, default=512)
    parser.add_argument("--min-stage1-contexts-per-token", type=int, default=1)
    return parser


def _distribution(values: list[int]) -> dict[str, int | float]:
    if not values:
        return {"min": 0, "median": 0, "mean": 0.0, "max": 0}
    return {
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "max": max(values),
    }


def main() -> int:
    args = _parser().parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite input validation: {args.output}")
    if args.min_stage1_contexts_per_token < 1:
        raise SystemExit("--min-stage1-contexts-per-token must be positive")
    if args.cache_dir:
        os.environ.setdefault("HF_HOME", str(args.cache_dir))
    import tokenizers
    import transformers

    tokenizer_kwargs = {
        "revision": args.revision,
        "cache_dir": str(args.cache_dir / "hub") if args.cache_dir else None,
        "use_fast": True,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.tokenizer_subfolder:
        tokenizer_kwargs["subfolder"] = args.tokenizer_subfolder
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model,
        **tokenizer_kwargs,
    )
    plan = expand_tokenizer(
        tokenizer,
        args.tier,
        tokenizers,
        base_vocab_size=args.base_vocab_size,
    )
    new_ids = {int(row["new_id"]) for row in plan}
    tier_tokens = {str(row["token"]) for row in plan}
    limits = {
        "contextual": args.stage1_examples,
        "general_replay": args.stage2_examples,
        "validation": args.validation_examples,
    }
    selected_counts = Counter()
    lengths: dict[str, list[int]] = {stage: [] for stage in limits}
    observed_new_ids: set[int] = set()
    stage1_context_counts = Counter({token: 0 for token in tier_tokens})
    for row in read_jsonl(args.sft):
        stage = str(row.get("stage") or "")
        if stage not in limits or selected_counts[stage] >= limits[stage]:
            continue
        example = masked_sft_example(tokenizer, row, args.max_length)
        selected_counts[stage] += 1
        lengths[stage].append(len(example["input_ids"]))
        if stage == "contextual":
            observed_new_ids.update(set(example["input_ids"]) & new_ids)
            stage1_context_counts.update(
                tier_tokens.intersection(row.get("matched_new_tokens") or ())
            )
    if dict(selected_counts) != limits:
        raise ValueError(
            f"SFT does not satisfy declared CPU validation counts: {dict(selected_counts)}"
        )
    missing = sorted(new_ids - observed_new_ids)
    if missing:
        raise ValueError(
            f"{len(missing)} new token IDs are absent from the selected stage-1 pilot"
        )
    underexposed = sorted(
        token
        for token, count in stage1_context_counts.items()
        if count < args.min_stage1_contexts_per_token
    )
    if underexposed:
        raise ValueError(
            f"{len(underexposed)} tier tokens have fewer than "
            f"{args.min_stage1_contexts_per_token} selected stage-1 contexts"
        )
    payload = {
        "schema_version": 1,
        "model": {"id": args.model, "revision": args.revision},
        "tier": {"path": str(args.tier), "sha256": sha256_file(args.tier)},
        "sft": {"path": str(args.sft), "sha256": sha256_file(args.sft)},
        "max_length": args.max_length,
        "selected": dict(selected_counts),
        "lengths": {
            stage: _distribution(values) for stage, values in lengths.items()
        },
        "new_token_count": len(new_ids),
        "new_tokens_observed_in_stage1": len(observed_new_ids),
        "stage1_context_coverage": {
            "required_min_per_token": args.min_stage1_contexts_per_token,
            "observed": _distribution(list(stage1_context_counts.values())),
        },
        "tokenizer_round_trip": True,
        "passed": True,
    }
    write_json(args.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
