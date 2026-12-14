from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import read_jsonl


def minimum_coverage_prefix(
    rows: Iterable[Mapping[str, Any]],
    *,
    tokens: set[str],
    pair_ids: set[str],
    minimum_contexts: int,
    minimum_rows: int,
    maximum_rows: int,
) -> int:
    if not tokens or not pair_ids:
        raise ValueError("tokens and semantic pairs must be non-empty")
    if minimum_contexts < 1 or minimum_rows < 1 or maximum_rows < minimum_rows:
        raise ValueError("invalid prefix bounds")

    token_counts: Counter[str] = Counter()
    pair_counts: Counter[str] = Counter()
    contextual_rows = 0
    for row in rows:
        if row.get("split") != "train" or row.get("stage") != "contextual":
            continue
        contextual_rows += 1
        token_counts.update(tokens.intersection(row.get("matched_new_tokens") or ()))
        pair_counts.update(pair_ids.intersection(row.get("matched_term_pair_ids") or ()))
        if contextual_rows < minimum_rows:
            continue
        if all(token_counts[token] >= minimum_contexts for token in tokens) and all(
            pair_counts[pair_id] >= minimum_contexts for pair_id in pair_ids
        ):
            return contextual_rows
        if contextual_rows >= maximum_rows:
            break
    raise ValueError(
        "the declared prefix ceiling does not provide the required token and "
        "semantic-pair exposure"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Find the shortest deterministic contextual training prefix"
    )
    parser.add_argument("--sft", type=Path, required=True)
    parser.add_argument("--tier", type=Path, required=True)
    parser.add_argument("--selected-pairs", type=Path, required=True)
    parser.add_argument("--minimum-contexts", type=int, required=True)
    parser.add_argument("--minimum-rows", type=int, required=True)
    parser.add_argument("--maximum-rows", type=int, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    tokens = {str(row["token"]) for row in read_jsonl(args.tier)}
    pair_ids = {str(row["pair_id"]) for row in read_jsonl(args.selected_pairs)}
    prefix = minimum_coverage_prefix(
        read_jsonl(args.sft),
        tokens=tokens,
        pair_ids=pair_ids,
        minimum_contexts=args.minimum_contexts,
        minimum_rows=args.minimum_rows,
        maximum_rows=args.maximum_rows,
    )
    print(prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
