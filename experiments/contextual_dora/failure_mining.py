from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import (
    count_literal,
    normalize_text,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)

SPLITS = ("train", "validation", "test")


def pair_id(
    source_lang: str,
    target_lang: str,
    source: str,
    target: str,
) -> str:
    payload = json.dumps(
        [
            normalize_text(source_lang),
            normalize_text(target_lang),
            normalize_text(source).casefold(),
            normalize_text(target).casefold(),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalized_term(term: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, Any]:
    source = normalize_text(str(term.get("source") or ""))
    target = normalize_text(str(term.get("target") or ""))
    source_lang = normalize_text(
        str(term.get("source_lang") or row.get("source_lang") or "")
    )
    target_lang = normalize_text(
        str(term.get("target_lang") or row.get("target_lang") or "")
    )
    if not source or not target or not source_lang or not target_lang:
        raise ValueError("term pairs require source, target, and language labels")
    return {
        **dict(term),
        "source": source,
        "target": target,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "pair_id": pair_id(source_lang, target_lang, source, target),
    }


def _hash_score(value: str, salt: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{salt}:{value}".encode()).digest(), "big"
    )


def choose_mining_documents(
    document_ids: Iterable[str], *, ratio: float, salt: str
) -> set[str]:
    unique = sorted(set(document_ids))
    if not 0 < ratio < 1:
        raise ValueError("mining document ratio must be between zero and one")
    if not unique:
        raise ValueError("no training documents are available")
    count = max(1, math.ceil(len(unique) * ratio))
    ordered = sorted(unique, key=lambda value: (_hash_score(value, salt), value))
    return set(ordered[:count])


def pair_document_coverage(
    rows: Iterable[Mapping[str, Any]],
) -> dict[str, int]:
    """Count distinct train documents with a scorable reference for each pair."""
    documents: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row.get("split") != "train":
            continue
        document_id = str(row.get("document_id") or "")
        reference = str(row.get("target") or row.get("reference") or "")
        if not document_id or not reference:
            continue
        seen_pairs: set[str] = set()
        for raw_term in row.get("proper_terms") or ():
            term = normalized_term(raw_term, row)
            key = term["pair_id"]
            if key in seen_pairs or not count_literal(reference, term["target"]):
                continue
            seen_pairs.add(key)
            documents[key].add(document_id)
    return {key: len(value) for key, value in documents.items()}


def prepare_mining_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    mining_documents: set[str],
    min_pair_documents: int,
    eligible_pair_ids: set[str] | None = None,
    max_pair_documents: int | None = None,
    seed: str = "failure-mining-v1",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if min_pair_documents < 1:
        raise ValueError("min_pair_documents must be positive")
    if max_pair_documents is not None and max_pair_documents < min_pair_documents:
        raise ValueError(
            "max_pair_documents must be at least min_pair_documents when set"
        )
    provisional: list[dict[str, Any]] = []
    pair_documents: dict[str, set[str]] = defaultdict(set)
    pair_document_rows: dict[tuple[str, str], list[int]] = defaultdict(list)
    rows_with_annotations = 0
    terms_missing_from_reference = 0
    for original in rows:
        if original.get("split") != "train":
            continue
        document_id = str(original.get("document_id") or "")
        if document_id not in mining_documents:
            continue
        reference = str(original.get("target") or original.get("reference") or "")
        terms = []
        seen_pairs: set[str] = set()
        for raw_term in original.get("proper_terms") or ():
            term = normalized_term(raw_term, original)
            if not count_literal(reference, term["target"]):
                terms_missing_from_reference += 1
                continue
            if term["pair_id"] in seen_pairs:
                continue
            seen_pairs.add(term["pair_id"])
            if (
                eligible_pair_ids is not None
                and term["pair_id"] not in eligible_pair_ids
            ):
                continue
            terms.append(term)
            pair_documents[term["pair_id"]].add(document_id)
        if not terms:
            continue
        rows_with_annotations += 1
        provisional.append(
            {
                **dict(original),
                "reference": reference,
                "proper_terms": terms,
                "selection_role": "base_failure_mining_only",
            }
        )
        row_index = len(provisional) - 1
        for term in terms:
            pair_document_rows[(term["pair_id"], document_id)].append(row_index)

    eligible = {
        key
        for key, documents in pair_documents.items()
        if len(documents) >= min_pair_documents
    }
    selected_row_pairs: dict[int, set[str]] | None = None
    pair_document_probes = sum(len(pair_documents[key]) for key in eligible)
    if max_pair_documents is not None:
        selected_row_pairs = defaultdict(set)
        pair_document_probes = 0
        for key in sorted(eligible):
            ordered_documents = sorted(
                pair_documents[key],
                key=lambda document_id: (
                    _hash_score(f"{key}:{document_id}", f"{seed}:pair-document"),
                    document_id,
                ),
            )[:max_pair_documents]
            pair_document_probes += len(ordered_documents)
            for document_id in ordered_documents:
                candidates = pair_document_rows[(key, document_id)]
                row_index = min(
                    candidates,
                    key=lambda index: (
                        _hash_score(
                            f'{key}:{document_id}:{provisional[index].get("id", index)}',
                            f"{seed}:representative-row",
                        ),
                        str(provisional[index].get("id") or index),
                    ),
                )
                selected_row_pairs[row_index].add(key)

    output = []
    direction_counts: Counter[str] = Counter()
    for row_index, row in enumerate(provisional):
        terms = [
            term
            for term in row["proper_terms"]
            if term["pair_id"] in eligible
            and (
                selected_row_pairs is None
                or term["pair_id"] in selected_row_pairs.get(row_index, set())
            )
        ]
        if not terms:
            continue
        terms.sort(key=lambda term: term["pair_id"])
        prepared = {**row, "proper_terms": terms}
        output.append(prepared)
        direction_counts[f'{row["source_lang"]}->{row["target_lang"]}'] += 1
    return output, {
        "rows_before_pair_evidence_filter": rows_with_annotations,
        "rows": len(output),
        "eligible_pairs": len(eligible),
        "min_pair_documents": min_pair_documents,
        "source_coverage_pair_filter": eligible_pair_ids is not None,
        "source_coverage_eligible_pairs": (
            len(eligible_pair_ids) if eligible_pair_ids is not None else None
        ),
        "max_probe_documents_per_pair": max_pair_documents,
        "pair_document_probes": pair_document_probes,
        "one_representative_row_per_pair_document": max_pair_documents is not None,
        "terms_missing_from_reference": terms_missing_from_reference,
        "directions": dict(sorted(direction_counts.items())),
    }


def score_failure_predictions(
    rows: Iterable[Mapping[str, Any]],
    *,
    min_scorable_documents: int,
    min_failure_rate: float = 0.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if min_scorable_documents < 1:
        raise ValueError("min_scorable_documents must be positive")
    if not 0 <= min_failure_rate <= 1:
        raise ValueError("min_failure_rate must be between zero and one")
    stats: dict[str, dict[str, Any]] = {}
    for row in rows:
        reference = str(row.get("reference") or "")
        prediction = str(row.get("prediction") or "")
        document_id = str(row.get("document_id") or "")
        if not reference or not document_id:
            raise ValueError("prediction rows require reference and document_id")
        seen_pairs: set[str] = set()
        for raw_term in row.get("proper_terms") or ():
            term = normalized_term(raw_term, row)
            key = term["pair_id"]
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            if not count_literal(reference, term["target"]):
                continue
            item = stats.setdefault(
                key,
                {
                    "pair_id": key,
                    "source": term["source"],
                    "target": term["target"],
                    "source_lang": term["source_lang"],
                    "target_lang": term["target_lang"],
                    "scored_rows": 0,
                    "failed_rows": 0,
                    "scored_documents": set(),
                    "failed_documents": set(),
                },
            )
            item["scored_rows"] += 1
            item["scored_documents"].add(document_id)
            if not count_literal(prediction, term["target"]):
                item["failed_rows"] += 1
                item["failed_documents"].add(document_id)

    all_pairs = []
    selected = []
    for key in sorted(stats):
        item = stats[key]
        scored_documents = len(item.pop("scored_documents"))
        failed_documents = len(item.pop("failed_documents"))
        scored_rows = int(item["scored_rows"])
        failed_rows = int(item["failed_rows"])
        document_failure_rate = failed_documents / scored_documents
        is_selected = (
            scored_documents >= min_scorable_documents
            and failed_documents >= 1
            and document_failure_rate >= min_failure_rate
        )
        result = {
            **item,
            "scored_documents": scored_documents,
            "failed_documents": failed_documents,
            "failure_rate": failed_rows / scored_rows,
            "document_failure_rate": document_failure_rate,
            "selected": is_selected,
            "selection_reason": (
                "base_expected_target_omission_rate_meets_threshold"
                if is_selected
                else "insufficient_document_evidence_or_failure_rate_below_threshold"
            ),
        }
        all_pairs.append(result)
        if result["selected"]:
            selected.append(result)
    return all_pairs, selected


def split_for_document(
    document_id: str,
    *,
    salt: str,
    validation_ratio: float,
    test_ratio: float,
) -> str:
    if validation_ratio <= 0 or test_ratio <= 0:
        raise ValueError("validation and test ratios must be positive")
    if validation_ratio + test_ratio >= 1:
        raise ValueError("validation and test ratios must sum to less than one")
    value = _hash_score(document_id, salt) / 2**256
    if value < test_ratio:
        return "test"
    if value < test_ratio + validation_ratio:
        return "validation"
    return "train"


def build_selected_contexts(
    rows: Iterable[Mapping[str, Any]],
    *,
    selected_pair_ids: set[str],
    excluded_document_ids: set[str],
    split_salt: str,
    validation_ratio: float,
    test_ratio: float,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    by_split = {split: [] for split in SPLITS}
    split_documents = {split: set() for split in SPLITS}
    pair_rows = {split: Counter() for split in SPLITS}
    pair_documents = {
        split: defaultdict(set) for split in SPLITS
    }
    for original in rows:
        document_id = str(original.get("document_id") or "")
        if not document_id or document_id in excluded_document_ids:
            continue
        reference = str(original.get("target") or original.get("reference") or "")
        terms = []
        seen_pairs: set[str] = set()
        for raw_term in original.get("proper_terms") or ():
            term = normalized_term(raw_term, original)
            key = term["pair_id"]
            if key not in selected_pair_ids or key in seen_pairs:
                continue
            if not count_literal(reference, term["target"]):
                continue
            seen_pairs.add(key)
            terms.append(term)
        if not terms:
            continue
        split = split_for_document(
            document_id,
            salt=split_salt,
            validation_ratio=validation_ratio,
            test_ratio=test_ratio,
        )
        row = {
            **dict(original),
            "split": split,
            "reference": reference,
            "proper_terms": terms,
            "selection_source": "model_specific_base_failure_mining",
        }
        by_split[split].append(row)
        split_documents[split].add(document_id)
        for term in terms:
            key = term["pair_id"]
            pair_rows[split][key] += 1
            pair_documents[split][key].add(document_id)

    overlap = (
        (split_documents["train"] & split_documents["validation"])
        | (split_documents["train"] & split_documents["test"])
        | (split_documents["validation"] & split_documents["test"])
    )
    if overlap:
        raise AssertionError("document split overlap")
    coverage = []
    for key in sorted(selected_pair_ids):
        row = {"pair_id": key}
        for split in SPLITS:
            row[f"{split}_rows"] = pair_rows[split][key]
            row[f"{split}_documents"] = len(pair_documents[split][key])
        row["train_ready"] = (
            row["train_rows"] >= 50
            and row["train_documents"] >= 30
            and row["validation_documents"] >= 5
            and row["test_documents"] >= 5
        )
        coverage.append(row)
    train_ready_pairs = sum(bool(row["train_ready"]) for row in coverage)
    train_rows = len(by_split["train"])
    return by_split, {
        "rows": {split: len(by_split[split]) for split in SPLITS},
        "documents": {split: len(split_documents[split]) for split in SPLITS},
        "selected_pairs": len(selected_pair_ids),
        "train_ready_pairs": train_ready_pairs,
        "data_sufficiency": {
            "status": (
                "PASS" if train_rows >= 25_000 and train_ready_pairs >= 32 else "FAIL"
            ),
            "minimum_train_rows": 25_000,
            "minimum_train_ready_pairs": 32,
            "per_pair_train_ready_rule": {
                "train_rows": 50,
                "train_documents": 30,
                "validation_documents": 5,
                "test_documents": 5,
            },
        },
        "pair_coverage": coverage,
    }


def _distribution(values: list[int | float]) -> dict[str, int | float]:
    if not values:
        return {"min": 0, "median": 0, "max": 0}
    return {
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def _prepare_command(args: argparse.Namespace) -> int:
    if args.min_source_pair_documents < 0:
        raise SystemExit("min-source-pair-documents cannot be negative")
    for output in (args.output, args.manifest, args.mining_documents):
        if output.exists():
            raise SystemExit(f"refusing to overwrite failure-mining artifact: {output}")
    training_documents = {
        str(row["document_id"])
        for row in read_jsonl(args.input)
        if row.get("split") == "train" and row.get("document_id")
    }
    mining_documents = choose_mining_documents(
        training_documents,
        ratio=args.mining_document_ratio,
        salt=args.seed,
    )
    source_pair_documents: dict[str, int] = {}
    eligible_pair_ids: set[str] | None = None
    if args.min_source_pair_documents:
        source_pair_documents = pair_document_coverage(read_jsonl(args.input))
        eligible_pair_ids = {
            key
            for key, document_count in source_pair_documents.items()
            if document_count >= args.min_source_pair_documents
        }
    prepared, summary = prepare_mining_rows(
        read_jsonl(args.input),
        mining_documents=mining_documents,
        min_pair_documents=args.min_pair_documents,
        eligible_pair_ids=eligible_pair_ids,
        max_pair_documents=args.max_probe_documents_per_pair,
        seed=args.seed,
    )
    write_jsonl(args.output, prepared)
    args.mining_documents.parent.mkdir(parents=True, exist_ok=True)
    args.mining_documents.write_text(
        "".join(f"{value}\n" for value in sorted(mining_documents)),
        encoding="utf-8",
    )
    write_json(
        args.manifest,
        {
            "schema_version": (
                2
                if args.min_source_pair_documents
                or args.max_probe_documents_per_pair is not None
                else 1
            ),
            "selection_role": "base_failure_mining_only_never_training",
            "source": {"path": str(args.input), "sha256": sha256_file(args.input)},
            "document_split": {
                "method": "exact lowest SHA-256 document sample",
                "seed": args.seed,
                "ratio": args.mining_document_ratio,
                "training_documents": len(training_documents),
                "mining_documents": len(mining_documents),
                "document_ids_sha256": sha256_file(args.mining_documents),
            },
            "pair_evidence": summary,
            "source_pair_coverage": {
                "minimum_documents": args.min_source_pair_documents,
                "scorable_pairs": len(source_pair_documents),
                "eligible_pairs": (
                    len(eligible_pair_ids) if eligible_pair_ids is not None else None
                ),
                "role": "data coverage gate only; not a difficulty score or ranking",
            },
            "output": {"path": str(args.output), "sha256": sha256_file(args.output)},
        },
    )
    return 0


def _score_command(args: argparse.Namespace) -> int:
    for output in (args.all_pairs, args.selected_pairs, args.manifest):
        if output.exists():
            raise SystemExit(f"refusing to overwrite failure score artifact: {output}")
    all_pairs, selected = score_failure_predictions(
        read_jsonl(args.predictions),
        min_scorable_documents=args.min_scorable_documents,
        min_failure_rate=args.min_failure_rate,
    )
    write_jsonl(args.all_pairs, all_pairs)
    write_jsonl(args.selected_pairs, selected)
    write_json(
        args.manifest,
        {
            "schema_version": 2 if args.min_failure_rate > 0 else 1,
            "selection_rule": (
                "expected target is present in the reference and absent from the "
                "declared minimum share of base no-term outputs, measured once per "
                "distinct document"
            ),
            "uses_frequency_or_token_saving_score": False,
            "min_scorable_documents": args.min_scorable_documents,
            "min_document_failure_rate": args.min_failure_rate,
            "predictions": {
                "path": str(args.predictions),
                "sha256": sha256_file(args.predictions),
            },
            "counts": {"scored_pairs": len(all_pairs), "selected_pairs": len(selected)},
            "selected_failure_rows": _distribution(
                [int(row["failed_rows"]) for row in selected]
            ),
            "selected_failure_rates": _distribution(
                [float(row["failure_rate"]) for row in selected]
            ),
            "selected_document_failure_rates": _distribution(
                [float(row["document_failure_rate"]) for row in selected]
            ),
            "outputs": {
                "all_pairs": {
                    "path": str(args.all_pairs),
                    "sha256": sha256_file(args.all_pairs),
                },
                "selected_pairs": {
                    "path": str(args.selected_pairs),
                    "sha256": sha256_file(args.selected_pairs),
                },
            },
        },
    )
    return 0


def _build_command(args: argparse.Namespace) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {split: args.output_dir / f"{split}.jsonl" for split in SPLITS}
    outputs["coverage"] = args.output_dir / "pair_coverage.jsonl"
    outputs["manifest"] = args.output_dir / "manifest.json"
    if any(path.exists() for path in outputs.values()):
        raise SystemExit(f"refusing to overwrite selected data under {args.output_dir}")
    selected_pairs = list(read_jsonl(args.selected_pairs))
    selected_ids = {str(row["pair_id"]) for row in selected_pairs}
    mining_documents = {
        line.strip()
        for line in args.mining_documents.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    by_split, summary = build_selected_contexts(
        read_jsonl(args.input),
        selected_pair_ids=selected_ids,
        excluded_document_ids=mining_documents,
        split_salt=args.seed,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
    )
    coverage = summary.pop("pair_coverage")
    for split in SPLITS:
        write_jsonl(outputs[split], by_split[split])
    write_jsonl(outputs["coverage"], coverage)
    write_json(
        outputs["manifest"],
        {
            "schema_version": 1,
            "source": {"path": str(args.input), "sha256": sha256_file(args.input)},
            "selected_pairs": {
                "path": str(args.selected_pairs),
                "sha256": sha256_file(args.selected_pairs),
            },
            "excluded_mining_documents": {
                "count": len(mining_documents),
                "sha256": sha256_file(args.mining_documents),
            },
            "split": {
                "method": "document SHA-256",
                "seed": args.seed,
                "train_ratio": 1 - args.validation_ratio - args.test_ratio,
                "validation_ratio": args.validation_ratio,
                "test_ratio": args.test_ratio,
                "document_overlap": 0,
            },
            **summary,
            "outputs": {
                key: {"path": str(path), "sha256": sha256_file(path)}
                for key, path in outputs.items()
                if key != "manifest"
            },
        },
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare, score, and split model-specific base-failure term data"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare")
    prepare.add_argument("--input", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--mining-documents", type=Path, required=True)
    prepare.add_argument("--mining-document-ratio", type=float, default=0.15)
    prepare.add_argument("--min-pair-documents", type=int, default=3)
    prepare.add_argument("--min-source-pair-documents", type=int, default=0)
    prepare.add_argument("--max-probe-documents-per-pair", type=int)
    prepare.add_argument("--seed", default="failure-mining-v1")
    prepare.set_defaults(handler=_prepare_command)

    score = commands.add_parser("score")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--all-pairs", type=Path, required=True)
    score.add_argument("--selected-pairs", type=Path, required=True)
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--min-scorable-documents", type=int, default=3)
    score.add_argument("--min-failure-rate", type=float, default=0.0)
    score.set_defaults(handler=_score_command)

    build = commands.add_parser("build")
    build.add_argument("--input", type=Path, required=True)
    build.add_argument("--selected-pairs", type=Path, required=True)
    build.add_argument("--mining-documents", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--validation-ratio", type=float, default=0.1)
    build.add_argument("--test-ratio", type=float, default=0.1)
    build.add_argument("--seed", default="failure-selected-data-v1")
    build.set_defaults(handler=_build_command)
    return parser


def main() -> int:
    args = _parser().parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
