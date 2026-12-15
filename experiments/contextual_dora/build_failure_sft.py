from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from experiments.contextual_dora.build_scaled_sft import _matched_tokens, _patterns
from experiments.contextual_dora.build_sft import SYSTEM_TEMPLATE
from experiments.contextual_dora.common import (
    count_exact_literal,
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
        description=(
            "Build two-stage SFT from frozen failure-mined contexts plus general replay"
        )
    )
    parser.add_argument("--focused-train", type=Path, required=True)
    parser.add_argument("--focused-validation", type=Path, required=True)
    parser.add_argument("--focused-test", type=Path, required=True)
    parser.add_argument("--focused-manifest", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--tier", type=Path, required=True)
    parser.add_argument("--candidate-summary", type=Path, required=True)
    parser.add_argument(
        "--canonical-pairs",
        type=Path,
        help=(
            "optional frozen selected-pair file whose exact source/target spellings "
            "replace annotated observed variants in contextual SFT rows"
        ),
    )
    parser.add_argument("--evaluation-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--validation-eval-dir", type=Path, required=True)
    parser.add_argument("--validation-config", type=Path, required=True)
    parser.add_argument("--heldout-eval-dir", type=Path, required=True)
    parser.add_argument("--heldout-config", type=Path, required=True)
    parser.add_argument("--stage1-rows", type=int, default=302_774)
    parser.add_argument("--stage2-rows", type=int, default=128_106)
    parser.add_argument("--validation-rows", type=int, default=4_500)
    parser.add_argument("--eval-per-direction", type=int, default=100)
    parser.add_argument(
        "--pilot-prefix-rows",
        type=int,
        help=(
            "order this many stage-1 contextual rows as the deterministic pilot "
            "prefix; the full declared SFT size is unchanged"
        ),
    )
    parser.add_argument(
        "--pilot-min-contexts-per-token",
        type=int,
        default=1,
        help="minimum contextual rows per tier token inside the pilot prefix",
    )
    parser.add_argument(
        "--pilot-min-contexts-per-pair",
        type=int,
        default=0,
        help=(
            "minimum contextual rows per selected semantic pair inside the "
            "pilot prefix; zero disables this additional balancing"
        ),
    )
    parser.add_argument(
        "--include-all-focused-contexts",
        action="store_true",
        help=(
            "retain every selected-term focused row in stage 1 even when that "
            "row has no shared newly added token; DoRA still learns from it"
        ),
    )
    parser.add_argument(
        "--allow-tier-tokens-in-replay",
        action="store_true",
        help=(
            "retain natural replay rows that contain a tier token; new-token "
            "embeddings remain frozen during the replay stage"
        ),
    )
    parser.add_argument(
        "--max-combined-characters",
        type=int,
        help=(
            "Exclude SFT rows whose source and target character counts exceed "
            "this shared model-independent limit"
        ),
    )
    parser.add_argument("--seed", type=int, default=17)
    return parser


def _stable_score(seed: int, row_id: str, purpose: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{purpose}:{seed}:{row_id}".encode()).digest()[:16],
        "big",
    )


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


def _checked_rows(path: Path, expected_split: str) -> list[dict[str, Any]]:
    rows = []
    for row in read_jsonl(path):
        if row.get("split") != expected_split:
            raise ValueError(
                f"{path} contains split {row.get('split')!r}; expected {expected_split!r}"
            )
        if not row.get("document_id"):
            raise ValueError(f"{path} row is missing document_id")
        source = str(row.get("source") or "")
        target = str(row.get("target") or row.get("reference") or "")
        if not source or not target:
            raise ValueError(f"{path} row has an empty source or target")
        if row.get("source_sha256") != text_fingerprint(source):
            raise ValueError(f"{path} source fingerprint mismatch")
        if row.get("target_sha256") != text_fingerprint(target):
            raise ValueError(f"{path} target fingerprint mismatch")
        rows.append(dict(row))
    return rows


def _token_lookup(tokens: Iterable[str]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for token in tokens:
        normalized = normalize_text(token)
        if normalized in lookup and lookup[normalized] != token:
            raise ValueError("tier contains normalization-colliding tokens")
        lookup[normalized] = token
    return lookup


def _annotation_tokens(
    row: Mapping[str, Any],
    lookup: Mapping[str, str],
    pair_tokens: Mapping[str, tuple[str, ...]] | None = None,
) -> list[str]:
    matched = set()
    if not pair_tokens:
        matched = {
            lookup[normalized]
            for term in row.get("proper_terms") or ()
            if isinstance(term, Mapping)
            for key in ("source", "target")
            if (value := term.get(key))
            if (normalized := normalize_text(str(value))) in lookup
        }
    if pair_tokens:
        source = str(row.get("source") or "")
        target = str(row.get("target") or row.get("reference") or "")
        pair_ids = {
            str(term.get("pair_id") or "")
            for term in row.get("proper_terms") or ()
            if isinstance(term, Mapping) and term.get("pair_id")
        }
        matched.update(
            token
            for pair_id in pair_ids
            for token in pair_tokens.get(pair_id, ())
            if count_exact_literal(source, token)
            or count_exact_literal(target, token)
        )
    return sorted(matched)


def _tier_pair_tokens(
    tier_rows: Iterable[Mapping[str, Any]],
) -> dict[str, tuple[str, ...]]:
    by_pair: dict[str, list[str]] = defaultdict(list)
    for row in tier_rows:
        token = str(row["token"])
        for pair_id in row.get("pair_ids") or ():
            pair_id = str(pair_id)
            if token not in by_pair[pair_id]:
                by_pair[pair_id].append(token)
    return {pair_id: tuple(tokens) for pair_id, tokens in by_pair.items()}


def _replace_annotated_surfaces(
    text: str, replacements: Iterable[tuple[str, str]]
) -> str:
    mapping: dict[str, str] = {}
    for observed, canonical in replacements:
        if not observed or not canonical:
            raise ValueError("canonicalization surfaces must not be empty")
        if observed in mapping and mapping[observed] != canonical:
            raise ValueError("one observed surface maps to multiple canonical terms")
        mapping[observed] = canonical

    spans = []
    for observed, canonical in mapping.items():
        ascii_start = observed[0].isascii() and observed[0].isalnum()
        ascii_end = observed[-1].isascii() and observed[-1].isalnum()
        prefix = r"(?<![A-Za-z0-9])" if ascii_start else ""
        suffix = r"(?![A-Za-z0-9])" if ascii_end else ""
        matches = list(re.finditer(prefix + re.escape(observed) + suffix, text))
        if not matches:
            raise ValueError("annotated observed surface is absent from model input")
        spans.extend(
            (match.start(), match.end(), canonical) for match in matches
        )
    spans.sort(key=lambda item: (item[0], -(item[1] - item[0]), item[2]))
    selected = []
    cursor = -1
    for span in spans:
        if span[0] < cursor:
            continue
        selected.append(span)
        cursor = span[1]
    pieces = []
    cursor = 0
    for start, end, canonical in selected:
        pieces.extend((text[cursor:start], canonical))
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


def canonicalize_context_row(
    row: Mapping[str, Any],
    canonical_pairs: Mapping[str, tuple[str, str]],
    *,
    only_pair_id: str | None = None,
) -> dict[str, Any]:
    source_replacements = []
    target_replacements = []
    canonical_terms = []
    pair_ids = []
    for term in row.get("proper_terms") or ():
        if not isinstance(term, Mapping) or not term.get("pair_id"):
            continue
        pair_id = str(term["pair_id"])
        if only_pair_id is not None and pair_id != only_pair_id:
            continue
        if pair_id not in canonical_pairs:
            raise ValueError(f"context references an unselected pair_id: {pair_id}")
        canonical_source, canonical_target = canonical_pairs[pair_id]
        source_replacements.append((str(term["source"]), canonical_source))
        target_replacements.append((str(term["target"]), canonical_target))
        canonical_terms.append(
            {
                **dict(term),
                "source": canonical_source,
                "target": canonical_target,
            }
        )
        pair_ids.append(pair_id)
    if not pair_ids:
        return dict(row)
    original_source = str(row["source"])
    original_target = str(row.get("target") or row.get("reference") or "")
    source = _replace_annotated_surfaces(original_source, source_replacements)
    target = _replace_annotated_surfaces(original_target, target_replacements)
    return {
        **dict(row),
        "source": source,
        "target": target,
        "reference": target,
        "source_sha256": text_fingerprint(source),
        "target_sha256": text_fingerprint(target),
        "proper_terms": canonical_terms,
        "original_source_sha256": str(row["source_sha256"]),
        "original_target_sha256": str(row["target_sha256"]),
        "canonicalized_term_pair_ids": sorted(set(pair_ids)),
    }


def canonicalize_context_rows(
    row: Mapping[str, Any],
    canonical_pairs: Mapping[str, tuple[str, str]],
) -> list[dict[str, Any]]:
    """Split multi-pair rows so one observed span never receives two replacements."""
    pair_ids = list(
        dict.fromkeys(
            str(term.get("pair_id") or "")
            for term in row.get("proper_terms") or ()
            if isinstance(term, Mapping) and term.get("pair_id")
        )
    )
    if len(pair_ids) <= 1:
        return [canonicalize_context_row(row, canonical_pairs)]
    output = []
    for pair_id in pair_ids:
        canonicalized = canonicalize_context_row(
            row,
            canonical_pairs,
            only_pair_id=pair_id,
        )
        pair_hash = hashlib.sha256(pair_id.encode("utf-8")).hexdigest()[:12]
        canonicalized["id"] = f"{row['id']}::canonical::{pair_hash}"
        output.append(canonicalized)
    return output


def _within_combined_character_limit(
    row: Mapping[str, Any], maximum: int | None
) -> bool:
    if maximum is None:
        return True
    if maximum < 1:
        raise ValueError("maximum combined characters must be positive")
    source = str(row.get("source") or "")
    target = str(row.get("target") or row.get("reference") or "")
    return len(source) + len(target) <= maximum


def _bilingual_dedup_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row["source_sha256"],
        row["target_sha256"],
        tuple(row.get("canonicalized_term_pair_ids") or ()),
    )


def _original_bilingual_key(row: Mapping[str, Any]) -> tuple[str, str]:
    return (
        str(row.get("original_source_sha256") or row["source_sha256"]),
        str(row.get("original_target_sha256") or row["target_sha256"]),
    )


def _sft_payload(
    row: Mapping[str, Any], matched: list[str], *, stage: str
) -> dict[str, Any]:
    term_pair_ids = sorted(
        {
            str(term.get("pair_id") or "")
            for term in row.get("proper_terms") or ()
            if isinstance(term, Mapping) and term.get("pair_id")
        }
    )
    payload = {
        "id": row["id"],
        "task": "translation",
        "split": "validation" if stage == "validation" else "train",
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
        "matched_term_pair_ids": term_pair_ids,
        "is_replay": stage == "general_replay",
    }
    if row.get("canonicalized_term_pair_ids"):
        payload.update(
            {
                "canonicalized_term_pair_ids": row["canonicalized_term_pair_ids"],
                "original_source_sha256": row["original_source_sha256"],
                "original_target_sha256": row["original_target_sha256"],
            }
        )
    return payload


def _coverage_first(
    rows: list[dict[str, Any]], tokens: list[str], *, seed: int, purpose: str
) -> list[dict[str, Any]]:
    remaining = set(tokens)
    ordered = sorted(
        rows,
        key=lambda row: (_stable_score(seed, str(row["id"]), purpose), row["id"]),
    )
    prefix = []
    rest = []
    for row in ordered:
        if remaining.intersection(row["matched_new_tokens"]):
            prefix.append(row)
            remaining.difference_update(row["matched_new_tokens"])
        else:
            rest.append(row)
    if remaining:
        raise ValueError(f"{len(remaining)} tier tokens lack {purpose} context")
    return prefix + rest


def _balanced_coverage_first(
    rows: list[dict[str, Any]],
    tokens: list[str],
    *,
    seed: int,
    purpose: str,
    minimum_per_token: int,
    prefix_rows: int | None,
) -> list[dict[str, Any]]:
    """Put a deterministic, balanced token-coverage set at the front.

    The ordering changes only which examples a capped pilot sees. It does not
    remove rows from the full SFT dataset. Each selected row must reduce at
    least one token's current round deficit, so the balanced core contains at
    most ``len(tokens) * minimum_per_token`` rows.
    """
    if minimum_per_token < 1:
        raise ValueError("minimum pilot contexts per token must be positive")
    if prefix_rows is not None and prefix_rows < 1:
        raise ValueError("pilot prefix rows must be positive")
    token_set = set(tokens)
    ordered = sorted(
        enumerate(rows),
        key=lambda item: (
            _stable_score(seed, str(item[1]["id"]), purpose),
            str(item[1]["id"]),
            item[0],
        ),
    )
    selected_indices: set[int] = set()
    selected: list[dict[str, Any]] = []
    counts = Counter({token: 0 for token in tokens})
    for required_count in range(1, minimum_per_token + 1):
        for index, row in ordered:
            if index in selected_indices:
                continue
            matched = token_set.intersection(row["matched_new_tokens"])
            if not any(counts[token] < required_count for token in matched):
                continue
            selected_indices.add(index)
            selected.append(row)
            counts.update(matched)
        missing = sorted(
            token for token in tokens if counts[token] < required_count
        )
        if missing:
            raise ValueError(
                f"{len(missing)} tier tokens lack {required_count} {purpose} contexts"
            )
    remaining = [row for index, row in ordered if index not in selected_indices]
    if prefix_rows is None:
        return selected + remaining
    if len(selected) > prefix_rows:
        raise ValueError(
            f"balanced pilot core needs {len(selected)} rows; prefix has {prefix_rows}"
        )
    if len(rows) < prefix_rows:
        raise ValueError(
            f"only {len(rows)} contextual rows; pilot prefix needs {prefix_rows}"
        )
    fill_count = prefix_rows - len(selected)
    return selected + remaining[:fill_count] + remaining[fill_count:]


def _promote_pair_coverage(
    rows: list[dict[str, Any]],
    tokens: list[str],
    pair_ids: set[str],
    *,
    token_minimum: int,
    pair_minimum: int,
    prefix_rows: int,
) -> list[dict[str, Any]]:
    if pair_minimum < 1 or not pair_ids:
        return rows

    token_counts = Counter({token: 0 for token in tokens})
    pinned = 0
    for index, row in enumerate(rows, 1):
        token_counts.update(row["matched_new_tokens"])
        if all(token_counts[token] >= token_minimum for token in tokens):
            pinned = index
            break
    else:
        raise ValueError("token-balanced prefix cannot be identified")

    selected_indices = set(range(pinned))
    selected = list(rows[:pinned])
    pair_counts = Counter(
        pair_id
        for row in selected
        for pair_id in row["matched_term_pair_ids"]
        if pair_id in pair_ids
    )
    for required_count in range(1, pair_minimum + 1):
        for index, row in enumerate(rows):
            if index in selected_indices:
                continue
            matched = pair_ids.intersection(row["matched_term_pair_ids"])
            if not any(pair_counts[pair_id] < required_count for pair_id in matched):
                continue
            selected_indices.add(index)
            selected.append(row)
            pair_counts.update(matched)
        missing = sorted(
            pair_id for pair_id in pair_ids if pair_counts[pair_id] < required_count
        )
        if missing:
            raise ValueError(
                f"{len(missing)} selected semantic pairs lack {required_count} "
                "pilot contexts"
            )
    if len(selected) > prefix_rows:
        raise ValueError(
            f"joint token/pair pilot core needs {len(selected)} rows; "
            f"prefix has {prefix_rows}"
        )
    remaining = [row for index, row in enumerate(rows) if index not in selected_indices]
    return selected + remaining


def _direction(row: Mapping[str, Any]) -> str:
    source = str(row.get("source_lang") or "unknown").replace(" ", "-").casefold()
    target = str(row.get("target_lang") or "unknown").replace(" ", "-").casefold()
    return f"{source}-to-{target}"


def _evaluation_record(
    row: Mapping[str, Any],
    upstream: str,
    token_lookup: Mapping[str, str],
    evaluation_pair_ids: set[str] | None = None,
) -> dict[str, Any]:
    proper_terms = [
        dict(term)
        for term in row.get("proper_terms") or ()
        if isinstance(term, Mapping)
        if (
            str(term.get("pair_id") or "") in evaluation_pair_ids
            if evaluation_pair_ids is not None
            else any(
                normalize_text(str(term.get(key) or "")) in token_lookup
                for key in ("source", "target")
            )
        )
    ]
    if not proper_terms:
        raise ValueError("evaluation row has no tier-backed proper term")
    return {
        "id": row["id"],
        "domain": row.get("domain") or "public parallel translation context",
        "source_lang": row.get("source_lang") or "",
        "target_lang": row.get("target_lang") or "",
        "source": row["source"],
        "reference": row["target"],
        "proper_terms": proper_terms,
        "random_terms": [],
        "metadata": {
            "upstream": upstream,
            "document_id": row["document_id"],
        },
    }


def _write_evaluation_studies(
    rows: list[dict[str, Any]],
    token_lookup: Mapping[str, str],
    output_dir: Path,
    config_path: Path,
    *,
    label: str,
    per_direction: int,
    seed: int,
    pair_tokens: Mapping[str, tuple[str, ...]] | None = None,
    evaluation_pair_ids: set[str] | None = None,
) -> dict[str, int]:
    by_direction: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        row_pair_ids = {
            str(term.get("pair_id") or "")
            for term in row.get("proper_terms") or ()
            if isinstance(term, Mapping) and term.get("pair_id")
        }
        if (
            bool(row_pair_ids.intersection(evaluation_pair_ids))
            if evaluation_pair_ids is not None
            else bool(_annotation_tokens(row, token_lookup, pair_tokens))
        ):
            by_direction[_direction(row)].append(row)
    output_dir.mkdir(parents=True, exist_ok=False)
    config = []
    counts = {}
    for direction, direction_rows in sorted(by_direction.items()):
        direction_rows.sort(
            key=lambda row: (
                _stable_score(seed, str(row["id"]), f"{label}:{direction}"),
                row["id"],
            )
        )
        selected = direction_rows[:per_direction]
        if len(selected) < min(25, per_direction):
            raise ValueError(
                f"{label} direction {direction} has only {len(selected)} tier-bearing rows"
            )
        path = output_dir / f"{direction}.jsonl"
        write_jsonl(
            path,
            (
                _evaluation_record(
                    row,
                    label,
                    token_lookup,
                    evaluation_pair_ids,
                )
                for row in selected
            ),
        )
        counts[direction] = len(selected)
        config.append(
            {
                "label": f"{label} {direction}",
                "path": str(path.resolve()),
                "modes": ["no_term", "proper"],
                "max_new_tokens": 512,
                "toy_limit": min(8, len(selected)),
                "pilot_limit": len(selected),
            }
        )
    if not config:
        raise ValueError(f"no {label} evaluation studies were generated")
    write_json(config_path, config)
    return counts


def build_failure_sft(
    focused_train: list[dict[str, Any]],
    replay_rows: Iterable[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    tokens: list[str],
    *,
    stage1_rows: int,
    stage2_rows: int,
    validation_count: int,
    fixed_evaluation_hashes: set[str],
    seed: int,
    pilot_prefix_rows: int | None = None,
    pilot_min_contexts_per_token: int = 1,
    pilot_min_contexts_per_pair: int = 0,
    include_all_focused_contexts: bool = False,
    max_combined_characters: int | None = None,
    pair_tokens: Mapping[str, tuple[str, ...]] | None = None,
    canonical_pairs: Mapping[str, tuple[str, str]] | None = None,
    allow_tier_tokens_in_replay: bool = False,
) -> list[dict[str, Any]]:
    if stage1_rows < len(tokens) or stage2_rows < 1 or validation_count < len(tokens):
        raise ValueError("declared stage sizes cannot cover the complete token tier")
    lookup = _token_lookup(tokens)
    train_documents = {str(row["document_id"]) for row in focused_train}
    contextual = []
    used_bilingual = set()
    used_bilingual_texts = set()
    for original_row in focused_train:
        candidate_rows = (
            canonicalize_context_rows(original_row, canonical_pairs)
            if canonical_pairs
            else [original_row]
        )
        for row in candidate_rows:
            if not _within_combined_character_limit(row, max_combined_characters):
                continue
            if row["source_sha256"] in fixed_evaluation_hashes:
                raise ValueError("canonicalized train source overlaps fixed evaluation")
            matched = _annotation_tokens(row, lookup, pair_tokens)
            if not matched and not include_all_focused_contexts:
                continue
            key = _bilingual_dedup_key(row)
            if key in used_bilingual:
                continue
            used_bilingual.add(key)
            used_bilingual_texts.add(_original_bilingual_key(row))
            contextual.append(_sft_payload(row, matched, stage="contextual"))
    if pilot_prefix_rows is not None and pilot_prefix_rows > stage1_rows:
        raise ValueError("pilot prefix cannot exceed the declared stage-1 rows")
    contextual = _balanced_coverage_first(
        contextual,
        tokens,
        seed=seed,
        purpose="stage1-contextual",
        minimum_per_token=pilot_min_contexts_per_token,
        prefix_rows=pilot_prefix_rows,
    )
    selected_pair_ids = {
        str(term.get("pair_id") or "")
        for row in focused_train
        for term in row.get("proper_terms") or ()
        if isinstance(term, Mapping) and term.get("pair_id")
    }
    if pilot_min_contexts_per_pair:
        if pilot_prefix_rows is None:
            raise ValueError("semantic-pair balancing requires a pilot prefix")
        contextual = _promote_pair_coverage(
            contextual,
            tokens,
            selected_pair_ids,
            token_minimum=pilot_min_contexts_per_token,
            pair_minimum=pilot_min_contexts_per_pair,
            prefix_rows=pilot_prefix_rows,
        )

    patterns = _patterns(tokens)
    replay = []
    for row in replay_rows:
        if row.get("split") != "train":
            continue
        if str(row.get("document_id") or "") not in train_documents:
            continue
        source = str(row.get("source") or "")
        target = str(row.get("target") or row.get("reference") or "")
        if not source or not target:
            raise ValueError("replay row has an empty source or target")
        if not _within_combined_character_limit(row, max_combined_characters):
            continue
        source_hash = text_fingerprint(source)
        target_hash = text_fingerprint(target)
        if source_hash in fixed_evaluation_hashes:
            continue
        if not allow_tier_tokens_in_replay and _matched_tokens(source, target, patterns):
            continue
        key = (source_hash, target_hash)
        if key in used_bilingual_texts:
            continue
        used_bilingual_texts.add(key)
        checked = dict(row)
        checked["source_sha256"] = source_hash
        checked["target_sha256"] = target_hash
        replay.append(_sft_payload(checked, [], stage="general_replay"))
    replay.sort(
        key=lambda row: (
            _stable_score(seed, str(row["id"]), "general-replay"),
            row["id"],
        )
    )

    contextual_selected = contextual[:stage1_rows]
    stage1_replay_count = stage1_rows - len(contextual_selected)
    required_replay = stage1_replay_count + stage2_rows
    if len(replay) < required_replay:
        raise ValueError(
            f"only {len(replay)} eligible replay rows; need {required_replay}"
        )
    stage1_replay = replay[:stage1_replay_count]
    for row in stage1_replay:
        row["stage"] = "contextual"
        row["is_replay"] = True
    stage2 = replay[stage1_replay_count:required_replay]

    validation = []
    for original_row in validation_rows:
        candidate_rows = (
            canonicalize_context_rows(original_row, canonical_pairs)
            if canonical_pairs
            else [original_row]
        )
        for row in candidate_rows:
            if not _within_combined_character_limit(row, max_combined_characters):
                continue
            matched = _annotation_tokens(row, lookup, pair_tokens)
            if matched:
                validation.append(_sft_payload(row, matched, stage="validation"))
    validation = _coverage_first(
        validation, tokens, seed=seed, purpose="validation"
    )
    if len(validation) < validation_count:
        raise ValueError(
            f"only {len(validation)} tier-bearing validation rows; need {validation_count}"
        )
    return contextual_selected + stage1_replay + stage2 + validation[:validation_count]


def main() -> int:
    args = _parser().parse_args()
    files = (
        args.output,
        args.manifest,
        args.validation_config,
        args.heldout_config,
    )
    if any(path.exists() for path in files):
        raise SystemExit("refusing to overwrite a failure-mined SFT artifact")
    if args.validation_eval_dir.exists() or args.heldout_eval_dir.exists():
        raise SystemExit("refusing to overwrite an evaluation directory")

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
    tier_rows = list(read_jsonl(args.tier))
    tokens = [str(row["token"]) for row in tier_rows]
    if not tokens or len(tokens) != len(set(tokens)):
        raise SystemExit("tier must contain unique tokens and must not be empty")
    pair_tokens = _tier_pair_tokens(tier_rows)
    canonical_pairs = None
    if args.canonical_pairs:
        canonical_pairs = {
            str(row["pair_id"]): (str(row["source"]), str(row["target"]))
            for row in read_jsonl(args.canonical_pairs)
        }
        if not canonical_pairs:
            raise SystemExit("canonical pair input is empty")

    focused_manifest = read_json(args.focused_manifest)
    if focused_manifest.get("data_sufficiency", {}).get("status") != "PASS":
        raise SystemExit("focused data manifest did not pass its sufficiency gate")
    declared_outputs = focused_manifest.get("outputs", {})
    for split, path in (
        ("train", args.focused_train),
        ("validation", args.focused_validation),
        ("test", args.focused_test),
    ):
        if declared_outputs.get(split, {}).get("sha256") != sha256_file(path):
            raise SystemExit(f"focused {split} hash differs from its manifest")

    focused_train = _checked_rows(args.focused_train, "train")
    focused_validation = _checked_rows(args.focused_validation, "validation")
    focused_test = _checked_rows(args.focused_test, "test")
    split_documents = {
        "train": {str(row["document_id"]) for row in focused_train},
        "validation": {str(row["document_id"]) for row in focused_validation},
        "test": {str(row["document_id"]) for row in focused_test},
    }
    if any(
        split_documents[left] & split_documents[right]
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))
    ):
        raise SystemExit("focused train/validation/test document overlap detected")
    fixed_hashes = _evaluation_source_hashes(args.evaluation_config)
    if any(
        row["source_sha256"] in fixed_hashes
        for row in focused_train + focused_validation + focused_test
    ):
        raise SystemExit("focused/fixed-evaluation source overlap detected")

    rows = build_failure_sft(
        focused_train,
        read_jsonl(args.replay),
        focused_validation,
        tokens,
        stage1_rows=args.stage1_rows,
        stage2_rows=args.stage2_rows,
        validation_count=args.validation_rows,
        fixed_evaluation_hashes=fixed_hashes,
        seed=args.seed,
        pilot_prefix_rows=args.pilot_prefix_rows,
        pilot_min_contexts_per_token=args.pilot_min_contexts_per_token,
        pilot_min_contexts_per_pair=args.pilot_min_contexts_per_pair,
        include_all_focused_contexts=args.include_all_focused_contexts,
        max_combined_characters=args.max_combined_characters,
        pair_tokens=pair_tokens,
        canonical_pairs=canonical_pairs,
        allow_tier_tokens_in_replay=args.allow_tier_tokens_in_replay,
    )
    write_jsonl(args.output, rows)

    lookup = _token_lookup(tokens)
    validation_counts = _write_evaluation_studies(
        focused_validation,
        lookup,
        args.validation_eval_dir,
        args.validation_config,
        label="failure-mined validation",
        per_direction=args.eval_per_direction,
        seed=args.seed,
        evaluation_pair_ids=set(canonical_pairs) if canonical_pairs else None,
    )
    heldout_counts = _write_evaluation_studies(
        focused_test,
        lookup,
        args.heldout_eval_dir,
        args.heldout_config,
        label="failure-mined held-out test",
        per_direction=args.eval_per_direction,
        seed=args.seed,
        evaluation_pair_ids=set(canonical_pairs) if canonical_pairs else None,
    )

    stage_counts = Counter(str(row["stage"]) for row in rows)
    split_counts = Counter(str(row["split"]) for row in rows)
    train_token_contexts = Counter(
        token
        for row in rows
        if row["split"] == "train" and row["stage"] == "contextual"
        for token in row["matched_new_tokens"]
    )
    train_token_documents: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["split"] != "train" or row["stage"] != "contextual":
            continue
        for token in row["matched_new_tokens"]:
            train_token_documents[token].add(str(row["document_id"]))
    train_pair_contexts = Counter(
        pair_id
        for row in rows
        if row["split"] == "train" and row["stage"] == "contextual"
        for pair_id in row["matched_term_pair_ids"]
    )
    missing = set(tokens) - set(train_token_contexts)
    if missing:
        raise SystemExit(f"{len(missing)} tier tokens have no selected train context")
    train_documents = {
        str(row["document_id"]) for row in rows if row["split"] == "train"
    }
    selected_validation_documents = {
        str(row["document_id"]) for row in focused_validation
    }
    selected_test_documents = {str(row["document_id"]) for row in focused_test}
    if train_documents & (selected_validation_documents | selected_test_documents):
        raise SystemExit("SFT training document overlaps validation or test")

    pilot_prefix = None
    if args.pilot_prefix_rows is not None:
        pilot_rows = [
            row
            for row in rows
            if row["split"] == "train" and row["stage"] == "contextual"
        ][: args.pilot_prefix_rows]
        pilot_counts = Counter(
            token for row in pilot_rows for token in row["matched_new_tokens"]
        )
        pilot_pair_counts = Counter(
            pair_id for row in pilot_rows for pair_id in row["matched_term_pair_ids"]
        )
        observed_minimum = min((pilot_counts[token] for token in tokens), default=0)
        if observed_minimum < args.pilot_min_contexts_per_token:
            raise SystemExit("balanced pilot prefix does not satisfy its context floor")
        pilot_prefix = {
            "rows": len(pilot_rows),
            "required_min_contexts_per_token": args.pilot_min_contexts_per_token,
            "observed_min_contexts_per_token": observed_minimum,
            "observed_max_contexts_per_token": max(
                (pilot_counts[token] for token in tokens), default=0
            ),
            "required_min_contexts_per_semantic_pair": args.pilot_min_contexts_per_pair,
            "semantic_pairs": len(pilot_pair_counts),
            "observed_min_contexts_per_semantic_pair": min(
                pilot_pair_counts.values(), default=0
            ),
            "observed_max_contexts_per_semantic_pair": max(
                pilot_pair_counts.values(), default=0
            ),
        }

    manifest = {
        "schema_version": 1,
        "method": "frozen failure-mined contextual SFT plus general UN replay",
        "rows": len(rows),
        "splits": dict(sorted(split_counts.items())),
        "stages": dict(sorted(stage_counts.items())),
        "documents": len({str(row["document_id"]) for row in rows}),
        "tier_size": len(tokens),
        "min_train_contexts_per_token": min(train_token_contexts.values()),
        "median_train_contexts_per_token": sorted(train_token_contexts.values())[
            len(train_token_contexts) // 2
        ],
        "max_train_contexts_per_token": max(train_token_contexts.values()),
        "semantic_pairs_in_stage1": len(train_pair_contexts),
        "min_train_contexts_per_semantic_pair": min(
            train_pair_contexts.values(), default=0
        ),
        "min_train_documents_per_token": min(
            len(value) for value in train_token_documents.values()
        ),
        "pilot_prefix": pilot_prefix,
        "assistant_only_loss": True,
        "all_focused_contexts_eligible_for_stage1": args.include_all_focused_contexts,
        "max_combined_characters": args.max_combined_characters,
        "canonicalized_contexts": canonical_pairs is not None,
        "tier_tokens_allowed_in_replay": args.allow_tier_tokens_in_replay,
        "canonical_pairs": (
            {
                "path": str(args.canonical_pairs),
                "sha256": sha256_file(args.canonical_pairs),
                "pairs": len(canonical_pairs or {}),
            }
            if args.canonical_pairs
            else None
        ),
        "evaluation_overlap_count": 0,
        "document_overlap_count": 0,
        "tier": {"path": str(args.tier), "sha256": tier_sha256},
        "focused_data": {
            "manifest": {
                "path": str(args.focused_manifest),
                "sha256": sha256_file(args.focused_manifest),
            },
            "train": {"path": str(args.focused_train), "sha256": sha256_file(args.focused_train)},
            "validation": {
                "path": str(args.focused_validation),
                "sha256": sha256_file(args.focused_validation),
            },
            "test": {"path": str(args.focused_test), "sha256": sha256_file(args.focused_test)},
        },
        "replay": {"path": str(args.replay), "sha256": sha256_file(args.replay)},
        "fixed_evaluation": {
            "path": str(args.evaluation_config),
            "sha256": sha256_file(args.evaluation_config),
        },
        "validation_evaluation": {
            "config": str(args.validation_config),
            "config_sha256": sha256_file(args.validation_config),
            "counts": validation_counts,
        },
        "heldout_evaluation": {
            "config": str(args.heldout_config),
            "config_sha256": sha256_file(args.heldout_config),
            "counts": heldout_counts,
        },
        "output": {"path": str(args.output), "sha256": sha256_file(args.output)},
        "seed": args.seed,
    }
    write_json(args.manifest, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
