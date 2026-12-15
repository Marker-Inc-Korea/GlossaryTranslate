from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TIERS = (64, 128, 256, 512)


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def normalize_text(value: str) -> str:
    """Normalize only for counting and duplicate detection, never for model input."""
    return " ".join(unicodedata.normalize("NFC", value).strip().split())


def text_fingerprint(value: str) -> str:
    normalized = normalize_text(value).casefold().encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"expected an object at {path}:{line_number}")
            yield payload


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def resolve_path(value: str | Path, *, root: Path | None = None) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = (root or repository_root()) / path
    return path.resolve()


def literal_pattern(needle: str) -> re.Pattern[str]:
    normalized_needle = normalize_text(needle).casefold()
    if not normalized_needle:
        raise ValueError("literal needle must not be empty")
    ascii_start = normalized_needle[0].isascii() and normalized_needle[0].isalnum()
    ascii_end = normalized_needle[-1].isascii() and normalized_needle[-1].isalnum()
    prefix = r"(?<![a-z0-9])" if ascii_start else ""
    suffix = r"(?![a-z0-9])" if ascii_end else ""
    return re.compile(prefix + re.escape(normalized_needle) + suffix)


def count_literal(haystack: str, needle: str) -> int:
    normalized_haystack = normalize_text(haystack).casefold()
    if not normalize_text(needle):
        return 0
    pattern = literal_pattern(needle)
    return sum(1 for _match in pattern.finditer(normalized_haystack))


def count_exact_literal(haystack: str, needle: str) -> int:
    """Count case-sensitive model-input substrings with the usual ASCII boundary."""
    if not needle:
        return 0
    ascii_start = needle[0].isascii() and needle[0].isalnum()
    ascii_end = needle[-1].isascii() and needle[-1].isalnum()
    prefix = r"(?<![A-Za-z0-9])" if ascii_start else ""
    suffix = r"(?![A-Za-z0-9])" if ascii_end else ""
    return sum(1 for _match in re.finditer(prefix + re.escape(needle) + suffix, haystack))


def candidate_score(
    *,
    count: int,
    token_saving: int,
    character_length: int,
    seen_on_both_sides: bool,
) -> float:
    """Reference handoff score; document frequency is an eligibility/tie-break field."""
    if count < 1 or token_saving < 1 or character_length < 1:
        return 0.0
    side_bonus = 1.10 if seen_on_both_sides else 1.0
    return (
        math.log1p(count)
        * (1.0 + token_saving)
        * math.sqrt(min(character_length, 12))
        * side_bonus
    )


@dataclass(frozen=True, slots=True)
class Candidate:
    token: str
    old_subtoken_ids: tuple[int, ...]
    count: int
    doc_count: int
    sides: tuple[str, ...]
    source_count: int
    target_count: int

    @property
    def old_subtoken_count(self) -> int:
        return len(self.old_subtoken_ids)

    @property
    def token_saving(self) -> int:
        return self.old_subtoken_count - 1

    @property
    def char_len(self) -> int:
        return len(self.token)

    @property
    def score(self) -> float:
        return candidate_score(
            count=self.count,
            token_saving=self.token_saving,
            character_length=self.char_len,
            seen_on_both_sides=len(self.sides) == 2,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "count": self.count,
            "doc_count": self.doc_count,
            "sides": list(self.sides),
            "source_count": self.source_count,
            "target_count": self.target_count,
            "char_len": self.char_len,
            "old_subtoken_count": self.old_subtoken_count,
            "old_subtoken_ids": list(self.old_subtoken_ids),
            "token_saving": self.token_saving,
            "score": self.score,
        }


def rank_candidates(candidates: Iterable[Candidate]) -> list[Candidate]:
    return sorted(
        candidates,
        key=lambda row: (
            -row.score,
            -row.doc_count,
            -row.count,
            -row.token_saving,
            row.token,
        ),
    )


def candidate_is_eligible(
    candidate: Candidate,
    *,
    min_frequency: int,
    min_doc_frequency: int,
    min_chars: int = 2,
    max_chars: int = 32,
    min_subtokens: int = 2,
    max_subtokens: int = 16,
) -> bool:
    return (
        min_chars <= candidate.char_len <= max_chars
        and min_subtokens <= candidate.old_subtoken_count <= max_subtokens
        and candidate.count >= min_frequency
        and candidate.doc_count >= min_doc_frequency
    )


def source_target_from_row(row: Mapping[str, Any]) -> tuple[str, str]:
    source = str(row.get("source") or "")
    target = str(row.get("target") or row.get("reference") or "")
    if not source or not target:
        raise ValueError("context rows require non-empty source and target/reference")
    return source, target


def assert_training_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    checked: list[dict[str, Any]] = []
    for row in rows:
        split = str(row.get("split") or "")
        if split not in {"train", "validation"}:
            raise ValueError(f"context row has unsupported split {split!r}")
        if not row.get("document_id"):
            raise ValueError("context row is missing document_id")
        source, target = source_target_from_row(row)
        expected = text_fingerprint(source)
        if row.get("source_sha256") != expected:
            raise ValueError("context row source_sha256 does not match source")
        if row.get("target_sha256") != text_fingerprint(target):
            raise ValueError("context row target_sha256 does not match target")
        checked.append(dict(row))
    return checked
