from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from glossaryrag.io import read_jsonl
from glossaryrag.models import BenchmarkRecord
from glossaryrag.retriever import TrieGlossaryRetriever


@dataclass(frozen=True, slots=True)
class Study:
    label: str
    path: Path
    modes: tuple[str, ...]
    max_new_tokens: int
    toy_limit: int
    pilot_limit: int


@dataclass(frozen=True, slots=True)
class TermPair:
    source: str
    target: str
    source_lang: str
    target_lang: str
    domain: str
    occurrences: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "domain": self.domain,
            "occurrences": self.occurrences,
        }


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_studies(path: str | Path) -> tuple[Study, ...]:
    config_path = Path(path).resolve()
    root = repository_root()
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    studies = []
    for row in payload:
        data_path = Path(str(row["path"]))
        if not data_path.is_absolute():
            data_path = root / data_path
        studies.append(
            Study(
                label=str(row["label"]),
                path=data_path,
                modes=tuple(str(mode) for mode in row["modes"]),
                max_new_tokens=int(row["max_new_tokens"]),
                toy_limit=int(row["toy_limit"]),
                pilot_limit=int(row["pilot_limit"]),
            )
        )
    return tuple(studies)


def collect_term_pairs(studies: tuple[Study, ...]) -> tuple[TermPair, ...]:
    counts: Counter[tuple[str, str, str, str, str]] = Counter()
    for study in studies:
        for row in read_jsonl(study.path):
            record = BenchmarkRecord.from_dict(row)
            matches = TrieGlossaryRetriever(record.proper_terms).match(record.source)
            for match in matches:
                entry = match.entry
                key = (
                    entry.source,
                    entry.target,
                    entry.source_lang or record.source_lang,
                    entry.target_lang or record.target_lang,
                    entry.domain or record.domain,
                )
                counts[key] += 1
    return tuple(
        TermPair(*key, occurrences=count)
        for key, count in sorted(
            counts.items(),
            key=lambda item: (-item[1], *item[0]),
        )
    )


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    if not slug:
        raise ValueError(f"cannot make a slug from {value!r}")
    return slug


def write_json(path: str | Path, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
