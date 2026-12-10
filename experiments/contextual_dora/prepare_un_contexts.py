from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from experiments.contextual_dora.common import (
    normalize_text,
    sha256_file,
    text_fingerprint,
    write_json,
    write_jsonl,
)
from glossaryrag.models import GlossaryEntry
from glossaryrag.retriever import RetrievalConfig, TrieGlossaryRetriever

LANGUAGE_NAMES = {
    "en": "English",
    "es": "Spanish",
    "ru": "Russian",
    "zh": "Simplified Chinese",
}
DEFAULT_DIRECTIONS = ("en-es", "en-ru", "en-zh", "zh-en")
DEFAULT_SCHEMES = ("05", "08", "10", "18")
SCHEME_DOMAINS = {
    "05": "finance and economic development",
    "08": "information technology and communications",
    "10": "medical and public health",
    "18": "science and technology",
    "agrovoc": "agriculture and food",
}
_LABEL = re.compile(r'"((?:\\.|[^"\\])*)"@(en|es|ru|zh)\b')


@dataclass(frozen=True, slots=True)
class TermConcept:
    concept_id: str
    scheme: str
    labels: Mapping[str, str]

    @property
    def domain(self) -> str:
        return SCHEME_DOMAINS.get(self.scheme, "United Nations and public policy")


@dataclass(frozen=True, slots=True)
class AlignedRow:
    alignment_id: str
    document_key: str
    texts: Mapping[str, str]
    score: int


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build document-disjoint contextual translation rows from the public "
            "six-way United Nations Parallel Corpus"
        )
    )
    parser.add_argument("--ids", type=Path, required=True)
    for language in LANGUAGE_NAMES:
        parser.add_argument(f"--{language}", type=Path, required=True)
    parser.add_argument("--termbase", type=Path, required=True)
    parser.add_argument("--evaluation-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-groups", type=int, default=107_720)
    parser.add_argument("--validation-groups", type=int, default=20_000)
    parser.add_argument("--oversample-ratio", type=float, default=1.20)
    parser.add_argument("--validation-document-ratio", type=float, default=0.10)
    parser.add_argument("--min-characters", type=int, default=20)
    parser.add_argument("--max-characters", type=int, default=1_400)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--direction",
        action="append",
        choices=DEFAULT_DIRECTIONS,
        dest="directions",
    )
    parser.add_argument(
        "--scheme",
        action="append",
        dest="schemes",
        help="UN Thesaurus scheme; defaults to finance, communications, health, and science",
    )
    return parser


def _turtle_value(raw: str) -> str:
    return json.loads(f'"{raw}"')


def parse_un_thesaurus(path: Path) -> list[TermConcept]:
    """Parse the prefLabel and inScheme subset without adding an RDF dependency."""
    labels: dict[str, dict[str, str]] = defaultdict(dict)
    schemes: dict[str, str] = {}
    statement = ""
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip()
            if statement:
                statement = f"{statement} {line.strip()}"
                if line.rstrip().endswith(" ."):
                    concept_id = statement.split(None, 1)[0].removeprefix(":")
                    for value, language in _LABEL.findall(statement):
                        labels[concept_id].setdefault(language, _turtle_value(value))
                    statement = ""
                continue
            if line.startswith(":") and " skos:prefLabel " in line:
                statement = line
                if line.rstrip().endswith(" ."):
                    concept_id = statement.split(None, 1)[0].removeprefix(":")
                    for value, language in _LABEL.findall(statement):
                        labels[concept_id].setdefault(language, _turtle_value(value))
                    statement = ""
                continue
            if line.startswith(":") and " skos:inScheme :" in line:
                subject, raw_scheme = line.split(" skos:inScheme :", 1)
                schemes[subject.removeprefix(":")] = raw_scheme.split()[0].rstrip(" .")
    if statement:
        raise ValueError(f"unterminated prefLabel statement in {path}")
    concepts = [
        TermConcept(concept_id=concept_id, scheme=schemes.get(concept_id, ""), labels=row)
        for concept_id, row in labels.items()
        if len(set(row) & set(LANGUAGE_NAMES)) >= 2
    ]
    concepts.sort(key=lambda row: row.concept_id)
    if not concepts:
        raise ValueError(f"no multilingual concepts found in {path}")
    return concepts


def _document_key(alignment_id: str) -> str:
    """Drop sentence anchors while preserving the upstream document symbol."""
    first = alignment_id.strip().split("\t", 1)[0].split(maxsplit=1)[0]
    first = first.split(";", 1)[0]
    without_fragment = first.rsplit("#", 1)[0]
    without_sentence = re.sub(r"(?:[./:_-](?:s|seg|sentence)?\d+(?:\.\d+)*)$", "", without_fragment)
    return without_sentence or without_fragment or first


def _hash_int(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:16], "big")


def _split_for_document(document_key: str, *, ratio: float, seed: int) -> str:
    score = _hash_int(f"split:{seed}:{document_key}")
    return "validation" if score / 2**128 < ratio else "train"


def _parallel_rows(
    handles: Mapping[str, TextIO], ids_handle: TextIO
) -> Iterator[tuple[str, dict[str, str]]]:
    language_iterators = {language: iter(handle) for language, handle in handles.items()}
    for line_number, raw_id in enumerate(ids_handle, 1):
        texts: dict[str, str] = {}
        for language, iterator in language_iterators.items():
            try:
                texts[language] = normalize_text(next(iterator))
            except StopIteration as exc:
                raise ValueError(
                    f"{language} ended before ids at line {line_number}"
                ) from exc
        yield normalize_text(raw_id), texts
    for language, iterator in language_iterators.items():
        if next(iterator, None) is not None:
            raise ValueError(f"{language} contains more lines than ids")


def _push_smallest(heap: list[tuple[int, int, AlignedRow]], row: AlignedRow, limit: int) -> None:
    item = (-row.score, _hash_int(row.alignment_id), row)
    if len(heap) < limit:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def sample_aligned_rows(
    handles: Mapping[str, TextIO],
    ids_handle: TextIO,
    *,
    train_groups: int,
    validation_groups: int,
    oversample_ratio: float,
    validation_document_ratio: float,
    min_characters: int,
    max_characters: int,
    seed: int,
    excluded_source_hashes: set[str],
) -> dict[str, list[AlignedRow]]:
    if train_groups < 1 or validation_groups < 1:
        raise ValueError("train_groups and validation_groups must be positive")
    if oversample_ratio < 1.0:
        raise ValueError("oversample_ratio must be at least 1.0")
    if min_characters < 1 or max_characters < min_characters:
        raise ValueError("invalid character-length limits")
    limits = {
        "train": max(train_groups, round(train_groups * oversample_ratio)),
        "validation": max(
            validation_groups, round(validation_groups * oversample_ratio)
        ),
    }
    heaps: dict[str, list[tuple[int, int, AlignedRow]]] = {"train": [], "validation": []}
    for alignment_id, texts in _parallel_rows(handles, ids_handle):
        if not alignment_id or any(not texts[language] for language in LANGUAGE_NAMES):
            continue
        if any(
            not min_characters <= len(texts[language]) <= max_characters
            for language in LANGUAGE_NAMES
        ):
            continue
        if any(
            text_fingerprint(texts[language]) in excluded_source_hashes
            for language in ("en", "zh")
        ):
            continue
        document_key = _document_key(alignment_id)
        split = _split_for_document(
            document_key,
            ratio=validation_document_ratio,
            seed=seed,
        )
        score = _hash_int(f"sample:{seed}:{alignment_id}")
        _push_smallest(
            heaps[split],
            AlignedRow(
                alignment_id=alignment_id,
                document_key=document_key,
                texts=dict(texts),
                score=score,
            ),
            limits[split],
        )

    selected: dict[str, list[AlignedRow]] = {}
    quotas = {"train": train_groups, "validation": validation_groups}
    for split, heap in heaps.items():
        ordered = sorted((item[2] for item in heap), key=lambda row: (row.score, row.alignment_id))
        unique = []
        seen_english: set[str] = set()
        for row in ordered:
            fingerprint = text_fingerprint(row.texts["en"])
            if fingerprint in seen_english:
                continue
            seen_english.add(fingerprint)
            unique.append(row)
            if len(unique) == quotas[split]:
                break
        if len(unique) != quotas[split]:
            raise ValueError(
                f"only {len(unique)} unique {split} rows available; requested {quotas[split]}"
            )
        selected[split] = unique
    train_documents = {row.document_key for row in selected["train"]}
    validation_documents = {row.document_key for row in selected["validation"]}
    overlap = train_documents & validation_documents
    if overlap:
        raise AssertionError(f"document split overlap: {next(iter(overlap))}")
    return selected


def _evaluation_source_hashes(config_path: Path) -> set[str]:
    root = config_path.resolve().parents[2]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    hashes: set[str] = set()
    for study in config:
        path = Path(str(study["path"]))
        if not path.is_absolute():
            path = root / path
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                hashes.add(text_fingerprint(str(row.get("source") or "")))
    return hashes


def _direction_entries(
    concepts: Iterable[TermConcept], source_lang: str, target_lang: str
) -> tuple[GlossaryEntry, ...]:
    by_source: dict[str, GlossaryEntry | None] = {}
    for concept in concepts:
        source = normalize_text(concept.labels.get(source_lang, ""))
        target = normalize_text(concept.labels.get(target_lang, ""))
        if not source or not target or len(source) > 80 or len(target) > 120:
            continue
        entry = GlossaryEntry(
            source=source,
            target=target,
            source_lang=LANGUAGE_NAMES[source_lang],
            target_lang=LANGUAGE_NAMES[target_lang],
            domain=concept.domain,
            metadata={"concept_id": concept.concept_id, "scheme": concept.scheme},
        )
        key = source.casefold()
        previous = by_source.get(key)
        if previous is None and key in by_source:
            continue
        if previous is not None and previous.target.casefold() != target.casefold():
            by_source[key] = None
        else:
            by_source[key] = entry
    return tuple(row for row in by_source.values() if row is not None)


def _find_surface(text: str, term: str) -> str | None:
    escaped = re.escape(term).replace(r"\ ", r"\s+")
    ascii_start = term[0].isascii() and term[0].isalnum()
    ascii_end = term[-1].isascii() and term[-1].isalnum()
    prefix = r"(?<![A-Za-z0-9])" if ascii_start else ""
    suffix = r"(?![A-Za-z0-9])" if ascii_end else ""
    match = re.search(prefix + escaped + suffix, text, flags=re.IGNORECASE)
    return normalize_text(match.group(0)) if match else None


def _matched_entries(
    source: str,
    target: str,
    retriever: TrieGlossaryRetriever,
    *,
    max_terms: int = 16,
) -> list[dict[str, Any]]:
    rows = []
    for match in retriever.match(source, max_terms=max_terms):
        source_surface = normalize_text(source[match.start : match.end])
        target_surface = _find_surface(target, match.entry.target)
        if not source_surface or not target_surface:
            continue
        rows.append(
            GlossaryEntry(
                source=source_surface,
                target=target_surface,
                source_lang=match.entry.source_lang,
                target_lang=match.entry.target_lang,
                domain=match.entry.domain,
                metadata=match.entry.metadata,
            ).to_dict()
        )
    return rows


def build_context_rows(
    selected: Mapping[str, list[AlignedRow]],
    concepts: Iterable[TermConcept],
    *,
    directions: tuple[str, ...],
) -> Iterator[dict[str, Any]]:
    retrievers = {}
    for direction in directions:
        source_lang, target_lang = direction.split("-", 1)
        entries = _direction_entries(concepts, source_lang, target_lang)
        retrievers[direction] = TrieGlossaryRetriever(
            entries,
            config=RetrievalConfig(allow_english_inflections=False),
        )
    for split in ("train", "validation"):
        for aligned in selected[split]:
            alignment_digest = hashlib.sha256(
                aligned.alignment_id.encode("utf-8")
            ).hexdigest()
            document_id = "unpc-" + hashlib.sha256(
                aligned.document_key.encode("utf-8")
            ).hexdigest()[:20]
            for direction in directions:
                source_lang, target_lang = direction.split("-", 1)
                source = aligned.texts[source_lang]
                target = aligned.texts[target_lang]
                proper_terms = _matched_entries(
                    source,
                    target,
                    retrievers[direction],
                )
                domains = Counter(str(row.get("domain") or "") for row in proper_terms)
                domain = (
                    domains.most_common(1)[0][0]
                    if domains
                    else "United Nations and public policy"
                )
                yield {
                    "id": f"unpc-{alignment_digest[:20]}-{direction}",
                    "task": "translation",
                    "split": split,
                    "document_id": document_id,
                    "domain": domain,
                    "source_lang": LANGUAGE_NAMES[source_lang],
                    "target_lang": LANGUAGE_NAMES[target_lang],
                    "source": source,
                    "target": target,
                    "source_sha256": text_fingerprint(source),
                    "target_sha256": text_fingerprint(target),
                    "proper_terms": proper_terms,
                    "metadata": {
                        "upstream": "United Nations Parallel Corpus v1.0 six-way",
                        "license": "public domain; UN acknowledgement and disclaimer",
                        "alignment_id_sha256": alignment_digest,
                    },
                }


def main() -> int:
    args = _parser().parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite contextual data: {args.output}")
    directions = tuple(args.directions or DEFAULT_DIRECTIONS)
    schemes = tuple(args.schemes or DEFAULT_SCHEMES)
    source_paths = {language: getattr(args, language) for language in LANGUAGE_NAMES}
    excluded_hashes = _evaluation_source_hashes(args.evaluation_config)
    handles = {
        language: path.open(encoding="utf-8") for language, path in source_paths.items()
    }
    try:
        with args.ids.open(encoding="utf-8") as ids_handle:
            selected = sample_aligned_rows(
                handles,
                ids_handle,
                train_groups=args.train_groups,
                validation_groups=args.validation_groups,
                oversample_ratio=args.oversample_ratio,
                validation_document_ratio=args.validation_document_ratio,
                min_characters=args.min_characters,
                max_characters=args.max_characters,
                seed=args.seed,
                excluded_source_hashes=excluded_hashes,
            )
    finally:
        for handle in handles.values():
            handle.close()
    concepts = [
        concept for concept in parse_un_thesaurus(args.termbase) if concept.scheme in schemes
    ]
    if not concepts:
        raise SystemExit(f"no UN Thesaurus concepts found for schemes {schemes}")
    write_jsonl(
        args.output,
        build_context_rows(selected, concepts, directions=directions),
    )
    rows_per_group = len(directions)
    manifest = {
        "schema_version": 1,
        "source": "United Nations Parallel Corpus v1.0 six-way",
        "source_license": (
            "official records and parliamentary documents in the public domain; "
            "United Nations acknowledgement and corpus disclaimer required"
        ),
        "termbase": "United Nations Thesaurus",
        "termbase_terms": (
            "free non-commercial use with acknowledgement; raw and derived text not redistributed"
        ),
        "directions": list(directions),
        "termbase_schemes": list(schemes),
        "termbase_concepts": len(concepts),
        "groups": {split: len(rows) for split, rows in selected.items()},
        "rows": {
            split: len(rows) * rows_per_group for split, rows in selected.items()
        },
        "documents": {
            split: len({row.document_key for row in rows})
            for split, rows in selected.items()
        },
        "document_overlap": 0,
        "evaluation_overlap_count": 0,
        "evaluation_config": {
            "path": str(args.evaluation_config),
            "sha256": sha256_file(args.evaluation_config),
        },
        "inputs": {
            "ids": {"path": str(args.ids), "sha256": sha256_file(args.ids)},
            **{
                language: {"path": str(path), "sha256": sha256_file(path)}
                for language, path in source_paths.items()
            },
            "termbase": {
                "path": str(args.termbase),
                "sha256": sha256_file(args.termbase),
            },
        },
        "output": {"path": str(args.output), "sha256": sha256_file(args.output)},
        "sampling": {
            "method": "document-split deterministic minimum SHA-256 sample",
            "train_groups": args.train_groups,
            "validation_groups": args.validation_groups,
            "oversample_ratio": args.oversample_ratio,
            "validation_document_ratio": args.validation_document_ratio,
            "character_length": [args.min_characters, args.max_characters],
            "deduplicate_english": True,
            "seed": args.seed,
        },
        "redistributed": False,
    }
    write_json(args.manifest, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
