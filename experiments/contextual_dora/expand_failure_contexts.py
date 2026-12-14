from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from experiments.contextual_dora.common import (
    normalize_text,
    read_json,
    read_jsonl,
    resolve_path,
    sha256_file,
    text_fingerprint,
    write_json,
    write_jsonl,
)
from experiments.contextual_dora.failure_mining import (
    normalized_term,
    split_for_document,
)
from experiments.contextual_dora.prepare_un_contexts import _document_key

SPLITS = ("train", "validation", "test")
LANGUAGE_CODES = {
    "English": "en",
    "Spanish": "es",
    "Russian": "ru",
    "Simplified Chinese": "zh",
}
_BARE_XML_AMPERSAND = re.compile(
    rb"&(?!(?:#\d+|#x[0-9A-Fa-f]+|[A-Za-z_][A-Za-z0-9_.:-]*);)"
)


@dataclass(frozen=True, slots=True)
class SelectedPair:
    pair_id: str
    source: str
    target: str
    source_lang: str
    target_lang: str
    raw: Mapping[str, Any]
    target_pattern: re.Pattern[str]


def _literal_pattern(value: str) -> re.Pattern[str]:
    normalized = normalize_text(value).casefold()
    if not normalized:
        raise ValueError("selected term surfaces must not be empty")
    prefix = (
        r"(?<![a-z0-9])"
        if normalized[0].isascii() and normalized[0].isalnum()
        else ""
    )
    suffix = (
        r"(?![a-z0-9])"
        if normalized[-1].isascii() and normalized[-1].isalnum()
        else ""
    )
    return re.compile(prefix + re.escape(normalized) + suffix)


def _matched_surface(text: str, value: str) -> str:
    """Return the exact observed casing that the added tokenizer token can match."""
    normalized_text = normalize_text(text)
    folded_parts: list[str] = []
    source_indexes: list[int] = []
    for index, character in enumerate(normalized_text):
        folded = character.casefold()
        folded_parts.append(folded)
        source_indexes.extend([index] * len(folded))
    match = _literal_pattern(value).search("".join(folded_parts))
    if match is None:
        raise ValueError("selected canonical term is absent from a matched context")
    start = source_indexes[match.start()]
    end = source_indexes[match.end() - 1] + 1
    return normalize_text(normalized_text[start:end])


def _source_union_pattern(values: list[str]) -> re.Pattern[str]:
    alternatives = []
    for value in sorted(set(values), key=lambda item: (-len(item), item)):
        alternatives.append(_literal_pattern(value).pattern)
    if not alternatives:
        raise ValueError("at least one selected source surface is required")
    return re.compile("|".join(alternatives))


def load_selected_pairs(
    paths: Mapping[str, Path],
) -> tuple[dict[str, SelectedPair], dict[str, set[str]]]:
    pairs: dict[str, SelectedPair] = {}
    model_pair_ids: dict[str, set[str]] = {}
    for model_key, path in sorted(paths.items()):
        selected_ids: set[str] = set()
        for raw in read_jsonl(path):
            term = normalized_term(raw, raw)
            candidate = SelectedPair(
                pair_id=term["pair_id"],
                source=term["source"],
                target=term["target"],
                source_lang=term["source_lang"],
                target_lang=term["target_lang"],
                raw=dict(raw),
                target_pattern=_literal_pattern(term["target"]),
            )
            previous = pairs.get(candidate.pair_id)
            if previous is not None and (
                previous.source,
                previous.target,
                previous.source_lang,
                previous.target_lang,
            ) != (
                candidate.source,
                candidate.target,
                candidate.source_lang,
                candidate.target_lang,
            ):
                raise ValueError(f"conflicting selected pair {candidate.pair_id}")
            pairs[candidate.pair_id] = candidate
            selected_ids.add(candidate.pair_id)
        if not selected_ids:
            raise ValueError(f"no selected pairs found for {model_key}")
        model_pair_ids[model_key] = selected_ids
    return pairs, model_pair_ids


class PairMatcher:
    def __init__(self, pairs: Mapping[str, SelectedPair]) -> None:
        by_source_language: dict[str, dict[str, list[SelectedPair]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for pair in pairs.values():
            if pair.source_lang not in LANGUAGE_CODES:
                raise ValueError(f"unsupported source language {pair.source_lang}")
            if pair.target_lang not in LANGUAGE_CODES:
                raise ValueError(f"unsupported target language {pair.target_lang}")
            key = normalize_text(pair.source).casefold()
            by_source_language[pair.source_lang][key].append(pair)
        self._indexes = {
            language: (
                rows,
                _source_union_pattern(list(rows)),
                {surface: _literal_pattern(surface) for surface in rows},
            )
            for language, rows in by_source_language.items()
        }

    def source_matches(
        self, source_language: str, source: str
    ) -> list[SelectedPair]:
        index = self._indexes.get(source_language)
        if index is None or not source:
            return []
        by_surface, source_union, source_patterns = index
        normalized_source = source.casefold()
        if source_union.search(normalized_source) is None:
            return []
        surfaces = {
            surface
            for surface, pattern in source_patterns.items()
            if surface in normalized_source and pattern.search(normalized_source)
        }
        rows = {
            pair.pair_id: pair
            for surface in surfaces
            for pair in by_surface[surface]
        }
        return [rows[key] for key in sorted(rows)]

    def match(self, texts: Mapping[str, str]) -> dict[tuple[str, str], list[SelectedPair]]:
        matched: dict[tuple[str, str], dict[str, SelectedPair]] = defaultdict(dict)
        for source_language in self._indexes:
            source = texts.get(LANGUAGE_CODES[source_language], "")
            for pair in self.source_matches(source_language, source):
                target = texts.get(LANGUAGE_CODES[pair.target_lang], "")
                if target and pair.target_pattern.search(target.casefold()):
                    matched[(pair.source_lang, pair.target_lang)][pair.pair_id] = pair
        return {
            direction: [rows[key] for key in sorted(rows)]
            for direction, rows in matched.items()
        }


def iter_json_array(handle: TextIO, *, chunk_size: int = 1024 * 1024) -> Iterator[Any]:
    """Incrementally read a top-level JSON array without adding a dependency."""
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0
    started = False
    while True:
        chunk = handle.read(chunk_size)
        eof = chunk == ""
        if position:
            buffer = buffer[position:]
            position = 0
        buffer += chunk
        while True:
            while position < len(buffer) and (
                buffer[position].isspace() or (started and buffer[position] == ",")
            ):
                position += 1
            if not started:
                if position >= len(buffer):
                    break
                if buffer[position] != "[":
                    raise ValueError("expected a top-level JSON array")
                started = True
                position += 1
                continue
            if position >= len(buffer):
                break
            if buffer[position] == "]":
                return
            try:
                value, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                if eof:
                    raise ValueError("unterminated JSON array") from None
                break
            yield value
            position = end
        if eof:
            raise ValueError("unterminated JSON array")


def _evaluation_hashes(config_path: Path, *, root: Path) -> set[str]:
    hashes: set[str] = set()
    for study in read_json(config_path):
        path = resolve_path(str(study["path"]), root=root)
        for row in read_jsonl(path):
            hashes.add(text_fingerprint(str(row.get("source") or "")))
    return hashes


def _un_document_id(alignment_id: str) -> str:
    digest = hashlib.sha256(_document_key(alignment_id).encode("utf-8")).hexdigest()
    return f"unpc-{digest[:20]}"


def _wikimedia_document_id(record_id: str) -> str:
    article_id = record_id.split("/", 1)[0].strip()
    if not article_id:
        raise ValueError("Wikimedia record is missing its article identifier")
    digest = hashlib.sha256(f"wikimedia:{article_id}".encode()).hexdigest()
    return f"wikimedia-20261204-{digest[:20]}"


def _opus_document_id(corpus: str, version: str, source_document: str) -> str:
    """Group every alignment from one OPUS source document into one split."""
    parts = Path(source_document.removesuffix(".gz")).parts
    if len(parts) < 2:
        raise ValueError("OPUS alignment is missing its source document")
    relative_document = "/".join(parts[1:]).removesuffix(".xml")
    if corpus == "UNPC":
        # The original six-way release and OPUS pairwise packaging retain the
        # same upstream document path. Reusing its identity keeps one UN
        # document in one split and excludes every v3 mining document.
        return _un_document_id(relative_document)
    digest = hashlib.sha256(
        f"opus:{corpus}:{version}:{relative_document}".encode()
    ).hexdigest()
    return f"opus-{corpus.casefold()}-{version}-{digest[:20]}"


def _opus_raw_member(corpus: str, document: str) -> str:
    """Map an OPUS alignment document reference to its raw-archive member."""
    parts = Path(document.removesuffix(".gz")).parts
    if len(parts) < 2 or not parts[0] or not parts[-1].endswith(".xml"):
        raise ValueError(f"unsupported OPUS document reference: {document}")
    return f"{corpus}/raw/{'/'.join(parts)}"


def _read_opus_document(
    archive: zipfile.ZipFile,
    *,
    corpus: str,
    document: str,
) -> tuple[dict[str, str], bool]:
    member = _opus_raw_member(corpus, document)
    try:
        with archive.open(member) as handle:
            payload = handle.read()
    except KeyError as error:
        raise ValueError(f"OPUS archive lacks declared document {member}") from error
    bare_ampersand_repaired = False
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as first_error:
        # UNPC v1.0 contains a document title with a literal ``&`` in both
        # language archives. Repair only bare ampersands, leaving sentence
        # text and every already-valid XML entity byte-for-byte equivalent.
        repaired, repair_count = _BARE_XML_AMPERSAND.subn(b"&amp;", payload)
        if repair_count == 0:
            raise ValueError(
                f"malformed OPUS XML document {member}: {first_error}"
            ) from first_error
        try:
            root = ET.fromstring(repaired)
            bare_ampersand_repaired = True
        except ET.ParseError as repaired_error:
            raise ValueError(
                f"malformed OPUS XML document {member} after bare-ampersand "
                f"repair: {repaired_error}"
            ) from repaired_error
    sentences: dict[str, str] = {}
    for sentence in root.iter("s"):
        sentence_id = str(sentence.get("id") or "")
        if not sentence_id or sentence_id in sentences:
            raise ValueError(f"invalid OPUS sentence id in {member}")
        sentences[sentence_id] = normalize_text("".join(sentence.itertext()))
    # Some upstream corpora retain a document shell for an unavailable
    # translation. An empty sentence map is valid only while every alignment
    # on that side also has an empty id list; _aligned_opus_text still raises
    # if any link references a missing sentence.
    return sentences, bare_ampersand_repaired


def _aligned_opus_text(sentences: Mapping[str, str], raw_ids: str) -> str:
    ids = raw_ids.split()
    if not ids:
        return ""
    try:
        return normalize_text(" ".join(sentences[sentence_id] for sentence_id in ids))
    except KeyError as error:
        raise ValueError(
            f"OPUS alignment references missing sentence {error.args[0]}"
        ) from error


def iter_opus_document_alignments(
    *,
    alignment_path: Path,
    source_archive_path: Path,
    target_archive_path: Path,
    corpus: str,
    expected_documents: int,
    expected_alignment_pairs: int,
    stats: Counter[str] | None = None,
) -> Iterator[dict[str, str]]:
    """Yield document-grouped OPUS rows while validating the complete alignment."""
    document_count = 0
    alignment_count = 0
    with (
        zipfile.ZipFile(source_archive_path) as source_archive,
        zipfile.ZipFile(target_archive_path) as target_archive,
        gzip.open(alignment_path, "rb") as alignment_handle,
    ):
        for _, group in ET.iterparse(alignment_handle, events=("end",)):
            if group.tag != "linkGrp":
                continue
            document_count += 1
            source_document = str(group.get("fromDoc") or "")
            target_document = str(group.get("toDoc") or "")
            links = group.findall("link")
            # OPUS UNPC includes declared document groups whose unavailable
            # translation side is an empty TEI body and whose alignment group
            # has no links. Count the group toward the upstream document total,
            # but do not require sentence data that no alignment can reference.
            if not links:
                group.clear()
                continue
            source_sentences, source_repaired = _read_opus_document(
                source_archive,
                corpus=corpus,
                document=source_document,
            )
            target_sentences, target_repaired = _read_opus_document(
                target_archive,
                corpus=corpus,
                document=target_document,
            )
            if stats is not None and source_repaired:
                stats[
                    f"opus_{corpus.casefold()}_source_documents_"
                    "bare_ampersand_repaired"
                ] += 1
            if stats is not None and target_repaired:
                stats[
                    f"opus_{corpus.casefold()}_target_documents_"
                    "bare_ampersand_repaired"
                ] += 1
            for link in links:
                alignment_count += 1
                raw_targets = str(link.get("xtargets") or "")
                sides = raw_targets.split(";")
                if len(sides) != 2:
                    raise ValueError(f"invalid OPUS xtargets value: {raw_targets}")
                yield {
                    "link_id": str(link.get("id") or alignment_count),
                    "source_document": source_document,
                    "target_document": target_document,
                    "source": _aligned_opus_text(source_sentences, sides[0]),
                    "target": _aligned_opus_text(target_sentences, sides[1]),
                    "xtargets": raw_targets,
                }
            group.clear()
    if document_count != expected_documents:
        raise ValueError(
            f"OPUS alignment has {document_count} documents; expected {expected_documents}"
        )
    if alignment_count != expected_alignment_pairs:
        raise ValueError(
            "OPUS alignment has "
            f"{alignment_count} pairs; expected {expected_alignment_pairs}"
        )


def _validate_opus_repair_counts(
    stats: Mapping[str, int], quality_filters: Mapping[str, Any]
) -> None:
    parser_policy = quality_filters.get("opus_xml_parser_policy", {})
    expected_repairs = parser_policy.get(
        "expected_bare_ampersand_repaired_documents", {}
    )
    for stat_name, expected_count in expected_repairs.items():
        actual_count = int(stats.get(str(stat_name), 0))
        if actual_count != int(expected_count):
            raise ValueError(
                f"{stat_name}={actual_count}; expected {int(expected_count)}"
            )


class ExpandedWriter:
    def __init__(
        self,
        *,
        output_root: Path,
        model_pair_ids: Mapping[str, set[str]],
        fixed_evaluation_hashes: set[str],
        mining_source_hashes: set[str],
        split_seed: str,
        validation_ratio: float,
        test_ratio: float,
        selection_source: str,
        data_sufficiency_gate: Mapping[str, Any],
    ) -> None:
        self.output_root = output_root
        self.model_pair_ids = model_pair_ids
        self.fixed_evaluation_hashes = fixed_evaluation_hashes
        self.mining_source_hashes = mining_source_hashes
        self.split_seed = split_seed
        self.validation_ratio = validation_ratio
        self.test_ratio = test_ratio
        self.selection_source = selection_source
        self.minimum_train_rows = int(data_sufficiency_gate["minimum_train_rows"])
        self.minimum_train_ready_pairs = int(
            data_sufficiency_gate["minimum_train_ready_pairs"]
        )
        train_ready_pair = data_sufficiency_gate["train_ready_pair"]
        self.minimum_pair_train_rows = int(train_ready_pair["minimum_train_rows"])
        self.minimum_pair_train_documents = int(
            train_ready_pair["minimum_train_documents"]
        )
        self.minimum_pair_validation_documents = int(
            train_ready_pair["minimum_validation_documents"]
        )
        self.minimum_pair_test_documents = int(
            train_ready_pair["minimum_test_documents"]
        )
        self.stack = ExitStack()
        self.handles: dict[str, dict[str, TextIO]] = {}
        self.rows = {model: Counter() for model in model_pair_ids}
        self.documents = {
            model: {split: set() for split in SPLITS} for model in model_pair_ids
        }
        self.pair_rows = {
            model: {split: Counter() for split in SPLITS} for model in model_pair_ids
        }
        self.pair_documents = {
            model: {split: defaultdict(set) for split in SPLITS}
            for model in model_pair_ids
        }
        self.source_rows = {
            model: {split: Counter() for split in SPLITS} for model in model_pair_ids
        }
        self.direction_rows = {
            model: {split: Counter() for split in SPLITS} for model in model_pair_ids
        }
        self.seen = {model: set() for model in model_pair_ids}
        self.stats: Counter[str] = Counter()

    def __enter__(self) -> ExpandedWriter:
        for model_key in self.model_pair_ids:
            model_root = self.output_root / model_key
            model_root.mkdir(parents=True, exist_ok=False)
            self.handles[model_key] = {
                split: self.stack.enter_context(
                    (model_root / f"{split}.jsonl").open("w", encoding="utf-8")
                )
                for split in SPLITS
            }
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stack.__exit__(*exc_info)

    def add(
        self,
        *,
        row_id: str,
        document_id: str,
        source: str,
        target: str,
        source_lang: str,
        target_lang: str,
        pairs: list[SelectedPair],
        source_name: str,
        source_metadata: Mapping[str, Any],
    ) -> None:
        source_hash = text_fingerprint(source)
        if source_hash in self.fixed_evaluation_hashes:
            self.stats["fixed_evaluation_overlap_rows"] += 1
            return
        if source_hash in self.mining_source_hashes:
            self.stats["mining_source_overlap_rows"] += 1
            return
        target_hash = text_fingerprint(target)
        split = split_for_document(
            document_id,
            salt=self.split_seed,
            validation_ratio=self.validation_ratio,
            test_ratio=self.test_ratio,
        )
        pair_by_id = {pair.pair_id: pair for pair in pairs}
        for model_key, eligible_ids in self.model_pair_ids.items():
            selected_ids = sorted(set(pair_by_id) & eligible_ids)
            if not selected_ids:
                continue
            duplicate_key = (source_lang, target_lang, source_hash, target_hash)
            if duplicate_key in self.seen[model_key]:
                self.stats[f"{model_key}:duplicate_rows"] += 1
                continue
            self.seen[model_key].add(duplicate_key)
            terms = []
            for pair_id in selected_ids:
                pair = pair_by_id[pair_id]
                terms.append(
                    {
                        "pair_id": pair.pair_id,
                        "source": _matched_surface(source, pair.source),
                        "target": _matched_surface(target, pair.target),
                        "source_lang": pair.source_lang,
                        "target_lang": pair.target_lang,
                    }
                )
                self.pair_rows[model_key][split][pair_id] += 1
                self.pair_documents[model_key][split][pair_id].add(document_id)
            row = {
                "id": row_id,
                "task": "translation",
                "split": split,
                "document_id": document_id,
                "domain": "public parallel translation context",
                "source_lang": source_lang,
                "target_lang": target_lang,
                "source": source,
                "target": target,
                "reference": target,
                "source_sha256": source_hash,
                "target_sha256": target_hash,
                "proper_terms": terms,
                "selection_source": self.selection_source,
                "metadata": {"source_name": source_name, **source_metadata},
            }
            self.handles[model_key][split].write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )
            self.rows[model_key][split] += 1
            self.documents[model_key][split].add(document_id)
            self.source_rows[model_key][split][source_name] += 1
            self.direction_rows[model_key][split][
                f"{source_lang}->{target_lang}"
            ] += 1

    def manifests(self) -> dict[str, Any]:
        summaries: dict[str, Any] = {}
        for model_key, selected_ids in self.model_pair_ids.items():
            coverage = []
            for pair_id in sorted(selected_ids):
                row: dict[str, Any] = {"pair_id": pair_id}
                for split in SPLITS:
                    row[f"{split}_rows"] = self.pair_rows[model_key][split][pair_id]
                    row[f"{split}_documents"] = len(
                        self.pair_documents[model_key][split][pair_id]
                    )
                row["train_ready"] = (
                    row["train_rows"] >= self.minimum_pair_train_rows
                    and row["train_documents"] >= self.minimum_pair_train_documents
                    and row["validation_documents"]
                    >= self.minimum_pair_validation_documents
                    and row["test_documents"] >= self.minimum_pair_test_documents
                )
                coverage.append(row)
            train_ready = sum(bool(row["train_ready"]) for row in coverage)
            train_rows = self.rows[model_key]["train"]
            summaries[model_key] = {
                "rows": dict(self.rows[model_key]),
                "documents": {
                    split: len(self.documents[model_key][split]) for split in SPLITS
                },
                "source_rows": {
                    split: dict(sorted(self.source_rows[model_key][split].items()))
                    for split in SPLITS
                },
                "direction_rows": {
                    split: dict(sorted(self.direction_rows[model_key][split].items()))
                    for split in SPLITS
                },
                "term_annotations": {
                    split: sum(self.pair_rows[model_key][split].values())
                    for split in SPLITS
                },
                "mean_term_annotations_per_row": {
                    split: (
                        sum(self.pair_rows[model_key][split].values())
                        / self.rows[model_key][split]
                        if self.rows[model_key][split]
                        else 0.0
                    )
                    for split in SPLITS
                },
                "selected_pairs": len(selected_ids),
                "train_ready_pairs": train_ready,
                "data_sufficiency": {
                    "status": (
                        "PASS"
                        if train_rows >= self.minimum_train_rows
                        and train_ready >= self.minimum_train_ready_pairs
                        else "FAIL"
                    ),
                    "minimum_train_rows": self.minimum_train_rows,
                    "minimum_train_ready_pairs": self.minimum_train_ready_pairs,
                    "train_ready_pair": {
                        "minimum_train_rows": self.minimum_pair_train_rows,
                        "minimum_train_documents": self.minimum_pair_train_documents,
                        "minimum_validation_documents": (
                            self.minimum_pair_validation_documents
                        ),
                        "minimum_test_documents": self.minimum_pair_test_documents,
                    },
                },
                "pair_coverage": coverage,
            }
        return summaries


def _verify_file(path: Path, expected_sha256: str) -> None:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}")


def _verify_zip_member(path: Path, member: str, expected_sha256: str) -> None:
    with zipfile.ZipFile(path) as archive:
        try:
            actual = hashlib.sha256(archive.read(member)).hexdigest()
        except KeyError as error:
            raise ValueError(f"archive {path} lacks required member {member}") from error
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}:{member}: {actual}")


def _prepare_output_root(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite expanded data under {path}")
    path.mkdir(parents=True)


def expand_from_plan(plan_path: Path, *, root: Path | None = None) -> dict[str, Any]:
    repository = (root or Path.cwd()).resolve()
    plan = read_json(plan_path)
    inputs = plan["inputs"]
    selected_paths = {
        model: resolve_path(row["path"], root=repository)
        for model, row in inputs["selected_pairs"].items()
    }
    mining_path = resolve_path(inputs["mining_documents"]["path"], root=repository)
    mining_rows_spec = inputs.get("mining_rows")
    mining_rows_path = (
        resolve_path(mining_rows_spec["path"], root=repository)
        if mining_rows_spec is not None
        else None
    )
    evaluation_path = resolve_path(inputs["evaluation_config"]["path"], root=repository)
    un_paths = {
        key: resolve_path(row["path"], root=repository)
        for key, row in inputs["unpc"]["files"].items()
    }
    wikimedia_rows = [
        {
            **row,
            "resolved_path": resolve_path(row["path"], root=repository),
        }
        for row in inputs["wikimedia"]["files"]
    ]
    opus_specs = list(inputs.get("opus_sources", []))
    if inputs.get("opus_dgt") is not None:
        opus_specs.append(inputs["opus_dgt"])
    opus_sources = [
        {
            **spec,
            "resolved_files": {
                key: resolve_path(row["path"], root=repository)
                for key, row in spec["files"].items()
            },
        }
        for spec in opus_specs
    ]
    for model, path in selected_paths.items():
        _verify_file(path, inputs["selected_pairs"][model]["sha256"])
    _verify_file(mining_path, inputs["mining_documents"]["sha256"])
    if mining_rows_spec is not None and mining_rows_path is not None:
        _verify_file(mining_rows_path, mining_rows_spec["sha256"])
    _verify_file(evaluation_path, inputs["evaluation_config"]["sha256"])
    for key, path in un_paths.items():
        _verify_file(path, inputs["unpc"]["files"][key]["sha256"])
    for row in wikimedia_rows:
        _verify_file(row["resolved_path"], row["sha256"])
    for spec in opus_sources:
        for key, path in spec["resolved_files"].items():
            _verify_file(path, spec["files"][key]["sha256"])
        for member_key, hash_key in (
            ("archive_license_member", "archive_license_sha256"),
            ("archive_readme_member", "archive_readme_sha256"),
        ):
            if spec.get(member_key) is not None:
                _verify_zip_member(
                    spec["resolved_files"]["source_archive"],
                    str(spec[member_key]),
                    str(spec[hash_key]),
                )

    quality = plan["quality_filters"]
    parser_audit = quality.get("opus_xml_parser_policy", {}).get(
        "full_archive_audit"
    )
    if parser_audit is not None:
        parser_audit_path = resolve_path(parser_audit["path"], root=repository)
        _verify_file(parser_audit_path, str(parser_audit["sha256"]))

    output_root = resolve_path(plan["output_root"], root=repository)
    _prepare_output_root(output_root)
    pairs, model_pair_ids = load_selected_pairs(selected_paths)
    matcher = PairMatcher(pairs)
    fixed_hashes = _evaluation_hashes(evaluation_path, root=repository)
    mining_source_hashes = (
        {
            text_fingerprint(str(row.get("source") or ""))
            for row in read_jsonl(mining_rows_path)
        }
        if mining_rows_path is not None
        else set()
    )
    if mining_rows_spec is not None and len(mining_source_hashes) != int(
        mining_rows_spec["unique_source_fingerprints"]
    ):
        raise ValueError("failure-mining source fingerprint count differs from plan")
    mining_documents = {
        line.strip()
        for line in mining_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    minimum_characters = int(quality["minimum_characters"])
    maximum_characters = int(quality["maximum_characters"])
    split = plan["split"]
    data_sufficiency_gate = plan.get(
        "data_sufficiency_gate",
        {
            "minimum_train_rows": 25_000,
            "minimum_train_ready_pairs": 32,
            "train_ready_pair": {
                "minimum_train_rows": 50,
                "minimum_train_documents": 30,
                "minimum_validation_documents": 5,
                "minimum_test_documents": 5,
            },
        },
    )
    selection_source = str(
        plan.get(
            "selection_source", "frozen_model_specific_base_failure_mining_v2"
        )
    )
    if not selection_source:
        raise ValueError("selection_source must not be empty")

    with ExpandedWriter(
        output_root=output_root,
        model_pair_ids=model_pair_ids,
        fixed_evaluation_hashes=fixed_hashes,
        mining_source_hashes=mining_source_hashes,
        split_seed=str(split["seed"]),
        validation_ratio=float(split["validation_ratio"]),
        test_ratio=float(split["test_ratio"]),
        selection_source=selection_source,
        data_sufficiency_gate=data_sufficiency_gate,
    ) as writer:
        handles = {
            language: un_paths[language].open(encoding="utf-8")
            for language in LANGUAGE_CODES.values()
        }
        try:
            with un_paths["ids"].open(encoding="utf-8") as ids_handle:
                un_row_count = 0
                for line_number, raw_alignment_id in enumerate(ids_handle, 1):
                    un_row_count = line_number
                    raw_texts = {}
                    for language, handle in handles.items():
                        raw = handle.readline()
                        if not raw:
                            raise ValueError(
                                f"UN {language} ended before ids at line {line_number}"
                            )
                        raw_texts[language] = raw
                    texts = {
                        "en": normalize_text(raw_texts["en"]),
                        "zh": normalize_text(raw_texts["zh"]),
                    }
                    for source_language in ("English", "Simplified Chinese"):
                        source_code = LANGUAGE_CODES[source_language]
                        source = texts[source_code]
                        if not minimum_characters <= len(source) <= maximum_characters:
                            texts[source_code] = ""
                    matched_rows: dict[
                        tuple[str, str], dict[str, SelectedPair]
                    ] = defaultdict(dict)
                    for source_language in ("English", "Simplified Chinese"):
                        source_code = LANGUAGE_CODES[source_language]
                        for pair in matcher.source_matches(
                            source_language, texts[source_code]
                        ):
                            target_code = LANGUAGE_CODES[pair.target_lang]
                            if target_code not in texts:
                                texts[target_code] = normalize_text(raw_texts[target_code])
                            target = texts[target_code]
                            if pair.target_pattern.search(target.casefold()):
                                matched_rows[(pair.source_lang, pair.target_lang)][
                                    pair.pair_id
                                ] = pair
                    matched = {
                        direction: [rows[key] for key in sorted(rows)]
                        for direction, rows in matched_rows.items()
                    }
                    if not matched:
                        continue
                    alignment_id = normalize_text(raw_alignment_id)
                    document_id = _un_document_id(alignment_id)
                    if document_id in mining_documents:
                        writer.stats["excluded_un_mining_rows"] += 1
                        continue
                    alignment_hash = hashlib.sha256(
                        alignment_id.encode("utf-8")
                    ).hexdigest()
                    for (source_lang, target_lang), selected in matched.items():
                        source = texts[LANGUAGE_CODES[source_lang]]
                        target = texts[LANGUAGE_CODES[target_lang]]
                        if not (
                            minimum_characters <= len(source) <= maximum_characters
                            and minimum_characters <= len(target) <= maximum_characters
                        ):
                            continue
                        direction = f"{LANGUAGE_CODES[source_lang]}-{LANGUAGE_CODES[target_lang]}"
                        writer.add(
                            row_id=f"unpc-{alignment_hash[:20]}-{direction}",
                            document_id=document_id,
                            source=source,
                            target=target,
                            source_lang=source_lang,
                            target_lang=target_lang,
                            pairs=selected,
                            source_name="unpc-v1-full-six-way",
                            source_metadata={
                                "upstream": "United Nations Parallel Corpus v1.0 six-way",
                                "license": "public domain; UN acknowledgement and disclaimer",
                                "alignment_id_sha256": alignment_hash,
                            },
                        )
            expected_un_rows = int(inputs["unpc"]["expected_aligned_rows"])
            if un_row_count != expected_un_rows:
                raise ValueError(
                    f"UN ids contains {un_row_count} rows; expected {expected_un_rows}"
                )
            for language, handle in handles.items():
                if handle.readline():
                    raise ValueError(f"UN {language} contains more rows than ids")
        finally:
            for handle in handles.values():
                handle.close()

        for source_row in wikimedia_rows:
            direction = str(source_row["direction"])
            source_code, target_code = direction.split("-", 1)
            source_lang = next(
                name for name, code in LANGUAGE_CODES.items() if code == source_code
            )
            target_lang = next(
                name for name, code in LANGUAGE_CODES.items() if code == target_code
            )
            with gzip.open(
                source_row["resolved_path"], "rt", encoding="utf-8"
            ) as handle:
                for record in iter_json_array(handle):
                    if not isinstance(record, dict):
                        raise ValueError("Wikimedia array entries must be objects")
                    if (
                        record.get("sourceLanguage") != source_code
                        or record.get("targetLanguage") != target_code
                    ):
                        raise ValueError(f"unexpected language labels in {direction}")
                    source = normalize_text(
                        str((record.get("source") or {}).get("content") or "")
                    )
                    target = normalize_text(
                        str((record.get("target") or {}).get("content") or "")
                    )
                    if not (
                        minimum_characters <= len(source) <= maximum_characters
                        and minimum_characters <= len(target) <= maximum_characters
                    ):
                        writer.stats["wikimedia_length_or_empty_rows"] += 1
                        continue
                    if source.casefold() == target.casefold():
                        writer.stats["wikimedia_identical_rows"] += 1
                        continue
                    texts = {source_code: source, target_code: target}
                    matched = matcher.match(texts).get((source_lang, target_lang), [])
                    if not matched:
                        continue
                    record_id = str(record.get("id") or "")
                    document_id = _wikimedia_document_id(record_id)
                    record_hash = hashlib.sha256(
                        f"{direction}:{record_id}".encode()
                    ).hexdigest()
                    writer.add(
                        row_id=f"wikimedia-20261204-{record_hash[:20]}-{direction}",
                        document_id=document_id,
                        source=source,
                        target=target,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        pairs=matched,
                        source_name="wikimedia-contenttranslation-20261204",
                        source_metadata={
                            "upstream": "Wikimedia Content Translation 2026-12-04",
                            "license": "CC BY-SA 4.0",
                            "record_id_sha256": record_hash,
                        },
                    )

        for opus_spec in opus_sources:
            corpus = str(opus_spec["corpus"])
            version = str(opus_spec["version"])
            alignment_source_code = str(opus_spec["source_language"])
            alignment_target_code = str(opus_spec["target_language"])
            directions = list(
                opus_spec.get(
                    "directions",
                    [f"{alignment_source_code}-{alignment_target_code}"],
                )
            )
            valid_directions = {
                f"{alignment_source_code}-{alignment_target_code}",
                f"{alignment_target_code}-{alignment_source_code}",
            }
            if not directions or not set(directions) <= valid_directions:
                raise ValueError(f"invalid OPUS directions for {corpus}: {directions}")
            source_name = str(opus_spec["source_name"])
            for record in iter_opus_document_alignments(
                alignment_path=opus_spec["resolved_files"]["alignment"],
                source_archive_path=opus_spec["resolved_files"]["source_archive"],
                target_archive_path=opus_spec["resolved_files"]["target_archive"],
                corpus=corpus,
                expected_documents=int(opus_spec["expected_documents"]),
                expected_alignment_pairs=int(opus_spec["expected_alignment_pairs"]),
                stats=writer.stats,
            ):
                aligned_texts = {
                    alignment_source_code: record["source"],
                    alignment_target_code: record["target"],
                }
                if not (
                    minimum_characters
                    <= len(record["source"])
                    <= maximum_characters
                    and minimum_characters
                    <= len(record["target"])
                    <= maximum_characters
                ):
                    writer.stats[
                        f"opus_{corpus.casefold()}_length_or_empty_rows"
                    ] += 1
                    continue
                document_id = _opus_document_id(
                    corpus, version, record["source_document"]
                )
                if document_id in mining_documents:
                    writer.stats[f"opus_{corpus.casefold()}_mining_rows"] += 1
                    continue
                alignment_key = ":".join(
                    (
                        record["source_document"],
                        record["target_document"],
                        record["link_id"],
                        record["xtargets"],
                    )
                )
                alignment_hash = hashlib.sha256(alignment_key.encode()).hexdigest()
                matched_directions = matcher.match(aligned_texts)
                for direction in directions:
                    source_code, target_code = direction.split("-", 1)
                    source_lang = next(
                        name
                        for name, code in LANGUAGE_CODES.items()
                        if code == source_code
                    )
                    target_lang = next(
                        name
                        for name, code in LANGUAGE_CODES.items()
                        if code == target_code
                    )
                    source = aligned_texts[source_code]
                    target = aligned_texts[target_code]
                    matched = matched_directions.get(
                        (source_lang, target_lang), []
                    )
                    if not matched:
                        continue
                    writer.add(
                        row_id=(
                            f"opus-{corpus.casefold()}-{version}-"
                            f"{alignment_hash[:20]}-{direction}"
                        ),
                        document_id=document_id,
                        source=source,
                        target=target,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        pairs=matched,
                        source_name=source_name,
                        source_metadata={
                            "upstream": f"OPUS {corpus} {version}",
                            "license": str(opus_spec["license"]),
                            "source_url": str(opus_spec["source_url"]),
                            "latest_update": str(opus_spec["latest_update"]),
                            "owner": str(opus_spec["owner"]),
                            "alignment_id_sha256": alignment_hash,
                        },
                    )

        _validate_opus_repair_counts(writer.stats, quality)
        summaries = writer.manifests()

    for model_key, summary in summaries.items():
        model_root = output_root / model_key
        coverage = summary.pop("pair_coverage")
        coverage_path = model_root / "pair_coverage.jsonl"
        write_jsonl(coverage_path, coverage)
        manifest = {
            "schema_version": 1,
            "plan": {"path": str(plan_path), "sha256": sha256_file(plan_path)},
            "selected_pair_input": {
                "path": str(selected_paths[model_key]),
                "sha256": sha256_file(selected_paths[model_key]),
            },
            "excluded_mining_documents": {
                "count": len(mining_documents),
                "sha256": sha256_file(mining_path),
            },
            "excluded_mining_source_fingerprints": {
                "count": len(mining_source_hashes),
                "sha256": (
                    sha256_file(mining_rows_path)
                    if mining_rows_path is not None
                    else None
                ),
            },
            # Matching rows are rejected in ExpandedWriter.add, so output overlap is
            # always zero. The aggregate writer_stats separately records how many
            # candidate rows were excluded by this guard.
            "fixed_evaluation_overlap_count": 0,
            "split": {
                **split,
                "document_overlap": 0,
            },
            **summary,
            "outputs": {
                split_name: {
                    "path": str(model_root / f"{split_name}.jsonl"),
                    "sha256": sha256_file(model_root / f"{split_name}.jsonl"),
                }
                for split_name in SPLITS
            }
            | {
                "coverage": {
                    "path": str(coverage_path),
                    "sha256": sha256_file(coverage_path),
                }
            },
        }
        write_json(model_root / "manifest.json", manifest)
    aggregate = {
        "schema_version": 1,
        "plan_sha256": sha256_file(plan_path),
        "writer_stats": dict(sorted(writer.stats.items())),
        "models": {
            model: {
                key: value
                for key, value in summary.items()
                if key in {
                    "rows",
                    "documents",
                    "source_rows",
                    "direction_rows",
                    "term_annotations",
                    "mean_term_annotations_per_row",
                    "selected_pairs",
                    "train_ready_pairs",
                    "data_sufficiency",
                }
            }
            for model, summary in summaries.items()
        },
    }
    write_json(output_root / "aggregate.json", aggregate)
    return aggregate


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Expand frozen failure-selected term contexts from declared sources"
    )
    parser.add_argument("--plan", type=Path, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    expand_from_plan(args.plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
