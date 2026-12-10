from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from experiments.contextual_dora.agrovoc import parse_agrovoc_core
from experiments.contextual_dora.common import (
    normalize_text,
    sha256_file,
    text_fingerprint,
    write_json,
    write_jsonl,
)
from experiments.contextual_dora.expand_failure_contexts import (
    LANGUAGE_CODES,
    _literal_pattern,
    _un_document_id,
)
from experiments.contextual_dora.failure_mining import pair_id
from experiments.contextual_dora.prepare_un_contexts import (
    DEFAULT_DIRECTIONS,
    DEFAULT_SCHEMES,
    LANGUAGE_NAMES,
    _direction_entries,
    _document_key,
    parse_un_thesaurus,
)
from glossaryrag.models import GlossaryEntry
from glossaryrag.retriever import RetrievalConfig, TrieGlossaryRetriever


@dataclass(frozen=True, slots=True)
class AuditPair:
    pair_id: str
    source: str
    target: str
    source_lang: str
    target_lang: str
    domain: str
    concept_id: str
    scheme: str
    provenance_sources: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "source": self.source,
            "target": self.target,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "domain": self.domain,
            "concept_id": self.concept_id,
            "scheme": self.scheme,
            "provenance_sources": list(self.provenance_sources),
        }


@dataclass(frozen=True, slots=True)
class Probe:
    document_score: int
    row_score: int
    row: Mapping[str, Any]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit every declared UN Thesaurus pair against the complete six-way "
            "UN Parallel Corpus and retain deterministic base-failure probes"
        )
    )
    parser.add_argument("--ids", type=Path, required=True)
    for language in LANGUAGE_NAMES:
        parser.add_argument(f"--{language}", type=Path, required=True)
    parser.add_argument("--termbase", type=Path, required=True)
    parser.add_argument(
        "--agrovoc",
        type=Path,
        help="Optional official AGROVOC core N-Triples ZIP to merge into the inventory",
    )
    parser.add_argument("--evaluation-config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--min-characters", type=int, default=20)
    parser.add_argument("--max-characters", type=int, default=1_400)
    parser.add_argument("--probe-documents", type=int, default=10)
    parser.add_argument("--probe-seed", default="full-un-failure-mining-v3")
    parser.add_argument("--progress-rows", type=int, default=100_000)
    parser.add_argument("--direction", action="append", choices=DEFAULT_DIRECTIONS)
    parser.add_argument("--scheme", action="append")
    return parser


def build_pair_inventory(
    termbase: Path,
    *,
    directions: Iterable[str] = DEFAULT_DIRECTIONS,
    schemes: Iterable[str] = DEFAULT_SCHEMES,
) -> dict[str, AuditPair]:
    selected_schemes = set(schemes)
    concepts = [
        concept
        for concept in parse_un_thesaurus(termbase)
        if concept.scheme in selected_schemes
    ]
    inventory: dict[str, AuditPair] = {}
    for direction in directions:
        source_code, target_code = direction.split("-", 1)
        for entry in _direction_entries(concepts, source_code, target_code):
            key = pair_id(
                entry.source_lang,
                entry.target_lang,
                entry.source,
                entry.target,
            )
            row = AuditPair(
                pair_id=key,
                source=entry.source,
                target=entry.target,
                source_lang=entry.source_lang,
                target_lang=entry.target_lang,
                domain=entry.domain,
                concept_id=str(entry.metadata.get("concept_id") or ""),
                scheme=str(entry.metadata.get("scheme") or ""),
                provenance_sources=("un_thesaurus",),
            )
            previous = inventory.get(key)
            if previous is not None and previous != row:
                raise ValueError(f"conflicting term pair {key}")
            inventory[key] = row
    if not inventory:
        raise ValueError("the selected UN Thesaurus scope produced no term pairs")
    return inventory


def build_agrovoc_pair_inventory(
    archive: Path,
    *,
    directions: Iterable[str] = DEFAULT_DIRECTIONS,
) -> dict[str, AuditPair]:
    concepts = parse_agrovoc_core(archive)
    inventory: dict[str, AuditPair] = {}
    for direction in directions:
        source_code, target_code = direction.split("-", 1)
        for entry in _direction_entries(concepts, source_code, target_code):
            key = pair_id(
                entry.source_lang,
                entry.target_lang,
                entry.source,
                entry.target,
            )
            row = AuditPair(
                pair_id=key,
                source=entry.source,
                target=entry.target,
                source_lang=entry.source_lang,
                target_lang=entry.target_lang,
                domain=entry.domain,
                concept_id=str(entry.metadata.get("concept_id") or ""),
                scheme="agrovoc",
                provenance_sources=("agrovoc",),
            )
            previous = inventory.get(key)
            if previous is not None and previous != row:
                raise ValueError(f"conflicting AGROVOC term pair {key}")
            inventory[key] = row
    if not inventory:
        raise ValueError("the selected AGROVOC scope produced no term pairs")
    return inventory


def merge_pair_inventories(
    *inventories: Mapping[str, AuditPair],
) -> dict[str, AuditPair]:
    merged: dict[str, AuditPair] = {}
    for inventory in inventories:
        for key, row in inventory.items():
            previous = merged.get(key)
            if previous is None:
                merged[key] = row
                continue
            identity = (
                normalize_text(previous.source).casefold(),
                normalize_text(previous.target).casefold(),
                normalize_text(previous.source_lang),
                normalize_text(previous.target_lang),
            )
            incoming_identity = (
                normalize_text(row.source).casefold(),
                normalize_text(row.target).casefold(),
                normalize_text(row.source_lang),
                normalize_text(row.target_lang),
            )
            if identity != incoming_identity:
                raise ValueError(f"pair ID collision for {key}")
            sources = tuple(
                sorted(set(previous.provenance_sources) | set(row.provenance_sources))
            )
            merged[key] = replace(previous, provenance_sources=sources)
    if not merged:
        raise ValueError("no term pairs were available to merge")
    return merged


def _source_matchers(
    pairs: Mapping[str, AuditPair],
) -> tuple[
    dict[str, TrieGlossaryRetriever],
    dict[str, dict[str, tuple[AuditPair, ...]]],
]:
    by_language: dict[str, dict[str, list[AuditPair]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in pairs.values():
        by_language[row.source_lang][normalize_text(row.source).casefold()].append(row)

    matchers: dict[str, TrieGlossaryRetriever] = {}
    frozen: dict[str, dict[str, tuple[AuditPair, ...]]] = {}
    for language, by_surface in by_language.items():
        entries = [
            GlossaryEntry(source=surface, target="audit-placeholder")
            for surface in sorted(by_surface)
        ]
        matchers[language] = TrieGlossaryRetriever(
            entries,
            config=RetrievalConfig(
                case_sensitive=False,
                longest_overlap_wins=True,
                unique_source_terms=True,
                ascii_word_boundaries=True,
                allow_english_inflections=False,
            ),
        )
        frozen[language] = {
            surface: tuple(sorted(rows, key=lambda item: item.pair_id))
            for surface, rows in by_surface.items()
        }
    return matchers, frozen


def _evaluation_source_hashes(config_path: Path) -> set[str]:
    repository = config_path.resolve().parents[2]
    rows = json.loads(config_path.read_text(encoding="utf-8"))
    hashes: set[str] = set()
    for study in rows:
        path = Path(str(study["path"]))
        if not path.is_absolute():
            path = repository / path
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                hashes.add(text_fingerprint(str(row.get("source") or "")))
    return hashes


def _score(seed: str, *values: str) -> int:
    payload = ":".join((seed, *values))
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest(), "big")


def _keep_probe(
    selected: dict[str, Probe],
    *,
    pair: AuditPair,
    document_id: str,
    row: Mapping[str, Any],
    limit: int,
    seed: str,
) -> None:
    document_score = _score(seed, "pair-document", pair.pair_id, document_id)
    row_score = _score(seed, "representative-row", pair.pair_id, str(row["id"]))
    candidate = Probe(document_score=document_score, row_score=row_score, row=row)
    previous = selected.get(document_id)
    if previous is not None:
        if row_score < previous.row_score:
            selected[document_id] = candidate
        return
    if len(selected) < limit:
        selected[document_id] = candidate
        return
    worst_document, worst = max(
        selected.items(), key=lambda item: (item[1].document_score, item[0])
    )
    if (document_score, document_id) < (worst.document_score, worst_document):
        del selected[worst_document]
        selected[document_id] = candidate


def _quantiles(values: Iterable[int]) -> dict[str, int | None]:
    ordered = sorted(values)
    if not ordered:
        return {
            key: None
            for key in ("min", "p10", "p25", "median", "p75", "p90", "p95", "max")
        }

    def at(proportion: float) -> int:
        return ordered[min(len(ordered) - 1, math.floor((len(ordered) - 1) * proportion))]

    return {
        key: at(proportion)
        for key, proportion in (
            ("min", 0),
            ("p10", 0.10),
            ("p25", 0.25),
            ("median", 0.50),
            ("p75", 0.75),
            ("p90", 0.90),
            ("p95", 0.95),
            ("max", 1),
        )
    }


def audit_corpus(
    *,
    ids: Path,
    language_paths: Mapping[str, Path],
    pairs: Mapping[str, AuditPair],
    evaluation_hashes: set[str],
    output_root: Path,
    min_characters: int,
    max_characters: int,
    probe_documents: int,
    probe_seed: str,
    progress_rows: int,
    inventory_scope: str = "complete declared UN Thesaurus inventory",
) -> dict[str, Any]:
    if min_characters < 1 or max_characters < min_characters:
        raise ValueError("invalid character limits")
    if probe_documents < 1 or progress_rows < 1:
        raise ValueError("probe_documents and progress_rows must be positive")
    output_root.mkdir(parents=True, exist_ok=True)
    outputs = {
        "inventory": output_root / "all-pairs.jsonl",
        "coverage": output_root / "full-un-pair-coverage.jsonl",
        "probes": output_root / "probe-candidates.jsonl",
        "summary": output_root / "full-un-coverage-summary.json",
    }
    existing = [str(path) for path in outputs.values() if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite audit outputs: {existing}")

    write_jsonl(outputs["inventory"], (pairs[key].to_dict() for key in sorted(pairs)))
    matchers, by_surface = _source_matchers(pairs)
    target_patterns = {key: _literal_pattern(row.target) for key, row in pairs.items()}
    source_rows: Counter[str] = Counter()
    reference_rows: Counter[str] = Counter()
    documents: dict[str, set[str]] = defaultdict(set)
    probes: dict[str, dict[str, Probe]] = defaultdict(dict)
    direction_rows: Counter[str] = Counter()
    scanned = 0
    source_quality_rows = 0
    source_match_rows = 0
    evaluation_excluded_rows = 0
    start = time.monotonic()

    handles = {
        language: path.open(encoding="utf-8")
        for language, path in language_paths.items()
    }
    try:
        with ids.open(encoding="utf-8") as ids_handle:
            for line_number, raw_id in enumerate(ids_handle, 1):
                scanned = line_number
                raw = {language: handle.readline() for language, handle in handles.items()}
                if any(not value for value in raw.values()):
                    raise RuntimeError(f"parallel file ended early at line {line_number}")
                texts = {language: normalize_text(value) for language, value in raw.items()}
                document_id: str | None = None
                matched_row = False
                alignment_id = normalize_text(raw_id)

                for source_language, matcher in matchers.items():
                    source_code = LANGUAGE_CODES[source_language]
                    source = texts[source_code]
                    if not min_characters <= len(source) <= max_characters:
                        continue
                    source_quality_rows += 1
                    if text_fingerprint(source) in evaluation_hashes:
                        evaluation_excluded_rows += 1
                        continue
                    matches = matcher.match(source)
                    if not matches:
                        continue
                    matched_row = True
                    if document_id is None:
                        document_id = _un_document_id(_document_key(alignment_id))
                    for match in matches:
                        surface = normalize_text(match.entry.source).casefold()
                        for pair in by_surface[source_language][surface]:
                            source_rows[pair.pair_id] += 1
                            target_code = LANGUAGE_CODES[pair.target_lang]
                            target = texts[target_code]
                            if not min_characters <= len(target) <= max_characters:
                                continue
                            if source.casefold() == target.casefold():
                                continue
                            if target_patterns[pair.pair_id].search(target.casefold()) is None:
                                continue
                            reference_rows[pair.pair_id] += 1
                            documents[pair.pair_id].add(document_id)
                            direction = f"{pair.source_lang}->{pair.target_lang}"
                            direction_rows[direction] += 1
                            alignment_digest = hashlib.sha256(
                                alignment_id.encode("utf-8")
                            ).hexdigest()
                            probe_row = {
                                "id": f"unpc-{alignment_digest[:20]}-{source_code}-{target_code}",
                                "task": "translation",
                                "split": "mining",
                                "document_id": document_id,
                                "domain": pair.domain,
                                "source_lang": pair.source_lang,
                                "target_lang": pair.target_lang,
                                "source": source,
                                "target": target,
                                "reference": target,
                                "source_sha256": text_fingerprint(source),
                                "target_sha256": text_fingerprint(target),
                                "selection_role": "base_failure_probe_candidate_only",
                                "metadata": {
                                    "upstream": "United Nations Parallel Corpus v1.0 six-way",
                                    "alignment_id_sha256": alignment_digest,
                                },
                            }
                            _keep_probe(
                                probes[pair.pair_id],
                                pair=pair,
                                document_id=document_id,
                                row=probe_row,
                                limit=probe_documents,
                                seed=probe_seed,
                            )
                if matched_row:
                    source_match_rows += 1
                if line_number % progress_rows == 0:
                    elapsed = time.monotonic() - start
                    print(
                        json.dumps(
                            {
                                "event": "progress",
                                "rows": line_number,
                                "rows_per_second": round(line_number / elapsed, 1),
                                "pairs_with_reference_matches": sum(
                                    value > 0 for value in reference_rows.values()
                                ),
                                "elapsed_seconds": round(elapsed, 1),
                            }
                        ),
                        flush=True,
                    )
            for language, handle in handles.items():
                if handle.readline():
                    raise RuntimeError(f"{language} contains more rows than ids")
    finally:
        for handle in handles.values():
            handle.close()

    coverage_rows = []
    for key in sorted(pairs):
        pair = pairs[key]
        coverage_rows.append(
            {
                "pair_id": key,
                "source_rows": source_rows[key],
                "reference_rows": reference_rows[key],
                "reference_documents": len(documents[key]),
                "probe_documents": len(probes[key]),
                "direction": f"{pair.source_lang}->{pair.target_lang}",
                "domain": pair.domain,
                "scheme": pair.scheme,
                "provenance_sources": list(pair.provenance_sources),
            }
        )
    write_jsonl(outputs["coverage"], coverage_rows)

    merged_probes: dict[str, dict[str, Any]] = {}
    pair_document_probes = 0
    for key in sorted(pairs):
        pair = pairs[key]
        for _document_id, probe in sorted(
            probes[key].items(),
            key=lambda item: (item[1].document_score, item[0]),
        ):
            pair_document_probes += 1
            row = probe.row
            merged_key = str(row["id"])
            merged = merged_probes.setdefault(
                merged_key,
                {**dict(row), "proper_terms": [], "probe_pair_ids": []},
            )
            merged["proper_terms"].append(pair.to_dict())
            merged["probe_pair_ids"].append(key)
    for row in merged_probes.values():
        row["proper_terms"].sort(key=lambda item: item["pair_id"])
        row["probe_pair_ids"].sort()
    write_jsonl(
        outputs["probes"],
        (merged_probes[key] for key in sorted(merged_probes)),
    )

    document_counts = [len(documents[key]) for key in pairs]
    thresholds = (1, 5, 10, 20, 30, 40, 50, 75, 100, 150, 200, 300, 500, 1000)
    elapsed = time.monotonic() - start
    summary = {
        "schema_version": 1,
        "scope": f"{inventory_scope} before base-failure selection",
        "aligned_rows": scanned,
        "source_quality_direction_rows": source_quality_rows,
        "source_match_rows": source_match_rows,
        "evaluation_excluded_direction_rows": evaluation_excluded_rows,
        "pair_inventory": len(pairs),
        "inventory_source_pair_counts": {
            source: sum(source in pair.provenance_sources for pair in pairs.values())
            for source in sorted(
                {
                    source
                    for pair in pairs.values()
                    for source in pair.provenance_sources
                }
            )
        },
        "pairs_with_reference_matches": sum(value > 0 for value in reference_rows.values()),
        "reference_row_distribution": _quantiles(reference_rows[key] for key in pairs),
        "reference_document_distribution": _quantiles(document_counts),
        "document_threshold_counts": {
            str(threshold): sum(value >= threshold for value in document_counts)
            for threshold in thresholds
        },
        "direction_reference_annotations": dict(sorted(direction_rows.items())),
        "probe_documents_per_pair_cap": probe_documents,
        "pair_document_probes": pair_document_probes,
        "unique_probe_rows": len(merged_probes),
        "probe_seed": probe_seed,
        "matching": {
            "source": (
                "NFC casefolded trie, longest non-overlapping surface, "
                "ASCII boundaries, no inflections"
            ),
            "target": "NFC casefolded literal with ASCII boundaries",
            "frequency_or_token_saving_used_for_selection": False,
        },
        "outputs": {name: str(path) for name, path in outputs.items() if name != "summary"},
        "elapsed_seconds": elapsed,
    }
    write_json(outputs["summary"], summary)
    print(json.dumps({"event": "complete", **summary}, indent=2), flush=True)
    return summary


def main() -> int:
    args = _parser().parse_args()
    directions = tuple(args.direction or DEFAULT_DIRECTIONS)
    schemes = tuple(args.scheme or DEFAULT_SCHEMES)
    pairs = build_pair_inventory(
        args.termbase,
        directions=directions,
        schemes=schemes,
    )
    inventory_scope = "complete declared UN Thesaurus inventory"
    if args.agrovoc is not None:
        pairs = merge_pair_inventories(
            pairs,
            build_agrovoc_pair_inventory(args.agrovoc, directions=directions),
        )
        inventory_scope = "combined UN Thesaurus and AGROVOC preferred-label inventory"
    audit_corpus(
        ids=args.ids,
        language_paths={
            language: getattr(args, language) for language in LANGUAGE_NAMES
        },
        pairs=pairs,
        evaluation_hashes=_evaluation_source_hashes(args.evaluation_config),
        output_root=args.output_root,
        min_characters=args.min_characters,
        max_characters=args.max_characters,
        probe_documents=args.probe_documents,
        probe_seed=args.probe_seed,
        progress_rows=args.progress_rows,
        inventory_scope=inventory_scope,
    )
    summary_path = args.output_root / "full-un-coverage-summary.json"
    persisted = json.loads(summary_path.read_text(encoding="utf-8"))
    persisted["inputs"] = {
        "ids": {"path": str(args.ids), "sha256": sha256_file(args.ids)},
        **{
            language: {
                "path": str(getattr(args, language)),
                "sha256": sha256_file(getattr(args, language)),
            }
            for language in LANGUAGE_NAMES
        },
        "termbase": {
            "path": str(args.termbase),
            "sha256": sha256_file(args.termbase),
        },
        **(
            {
                "agrovoc": {
                    "path": str(args.agrovoc),
                    "sha256": sha256_file(args.agrovoc),
                }
            }
            if args.agrovoc is not None
            else {}
        ),
        "evaluation_config": {
            "path": str(args.evaluation_config),
            "sha256": sha256_file(args.evaluation_config),
        },
    }
    persisted["directions"] = list(directions)
    persisted["schemes"] = list(schemes)
    write_json(summary_path, persisted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
