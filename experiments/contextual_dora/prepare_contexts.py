from __future__ import annotations

import argparse
import csv
import hashlib
import io
import random
import zipfile
from collections import Counter
from pathlib import Path

from experiments.contextual_dora.common import (
    normalize_text,
    text_fingerprint,
    write_json,
    write_jsonl,
)
from glossaryrag.datasets.tico19 import LANGUAGE_NAMES, _load_terms
from glossaryrag.retriever import TrieGlossaryRetriever


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build document-grouped contextual translation rows from TICO-19 dev"
    )
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--terminology", type=Path, required=True)
    parser.add_argument("--target-lang", choices=sorted(LANGUAGE_NAMES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--validation-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=17)
    return parser


def _group_key(row: dict[str, str]) -> str:
    string_id = normalize_text(str(row.get("stringID") or ""))
    url = normalize_text(str(row.get("url") or ""))
    prefix = string_id.split(":", 1)[0]
    return url or prefix or string_id


def _document_id(group_key: str) -> str:
    digest = hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:20]
    return f"tico19-{digest}"


def _split_for(document_id: str, *, validation_ratio: float, seed: int) -> str:
    value = hashlib.sha256(f"{seed}:{document_id}".encode()).digest()
    fraction = int.from_bytes(value[:8], "big") / 2**64
    return "validation" if fraction < validation_ratio else "train"


def prepare_tico19_contexts(
    archive_path: Path,
    terminology_path: Path,
    output_path: Path,
    *,
    target_lang: str,
    validation_ratio: float,
    seed: int,
) -> dict:
    if not 0.0 < validation_ratio < 0.5:
        raise ValueError("validation_ratio must be between 0 and 0.5")
    terms = _load_terms(terminology_path, target_lang)
    retriever = TrieGlossaryRetriever(terms)
    member = f"tico19-testset/dev/dev.en-{target_lang}.tsv"
    with zipfile.ZipFile(archive_path) as archive:
        text = archive.read(member).decode("utf-8")

    rows = []
    split_counts = {"train": 0, "validation": 0}
    document_ids: set[str] = set()
    document_splits: dict[str, str] = {}
    for index, upstream in enumerate(csv.DictReader(io.StringIO(text), delimiter="\t")):
        source = normalize_text(str(upstream.get("sourceString") or ""))
        target = normalize_text(str(upstream.get("targetString") or ""))
        if not source or not target:
            continue
        matches = retriever.match(source)
        group_key = _group_key(upstream)
        if not group_key:
            raise ValueError(f"TICO-19 dev row {index} has no stable document group")
        document_id = _document_id(group_key)
        split = _split_for(document_id, validation_ratio=validation_ratio, seed=seed)
        previous_split = document_splits.setdefault(document_id, split)
        if previous_split != split:
            raise AssertionError("document group was assigned to multiple splits")
        split_counts[split] += 1
        document_ids.add(document_id)
        rows.append(
            {
                "id": f"tico19-dev-en-{target_lang}-{index:05d}",
                "task": "translation",
                "split": split,
                "document_id": document_id,
                "domain": "medical and public health",
                "source_lang": "English",
                "target_lang": LANGUAGE_NAMES[target_lang],
                "source": source,
                "target": target,
                "source_sha256": text_fingerprint(source),
                "target_sha256": text_fingerprint(target),
                "proper_terms": [match.entry.to_dict() for match in matches],
                "metadata": {
                    "upstream": "TICO-19 dev",
                    "license": str(upstream.get("license") or "CC0-1.0"),
                },
            }
        )
    random.Random(seed).shuffle(rows)
    write_jsonl(output_path, rows)
    return {
        "schema_version": 1,
        "source": "TICO-19 dev",
        "target_lang": target_lang,
        "rows": len(rows),
        "documents": len(document_ids),
        "splits": split_counts,
        "document_splits": dict(sorted(Counter(document_splits.values()).items())),
        "grouping": "SHA-256 of upstream URL or stringID prefix",
        "validation_ratio": validation_ratio,
        "seed": seed,
        "redistributed": False,
    }


def main() -> int:
    args = _parser().parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite contextual data: {args.output}")
    manifest = prepare_tico19_contexts(
        args.archive,
        args.terminology,
        args.output,
        target_lang=args.target_lang,
        validation_ratio=args.validation_ratio,
        seed=args.seed,
    )
    write_json(args.manifest, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
