from __future__ import annotations

import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from experiments.contextual_dora.prepare_un_contexts import TermConcept

SKOSXL_PREF_LABEL = "http://www.w3.org/2008/05/skos-xl#prefLabel"
SKOSXL_LITERAL_FORM = "http://www.w3.org/2008/05/skos-xl#literalForm"

_RESOURCE_TRIPLE = re.compile(
    r"^<([^>]+)> <([^>]+)> <([^>]+)> \.\s*$"
)
_LITERAL_TRIPLE = re.compile(
    r'^<([^>]+)> <([^>]+)> ("(?:\\.|[^"\\])*")@([A-Za-z0-9-]+) \.\s*$'
)
_LONG_UNICODE_ESCAPE = re.compile(r"\\U([0-9A-Fa-f]{8})")


def _decode_literal(value: str) -> str:
    """Decode the N-Triples string escapes used by AGROVOC without RDF deps."""
    value = _LONG_UNICODE_ESCAPE.sub(
        lambda match: chr(int(match.group(1), 16)), value
    )
    return str(json.loads(value))


def _nt_member(archive: zipfile.ZipFile) -> str:
    members = [name for name in archive.namelist() if name.casefold().endswith(".nt")]
    if len(members) != 1:
        raise ValueError(
            f"expected exactly one N-Triples member, found {len(members)}"
        )
    return members[0]


def parse_agrovoc_core(
    path: Path,
    *,
    languages: tuple[str, ...] = ("en", "es", "ru", "zh"),
) -> list[TermConcept]:
    """Stream AGROVOC SKOS-XL preferred labels from its official core ZIP.

    The archive is scanned twice so label resources may occur before or after the
    concepts that reference them. Only the requested language literals are retained.
    """
    selected_languages = set(languages)
    if len(selected_languages) < 2 or any(not value for value in selected_languages):
        raise ValueError("at least two non-empty AGROVOC languages are required")

    labels: dict[str, tuple[str, str]] = {}
    with zipfile.ZipFile(path) as archive:
        member = _nt_member(archive)
        with archive.open(member) as handle:
            for line_number, raw in enumerate(handle, 1):
                line = raw.decode("utf-8")
                if f" <{SKOSXL_LITERAL_FORM}> " not in line:
                    continue
                match = _LITERAL_TRIPLE.match(line)
                if match is None or match.group(2) != SKOSXL_LITERAL_FORM:
                    raise ValueError(
                        f"malformed AGROVOC literalForm at line {line_number}"
                    )
                language = match.group(4).casefold()
                if language not in selected_languages:
                    continue
                label_uri = match.group(1)
                value = _decode_literal(match.group(3)).strip()
                if not value:
                    continue
                previous = labels.get(label_uri)
                current = (language, value)
                if previous is not None and previous != current:
                    raise ValueError(f"conflicting AGROVOC label resource {label_uri}")
                labels[label_uri] = current

        concepts: dict[str, dict[str, str]] = defaultdict(dict)
        with archive.open(member) as handle:
            for line_number, raw in enumerate(handle, 1):
                line = raw.decode("utf-8")
                if f" <{SKOSXL_PREF_LABEL}> " not in line:
                    continue
                match = _RESOURCE_TRIPLE.match(line)
                if match is None or match.group(2) != SKOSXL_PREF_LABEL:
                    raise ValueError(
                        f"malformed AGROVOC prefLabel at line {line_number}"
                    )
                label = labels.get(match.group(3))
                if label is None:
                    continue
                language, value = label
                previous = concepts[match.group(1)].get(language)
                if previous is not None and previous != value:
                    raise ValueError(
                        f"multiple AGROVOC preferred labels for {match.group(1)}@{language}"
                    )
                concepts[match.group(1)][language] = value

    rows = [
        TermConcept(concept_id=concept_id, scheme="agrovoc", labels=concept_labels)
        for concept_id, concept_labels in concepts.items()
        if len(set(concept_labels) & selected_languages) >= 2
    ]
    rows.sort(key=lambda row: row.concept_id)
    if not rows:
        raise ValueError(f"no multilingual AGROVOC concepts found in {path}")
    return rows
