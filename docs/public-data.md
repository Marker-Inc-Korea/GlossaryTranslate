# Public evaluation data

The repository does not redistribute benchmark text.

| Domain | Benchmark | Directions | Upstream license | Use here |
|---|---|---|---|---|
| Medical/public health | TICO-19 | English to multiple languages | CC0-1.0 | Sentence-level glossary effect |
| Information technology | WMT25 Terminology Track 1 | English to German, Spanish, Russian | CC BY-NC 4.0 | Proper/random/no-term causal comparison |
| Finance | WMT25 Terminology Track 2 | English and Traditional Chinese | CC BY-NC 4.0 | Long-document, large-dictionary evaluation |

WMT25 is non-commercial research data. Do not copy it into commercial products.
The software remains Apache-2.0 and can be used with an organization's own data.

Official sources:

- https://tico-19.github.io/
- https://github.com/wmt-conference/wmt25-terminology

## Snapshot validation note

The downloaded English-French TICO-19 test snapshot contains mismatched source and
reference rows in an observed `PubMed_8` segment. French is therefore excluded from
the release benchmark rather than reporting a misleading score. The medical study
uses Russian, Latin American Spanish, and Simplified Chinese after language-script
and sampled row-alignment checks.

The exact downloaded files used by the public report are pinned by SHA-256 in
[`reports/public-source-files.sha256`](../reports/public-source-files.sha256).

## Optional contextual-training sources

The separate tokenizer/contextual-DoRA research experiment also uses the official UN
Parallel Corpus v1.0 six-way subset and the United Nations Thesaurus. These sources
are not part of the packaged benchmark and are not redistributed by this repository.

| Resource | Use | Terms |
|---|---|---|
| UN Parallel Corpus v1.0 | Document-grouped English/Spanish/Russian/Chinese translation context | Official records are public domain; acknowledge the UN and retain the corpus disclaimer |
| UN Thesaurus | Independent multilingual health, communications, finance, and science term candidates | Free non-commercial use with UN acknowledgement |
| Wikimedia Content Translation 2026-12-04 | Additional article-grouped English/Spanish/Russian/Chinese contexts for frozen hard-term pairs | CC BY-SA 4.0; attribution and share-alike apply |
| DGT Translation Memory v2021 via OPUS | Additional document-grouped English-Spanish contexts for the unchanged full-corpus hard-term pairs | European Commission reuse terms; state the official source, latest update, and European Commission ownership |

Exact URLs, downloaded hashes, selected subject schemes, and redistribution boundaries
are in
[`experiments/contextual_dora/public_sources.json`](../experiments/contextual_dora/public_sources.json).
The later DGT supplement is pinned separately in
[`failure_mined_data_expansion_plan_v4.json`](../experiments/contextual_dora/failure_mined_data_expansion_plan_v4.json),
including upstream file, embedded license, and embedded README hashes.
These data terms are separate from the repository's Apache-2.0 code license. Do not
publish the raw/processed text, extracted terms, adapters, or model weights as an
Apache-2.0 project artifact. Wikimedia-derived material additionally retains its
CC BY-SA 4.0 obligations.
