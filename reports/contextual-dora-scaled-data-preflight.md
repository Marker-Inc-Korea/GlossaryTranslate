# Scaled contextual embedding + DoRA data preflight

## Status

**The public contextual data and both model-specific 64-token inputs are ready for a
gated Slurm pilot. No scaled training or quality result is claimed in this report.**

The earlier TICO-only Qwen run stopped before its first optimizer step because
`expanded_init` failed its declared fixed-test safety gate. That run and the older
embedding-only negative result remain unchanged. This successor addresses the separate
data-coverage problem and uses a validation-first protocol; it does not reinterpret or
overwrite either result.

Canonical declarations:

- `experiments/contextual_dora/public_sources.json`
- `experiments/contextual_dora/scaled_pilot_plan.json`
- `experiments/contextual_dora/models.json`
- `experiments/slurm/run_contextual_dora_scaled_pilot.sbatch`

## Public sources and boundary

The context source is the official United Nations Parallel Corpus v1.0 six-way subset:
manually translated UN records from 1990–2014. The term source is the United Nations
Thesaurus, limited to schemes 05, 08, 10, and 18 for finance/economic development,
communications, health, and science/technology.

- Six-way corpus rows checked per file: 11,365,709
- UN corpus archive chunk SHA-256 values: pinned in `public_sources.json`
- UN Thesaurus TTL SHA-256:
  `b517b15f6c3b2595393af793d7d474a70cfbbcca2e9ee0056b9eb86ff7cca604`
- Selected multilingual thesaurus concepts: 1,558
- Raw and processed text, extracted terms, adapters, and weights: ignored local data,
  not redistribution artifacts
- Fixed TICO/WMT source-fingerprint overlap: 0

UN corpus text is public domain subject to acknowledgement and its disclaimer. The UN
Thesaurus declaration permits non-commercial use with acknowledgement. These data
terms are separate from the Apache-2.0 code license.

## Context construction

The sampler assigns complete upstream documents to train or validation before selecting
aligned rows. It removes empty, duplicate-English, fixed-test-overlap, shorter-than-20,
and longer-than-1,400-character alignments. One selected six-way alignment produces the
four declared translation directions: en-es, en-ru, en-zh, and zh-en.

| Item | Count |
|---|---:|
| Train alignment groups | 107,720 |
| Train translation rows | 430,880 |
| Train documents | 8,775 |
| Validation-pool alignment groups | 20,000 |
| Validation-pool translation rows | 80,000 |
| Validation-pool documents | 1,009 |
| Train/validation document overlap | 0 |
| Train rows with an independently matched bilingual term | 87,891 |
| Validation-pool rows with an independently matched bilingual term | 16,166 |

Processed context SHA-256:
`9e8ed5deab27ae95b9f342f72d052dd4c0eca328e0d3ac58e1eab956613a25ce`.
The ignored manifest also records SHA-256 for each extracted language and ID file.

## Model-specific candidates

Candidates are counted only through train-split bilingual term annotations. The score
remains the handoff formula based on frequency, original subtoken saving, character
length, and a both-sides bonus. Smaller tiers add an exposure floor while remaining
nested: 50 documents for 64, 30 for 128, 20 for 256, and 10 for 512.

| Model tokenizer | Inventory | Eligible | Tier 64 | Tier 128 | Tier 256 | Tier 512 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-30B-A3B | 2,448 | 592 | 64 | 128 | 256 | 512 |
| Gemma 4 31B | 2,422 | 572 | 64 | 128 | 256 | 512 |

For Qwen tier 64, the candidate-analysis minimum is 58 occurrences and 52 documents.
For Gemma tier 64, it is 58 occurrences and 50 documents. The tiers are recalculated
against each pinned tokenizer; token IDs are not shared across models.

## SFT scale and exposure

Each model receives the same source rows but its own tier matches and SFT hash.

| Item | Qwen3-30B-A3B | Gemma 4 31B |
|---|---:|---:|
| Stage 1, new embeddings + q/k/v/o DoRA | 302,774 | 302,774 |
| Stage 2, DoRA-only general replay | 128,106 | 128,106 |
| Separate validation | 4,500 | 4,500 |
| Minimum train contexts per selected token | 71 | 71 |
| Median train contexts per selected token | 429 | 432 |
| Maximum train contexts per selected token | 7,320 | 7,320 |
| Minimum train documents per selected token | 55 | 55 |

SFT SHA-256:

- Qwen: `0761b69172a01fb17f8425e3090be2061c004ccda59caa801e1ba4a667fd5361`
- Gemma: `581a8f325eb3bc84f49f1c532730fb7af56b2e8c50ec04367ca5cdae08c0da46`

Compared with the TICO-only train set, the row count rises from 1,261 to 430,880 and
the Qwen tier-64 minimum/median exposure rises from 2/18 to 71/429 contexts. This
resolves the declared data-scale blocker; it does not by itself prove that training
will recover initialization quality.

## CPU tokenizer and sequence preflight

The exact 50,000 stage-1, 10,000 stage-2, and 512 validation examples declared for the
GPU pilot were tokenized with each pinned tokenizer after adding its 64-token tier.
All 64 new IDs occurred in stage 1 and every added token passed round-trip checks.

| Model | Stage-1 median / max | Stage-2 median / max | Validation median / max | Limit |
|---|---:|---:|---:|---:|
| Qwen3-30B-A3B | 138 / 1,216 | 116 / 844 | 144 / 569 | 2,048 |
| Gemma 4 31B | 127 / 1,187 | 109 / 806 | 130 / 467 | 2,048 |

This preflight also exposed and fixed two previously unexercised paths before GPU
submission: Transformers 5 returns a `BatchEncoding` from Qwen's chat template, and
Gemma's generation prefix differs from its full-assistant template. Assistant-only
labels now use the direct prefix when valid and a tokenizer offset boundary otherwise.

## Declared GPU stop boundary

The scaled run first compares `base` and `expanded_init` only on the disjoint UN
validation studies. It stops on a catastrophic initialization loss greater than 35
terminology points or 10 chrF. If that diagnostic passes, it trains the capped
50,000-row contextual stage and 10,000-row replay stage. The fixed TICO/WMT test is
opened only if `contextual_trained` recovers over `expanded_init` and remains within 10
terminology points and 3 chrF of base on validation.

The old 10-point fixed-test initialization gate is not changed retroactively. The
wider validation diagnostic has a different purpose: permit the separately declared
recovery experiment while still rejecting catastrophic or degenerate initialization.
