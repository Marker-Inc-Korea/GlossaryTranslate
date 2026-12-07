# Failure-mined contextual data expansion and tier-64 input gate

## Scope

This is the data and CPU-input gate for the separately named contextual embedding +
DoRA successor. It does not revise the earlier embedding-only or frequency-selected
results. It also does not change semantic term selection: the Qwen 69-pair and Gemma
55-pair sets selected by repeated model-specific base/no-term failures remain frozen.
No frequency-selected or token-saving-selected semantic pair was added.

Raw terms, source/reference text, SFT rows, tokenizers, adapters, and model weights are
ignored and are not redistributed. The committed evidence contains only aggregate
counts, hashes, code, and reproducible path declarations.

## Data remedy

The failed predecessor had searched only the original deterministic 127,720 aligned
UN groups. The successor scans all 11,365,709 six-way UN alignments and adds the
article-grouped Wikimedia Content Translation dump dated 2026-12-04. A row is eligible
only when it contains both the frozen source surface and its expected target surface.
It must also pass the 20--1,400 character filter. Exact bilingual duplicates, all
failure-mining documents, and all fixed TICO/WMT source fingerprints are excluded.
Whole documents are assigned with the unchanged `failure-selected-data-v2` 80/10/10
hash split.

UN material retains its acknowledgement and corpus disclaimer. Wikimedia material is
CC BY-SA 4.0 and remains separate from the Apache-2.0 code license.

## Expanded data result

| Model | Frozen pairs | Train | Validation | Test | Train-ready pairs | Gate |
|---|---:|---:|---:|---:|---:|---|
| Qwen3-30B-A3B | 69 | 590,375 | 72,749 | 104,621 | 69 | PASS |
| Gemma 4 31B | 55 | 461,172 | 56,707 | 82,405 | 55 | PASS |

The unchanged gate requires at least 25,000 training rows and 32 train-ready pairs.
Every frozen pair is now train-ready for its own model. Mean selected-term annotations
per row are 1.027 for Qwen training data and 1.018 for Gemma training data.

Independent streaming validation recomputed every output fingerprint, term
occurrence, bilingual duplicate key, pair/document count, and split membership. Both
models have zero document overlap, zero fixed-evaluation overlap, zero mining-document
overlap, and zero exact bilingual duplicates. Both UN and Wikimedia rows remain in
each model's output.

## Token candidate result

Candidate scoring remains the handoff formula based on training-only count, document
frequency, old subtoken count, and token saving. This ranks token surfaces only within
the frozen semantic pair sets.

| Model | Tokenizer candidates | Eligible | Tier 64 | Tier 128 | Tier 256 | Tier 512 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-30B-A3B | 231 | 171 | 64/64 | 128/128 | 158/256 | 171/512 |
| Gemma 4 31B | 173 | 122 | 64/64 | 108/128 | 113/256 | 122/512 |

The first 64-token tier is complete for both models. Larger incomplete tiers are
reported honestly rather than backfilled with semantic terms that did not satisfy the
base-failure selection rule. The Qwen tier-64 minimum is 128 occurrences in 61
documents; the Gemma minimum is 172 occurrences in 61 documents.

## Two-stage SFT input

Each model has a separate 435,380-row assistant-only SFT artifact:

- stage 1: 302,774 contextual rows, with new-token embeddings and q/k/v/o DoRA
  trainable;
- stage 2: 128,106 general UN replay rows from training documents only, with embeddings
  frozen and DoRA trainable;
- validation loss: 4,500 document-disjoint rows.

The selected Qwen tokens have at least 102 training contexts and 60 training documents
per token. The selected Gemma tokens have at least 151 contexts and 61 documents per
token. Validation and held-out evaluation each contain 100 rows in all four language
directions and compare `base`, `expanded_init`, and `contextual_trained` under identical
`no_term` and `proper` conditions.

CPU tokenization preflight checked the exact 50,000 stage-1, 10,000 stage-2, and 512
validation rows that the capped pilot will consume. All 64 new token IDs occur in the
stage-1 prefix for both models, tokenizer round-trip passes, and no sequence exceeds
the fixed 2,048-token limit. Maximum observed lengths are 1,248 tokens in both stage-1
inputs.

## Reproducibility and next gate

Canonical aggregate evidence is
`experiments/contextual_dora/failure_mined_contextual_input_result.json`. The data
expansion plan, training plan, implementation, and Slurm entry point are:

- `experiments/contextual_dora/failure_mined_data_expansion_plan.json`
- `experiments/contextual_dora/failure_mined_contextual_pilot_plan.json`
- `experiments/contextual_dora/expand_failure_contexts.py`
- `experiments/contextual_dora/build_failure_sft.py`
- `experiments/slurm/run_contextual_dora_failure_mined.sbatch`

At this checkpoint no GPU work has been submitted. The exact ignored inputs and their
hashes must pass `check_failure_inputs` from a clean committed tree before Qwen is
submitted through Slurm. Gemma is a separate subsequent job and never shares a tier,
tokenizer, or adapter with Qwen. Held-out and fixed TICO/WMT tests remain closed unless
the model-specific validation gate passes.
