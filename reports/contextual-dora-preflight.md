# Contextual embedding + DoRA preflight

This document records the **CPU-only data and implementation preflight completed on
2026-12-01**. The subsequent Qwen3-30B-A3B 64-token initialization check is reported
separately in
[`contextual-dora-qwen-tier64-initialization.md`](contextual-dora-qwen-tier64-initialization.md).
The previous embedding-only pilot and its negative result remain unchanged.

## Scope and data boundary

- Candidate audit date: 2026-12-01
- Context source: public TICO-19 `dev`, CC0-1.0
- Evaluation source: the existing TICO-19 `test` and WMT25 studies
- Train/validation grouping: stable upstream document group, then deterministic hash
- Train/evaluation exact source fingerprint overlap: **0**
- Context rows prepared per direction: 971 (805 train, 166 validation)
- Directions: English→Russian, English→Latin American Spanish, English→Simplified
  Chinese
- Combined candidate-analysis train rows: 2,415 across 10 train document groups
  (13 groups including validation)

The repository does not redistribute contextual sentences or token strings. Prepared
JSONL, candidate lists, SFT rows, model weights, and predictions remain in ignored
`data/processed/` and `results/` paths.

## Audit of the previous 3,298 Qwen candidates

The exact old inventory was rescored with boundary-aware literal matching over the
same 3,020 benchmark records used to create that pilot. This audit is explicitly
marked `eligible_for_training=false`: its frequency and document-frequency statistics
come from evaluation records. Because those prepared benchmark rows have no stable
document ID, the legacy audit uses record IDs as the document-frequency fallback.

- Inventory: 3,298
- Eligible after length 2–32, original split 2–16, frequency ≥2, document frequency
  ≥2: 1,549
- Requested tier files: 64/128/256/512, all complete for audit purposes

| Audit tier | Median frequency | Median document frequency | Median old subtokens | Median saving | Both source/target sides | Frequency-weighted saving |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 12.0 | 10.0 | 6.0 | 5.0 | 52 | 16,061 |
| 128 | 10.0 | 9.0 | 5.0 | 4.0 | 94 | 18,971 |
| 256 | 8.0 | 6.5 | 5.0 | 4.0 | 177 | 24,568 |
| 512 | 7.0 | 6.0 | 4.0 | 3.0 | 342 | 30,107 |

These tiers explain how aggressive the old 3,298-token addition was; they are blocked
from SFT construction and Slurm training.

## Leakage-free model-specific tiers

Training candidate universes were rebuilt from TICO-19 `dev` glossary strings only,
using each pinned base tokenizer. Evaluation-derived membership was not reused.

| Model | Fragmented train inventory | Eligible | Complete tiers | 64-tier median frequency | Median document frequency | Median old subtokens | Median saving |
|---|---:|---:|---|---:|---:|---:|---:|
| Qwen3-30B-A3B | 391 | 116 | 64 only | 19.0 | 3.0 | 3.0 | 2.0 |
| Gemma 4 31B | 379 | 106 | 64 only | 15.0 | 3.0 | 3.0 | 2.0 |

Files for 128/256/512 are still generated, but their manifests mark them incomplete.
With the current train source, **neither model may advance beyond 64 tokens**. Qwen
has 116 eligible candidates and Gemma 4 has 106, so a 128-token run is already below
the declared coverage gate.

## Contextual SFT staging

The SFT builder uses complete source sentences and human target translations. It
emits system/user/assistant messages and the trainer masks loss to assistant tokens.
Rows without a selected new token provide replay context and are sampled
deterministically at a target ratio of 0.25.

| Model tier | Total rows | Train | Validation | Document groups | Replay rows | Min/max train contexts per token | Evaluation overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen 64 | 1,607 | 1,261 | 346 | 13 | 321 | 2 / 492 | 0 |
| Gemma 4 64 | 1,458 | 1,174 | 284 | 13 | 292 | 2 / 492 | 0 |

The large max/min gap shows that exposure remains imbalanced. The first GPU run is
therefore a validation pilot, not evidence that 64 tokens are all sufficiently
trained. Per-token and per-document results must be reviewed before adding another
public context source.

## GPU gates declared before execution

- Exact public model revisions are pinned in `experiments/contextual_dora/models.json`.
- The tokenizer uses mean-of-original-subtokens initialization.
- ASCII-bounded candidates use `single_word=true`; all candidates are tested alone,
  in sentence context, against internal-word overmatch, and after save/reload.
- PEFT DoRA targets only language self-attention q/k/v/o modules; vision,
  router/gate, expert, and MLP parameters are excluded.
- PEFT trainable-token deltas restrict embedding learning to selected new IDs.
- The full pre-existing embedding prefix is hashed before training, after the first
  optimizer step, and after training.
- First-step embedding and DoRA gradient norms must both be nonzero.
- Validation loss is measured before and after the single training epoch.
- `base`, `expanded_init`, and `contextual_trained` use the same records, prompts,
  deterministic decoding, and `no_term`/`proper` modes.
- Paired bootstrap comparisons use 1,000 samples.
- A pretraining gate stops before SFT if any study loses more than 10 percentage
  points of proper-prompt terminology success or 3 chrF from expansion alone.
- A post-training failure blocks larger tiers if contextual training does not recover
  both terminology success and chrF over `expanded_init`.

## Preflight conclusion at the time

The declared next step was to install `experiments/contextual_dora/requirements.txt`
and submit **one model at a time** through
`experiments/slurm/run_contextual_dora_pilot.sbatch`, starting at 64 tokens. That
Qwen initialization check has now run and stopped at its pretraining safety gate;
see the linked result report. No 128/256/512 job may be submitted with the current
context source.
