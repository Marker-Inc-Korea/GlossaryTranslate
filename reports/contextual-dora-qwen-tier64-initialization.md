# Qwen3-30B-A3B 64-token initialization result

## Status

**Result: stopped at the pretraining safety gate. No contextual SFT or DoRA update
was run.**

The first leakage-free 64-token pilot evaluated the pinned
`Qwen/Qwen3-30B-A3B` revision declared in
`experiments/contextual_dora/models.json`. It compared the unchanged base model with
the same model after adding 64 tokens and initializing each new input/output row to
the mean of its original subtoken rows. This was the predeclared initialization
safety check before contextual embedding plus DoRA training.

- Execution date: 2026-12-02
- Source Git commit: `8a9442a`
- Slurm job: `15918` (`glossaryrag-context-dora`)
- GPU: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 97,887 MiB
- Elapsed time: 2:52:56
- Maximum resident memory reported by Slurm: 60,851 MiB
- Exit: code 1 from the intentional pretraining gate
- Raw predictions and runtime artifacts: ignored local
  `results/contextual-dora/runs/qwen3-30b-a3b/contextual-dora-tier64-15918/`

The exact submission shape was:

```bash
sbatch --export=ALL,PROJECT_DIR="$PWD",MODEL_KEY=qwen3-30b-a3b \
  experiments/slurm/run_contextual_dora_pilot.sbatch
```

## Data and comparison boundary

The token tier and contextual SFT inputs were built only from the public TICO-19
`dev` split as documented in `reports/contextual-dora-preflight.md`. Evaluation used
the existing fixed pilot limits and deterministic decoding:

- 100 records each for medical en-ru, en-es-LA, and en-zh;
- 100 records each for IT en-de, en-es, and en-ru;
- 2 records each for finance en-zh and zh-en;
- the same records in `no_term` and `proper` prompt modes;
- 1,208 predictions per model variant.

Candidate selection did not use these evaluation results. The 3,298-token legacy
inventory remained audit-only, and no evaluation-derived token was introduced into
training data.

## Pretraining gate result

The gate was declared before execution. For every study under the `proper` glossary
condition, expansion alone could lose at most 10 percentage points of terminology
success and 3 chrF from the base model.

| Study | Base term success | Expanded term success | Delta | Base chrF | Expanded chrF | Delta |
|---|---:|---:|---:|---:|---:|---:|
| Medical en-ru | 74.31% | 58.33% | **-15.97 pp** | 55.49 | 54.00 | -1.49 |
| Medical en-es-LA | 97.92% | 75.69% | **-22.22 pp** | 72.97 | 72.09 | -0.89 |
| Medical en-zh | 74.31% | 69.44% | -4.86 pp | 41.00 | 39.83 | -1.17 |
| IT en-de | 86.92% | 86.92% | 0.00 pp | 70.98 | 70.98 | 0.00 |
| IT en-es | 79.25% | 79.25% | 0.00 pp | 70.95 | 70.95 | 0.00 |
| IT en-ru | 64.71% | 64.71% | 0.00 pp | 63.56 | 63.56 | 0.00 |
| Finance en-zh | 90.36% | 90.36% | 0.00 pp | 48.14 | 48.14 | 0.00 |
| Finance zh-en | 87.76% | 87.76% | 0.00 pp | 74.34 | 74.34 | 0.00 |

The medical en-ru and en-es-LA terminology deltas exceeded the declared limit, so
`pretrain-gate.json` recorded `passed=false`. The chrF limit was not exceeded. The
script stopped before creating any trainable adapter, as designed.

The no-glossary medical comparisons also changed after expansion:

| Study | Base term success | Expanded term success | Delta | Base chrF | Expanded chrF | Delta |
|---|---:|---:|---:|---:|---:|---:|
| Medical en-ru | 43.06% | 38.19% | -4.86 pp | 56.03 | 55.21 | -0.82 |
| Medical en-es-LA | 87.50% | 76.39% | -11.11 pp | 74.51 | 73.20 | -1.31 |
| Medical en-zh | 49.31% | 45.14% | -4.17 pp | 40.06 | 38.32 | -1.74 |

## Interpretation

The result supports the handoff concern that mean-of-subtokens initialization is not
by itself a safe replacement for a sequence of already trained subtokens. In the raw
paired predictions, expansion changed 81 of 200 medical en-ru outputs and 84 of 200
medical en-es-LA outputs. Under `proper`, 19 en-ru records and 24 en-es-LA records
lost at least one exact terminology match, while only 3 en-ru records and no
en-es-LA records improved. Inspection showed partial-term generations in several of
the degraded records; this is aggregate diagnostic evidence, not a new token-selection
signal.

The unchanged IT and finance outputs are not evidence of broad safety or improvement:
the 64-token tier was derived from TICO medical contexts, so those evaluation prompts
did not exercise the same added strings. The finance sample is also only two records
per direction.

## Decision and next boundary

- Do not bypass or relax the recorded gate after observing the test result.
- Do not run contextual training, Gemma 4, or a larger tier from this failed 64-token
  configuration.
- Keep the failed run and previous embedding-only pilot unchanged.
- Any follow-up must be a separately declared validation-only diagnostic of token
  boundaries, tier size, and initialization risk. It must not select tokens or tune
  thresholds against these test predictions.
- With only 116 eligible Qwen candidates and 106 eligible Gemma 4 candidates, the
  128/256/512 tiers remain blocked independently of this quality failure.

This run therefore provides a valid negative initialization result, not a trained
model-quality result.
