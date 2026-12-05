# Scaled contextual embedding + DoRA tier-64 pilot

## Status

- Qwen3-30B-A3B completed training and validation under Slurm job `15933`.
- The Qwen run passed tokenizer, initialization, trainable-scope, and embedding-row
  invariants, but failed the predeclared post-training validation quality gate.
- Gemma 4 completed its separate base/expanded-initialization validation under Slurm
  job `15947`, but failed the predeclared initialization diagnostic before training.
- Neither model opened the fixed TICO/WMT test set. No Qwen tokenizer or adapter was
  shared with Gemma.

This report is an experiment record, not a claim that contextual token training is a
release-ready improvement.

## Inputs

The scaled pilot uses the public UN Parallel Corpus and UN Thesaurus preparation
recorded in `experiments/contextual_dora/public_sources.json` and
`experiments/contextual_dora/scaled_pilot_plan.json`.

- Training rows: 430,880
- Stage-1 contextual rows available: 302,774
- Stage-2 general replay rows available: 128,106
- Validation rows available: 4,500
- Pilot consumption: 50,000 contextual + 10,000 replay + 512 validation-loss rows
- Token tier: 64 model-specific tokens
- Model revision: `Qwen/Qwen3-30B-A3B@ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`
- Source commit: `0483ae6402a2b6c5c8bbba7f58403d4e5a6ac9fd`
- SFT SHA-256: `0761b69172a01fb17f8425e3090be2061c004ccda59caa801e1ba4a667fd5361`
- Tier SHA-256: `d661c49cbe77f771ec7fdde8a3d34de9befa98d76e17579d379e49bdcae81bed`

Raw predictions, adapters, and runtime manifests remain in the established ignored
result path:

```text
results/contextual-dora-scaled/runs/qwen3-30b-a3b/
  contextual-dora-scaled-tier64-15933/
```

## Training and automatic invariants

The run trained 13,975,552 parameters: new-token embedding deltas plus q/k/v/o DoRA.
It completed 3,125 stage-1 and 625 stage-2 optimizer steps in 96,984 seconds.

| Check | Result |
|---|---:|
| Tokenizer round-trip | pass |
| Mean-subtoken initialization | pass |
| Trainable parameter scope | pass |
| New-token embedding gradient present | pass |
| DoRA gradient present | pass |
| Pre-existing input embedding rows unchanged | pass |
| Pre-existing output embedding rows unchanged | pass |
| New-token embedding rows unchanged during stage 2 | pass |

Validation loss changed from 2.5309 before training to 0.6793 after stage 1 and
0.7303 after stage 2. The old input/output row hashes and the before/after stage-2
new-token embedding hashes match exactly.

## Document-disjoint UN validation

The table reports the `proper` glossary condition. Term success is the exact matched
term percentage; chrF is corpus chrF.

| Direction | Variant | Term success | chrF | BLEU |
|---|---|---:|---:|---:|
| en→ru | base | 89.47% | 59.26 | 28.93 |
| en→ru | expanded_init | 80.70% | 59.12 | 28.16 |
| en→ru | contextual_trained | 74.56% | 61.72 | 33.11 |
| en→zh | base | 98.55% | 43.61 | 49.18 |
| en→zh | expanded_init | 98.55% | 43.73 | 49.49 |
| en→zh | contextual_trained | 99.28% | 47.04 | 52.60 |
| en→es | base | 97.56% | 66.61 | 39.41 |
| en→es | expanded_init | 82.11% | 65.68 | 38.53 |
| en→es | contextual_trained | 93.50% | 69.01 | 44.69 |
| zh→en | base | 97.69% | 68.30 | 37.40 |
| zh→en | expanded_init | 91.54% | 67.67 | 36.93 |
| zh→en | contextual_trained | 92.31% | 69.95 | 43.91 |

Contextual training improved proper-condition chrF in all four directions. It also
recovered the expanded-initialization term regression for en→zh, en→es, and zh→en.
For en→ru, however, term success fell 14.91 percentage points below base and 6.14
points below `expanded_init`.

The declared post-training gate allowed at most a 10-point term-success drop from
base and required recovery over `expanded_init`. The en→ru result violated both
requirements, so the gate failed and fixed-test evaluation did not run. Thresholds
were not changed after observing the result.

## Gemma 4 initialization diagnostic

Gemma used its separately generated tier and SFT with the pinned model revision
`google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475`.
Slurm job `15947` evaluated the same 800 document-disjoint UN validation records in
both modes for `base` and `expanded_init` (1,600 generations total).

| Direction | Variant | Term success | chrF | BLEU |
|---|---|---:|---:|---:|
| en→ru | base | 91.23% | 54.89 | 16.52 |
| en→ru | expanded_init | 48.25% | 49.27 | 11.61 |
| en→zh | base | 99.29% | 23.88 | 12.07 |
| en→zh | expanded_init | 97.87% | 19.91 | 8.80 |
| en→es | base | 99.19% | 55.85 | 19.63 |
| en→es | expanded_init | 49.19% | 45.91 | 11.85 |
| zh→en | base | 99.21% | 60.23 | 21.56 |
| zh→en | expanded_init | 82.54% | 55.69 | 17.03 |

The initialization diagnostic allowed at most a 35-point terminology-success drop
and a 10-point chrF drop. The en→ru term result dropped 42.98 points and en→es
dropped 50.00 points, so the job stopped before any optimizer step. The threshold
was not relaxed and no `contextual_trained` or fixed-test prediction was generated.

This failure is localized to strings replaced by selected new-token IDs rather than
to a general generation crash. Every proper-prompt record whose matched-term count
regressed contained at least one target term from the Gemma tier: 48 en→ru records,
3 en→zh records, 60 en→es records, and 21 zh→en records. The raw outputs frequently
render those terms as shortened fragments, while unrelated surrounding translation
remains intelligible. This is consistent with a model-specific failure of an
untrained mean-subtoken vector to preserve the full phrase behavior; it is not
evidence of inadequate row count in the expanded contextual SFT, because training
was deliberately never entered.

Gemma reproducibility evidence:

- Tier SHA-256:
  `53590232331246e2c40e6be04291c4449b5a6b55b6d9170092a6bc7382488844`
- SFT manifest SHA-256:
  `ee5c8db91f0881bdf6e0f285e7456add599fecff171a2468550216303af9cad1`
- Base evaluation SHA-256:
  `50712c42e73b7344675000b0eacda1333f47ee2363a155647591132de397cbe2`
- Expanded-initialization evaluation SHA-256:
  `e39fe99dbef5adf34daba3060176e6e8e9c64d63b390fbb8c00ca5c87aa3e585`
- Initialization diagnostic SHA-256:
  `9cf507ddd485fcead723bc82bb891a9f2ce4ee0228609934f6afbea219fbc905`
- Slurm state: `FAILED`, exit code `1:0`, elapsed `06:45:44`; the declared
  initialization stop condition caused the non-zero exit after all base and
  expanded-initialization validation predictions were written.

## Reproducibility evidence

- Training run manifest SHA-256:
  `bd8b8991d03bb722222c49f5b27f54d8009469dd11ec2f9c18bf0902435d51c8`
- Validation summary SHA-256:
  `57bd53fdf4c85ad3f18a7a773d8973388d1214386a279f5be55814af27fe0609`
- Post-training gate SHA-256:
  `a4aa47029e417e9a47462406a1f0cb56212fc00eeec0b5a8f84645d57f65dd4a`
- Slurm state: `FAILED` with exit code `1:0`, intentionally caused by the failed
  quality gate after all validation predictions were written.

## Interpretation

The scaled data fixed the original lack-of-context problem enough to reduce held-out
translation loss and improve chrF, but it did not make Qwen glossary adherence
uniformly safe. Gemma then exposed an earlier model-specific failure: mean-subtoken
initialization of the selected tier was already too destructive to pass the declared
pretraining diagnostic. Together, the results show that increasing public contextual
data from the toy scale to 430,880 rows was necessary but not sufficient. The next
experiment must change the token-selection or initialization design under a newly
declared validation protocol; it must not reuse the fixed test set or retroactively
weaken either failed gate.
