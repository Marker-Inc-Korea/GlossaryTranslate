# Model-specific base-failure mining v2

## Status

**The hard-term mining stage completed for Qwen3-30B-A3B and Gemma 4 31B, but
neither model passed the predeclared data-sufficiency gate. No tokenizer expansion,
DoRA training, or fixed TICO/WMT evaluation was submitted.**

The completed frequency-selected pilot and the permissive v1 failure-mining input
remain unchanged. This v2 run uses only repeated model-specific base/no-term failures
to establish difficulty.

## Selection protocol

The public UN training data contains 2,085 scorable bilingual term pairs. The v2
protocol applies the following fixed funnel:

1. Require the pair in at least 30 distinct source documents as a data-coverage gate.
2. Reserve an exact 15% document sample for mining and never reuse it for adaptation.
3. Score one deterministic representative row in 5--10 mining documents per pair.
4. Select the pair only if at least 40% of the distinct-document base/no-term outputs
   omit the expected target that is present in the reference.

Frequency, document frequency, character length, and token savings do not rank or
select hard terms.

| Funnel stage | Count |
|---|---:|
| Scorable UN term pairs | 2,085 |
| At least 30 UN train documents | 333 |
| At least 5 mining documents | 300 |
| Pair-document probes per model | 2,702 |
| Unique inference rows per model | 2,554 |

## Model-specific results

| Model | Selected pairs | Train rows | Validation rows | Test rows | Train-ready pairs | Gate |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-30B-A3B | 69 | 8,390 | 1,016 | 1,676 | 38 | fail |
| Gemma 4 31B | 55 | 6,525 | 800 | 1,303 | 28 | fail |

The pair sets are not shared: 45 pairs overlap and the union contains 79 pairs.
Selected-pair omission rates range from 40% to 100%; the median is 75% for Qwen and
83.33% for Gemma.

| Direction | Qwen pairs | Gemma pairs |
|---|---:|---:|
| English to Russian | 12 | 9 |
| English to Simplified Chinese | 26 | 23 |
| English to Spanish | 9 | 7 |
| Simplified Chinese to English | 22 | 16 |

The derived rows are real parallel-sentence contexts containing the selected source
pair and its expected reference target. Qwen has 8,574 term annotations in 8,390
training rows (1.022 per row); Gemma has 6,614 in 6,525 rows (1.014 per row). Mining,
train, validation, and test document overlap is zero.

## Data gate and interpretation

Training required both at least 25,000 selected-context training rows and at least 32
train-ready pairs. A train-ready pair requires 50 training rows across 30 training
documents and at least five validation and five test documents.

Qwen passed the pair-count half of the gate with 38 train-ready pairs but reached only
33.56% of the required training rows. Gemma reached only 26.10% of the row target and
also had four fewer train-ready pairs than required. The threshold was not relaxed
after observing these results.

The next data step is therefore to add a separately licensed, document-grouped public
parallel source and collect only contexts containing the already selected
model-specific pairs. Frequency-only terms must not be added to fill the tier.

## Reproducibility

- Source commit: `13edb451cb9bd04ca3766b89c49203d965547969`
- Plan SHA-256: `d8db739f308d0ce8ccb45af3865a0ec10e1211c0edac61581831998ffbba815c`
- Input declaration SHA-256:
  `846922fc92e0e9491afd32d54dc533b36aa262a205d4e31b04af298ebc968d9e`
- Mining input SHA-256:
  `8c589c919c5109a56f6680f4c7f63dfeaef5fd2be805bab15bac3f68f5462740`
- UN contexts SHA-256:
  `9e8ed5deab27ae95b9f342f72d052dd4c0eca328e0d3ac58e1eab956613a25ce`
- Qwen jobs: prediction `16073`, finalize `16074`; elapsed 01:06:06; peak GPU
  allocation 57.67 GiB
- Gemma jobs: prediction `16075`, finalize `16076`; elapsed 01:26:16; peak GPU
  allocation 60.92 GiB
- Hardware: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
- Runtime: Python 3.12.13, PyTorch 2.9.1, Transformers 5.5.3, CUDA 12.8

Qwen hashes:

- predictions: `ae323ff4853fe4ab478acce6534eaa4c854ecb3394b345b920c8d8751a13898c`
- selected pairs: `6da656234e3dd5bec867665af30697bf2dedae096827c23e988de7a3735d2a7d`
- selection manifest: `89ea1a70c40f50bb552ad6138e9339bb855fe1b238115ffbbafebd4e75e3c36b`
- data manifest: `ecb03863f716fcd4739414e8d6a7c947ba0f75332e64fce7d9870f6577cf80ab`

Gemma hashes:

- predictions: `71aaceb9510e4c3cf47ad222bd3dc729a627cb5a6651ec6470f022ffed695f2f`
- selected pairs: `0f5082417ca7844ab3f28cc0f404162a5122d09d49af405c7c6d9917284d09be`
- selection manifest: `52f52d4e57ba21ecfde8178ee5def2f4409475ebd13db3f1515cb52a349b784f`
- data manifest: `5952dbb108f473173454bffcbe49e06f351c7ac26d7d8c82d4979ca59e28edc8`

Raw source, reference, term strings, predictions, selected pairs, and derived datasets
remain in ignored result paths and are not redistributed.
