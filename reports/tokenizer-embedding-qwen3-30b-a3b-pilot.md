# Tokenizer expansion and embedding-only adaptation: Pilot evaluation (Qwen3-30B-A3B)

This experiment compares the same base model and source records under three variants:

- `base`: the unmodified tokenizer and model.
- `expanded_init`: glossary strings are added as tokens and initialized from the mean
  of their original subtoken embeddings; no gradient update is applied.
- `expanded_trained`: the same expanded tokenizer after causal-LM training updates only
  the newly added input/output embedding rows.

Reference translations are evaluation-only. Training uses public glossary pairs, not
benchmark reference sentences. All comparisons are paired by source record.

## Runtime and adaptation

- Model: `Qwen/Qwen3-30B-A3B`
- Revision: `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`
- Base parameters: 30,532,122,624
- Model embedding rows (base/adapted): 151,936 / 154,967
- Added tokens: 3298
- Training pairs: 2339
- Processed examples: 7017
- Training epochs: 3
- Optimizer: SGD without momentum or weight decay
- Learning rate: 0.03
- Gradient accumulation: 4
- Maximum training length: 96 tokens
- Mean trained-row L2 change (input/output): 0.015556 / 0.019752
- Maximum sampled pre-existing-row change (input/output): 0.0 / 0.0
- GPU: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
- Peak allocated GPU memory: 58.78 GiB
- Training duration: 18289.1s
- PyTorch / Transformers / CUDA: 2.9.1 / 4.57.3 / 12.8
- Slurm training job: 15884
- Evaluation subset: `pilot_limit`
- Evaluation seed: 17
- Maximum context: 32768 tokens
- Decoding: greedy (`do_sample=False`) with Qwen thinking disabled
- Bootstrap samples: 1000

## Findings

- The unmodified tokenizer with the correct prompt-time glossary remained the strongest
  terminology condition in all eight pilot studies.
- Mean-of-subtokens tokenizer expansion without training was harmful in this setup. At
  fixed `proper` prompting, terminology success fell by **21.3 to 74.1 percentage
  points** versus `base`; every paired 95% interval was below zero.
- Three epochs of new-row-only training learned the synthetic glossary continuation
  task and produced some local recovery over `expanded_init`, but it did not close the
  gap to `base`. Under fixed `proper` prompting, `expanded_trained` still trailed base
  terminology success by **21.1 to 73.1 percentage points** in every study.
- Prompt-time glossary retrieval still raised terminology success for
  `expanded_trained` in six of eight studies, by **+5.5 to +18.5 points**. The two
  exceptions were medical English-to-Russian and English-to-Latin-American-Spanish.
- These results do **not** support adding this raw-token/decomposition-mean adaptation
  recipe to the package core. They indicate that a useful production adaptation would
  need a stronger contextual training objective and separate validation; prompt-time
  glossary guidance remains the supported default.

## Scores

Corpus BLEU/chrF are shown with terminology success and mean generation latency.

| Study | Variant | Mode | Records | BLEU | chrF | Term success | Mean latency |
|---|---|---|---:|---:|---:|---:|---:|
| Medical en-ru | base | no_term | 100 | 27.37 | 55.54 | 41.0% | 4.788s |
| Medical en-ru | base | proper | 100 | 27.67 | 55.29 | 72.9% | 4.745s |
| Medical en-ru | expanded_init | no_term | 100 | 24.44 | 51.46 | 20.8% | 4.528s |
| Medical en-ru | expanded_init | proper | 100 | 23.90 | 50.39 | 22.9% | 4.478s |
| Medical en-ru | expanded_trained | no_term | 100 | 24.96 | 52.11 | 25.0% | 4.502s |
| Medical en-ru | expanded_trained | proper | 100 | 24.19 | 51.06 | 22.2% | 4.487s |
| Medical en-es-LA | base | no_term | 100 | 53.02 | 74.89 | 87.5% | 4.161s |
| Medical en-es-LA | base | proper | 100 | 51.61 | 73.25 | 97.9% | 4.191s |
| Medical en-es-LA | expanded_init | no_term | 100 | 45.27 | 68.28 | 41.0% | 3.969s |
| Medical en-es-LA | expanded_init | proper | 100 | 43.59 | 65.79 | 29.9% | 3.954s |
| Medical en-es-LA | expanded_trained | no_term | 100 | 45.80 | 68.49 | 41.0% | 3.939s |
| Medical en-es-LA | expanded_trained | proper | 100 | 44.71 | 66.85 | 29.2% | 3.907s |
| Medical en-zh | base | no_term | 100 | 44.72 | 40.39 | 49.3% | 2.893s |
| Medical en-zh | base | proper | 100 | 43.27 | 41.05 | 75.7% | 3.044s |
| Medical en-zh | expanded_init | no_term | 100 | 42.39 | 35.51 | 38.2% | 2.833s |
| Medical en-zh | expanded_init | proper | 100 | 42.41 | 35.18 | 50.0% | 2.857s |
| Medical en-zh | expanded_trained | no_term | 100 | 42.13 | 35.57 | 37.5% | 2.821s |
| Medical en-zh | expanded_trained | proper | 100 | 43.54 | 36.46 | 51.4% | 2.836s |
| IT en-de | base | no_term | 100 | 38.05 | 66.53 | 32.7% | 3.740s |
| IT en-de | base | proper | 100 | 44.51 | 71.18 | 87.9% | 3.702s |
| IT en-de | base | random | 100 | 42.89 | 69.20 | 40.2% | 3.721s |
| IT en-de | expanded_init | no_term | 100 | 36.45 | 64.53 | 29.9% | 3.666s |
| IT en-de | expanded_init | proper | 100 | 37.86 | 64.64 | 44.9% | 3.575s |
| IT en-de | expanded_init | random | 100 | 40.55 | 67.14 | 35.5% | 3.631s |
| IT en-de | expanded_trained | no_term | 100 | 36.26 | 64.04 | 28.0% | 3.678s |
| IT en-de | expanded_trained | proper | 100 | 39.76 | 65.50 | 46.7% | 3.620s |
| IT en-de | expanded_trained | random | 100 | 40.52 | 66.94 | 33.6% | 3.672s |
| IT en-es | base | no_term | 100 | 43.57 | 66.44 | 38.7% | 3.182s |
| IT en-es | base | proper | 100 | 49.56 | 71.34 | 81.1% | 3.210s |
| IT en-es | base | random | 100 | 47.58 | 69.86 | 43.4% | 3.201s |
| IT en-es | expanded_init | no_term | 100 | 42.00 | 65.02 | 34.9% | 3.161s |
| IT en-es | expanded_init | proper | 100 | 44.54 | 66.61 | 44.3% | 3.161s |
| IT en-es | expanded_init | random | 100 | 45.49 | 67.95 | 38.7% | 3.164s |
| IT en-es | expanded_trained | no_term | 100 | 41.25 | 64.61 | 33.0% | 3.180s |
| IT en-es | expanded_trained | proper | 100 | 44.16 | 66.73 | 45.3% | 3.153s |
| IT en-es | expanded_trained | random | 100 | 45.08 | 67.78 | 37.7% | 3.162s |
| IT en-ru | base | no_term | 100 | 30.65 | 60.07 | 23.5% | 3.858s |
| IT en-ru | base | proper | 100 | 33.75 | 62.76 | 65.7% | 3.876s |
| IT en-ru | base | random | 100 | 32.33 | 62.63 | 23.5% | 3.880s |
| IT en-ru | expanded_init | no_term | 100 | 29.48 | 58.47 | 21.6% | 3.783s |
| IT en-ru | expanded_init | proper | 100 | 30.90 | 59.53 | 31.4% | 3.800s |
| IT en-ru | expanded_init | random | 100 | 31.80 | 60.98 | 21.6% | 3.797s |
| IT en-ru | expanded_trained | no_term | 100 | 29.08 | 57.89 | 21.6% | 3.761s |
| IT en-ru | expanded_trained | proper | 100 | 30.43 | 59.12 | 31.4% | 3.786s |
| IT en-ru | expanded_trained | random | 100 | 31.80 | 61.42 | 22.5% | 3.793s |
| Finance en-zh | base | no_term | 2 | 41.51 | 37.93 | 33.1% | 177.428s |
| Finance en-zh | base | proper | 2 | 53.70 | 48.08 | 90.4% | 179.950s |
| Finance en-zh | base | random | 2 | 48.90 | 44.07 | 41.0% | 178.504s |
| Finance en-zh | expanded_init | no_term | 2 | 35.11 | 34.10 | 20.5% | 164.477s |
| Finance en-zh | expanded_init | proper | 2 | 35.14 | 34.13 | 21.7% | 167.829s |
| Finance en-zh | expanded_init | random | 2 | 37.88 | 36.33 | 20.5% | 162.928s |
| Finance en-zh | expanded_trained | no_term | 2 | 34.67 | 33.81 | 19.9% | 163.892s |
| Finance en-zh | expanded_trained | proper | 2 | 35.05 | 34.00 | 27.1% | 163.821s |
| Finance en-zh | expanded_trained | random | 2 | 38.21 | 36.42 | 21.7% | 164.525s |
| Finance zh-en | base | no_term | 2 | 32.19 | 71.89 | 52.4% | 166.053s |
| Finance zh-en | base | proper | 2 | 37.75 | 74.25 | 88.4% | 163.754s |
| Finance zh-en | base | random | 2 | 33.95 | 72.93 | 53.7% | 166.597s |
| Finance zh-en | expanded_init | no_term | 2 | 25.90 | 64.54 | 14.3% | 150.919s |
| Finance zh-en | expanded_init | proper | 2 | 25.00 | 65.46 | 18.4% | 156.218s |
| Finance zh-en | expanded_init | random | 2 | 27.60 | 65.51 | 19.7% | 150.486s |
| Finance zh-en | expanded_trained | no_term | 2 | 25.31 | 64.96 | 15.0% | 150.884s |
| Finance zh-en | expanded_trained | proper | 2 | 26.10 | 65.31 | 19.7% | 154.222s |
| Finance zh-en | expanded_trained | random | 2 | 27.89 | 65.26 | 21.8% | 149.279s |

## Correct-glossary effect within each variant

Values are paired mean per-record deltas with 95% bootstrap confidence intervals.

| Study | Variant | BLEU delta | chrF delta | Term-success delta |
|---|---|---:|---:|---:|
| Medical en-ru | base | -0.59 [-3.96, +2.75] | -3.20 [-6.63, +0.10] | +40.00%p [+30.58, +49.59] |
| Medical en-ru | expanded_init | +0.02 [-2.41, +2.37] | -1.29 [-3.85, +1.25] | +5.10%p [-2.49, +13.33] |
| Medical en-ru | expanded_trained | -1.26 [-3.84, +1.46] | -2.34 [-5.55, +0.74] | -0.40%p [-7.20, +6.33] |
| Medical en-es-LA | base | -2.18 [-4.86, +0.28] | -2.70 [-4.77, -0.88] | +10.34%p [+5.48, +15.87] |
| Medical en-es-LA | expanded_init | -3.46 [-5.47, -1.48] | -4.72 [-7.25, -2.32] | -7.85%p [-16.60, +2.41] |
| Medical en-es-LA | expanded_trained | -1.13 [-4.21, +2.66] | -3.25 [-5.88, -0.72] | -10.20%p [-18.33, -1.63] |
| Medical en-zh | base | +0.55 [-1.61, +3.05] | +2.48 [+0.24, +5.14] | +27.34%p [+19.61, +35.63] |
| Medical en-zh | expanded_init | +0.80 [-1.30, +2.83] | +1.40 [-0.67, +3.60] | +14.69%p [+8.00, +22.00] |
| Medical en-zh | expanded_trained | +1.93 [-0.36, +4.02] | +2.16 [-0.10, +4.28] | +15.06%p [+8.56, +22.03] |
| IT en-de | base | +7.86 [+5.20, +10.67] | +6.19 [+4.21, +8.32] | +56.00%p [+46.00, +65.00] |
| IT en-de | expanded_init | +1.82 [-0.46, +4.44] | +1.04 [-0.77, +2.96] | +16.00%p [+8.50, +23.50] |
| IT en-de | expanded_trained | +4.09 [+1.51, +7.11] | +2.40 [+0.57, +4.27] | +18.50%p [+10.00, +26.51] |
| IT en-es | base | +8.42 [+4.69, +12.33] | +6.44 [+3.99, +9.04] | +41.50%p [+32.00, +51.50] |
| IT en-es | expanded_init | +2.49 [+0.05, +5.07] | +1.47 [-0.30, +3.36] | +9.50%p [+1.50, +17.50] |
| IT en-es | expanded_trained | +2.43 [-0.21, +5.12] | +1.95 [+0.13, +3.82] | +12.50%p [+5.50, +20.50] |
| IT en-ru | base | +3.47 [+0.51, +6.69] | +4.13 [+1.94, +6.51] | +41.50%p [+32.00, +51.00] |
| IT en-ru | expanded_init | +0.79 [-1.88, +3.57] | +0.12 [-2.01, +2.12] | +9.00%p [+3.00, +16.00] |
| IT en-ru | expanded_trained | +0.79 [-1.20, +2.89] | +0.43 [-1.46, +2.17] | +9.00%p [+2.00, +16.00] |
| Finance en-zh | base | +13.60 [+11.03, +16.17] | +11.80 [+8.89, +14.70] | +57.21%p [+57.14, +57.28] |
| Finance en-zh | expanded_init | -0.23 [-0.73, +0.27] | -0.40 [-1.15, +0.35] | +1.59%p [+0.00, +3.17] |
| Finance en-zh | expanded_trained | +0.04 [-0.59, +0.66] | -0.14 [-0.73, +0.45] | +7.67%p [+5.83, +9.52] |
| Finance zh-en | base | +5.87 [+5.51, +6.23] | +2.68 [+2.16, +3.20] | +35.95%p [+35.71, +36.19] |
| Finance zh-en | expanded_init | -0.43 [-1.22, +0.37] | +1.07 [+0.79, +1.34] | +3.57%p [+2.38, +4.76] |
| Finance zh-en | expanded_trained | +0.83 [+0.77, +0.90] | +0.65 [+0.19, +1.10] | +5.48%p [+3.81, +7.14] |

## Model-adaptation effect at fixed prompting mode

These comparisons keep the source record and glossary prompting mode fixed.

| Study | Mode | Variant comparison | BLEU delta | chrF delta | Term-success delta |
|---|---|---|---:|---:|---:|
| Medical en-ru | no_term | base->expanded_init | -3.91 [-7.03, -1.06] | -6.29 [-9.37, -3.45] | -17.87%p [-25.58, -10.37] |
| Medical en-ru | no_term | expanded_init->expanded_trained | +1.49 [+0.00, +3.34] | +1.85 [+0.26, +3.57] | +4.20%p [+1.20, +8.60] |
| Medical en-ru | no_term | base->expanded_trained | -2.42 [-5.83, +0.95] | -4.44 [-7.45, -1.45] | -13.67%p [-21.34, -6.50] |
| Medical en-ru | proper | base->expanded_init | -3.31 [-4.97, -1.55] | -4.38 [-6.49, -2.14] | -52.77%p [-62.15, -43.32] |
| Medical en-ru | proper | expanded_init->expanded_trained | +0.21 [-1.24, +1.49] | +0.80 [-0.63, +2.33] | -1.30%p [-5.80, +3.20] |
| Medical en-ru | proper | base->expanded_trained | -3.10 [-5.22, -0.93] | -3.59 [-6.07, -0.80] | -54.07%p [-63.08, -44.82] |
| Medical en-es-LA | no_term | base->expanded_init | -6.06 [-9.23, -3.30] | -6.85 [-8.88, -4.92] | -46.82%p [-56.33, -38.76] |
| Medical en-es-LA | no_term | expanded_init->expanded_trained | +0.17 [-1.08, +1.48] | +0.03 [-0.64, +0.74] | +0.50%p [-3.92, +5.42] |
| Medical en-es-LA | no_term | base->expanded_trained | -5.89 [-9.23, -3.06] | -6.82 [-8.94, -4.70] | -46.32%p [-56.22, -36.90] |
| Medical en-es-LA | proper | base->expanded_init | -7.33 [-9.98, -4.53] | -8.87 [-11.52, -6.14] | -65.01%p [-73.63, -55.97] |
| Medical en-es-LA | proper | expanded_init->expanded_trained | +2.50 [+0.51, +5.21] | +1.50 [+0.27, +3.01] | -1.86%p [-6.38, +2.15] |
| Medical en-es-LA | proper | base->expanded_trained | -4.83 [-8.05, -1.08] | -7.37 [-10.03, -4.70] | -66.86%p [-75.80, -57.92] |
| Medical en-zh | no_term | base->expanded_init | -2.49 [-4.53, -0.53] | -3.86 [-5.82, -2.05] | -8.64%p [-15.50, -2.43] |
| Medical en-zh | no_term | expanded_init->expanded_trained | -0.24 [-1.04, +0.37] | +0.03 [-0.36, +0.40] | -0.17%p [-3.17, +2.67] |
| Medical en-zh | no_term | base->expanded_trained | -2.73 [-4.90, -0.73] | -3.83 [-5.83, -2.00] | -8.81%p [-15.76, -2.62] |
| Medical en-zh | proper | base->expanded_init | -2.24 [-5.10, +0.22] | -4.93 [-7.97, -2.23] | -21.29%p [-29.55, -13.37] |
| Medical en-zh | proper | expanded_init->expanded_trained | +0.89 [-0.21, +2.21] | +0.79 [-0.14, +1.75] | +0.20%p [-2.63, +2.53] |
| Medical en-zh | proper | base->expanded_trained | -1.35 [-4.00, +1.00] | -4.14 [-6.88, -1.64] | -21.09%p [-29.50, -13.10] |
| IT en-de | no_term | base->expanded_init | -2.06 [-3.65, -0.42] | -2.14 [-3.24, -1.12] | -3.00%p [-7.00, +1.00] |
| IT en-de | no_term | expanded_init->expanded_trained | +0.17 [-1.23, +1.58] | -0.24 [-1.14, +0.61] | -1.50%p [-5.00, +1.50] |
| IT en-de | no_term | base->expanded_trained | -1.89 [-3.57, -0.20] | -2.39 [-3.51, -1.22] | -4.50%p [-8.50, -1.00] |
| IT en-de | proper | base->expanded_init | -8.10 [-11.13, -5.17] | -7.29 [-9.59, -5.21] | -43.00%p [-52.00, -33.99] |
| IT en-de | proper | expanded_init->expanded_trained | +2.45 [+0.85, +4.60] | +1.11 [+0.21, +2.14] | +1.00%p [-3.50, +5.50] |
| IT en-de | proper | base->expanded_trained | -5.66 [-8.96, -2.42] | -6.18 [-8.66, -4.01] | -42.00%p [-51.00, -32.99] |
| IT en-es | no_term | base->expanded_init | -1.41 [-3.49, +0.44] | -1.24 [-2.69, +0.18] | -3.50%p [-8.00, +0.50] |
| IT en-es | no_term | expanded_init->expanded_trained | -0.66 [-1.81, +0.27] | -0.47 [-1.44, +0.40] | -2.00%p [-5.00, +0.00] |
| IT en-es | no_term | base->expanded_trained | -2.07 [-4.03, -0.14] | -1.71 [-3.06, -0.44] | -5.50%p [-10.50, -1.00] |
| IT en-es | proper | base->expanded_init | -7.34 [-11.11, -3.93] | -6.21 [-8.91, -3.91] | -35.50%p [-45.00, -26.50] |
| IT en-es | proper | expanded_init->expanded_trained | -0.72 [-1.79, +0.25] | +0.01 [-0.77, +0.78] | +1.00%p [-3.00, +5.00] |
| IT en-es | proper | base->expanded_trained | -8.06 [-11.87, -4.68] | -6.20 [-8.79, -4.08] | -34.50%p [-43.50, -25.50] |
| IT en-ru | no_term | base->expanded_init | -0.49 [-2.63, +1.68] | -0.53 [-2.17, +1.31] | -1.50%p [-5.00, +2.00] |
| IT en-ru | no_term | expanded_init->expanded_trained | -0.56 [-2.98, +1.51] | -0.98 [-2.67, +0.43] | +0.00%p [-3.00, +3.00] |
| IT en-ru | no_term | base->expanded_trained | -1.04 [-2.51, +0.57] | -1.51 [-3.21, +0.37] | -1.50%p [-4.00, +0.00] |
| IT en-ru | proper | base->expanded_init | -3.17 [-6.43, +0.15] | -4.54 [-7.52, -1.89] | -34.00%p [-43.00, -25.00] |
| IT en-ru | proper | expanded_init->expanded_trained | -0.55 [-1.71, +0.35] | -0.67 [-1.99, +0.33] | +0.00%p [+0.00, +0.00] |
| IT en-ru | proper | base->expanded_trained | -3.72 [-6.99, -0.71] | -5.21 [-7.99, -2.87] | -34.00%p [-43.00, -25.00] |
| Finance en-zh | no_term | base->expanded_init | -7.46 [-9.40, -5.52] | -4.44 [-5.52, -3.36] | -13.89%p [-19.05, -8.74] |
| Finance en-zh | no_term | expanded_init->expanded_trained | -0.57 [-0.82, -0.32] | -0.50 [-0.87, -0.14] | -0.79%p [-1.59, +0.00] |
| Finance en-zh | no_term | base->expanded_trained | -8.04 [-10.23, -5.85] | -4.94 [-6.38, -3.50] | -14.69%p [-20.63, -8.74] |
| Finance en-zh | proper | base->expanded_init | -21.30 [-26.31, -16.29] | -16.64 [-21.37, -11.90] | -69.52%p [-73.02, -66.02] |
| Finance en-zh | proper | expanded_init->expanded_trained | -0.31 [-0.68, +0.07] | -0.24 [-0.44, -0.03] | +5.29%p [+4.76, +5.83] |
| Finance en-zh | proper | base->expanded_trained | -21.60 [-26.99, -16.21] | -16.87 [-21.82, -11.93] | -64.22%p [-68.25, -60.19] |
| Finance zh-en | no_term | base->expanded_init | -8.80 [-12.84, -4.75] | -10.01 [-14.25, -5.77] | -41.67%p [-50.00, -33.33] |
| Finance zh-en | no_term | expanded_init->expanded_trained | -1.44 [-2.72, -0.17] | -0.65 [-2.31, +1.00] | -0.95%p [-4.76, +2.86] |
| Finance zh-en | no_term | base->expanded_trained | -10.24 [-15.56, -4.92] | -10.66 [-16.56, -4.77] | -42.62%p [-54.76, -30.48] |
| Finance zh-en | proper | base->expanded_init | -15.09 [-18.70, -11.48] | -11.62 [-16.10, -7.13] | -74.05%p [-83.33, -64.76] |
| Finance zh-en | proper | expanded_init->expanded_trained | -0.19 [-2.19, +1.82] | -1.07 [-2.55, +0.40] | +0.95%p [+0.00, +1.90] |
| Finance zh-en | proper | base->expanded_trained | -15.28 [-20.89, -9.66] | -12.69 [-18.65, -6.73] | -73.10%p [-83.33, -62.86] |

## Limitations

- This is a deterministic subset pilot, not the full public benchmark; each
  finance direction has only two documents.
- The evaluated glossary pairs are intentionally seen during adaptation, so this
  does not test unseen-term generalization.
- Training uses isolated synthetic glossary-mapping continuations without source
  sentence context or benchmark reference translations.
- One pre-declared optimizer/configuration is evaluated without a hyperparameter
  sweep. A negative result applies to this recipe, not every tokenizer or
  embedding-adaptation method.

## Reproducibility hashes

- Study configuration SHA-256: `e08710978c03f242b54460a51eb94554015115ffd63292d699b05fd9165b33c2`
- Selected training pairs SHA-256: `d1af07b59b91d8c2c00cc0bbefc425d7d55fc003f38529b0eef16e6d833e4b23`
- Saved embedding rows SHA-256: `6d4037d9d56b3cdf3f10297645694d84b4a45837e89196557e84942b346492b5`

| Prepared public source | SHA-256 |
|---|---|
| `data/processed/tico19-en-ru-500.jsonl` | `f51d78e4457308ec9614aba0dee419e02855013d8cd43f7b4b74f91e309f836f` |
| `data/processed/tico19-en-es-la-500.jsonl` | `577d2acf5c08c82bd89e8c3fd3631dacffe66f65414db24659e841a280faf3db` |
| `data/processed/tico19-en-zh-500.jsonl` | `741830bc25f41cab462871956671978c476aa6c8ff1fd3399c3f9cfeca6bdf67` |
| `data/processed/wmt25-it-en-de-500.jsonl` | `c46242f85e0387389d1c8a8fb1ff5fbc27679ef566115f53a2e0ae7bd95d3fdb` |
| `data/processed/wmt25-it-en-es-500.jsonl` | `4212ff2608ce0f22e73aecf0e1d1ee7bf5abcb27a70efa08efdb3b22860f2c22` |
| `data/processed/wmt25-it-en-ru-500.jsonl` | `8c6ac382278c63ed6dde5c03e14f515b75eb77ae23958ab19efabcc580bb5d8d` |
| `data/processed/wmt25-finance-en-zh-10.jsonl` | `0664000e5b88bfd0829ddda5161de9dbdebb89fe8b3261b216713c22dd922d3c` |
| `data/processed/wmt25-finance-zh-en-10.jsonl` | `3caa48549c3ca0394bbfd76f469264316cfc83ec036a882f102983ad0b78651e` |

## Interpretation boundary

This is a separate weight-adaptation experiment, not evidence for the package's
weight-free core method. The report must be labeled toy or pilot unless every
committed public benchmark record is evaluated. Glossary terms are intentionally
seen during embedding training; reference translations are not.
