# Tokenizer expansion and embedding-only adaptation experiment

> Before designing a separate contextual successor experiment, read the Korean technical handoff:
> [`REFERENCE_METHOD_HANDOFF.md`](REFERENCE_METHOD_HANDOFF.md). It documents the
> previous contextual SFT + trainable embeddings + attention DoRA method, explains why
> the present embedding-only pilot is not equivalent, and defines staged validation
> gates for a Qwen3 implementation. Preserve this embedding-only pilot and its negative
> report as an unchanged baseline.

This experiment is deliberately separate from the package's weight-free glossary RAG
core. It measures whether adding glossary strings to a model tokenizer and updating
only their new input/output embedding rows changes translation and glossary adherence.

## Experimental controls

The same base model, revision, source records, prompts, and greedy decoding are used for
three model variants:

1. `base`: unchanged model and tokenizer.
2. `expanded_init`: fragmented glossary strings are added as raw tokens. Each new row
   is initialized as the mean of the string's original subtoken rows.
3. `expanded_trained`: the initialized rows are trained with a causal-language-model
   objective that predicts the complete preferred target term from the source term and
   language/domain metadata, while every pre-existing model row and transformer
   parameter is frozen.

Every model variant is evaluated in `no_term` and `proper` modes. WMT25 studies also
retain the upstream `random` terminology control. This separates tokenizer expansion,
embedding training, and prompt-time glossary retrieval as far as this intervention
allows.

## Data boundary

Training uses only glossary pairs that the existing exact retriever finds in the
public benchmark source records. It does **not** use benchmark reference translations.
The term pair is serialized as reference data with source language, target language,
and domain. Benchmark references remain evaluation-only.

The experiment intentionally adapts to the evaluated public termbase. It therefore
tests organization-glossary adaptation, not unseen-term generalization. Raw benchmark
text, predictions, learned rows, and model caches remain in ignored result or node-local
paths. Only aggregate reports and reproducibility metadata may be committed.

## Models and hardware

- Pipeline check: `Qwen/Qwen3-0.6B` at revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Large single-GPU pilot: `Qwen/Qwen3-30B-A3B`, a 30.5B-parameter MoE model with
  3.3B activated parameters, at revision
  `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`.
- Hardware: one Slurm-allocated NVIDIA RTX PRO 6000 Blackwell Max-Q GPU (96 GB).

Both models and the project code use Apache-2.0-compatible public artifacts. Exact
model revisions must be passed through `MODEL_REVISION`; `main` is not accepted as
reproducibility metadata.

## Environment

The core package keeps its zero-dependency boundary. GPU-only experiment dependencies
are installed in a separate ignored environment:

```bash
uv venv .gpu-venv --python 3.12
uv pip install --python .gpu-venv/bin/python \
  -r experiments/tokenizer_embedding/requirements.txt
uv pip install --python .gpu-venv/bin/python -e '.[eval]'
```

## Execution

Run through Slurm only:

```bash
MODEL_REVISION=c1899de289a04d12100db370d81485cdf75e47ca \
PROJECT_DIR="$PWD" \
sbatch experiments/slurm/run_tokenizer_embedding_toy.sbatch

MODEL_REVISION=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 \
PROJECT_DIR="$PWD" \
sbatch experiments/slurm/run_tokenizer_embedding_large.sbatch
```

The large job trains on all matched public glossary pairs but evaluates a deterministic
pilot subset: 100 records per sentence-level direction and two documents per finance
direction. It uses three pre-declared training epochs by default; override `EPOCHS` only
for a separately labeled run, not after inspecting evaluation scores. The pilot must
not be described as a replacement for the committed full Qwen3-8B benchmark. A full
30B run requires changing `--limit-key pilot_limit` to `full` without altering prompts,
modes, model revision, or decoding.

The committed aggregate result is
[`reports/tokenizer-embedding-qwen3-30b-a3b-pilot.md`](../../reports/tokenizer-embedding-qwen3-30b-a3b-pilot.md).
Raw predictions and learned embedding rows remain ignored.
