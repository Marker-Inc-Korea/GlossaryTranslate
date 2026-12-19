# Contextual embedding + DoRA experiment

This is a separate successor to `experiments/tokenizer_embedding/`. It does not edit
or overwrite that embedding-only pilot. The package core remains weight-free.

## Safety boundary and current data status

The old Qwen pilot added 3,298 strings selected from benchmark records. Those strings
can be re-audited to explain the old run, but benchmark frequency or reference text
must not select training tokens. `candidate_analysis.py --evaluation-audit-only`
therefore marks every generated tier `eligible_for_training=false`, and
`build_sft.py` refuses to consume it.

The first leakage-free contextual source is the separate TICO-19 `dev` split. The
builder groups rows by a stable upstream document key, assigns whole documents to
train or validation, and stores only ignored local JSONL. The public repository does
not currently contain a separate IT or finance parallel training source. Those
domains remain blocked until a public, licensed, document-disjoint training source is
declared; WMT25 evaluation references are not training data.

Raw contextual JSONL, tier token strings, predictions, adapters, and model weights
stay under ignored `data/processed/` or `results/` paths.

## Model matrix

`models.json` pins two immutable public checkpoints:

- `Qwen/Qwen3-30B-A3B` (MoE)
- `google/gemma-4-31B-it` (30.7B dense Gemma 4)

Gemma 4 is loaded as a multimodal conditional-generation model but this experiment
uses text only. Model licenses remain separate from this repository's code license.

## CPU preparation

Prepare each TICO-19 dev direction. Repeat with the `es-LA` and `zh` paths declared in
`pilot_plan.json`.

```bash
source .venv/bin/activate
python -m experiments.contextual_dora.prepare_contexts \
  --archive data/raw/tico19/tico19-testset.zip \
  --terminology data/raw/tico19/terminologies/f_en-ru_RU.csv \
  --target-lang ru \
  --output data/processed/contextual-dora/tico19-dev-en-ru.jsonl \
  --manifest results/contextual-dora/context-manifests/tico19-dev-en-ru.json
```

Audit the exact old 3,298-token Qwen inventory without making it trainable:

```bash
python -m experiments.contextual_dora.candidate_analysis \
  --legacy-manifest results/tokenizer-embedding/tokenizer-embedding-30b-pilot-final-20261201-033928/adapter/manifest.json \
  --input data/processed/tico19-en-ru-500.jsonl \
  --input data/processed/tico19-en-es-la-500.jsonl \
  --input data/processed/tico19-en-zh-500.jsonl \
  --input data/processed/wmt25-it-en-de-500.jsonl \
  --input data/processed/wmt25-it-en-es-500.jsonl \
  --input data/processed/wmt25-it-en-ru-500.jsonl \
  --input data/processed/wmt25-finance-en-zh-10.jsonl \
  --input data/processed/wmt25-finance-zh-en-10.jsonl \
  --evaluation-audit-only \
  --output results/contextual-dora/legacy-audit-qwen3
```

For a training tier, **do not pass the legacy manifest**. Build the candidate universe
from the three prepared train files and the pinned model tokenizer. For Qwen:

```bash
python -m experiments.contextual_dora.candidate_analysis \
  --model Qwen/Qwen3-30B-A3B \
  --revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 \
  --input data/processed/contextual-dora/tico19-dev-en-ru.jsonl \
  --input data/processed/contextual-dora/tico19-dev-en-es-la.jsonl \
  --input data/processed/contextual-dora/tico19-dev-en-zh.jsonl \
  --output results/contextual-dora/candidates/qwen3-30b-a3b
```

For Gemma 4, substitute `google/gemma-4-31B-it`, its revision from `models.json`, and
the output directory `results/contextual-dora/candidates/gemma4-31b`. This recalculates
model-specific original subtoken IDs. Current preflight produces a complete 64 tier
for each model, but not a complete 128/256/512 tier.

Build SFT only from a training-eligible tier:

```bash
python -m experiments.contextual_dora.build_sft \
  --input data/processed/contextual-dora/tico19-dev-en-ru.jsonl \
  --input data/processed/contextual-dora/tico19-dev-en-es-la.jsonl \
  --input data/processed/contextual-dora/tico19-dev-en-zh.jsonl \
  --tier results/contextual-dora/candidates/qwen3-30b-a3b/tier-64.jsonl \
  --candidate-summary results/contextual-dora/candidates/qwen3-30b-a3b/candidate_summary.json \
  --evaluation-config experiments/tokenizer_embedding/studies.json \
  --output results/contextual-dora/sft/qwen3-30b-a3b/tier-64.jsonl \
  --manifest results/contextual-dora/sft/qwen3-30b-a3b/tier-64.manifest.json
```

## GPU gate

All model loading, preflight, training, and evaluation are run by
`experiments/slurm/run_contextual_dora_pilot.sbatch`. The script refuses a dirty
tracked tree, a non-Slurm CUDA process, incomplete 64-token/SFT inputs, or a GPU with
less than roughly 90 GiB. It trains exactly one epoch and evaluates the same records
and deterministic decoding in:

1. `base` × `no_term`/`proper`
2. `expanded_init` × `no_term`/`proper`
3. `contextual_trained` × `no_term`/`proper`

Before training, the script stops if `expanded_init` loses more than 10 percentage
points of proper-prompt terminology success or 3 chrF against `base` in any study.
After training it also requires recovery over `expanded_init`; failure preserves the
run artifacts but blocks tier expansion.

Do not submit the 128/256/512 tiers until the 64-token run satisfies the stop and
expansion rules in
[`REFERENCE_METHOD_HANDOFF.md`](../tokenizer_embedding/REFERENCE_METHOD_HANDOFF.md).

## Model-specific base-failure successor

The completed frequency-selected scaled pilot remains unchanged. Its successor uses
only model-specific base failures to select semantic term pairs. The original
one-failure v1 declaration and ignored input are preserved, but that selection rule
was superseded before adaptation by `failure_mined_plan_v2.json`.

The v2 protocol has two separate tests:

1. **Data coverage:** a pair must have scorable references in at least 30 distinct UN
   training documents. This does not establish model difficulty or rank the pair.
2. **Model difficulty:** from the fixed 15% mining holdout, score one deterministic
   representative row in 5--10 distinct documents. Select the pair only if at least
   40% of those base outputs omit the expected target.

Frequency, document frequency, character length, and token-saving scores cannot
select or rank hard terms. Qwen and Gemma are scored independently.

Prepare a mining-only 15% document sample from the UN training split. These documents
are permanently excluded from later training, validation, and test data:

```bash
python -m experiments.contextual_dora.failure_mining prepare \
  --input data/processed/contextual-dora-scaled/unpc-v1-contexts.jsonl \
  --output results/contextual-dora-failure-mined-v2/mining/input.jsonl \
  --manifest results/contextual-dora-failure-mined-v2/mining/manifest.json \
  --mining-documents results/contextual-dora-failure-mined-v2/mining/documents.txt \
  --mining-document-ratio 0.15 \
  --min-source-pair-documents 30 \
  --min-pair-documents 5 \
  --max-probe-documents-per-pair 10 \
  --seed failure-mining-v2
```

After committing the code, v2 plan, and aggregate input manifest, run each pinned base
model separately and sequentially under Slurm. The script stops before loading the
model unless at least 88 GiB is free on the assigned GPU. Greedy inference uses fixed
four-row batches and every EOS token from the pinned model's generation config;
resuming skips completed outputs without changing batch membership:

```bash
sbatch --export=ALL,PROJECT_DIR="$PWD",MODEL_KEY=qwen3-30b-a3b \
  experiments/slurm/run_failure_mining_base_v2.sbatch
# Submit Gemma only after the Qwen job has left the GPU.
sbatch --export=ALL,PROJECT_DIR="$PWD",MODEL_KEY=gemma4-31b \
  experiments/slurm/run_failure_mining_base_v2.sbatch
```

Score each model's predictions with the predeclared repeated-failure rule:

```bash
python -m experiments.contextual_dora.failure_mining score \
  --predictions results/contextual-dora-failure-mined-v2/mining/qwen3-30b-a3b/base.predictions.jsonl \
  --all-pairs results/contextual-dora-failure-mined-v2/mining/qwen3-30b-a3b/all_pairs.jsonl \
  --selected-pairs results/contextual-dora-failure-mined-v2/mining/qwen3-30b-a3b/selected_pairs.jsonl \
  --manifest results/contextual-dora-failure-mined-v2/mining/qwen3-30b-a3b/selection_manifest.json \
  --min-scorable-documents 5 \
  --min-failure-rate 0.4
```

Finally, collect all non-mining contexts containing selected pairs and split whole
documents 80/10/10. Repeat with the Gemma paths; never reuse one model's selected
pairs for the other:

```bash
python -m experiments.contextual_dora.failure_mining build \
  --input data/processed/contextual-dora-scaled/unpc-v1-contexts.jsonl \
  --selected-pairs results/contextual-dora-failure-mined-v2/mining/qwen3-30b-a3b/selected_pairs.jsonl \
  --mining-documents results/contextual-dora-failure-mined-v2/mining/documents.txt \
  --output-dir results/contextual-dora-failure-mined-v2/data/qwen3-30b-a3b \
  --seed failure-selected-data-v2
```

Do not start tokenizer expansion or adaptation training until the generated data
manifest passes the declared row and per-pair coverage gate. If it fails, add a
licensed document-grouped public parallel source rather than filling the tier with
frequency-only terms.

The `score` and `build` commands can be chained after each successful GPU mining job
with `experiments/slurm/run_failure_mining_finalize_v2.sbatch` and an `afterok` Slurm
dependency. A failed GPU job therefore cannot produce a partial or misleading
selected dataset.

### Current v2 result

The final Qwen and Gemma jobs completed, but neither selected-context dataset passed
the training gate. Qwen selected 69 pairs and produced 8,390 train rows with 38
train-ready pairs. Gemma selected 55 pairs and produced 6,525 train rows with 28
train-ready pairs. No tokenizer or DoRA training was submitted. Add a separately
licensed, document-grouped public parallel source for these already selected pairs
before rerunning the gate. See `reports/contextual-dora-failure-mined-v2.md`.

### Frozen-pair context expansion

The data-only successor keeps those 69 Qwen and 55 Gemma pairs unchanged. It scans
all alignments in the declared UN six-way release instead of only the original
127,720-row deterministic sample, and adds article-grouped Wikimedia Content
Translation records from the pinned 2026-12-04 CC BY-SA 4.0 dump. The builder checks
every input hash before reading data, excludes the original mining documents and fixed
evaluation fingerprints, requires the expected target in the reference, deduplicates
exact bilingual rows, and writes a new result root:

```bash
python -m experiments.contextual_dora.expand_failure_contexts \
  --plan experiments/contextual_dora/failure_mined_data_expansion_plan.json
```

Raw terms and texts remain ignored. The exact URLs, local input templates, hashes,
quality filters, split seed, output paths, and unchanged sufficiency gate are recorded
in `failure_mined_data_expansion_plan.json`. Do not submit tokenizer or DoRA training
until both model manifests pass that gate and the next run declaration is committed.

The completed expansion passes for both models: Qwen has 590,375 train rows and all
69 frozen pairs train-ready; Gemma has 461,172 train rows and all 55 pairs train-ready.
Independent streaming validation reports zero document, mining, fixed-evaluation, and
exact bilingual duplicate overlap. The model-specific 64-token tiers and exact
302,774 contextual + 128,106 replay SFT inputs also pass CPU tokenizer/length checks.
Aggregate hashes and counts are in `failure_mined_contextual_input_result.json`; the
declared GPU protocol is in `failure_mined_contextual_pilot_plan.json`.

The ignored data inputs are independently checked with:

```bash
python -m experiments.contextual_dora.validate_failure_data \
  --manifest results/contextual-dora-failure-mined-v2-expanded/data/$MODEL_KEY/manifest.json \
  --selected-pairs results/contextual-dora-failure-mined-v2/mining/$MODEL_KEY/selected_pairs.jsonl \
  --mining-documents results/contextual-dora-failure-mined-v2/mining/documents.txt \
  --evaluation-config experiments/tokenizer_embedding/studies.json \
  --output results/contextual-dora-failure-mined-v2-expanded/data/$MODEL_KEY/preflight.json
```

Submit only from a clean committed tree and only through Slurm:

```bash
sbatch --export=ALL,PROJECT_DIR="$PWD",MODEL_KEY=qwen3-30b-a3b \
  experiments/slurm/run_contextual_dora_failure_mined.sbatch
```

For this expanded failure-mined recovery run, the pretraining `base` versus
`expanded_init` thresholds are diagnostic only. A failed comparison is written to
`pretrain-diagnostic.json` but does not stop tier-64 training, because the initialized
new-token rows have not yet received contextual updates. Structural input and
parameter checks still stop immediately, and the posttraining validation gate still
blocks held-out and fixed-test evaluation.

### Full-corpus 6-of-10 successor

The separately named v3 successor audits all 6,161 directional UN Thesaurus pairs
before model inference. A 75-document availability floor leaves 1,385 pairs. Each
model then translates ten independent reference-matched documents, and a pair is
hard only when the expected target is present in every reference but absent from at
least six base/no-term outputs. This freezes 315 Qwen and 289 Gemma pairs; frequency
and token savings do not score difficulty.

The first full UN plus Wikimedia expansion retained zero split, mining,
fixed-evaluation, or exact-bilingual overlap. Qwen passed the fixed 430,880-row gate
with 435,560 train rows, while Gemma had 355,544 and therefore stopped before GPU
training. The v3 evidence is preserved in
`failure_mined_data_expansion_result_v3.json`.

The v4 data-only remedy keeps the exact selected-pair files and all thresholds frozen
while scanning the public, document-grouped DGT-TM v2021 English-Spanish alignment.
Because its scale probe adds only 11,930 Gemma train rows, v4 also scans the larger
UNPC v1.0 English-Spanish pairwise packaging and maps each shared UN document to the
same split/mining identity as the six-way release. Its plan verifies upstream file
hashes, embedded licenses/readmes, and exact document/alignment counts. It also
excludes every exact failure-mining source fingerprint across all input corpora. Run
it only from the clean commit containing the plan:

```bash
sbatch --export=ALL,PROJECT_DIR="$PWD" \
  experiments/slurm/run_failure_context_expansion_v4.sbatch
```

Raw UN, Wikimedia, and DGT text remains ignored and is never redistributed. Do not
stage tokenizer expansion or DoRA training until both v4 manifests pass the unchanged
scale gate and independent leak validation.

The first v4 CPU attempt, job `16176`, stopped in the UNPC scan because the parser
rejected an upstream zero-link document group whose Spanish TEI body was empty. That
partial output is preserved separately and is not an accepted dataset. The parser now
counts the declared group without inventing an aligned row, permits an empty side for
an explicit `1-0`/`0-1` alignment, and still rejects every missing sentence that a
non-empty alignment ID references. See
`failure_mined_data_expansion_attempt_v4.json`.

When the rerun passes, create model-specific 64/128/256/512 analyses from training
annotations only and use the largest complete common tier without semantic backfill.
The declared v4 pilot uses 256 tokens. Its complete SFT remains 302,774 contextual +
128,106 replay rows, while the capped 8,000-row first stage is ordered so every token
has at least 20 contextual rows before 2,000 DoRA-only replay rows. CPU tokenization
and the GPU trainer independently enforce that exposure floor. Exact paths, stop
conditions, and the two-model Slurm protocol are in
`failure_mined_contextual_pilot_plan_v4.json` and
`../slurm/run_contextual_dora_failure_mined_v4.sbatch`.

### Shared 340-pair Qwen/Gemma comparison

No GPU job was submitted from the model-specific v4 inputs. The separately named v5
comparison lowers the omission floor only far enough to create an adequately sized
shared pool: 349 pairs are missed by both base models in at least four of ten probe
documents, and a joint omission-only rank freezes 340. The aggregate selection file
records the exact source and output hashes without committing raw term strings:

```text
experiments/contextual_dora/failure_mined_joint_selection_result_v5.json
```

Run the two CPU Slurm gates from the clean commit containing the v5 plans:

```bash
sbatch --export=ALL,PROJECT_DIR="$PWD" \
  experiments/slurm/run_failure_context_expansion_v5.sbatch

# Submit only after the expansion job reports PASS.
sbatch --export=ALL,PROJECT_DIR="$PWD" \
  experiments/slurm/run_failure_input_preparation_v5.sbatch
```

The expansion passes the same selected-pair file to both model outputs and requires
byte-identical train, validation, test, and pair-coverage files. Input preparation
intersects tokenizer-eligible surfaces and writes model-specific old-subtoken IDs in
one identically ordered 256-surface tier. It then requires byte-identical SFT rows,
all 340 semantic pairs in stage 1, at least five pilot contexts per semantic pair,
and at least twenty per added-token surface. Do not submit
`run_contextual_dora_failure_mined_v5.sbatch` until both CPU gates pass and their
result hashes are committed.

Both CPU jobs now pass. The model paths have byte-identical 641,463/76,753/64,164
train/validation/test rows, and the shared SFT hash covers 302,774 contextual +
128,106 replay + 4,500 validation rows. All 340 pairs occur in stage 1 and satisfy the
five-context pilot floor; all 256 training-tier surfaces satisfy the twenty-context
floor and both tokenizer round-trip checks. The compact result-only evidence is in
`failure_mined_input_preparation_result_v5.json`. Commit that evidence before GPU
submission; do not treat CPU input success as a translation-quality result.

### Qwen4/Gemma4 shared 500-pair successor

The separately named v6 pipeline re-mines base/no-term failures for pinned Qwen4 and
Gemma4 checkpoints. Both 300-document-floor runs completed all 39,867 rows. The
observed joint grid contains 483 pairs at 4-of-10. The successor keeps that semantic
rule unchanged and lowers only the candidate evidence floor to 250 documents,
yielding 4,429 candidates and 43,971 input rows. Exact prompt-equivalence checks
permit reuse of the original 39,867 predictions, so each model infers only 4,104 new
rows before the complete input is rescored. Selection then tests five-document steps
from 300 down to 250 and uses the highest floor that retains 500 joint 4-of-10 pairs, so
lower-support candidates are excluded whenever a higher floor is sufficient.

The floor-250 incremental Gemma and Qwen4 mining jobs, selection, context expansion,
and input preparation continue through predeclared Slurm dependencies. The fast path
then runs Gemma4 on the shortest deterministic contextual prefix that gives every
selected semantic pair and tokenizer surface at least twenty exposures, followed by
2,000 replay rows. Exact inputs and ignored output paths are declared in
`failure_mined_plan_v6.json`. The full-scale Qwen4 entry point remains available with:

```bash
sbatch --export=ALL,PROJECT_DIR="$PWD",CACHE_ROOT="$CACHE_ROOT" \
  experiments/slurm/run_contextual_dora_v6_qwen4.sbatch
```

The launcher rechecks the completed data manifests, shared 500-pair tier, tokenizer
preflight, split sizes, and clean tracked Git state before starting GPU training.
The fast Gemma launcher is
`experiments/slurm/run_contextual_dora_v6_gemma_fast.sbatch`.

## Exact-canonical v7 successor

The ranked v6 tier-512 run is preserved but superseded. The v7 input policy starts
from the same frozen 500 semantic pairs and enumerates every exact canonical source
and expected-target spelling. A spelling already represented by one exact base-model
token is not added again; its selected adapter row is trainable in the full successor.
Every other spelling is added without ranking or a tier-size cap and retains
decomposition-mean initialization.

Observed corpus variants are not added in place of canonical selected terms. For SFT
only, the builder replaces an already annotated observed span with the frozen pair's
canonical spelling and retains the original row fingerprints as provenance. This
ensures every new embedding receives contextual gradients while natural public data,
general replay, validation evaluation, and held-out evaluation remain unchanged.
An ambiguous multi-pair row becomes one deterministic SFT copy per pair so a single
observed span is never rewritten to two different canonical strings.
The full declaration is `failure_mined_plan_v7_exact.json`.

Prepare and validate both model inputs without a GPU:

```bash
sbatch --export=ALL,PROJECT_DIR="$PWD",CACHE_ROOT="$CACHE_ROOT" \
  experiments/slurm/run_failure_exact_input_preparation_v7.sbatch
```

The earlier fast Gemma prefix run is preserved as a superseded pilot. To run the
complete 302,774-row first stage and 128,106-row remaining-data stage for both models
in the required Gemma4/Qwen4/Gemma4/Qwen4 order, submit the committed dependency chain:

```bash
PROJECT_DIR="$PWD" CACHE_ROOT="$CACHE_ROOT" \
  bash experiments/slurm/submit_contextual_dora_v7_ordered.sh
```

Each stage is one epoch. Stage 1 uses the base BPE model rather than selected-term
AddedToken matching. It promotes or adds deterministic merge paths while preserving
the normalizer, pre-tokenizer, existing token IDs, and unrelated merge order. Gemma
trains 871 selected BPE token deltas; Qwen trains 670 because its unchanged
pre-tokenizer splits 201 multi-segment surfaces before BPE. All 500 semantic pairs
remain in the same contextual SFT, so those Qwen phrases still train DoRA. Gradient
norms are aggregated through host memory, non-finite gradients and optimizer state
block an update, and resumable checkpoints are written every 100 optimizer steps.
Stage 2 resumes the same model's stage-1 adapter, freezes the embedding deltas, and
trains DoRA on the previously unused remaining rows. Every phase is followed by
paired evaluation before the next dependent job can start. GPU execution remains
Slurm-only. Both models request two RTX PRO 6000 GPUs. See
`failure_mined_ordered_training_plan_v16.json` and
`failure_mined_bpe_merge_preflight_v13.json`; prior plans and failed attempts remain
preserved.

## Scaled public-data successor

The first TICO-only Qwen run stopped at its pretraining initialization gate before any
optimizer step. It is preserved in
`reports/contextual-dora-qwen-tier64-initialization.md`. The separate scaled successor
uses the official UN Parallel Corpus and UN Thesaurus, with the complete declaration
in `scaled_pilot_plan.json` and source terms/hashes in `public_sources.json`.

The prepared train target is 430,880 rows, matching the aggregate reference-method
scale: 302,774 contextual rows followed by 128,106 general replay rows. A separate
4,500-row validation set is selected from a larger document-disjoint pool. Raw text,
term strings, tiers, SFT, predictions, and adapters remain ignored.

After downloading and extracting the declared sources, build the context pool:

```bash
python -m experiments.contextual_dora.prepare_un_contexts \
  --ids /tmp/glossaryrag-public-data/un-corpus/extracted/6way/UNv1.0.6way.ids \
  --en /tmp/glossaryrag-public-data/un-corpus/extracted/6way/UNv1.0.6way.en \
  --es /tmp/glossaryrag-public-data/un-corpus/extracted/6way/UNv1.0.6way.es \
  --ru /tmp/glossaryrag-public-data/un-corpus/extracted/6way/UNv1.0.6way.ru \
  --zh /tmp/glossaryrag-public-data/un-corpus/extracted/6way/UNv1.0.6way.zh \
  --termbase /tmp/un-thesaurus.ttl \
  --evaluation-config experiments/tokenizer_embedding/studies.json \
  --output data/processed/contextual-dora-scaled/unpc-v1-contexts.jsonl \
  --manifest results/contextual-dora-scaled/data-manifests/unpc-v1-contexts.json
```

Build model-specific tiers from training annotations only, using the immutable model
revision from `models.json`:

```bash
python -m experiments.contextual_dora.candidate_analysis \
  --model Qwen/Qwen3-30B-A3B \
  --revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 \
  --input data/processed/contextual-dora-scaled/unpc-v1-contexts.jsonl \
  --annotations-only --min-frequency 10 --min-doc-frequency 10 \
  --tier-min-doc-frequency 64:50 \
  --tier-min-doc-frequency 128:30 \
  --tier-min-doc-frequency 256:20 \
  --tier-min-doc-frequency 512:10 \
  --output results/contextual-dora-scaled/candidates/qwen3-30b-a3b
```

Then build the fixed two-stage SFT and validation studies:

```bash
python -m experiments.contextual_dora.build_scaled_sft \
  --input data/processed/contextual-dora-scaled/unpc-v1-contexts.jsonl \
  --tier results/contextual-dora-scaled/candidates/qwen3-30b-a3b/tier-64.jsonl \
  --candidate-summary results/contextual-dora-scaled/candidates/qwen3-30b-a3b/candidate_summary.json \
  --evaluation-config experiments/tokenizer_embedding/studies.json \
  --output results/contextual-dora-scaled/sft/qwen3-30b-a3b/tier-64.jsonl \
  --manifest results/contextual-dora-scaled/sft/qwen3-30b-a3b/tier-64.manifest.json \
  --validation-eval-dir results/contextual-dora-scaled/sft/qwen3-30b-a3b/validation/studies \
  --validation-config results/contextual-dora-scaled/sft/qwen3-30b-a3b/validation/studies.json
```

Repeat tier/SFT construction for Gemma with its own tokenizer and output directory.
Before submission, tokenize the exact capped pilot locally and record its round-trip
and sequence-length result (substitute the Gemma model/revision/paths for its run):

```bash
python -m experiments.contextual_dora.validate_scaled_inputs \
  --model Qwen/Qwen3-30B-A3B \
  --revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 \
  --tier results/contextual-dora-scaled/candidates/qwen3-30b-a3b/tier-64.jsonl \
  --sft results/contextual-dora-scaled/sft/qwen3-30b-a3b/tier-64.jsonl \
  --output results/contextual-dora-scaled/sft/qwen3-30b-a3b/tier-64.tokenization.json
```

After the generated manifests and exact run paths have been reviewed, committed, and
pushed, submit one model at a time:

```bash
sbatch --export=ALL,PROJECT_DIR="$PWD",MODEL_KEY=qwen3-30b-a3b \
  experiments/slurm/run_contextual_dora_scaled_pilot.sbatch
```

The scaled script evaluates initialization only on UN validation, performs the capped
two-stage pilot, and opens the fixed TICO/WMT test only if posttraining validation
passes. A failed gate preserves artifacts and stops the job; it must not be relaxed
after seeing fixed-test predictions.
