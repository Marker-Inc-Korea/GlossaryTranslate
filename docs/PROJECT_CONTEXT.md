# Project context

## Purpose

GlossaryRAG Translate is a standalone open-source project for organizations that need
an LLM translation system to follow their preferred terminology without retraining the
model. It loads a glossary, retrieves only entries that appear in the current source
text, serializes those matches as structured reference data, and sends the translation
request to an OpenAI-compatible local model endpoint.

The public project is intentionally independent from the private service in which the
idea was first explored. The reusable method, public implementation, and public
benchmark evidence belong here; private corpora, organization terminology, service
credentials, and internal deployment details do not.

## Current implementation

- Python package and CLI: `src/glossaryrag/`
- Glossary formats: CSV, TSV, JSONL, and TBX
- Matching: reusable character Trie, longest overlapping match, ASCII word-boundary
  protection, and common English inflection handling
- Prompt construction: matched glossary rows are delimited structured reference data
- Model access: OpenAI-compatible local endpoint; vLLM is the reference runtime but is
  not a hard package dependency
- Evaluation modes: no glossary, correct glossary, and random glossary where the
  benchmark provides a negative control
- Metrics: corpus BLEU, corpus chrF, terminology success, paired bootstrap confidence
  intervals, and mean generation latency
- Public demonstration: exportable Gradio glossary matcher and prompt preview
- CI: `.github/workflows/ci.yml`

## Public evidence available now

The committed public benchmark uses `Qwen/Qwen3-8B` at revision
`b968826d9c46dd6066d109eabc6255188de91218` with vLLM 0.23.0. It covers eight
domain-language studies across medical/public-health, information-technology, and
finance data.

The correct glossary improved terminology success in all eight studies. The paired
mean gain ranged from **+9.9 to +51.0 percentage points**. General BLEU and chrF also
improved clearly for the IT and finance studies, while some medical language pairs
showed small general-metric regressions despite stronger terminology adherence. The
project therefore reports both terminology success and general translation metrics
rather than treating either one as sufficient.

Canonical evidence:

- `reports/public-benchmark-public-v2.md`
- `reports/public-source-files.sha256`
- `docs/reference-runtime.md`
- `docs/evaluation.md`
- `docs/public-data.md`

A separate optional tokenizer/embedding pilot used `Qwen/Qwen3-30B-A3B` on a
deterministic subset. Raw-token expansion with decomposition-mean initialization and
new-row-only training underperformed the unmodified tokenizer in all eight studies at
fixed correct-glossary prompting. This is a reproducible negative result, not a
replacement for the full Qwen3-8B reference benchmark or a change to the weight-free
core. See `reports/tokenizer-embedding-qwen3-30b-a3b-pilot.md` and
`experiments/tokenizer_embedding/README.md`.

A separate successor pipeline is now staged under `experiments/contextual_dora/` for
model-specific candidate tiers, sentence-context translation SFT, new-token embedding
deltas, and language-attention q/k/v/o DoRA. It pins Qwen3-30B-A3B and the 30.7B dense
Gemma 4 31B model. The first TICO-only Qwen GPU run stopped at its predeclared
initialization gate before training; the result is preserved in
`reports/contextual-dora-qwen-tier64-initialization.md`.

A separately declared scaled successor now uses 430,880 public UN translation rows,
4,500 validation rows, and independent UN Thesaurus terms. Both model tokenizers have
complete nested 64/128/256/512 tiers. The tier-64 SFT minimum is 71 contexts across 55
documents per token, and CPU round-trip/sequence checks passed for both exact pilot
inputs. Qwen completed the capped two-stage run but failed the post-training term
quality gate; Gemma failed the initialization diagnostic before training. See
`reports/contextual-dora-scaled-tier64.md`.

The completed frequency-selected scaled pilot is followed by a separately named
failure-mined data stage. It reserves 15% of UN training documents for deterministic
base/no-term inference. Its v2 protocol first requires 30 source documents as a data
coverage gate, scores one deterministic row from 5--10 distinct mining documents, and
selects a semantic term pair only when at least 40% of those base outputs omit the
expected target. Qwen and Gemma receive independent selected pair sets. Mining
documents can never enter the derived train/validation/test data, and no adaptation
training begins until the declared data coverage gate passes. The earlier one-failure
v1 declaration remains preserved but is superseded by
`experiments/contextual_dora/failure_mined_plan_v2.json`.

The v2 mining run is complete for both models. Qwen selected 69 hard pairs and
produced 8,390 training contexts with 38 train-ready pairs; Gemma selected 55 and
produced 6,525 contexts with 28 train-ready pairs. Both failed the predeclared
25,000-row and 32-pair data gate, so no adaptation training was submitted. See
`reports/contextual-dora-failure-mined-v2.md`.

The data-only remedy keeps those term sets frozen, scans all 11,365,709 declared UN
alignments, and adds article-grouped Wikimedia Content Translation contexts. Qwen now
has 590,375 training rows with all 69 pairs train-ready; Gemma has 461,172 rows with
all 55 pairs train-ready. Independent validation found zero document, mining,
fixed-evaluation, or exact bilingual duplicate overlap. Separate 64-token tiers and
the exact 302,774 + 128,106 two-stage SFT inputs passed CPU round-trip and sequence
checks for both models. Larger tiers are not backfilled when the frozen hard-pair
inventory cannot complete them. See
`reports/contextual-dora-failure-mined-data-expansion.md`.

The first expanded tier-64 submission showed that Qwen's untrained
`expanded_init` variant can regress sharply before receiving contextual updates. For
this recovery experiment that comparison is now a recorded, non-blocking diagnostic;
all structural training checks and the post-training validation gate remain
blocking. The initial Qwen and partial Gemma attempts remain preserved, and resumed
Slurm runs reuse only their ignored deterministic validation predictions.

Gemma 4's pinned text architecture also has key-equals-value attention layers with no
separate `v_proj`, and its training forward requires multimodal token types even for
text-only batches. The experiment now accepts only those explicitly declared K=V
layers and supplies the processor-equivalent all-zero text token types; prior failed
jobs remain preserved and no optimizer update from them is reused.

The separate full-corpus v3 audit starts from all 6,161 declared directional term
pairs rather than a sample-derived inventory. Of 4,399 reference-matched pairs, 1,385
have at least 75 independent documents and were scored on ten deterministic held-out
documents per model. The exact 6-of-10 expected-target omission rule selected 315
Qwen pairs and 289 Gemma pairs, with no frequency or token-saving difficulty score.
The selections and 4,874 inference documents are now frozen by hash. Their next
data-only stage scans every declared UN alignment plus Wikimedia, excludes all mining
and fixed-evaluation overlap, and requires at least 430,880 training rows and 64
train-ready pairs per model before a 256-token contextual embedding+DoRA run can be
staged. Raw terms, predictions, context text, and learned artifacts remain ignored.

The first v3 context expansion passed that scale gate for Qwen (435,560 training
rows, 259 train-ready pairs) but not Gemma (355,544 rows, 229 pairs), so no v3 GPU
training was submitted. A separately named v4 data-only remedy keeps both hard-term
sets and every threshold frozen while adding document-grouped English-Spanish DGT-TM
v2021 contexts and the larger UNPC v1.0 English-Spanish pairwise packaging. DGT alone
adds only 11,930 Gemma training rows in the scale probe, so the pairwise UNPC view is
required. The plan maps shared UN documents to the original split/mining identity and
verifies all upstream files, embedded licenses/readmes, and exact document/alignment
counts before the unchanged leak and scale gates.

That v4 expansion and CPU input preparation completed, but no v4 GPU adaptation was
submitted. Qwen and Gemma would otherwise have used different 315- and 289-pair term
sets and different contextual rows. The next separately named v5 comparison instead
uses one shared set: among the 1,385 fully scored pairs, 349 were omitted by **both**
base models in at least four of ten independent documents, and the deterministic
joint-omission ranking freezes the strongest 340. Frequency and tokenizer savings do
not define semantic difficulty. The v5 expansion is declared to produce byte-identical
train, validation, and test rows for both models, followed by one identically ordered
256-surface tokenizer tier with model-specific old-subtoken initialization IDs. CPU
data expansion and input preparation now pass: both model paths contain the same
641,463 train, 76,753 validation, and 64,164 test rows; 277 of the 340 pairs meet the
strong train-ready gate. The full shared SFT has 302,774 contextual, 128,106 replay,
and 4,500 validation rows. Its 8,000-row pilot prefix covers every semantic pair at
least five times and every one of the shared 256 token surfaces at least twenty times;
both tokenizer round-trip checks pass. The Qwen v5 capped run completed without a
favorable post-training validation result. The Gemma v5 run was stopped after its
first stage when the comparison was superseded; no final Gemma artifact or held-out
v5 evaluation is claimed. See
`experiments/contextual_dora/failure_mined_joint_selection_result_v5.json` and
`experiments/contextual_dora/failure_mined_input_preparation_result_v5.json`.

The separately named v6 successor replaces Qwen3 with the pinned public
`Qwen/Qwen4-35B-A3B`, retains the pinned Gemma 4 model, and targets one shared set of
500 hard directional pairs. Its candidate inventory adds public AGROVOC preferred
labels to the UN Thesaurus, but selection remains based only on repeated expected-
target omissions by both base models. If fewer than 500 pairs meet the unchanged
4-of-10 joint criterion, the pipeline stops and reports the threshold grid rather
than relaxing it automatically. The first work is a CPU full-corpus data audit and a
separate two-GPU Qwen4 compatibility check; no v6 performance result exists yet. See
`experiments/contextual_dora/failure_mined_plan_v6.json`.

The v6 full-corpus CPU audit is complete. It checked 173,524 merged directional
pairs, found 32,217 with reference matches, and retained 7,658 at the preserved
75-document audit floor. That broad input would require 75,954 base translations.
For operational base mining, a separately recorded 300-document evidence floor keeps
4,016 candidates and 39,867 merged input rows. On the completed predecessor results,
the same floor retained a 23.1% joint 4-of-10 eligibility rate; v6 needs only 12.45%
to reach 500 pairs. This floor controls evidence volume only and does not classify or
rank semantic difficulty. Exact hashes and job evidence are in
`experiments/contextual_dora/failure_mining_input_v6.json`.

Both v6 300-document base-mining runs are complete: each model translated the same
39,867 rows and scored the same 4,016 candidates. The joint grid produced 483 pairs
at 4-of-10, so the predeclared 500-pair job stopped before expansion. On 2026-12-14
the user chose to keep the 4-of-10 semantic rule and lower only the candidate evidence
floor to 250 documents. This retains 4,429 candidates and 43,971 merged rows. Exact
prompt equivalence permits reuse of all 39,867 completed predictions; each model must
infer only 4,104 new rows before rescoring. If the unchanged rule yields 500 pairs,
the final set tests five-document steps from 300 down to 250 and uses the highest
floor that still retains 500 joint hard pairs; lower-support candidates are discarded when not
needed. Context expansion and byte-identical input preparation then continue
automatically. The first adaptation is Gemma4 on the shortest contextual prefix that exposes all 500
semantic pairs and every selected token surface at least twenty times, followed by
2,000 replay rows. Qwen4 and the complete 302,774 + 128,106 SFT remain available for
a later full-scale run. Both floor-250 mining runs are now complete. The unchanged
joint 4-of-10 rule retained 562 pairs across the complete pool; five-document evidence
steps selected 285 documents as the highest floor with at least 500 pairs, retaining
502 before the strongest 500 were frozen. The first context-expansion job stopped on
a Unicode presentation-form ligature that the casefold matcher accepted but the
observed-surface extractor could not map. Its partial outputs remain preserved
separately. The extractor now maps a casefolded match span back to the exact observed
source characters without changing model input text. No v6 adaptation result exists
yet. The completed rerun produced byte-identical model data with 1,940,292 train,
227,551 validation, and 195,270 test rows; all 500 pairs are train-ready. The first
input-preparation job then stopped because one Gemma-rendered SFT row had 2,057 tokens
against the fixed 2,048-token training limit. The shared SFT builder now excludes
source-plus-target rows over 1,200 characters before deterministic ordering and
backfill, keeping both models' SFT bytes identical rather than truncating one model's
input independently.

The subsequent v6 Gemma tier-512 optimizer run completed, but the user cancelled its
evaluation after finding that the tier mixed canonical selected-term spellings with
ranked observed variants and did not include every missing exact canonical spelling.
Its adapter and partial evaluations remain preserved under the original ignored v6
run path; no v6 quality result is claimed. A separately named v7 exact-canonical
successor keeps the same 500 semantic pairs and data splits. It adds every exact
selected source or expected-target spelling that is not already one exact model token,
without ranking or a tier cap. The full ordered successor trains adapter deltas for
both selected existing rows and mean-initialized new rows with q/k/v/o DoRA. Because some exact
spellings otherwise have no natural model-input occurrence, v7 creates auditable SFT
copies that replace only already annotated term spans with their frozen canonical
spellings; original public contexts remain unchanged. Both model inputs are prepared
first, then the shortest coverage-complete Gemma run is submitted after aggregate
input hashes are committed.

The v7 CPU preparation completed in Slurm job `16404`. The frozen 500 pairs contain
871 unique canonical source/target spellings. Qwen4 already has 246 as exact tokens
and will add 625; Gemma4 already has 269 and will add 602. Every new surface and all
500 pairs have at least twenty contexts in the deterministic 50,000-row pilot prefix,
both tokenizers pass round-trip, and the maximum observed sequence lengths are 697
and 709 against the 2,048 limit. Fifty new surfaces per model have no naturally exact
training spelling and therefore rely on the declared annotated-span canonicalization.
For Gemma, the shortest prefix satisfying the same twenty-context floors is exactly
10,000 rows. Exact hashes are committed in
`experiments/contextual_dora/failure_mined_exact_input_result_v7.json`.

The first v7 Gemma fast run trained only its declared 10,000 contextual and 2,000
remaining rows; the user cancelled its evaluation, so it is preserved as a
superseded pilot and has no reported quality result. The full successor is now
declared as four ordered phases: Qwen4 stage 1 and test, Gemma4 stage 1 and test,
Qwen4 remaining-data stage and test, then Gemma4 remaining-data stage and test.
Stage 1 uses all 302,774 contextual rows with all 871 selected-token embedding deltas
plus DoRA; stage 2
continues each model's own adapter on all 128,106 previously unused rows with the
embedding deltas frozen. Exact resources and output paths are recorded in
`experiments/contextual_dora/failure_mined_ordered_training_plan_v10.json`.

The first ordered Qwen4 submission stopped during mean initialization before data
tokenization or an optimizer step because an index tensor was copied directly
between the two GPUs holding the untied input and output embedding modules. Its three
unstarted dependents were cancelled. The failed chain is preserved; the replacement
constructs device-local index tensors and validates ID bounds before resubmission.
See `experiments/contextual_dora/failure_mined_ordered_training_attempt_v7.json`.

A later Qwen4 stage-1 attempt completed 2,668 optimizer updates and then encountered
a non-finite loss on the first row after an update. The row and its accumulation batch
were ordinary; the uninstrumented global clip had bypassed host staging while
collecting norms across GPUs, so the exact first non-finite tensor was not observable.
The current run trains all selected existing and new token adapter rows, stages every
gradient norm through CPU, checks gradients before AdamW and parameters/optimizer
state afterward, and writes resumable checkpoints every 100 updates. Evidence and the
replacement declaration are `failure_mined_ordered_training_attempt_v9.json` and
`failure_mined_ordered_training_plan_v10.json`. After the replacement waited for two
GPUs without starting, the resource-equivalent one-GPU Gemma path was restored; its
earlier 10,000 plus 2,000 row run peaked at 65.42 GiB. The current v11 order is Gemma
stage 1, Qwen stage 1, Gemma remaining data, then Qwen remaining data, with testing
after every phase. Its first Gemma submission then stopped before optimization because
three selected existing token IDs were never emitted in contextual tokenization even
though their surfaces encoded to those IDs in isolation. The v12 replacement maps a
selected existing literal atomically when that preserves its base ID without adding a
vocabulary row; all other existing rows must occur naturally in the full tokenized
input. It uses the same behavior for expanded-init and trained evaluation.
The corrected CPU sentence-tokenization preflight observes all 871 selected IDs in
all 302,774 stage-1 rows for both models: Gemma atomically registers all 269 existing
IDs, while Qwen registers 113 and observes its other 133 existing IDs naturally.
See `failure_mined_ordered_training_attempt_v12.json` and
`failure_mined_ordered_training_plan_v12.json`.

The user then rejected that AddedToken priority-matching remedy before its optimizer
started. The replacement keeps each model's base pre-tokenizer and token IDs and
composes supported selected surfaces through deterministic BPE merge paths. Gemma can
represent all 871 canonical surfaces this way. Qwen can represent 670; its unchanged
pre-tokenizer separates the other 201 multi-segment surfaces before BPE, so those
surfaces remain in the same 500-pair contextual SFT and are learned through DoRA
without a tokenizer exception. Full CPU tokenization of all 302,774 stage-1 rows
observes every declared trainable BPE token ID for both models, and save/reload leaves
the AddedToken inventory unchanged. The aggregate evidence and replacement declaration
are `failure_mined_bpe_merge_preflight_v13.json` and
`failure_mined_ordered_training_plan_v13.json`.

The first BPE-merge Gemma run was submitted with one GPU even though the user had
explicitly requested two. It was healthy through 50 optimizer updates but was
cancelled rather than continuing with the wrong resource declaration. The v14
replacement keeps the data, method, and phase order unchanged and requests two RTX
PRO 6000 GPUs for both Gemma and Qwen. The prior Qwen waits were caused by the
three-GPU per-user QOS limit while another user-owned GPU allocation was active, not
by model loading or training. See `failure_mined_ordered_training_attempt_v14.json`
and `failure_mined_ordered_training_plan_v14.json`.

The first two-GPU Gemma replacement then stopped during its pretraining validation
forward pass, before any optimizer update. PEFT had wrapped the untied output head
after Accelerate dispatched the base model and its wrapper called the linear
operation directly, bypassing Accelerate's input-device alignment. The final hidden
state was therefore on the second GPU while the output weight remained on the first.
The v15 replacement installs an explicit host-staged input-alignment pre-hook on each
trainable-token wrapper in both training and trained-model evaluation. See
`failure_mined_ordered_training_attempt_v15.json` and
`failure_mined_ordered_training_plan_v15.json`.

The corrected two-GPU run reached 300 optimizer updates with finite losses but then
exhausted the user's storage quota while atomically writing the 300-step checkpoint.
The complete 200-step adapter, optimizer, scheduler, cursor, and RNG checkpoint was
validated and retained; the obsolete 100-step and incomplete 300-step copies were
removed. The v16 replacement resumes from step 200, retains one rolling checkpoint,
and pre-prunes obsolete completed checkpoints before creating the next temporary
copy while always preserving one recovery point. See
`failure_mined_ordered_training_attempt_v16.json` and
`failure_mined_ordered_training_plan_v16.json`.

The first step-200 resume submission received the declared two-GPU Slurm allocation,
but the assigned devices were already occupied outside this experiment and had less
than 7 GiB free. It therefore stopped before model loading or any optimizer update.
The v17 replacement performs the same readiness check inside the valid allocation,
waits up to twelve hours for both assigned devices to have at least 88 GiB free, and
then resumes automatically without changing the data or training method. See
`failure_mined_ordered_training_attempt_v17.json` and
`failure_mined_ordered_training_plan_v17.json`.

The v17 waiting replacement was then cancelled before model loading after the user
explicitly requested a fresh step-zero run instead of recovering only 200 optimizer
updates. The v18 declaration preserves but does not load that checkpoint. It keeps
the bounded two-checkpoint atomic storage policy and starts when both assigned GPUs
have 60 GiB free, leaving more than 22 GiB above the measured 37.40 GiB per-GPU peak
from the completed portion of the same Gemma configuration. See
`failure_mined_ordered_training_attempt_v18.json` and
`failure_mined_ordered_training_plan_v18.json`.

The fresh v18 allocation later reached 59.95 GiB free on its limiting device but
remained before model loading because the readiness floor was 60 GiB and the
readiness process itself held a small CUDA context. The v19 declaration lowers only
that startup floor to 59 GiB. This still leaves more than 21 GiB above the measured
37.40 GiB per-GPU peak and changes no data, model, trainable parameter, optimizer,
checkpoint, phase-order, or evaluation setting. See
`failure_mined_ordered_training_attempt_v19.json` and
`failure_mined_ordered_training_plan_v19.json`.

The v19 allocation passed its point-in-time memory floor, but compute processes not
associated with its Slurm job entered both assigned devices during model loading.
The load completed but training had not begun when the run was cancelled. The v20
declaration requires five consecutive checks with at least 88 GiB free and no
foreign compute process on either assigned GPU before model loading. Submission can
also target one of multiple scheduler candidates without recording private node
names in this public repository. See
`failure_mined_ordered_training_attempt_v20.json` and
`failure_mined_ordered_training_plan_v20.json`.

## Public data and licenses

- TICO-19: medical/public-health evaluation, CC0
- WMT25 Terminology tracks: IT and finance evaluation, CC BY-NC 4.0
- UN Parallel Corpus v1.0: optional contextual training, public domain with UN
  acknowledgement and disclaimer
- UN Thesaurus: optional independent term candidates, non-commercial use with UN
  acknowledgement
- Wikimedia Content Translation 2026-12-04: optional article-grouped contextual
  training, CC BY-SA 4.0
- DGT Translation Memory v2021: optional document-grouped English-Spanish contextual
  training, European Commission reuse terms with source, update-date, and ownership
  acknowledgement
- AGROVOC Core: multilingual term candidates, selected-language content under CC BY
  IGO 3.0; raw and derived term strings are not redistributed
- Public source text is downloaded from upstream and is not redistributed in the
  package or result-only release bundle.

## Repository and release state

- GitHub: `https://github.com/Marker-Inc-Korea/GlossaryTranslate`
- Default branch: `main`
- Python distribution name: `glossaryrag-translate`
- Code license: Apache-2.0
- Unit tests, Ruff, wheel build, clean installation, secret scanning, public source
  hashes, GitHub push, and public aggregate report generation have been completed.
- Hugging Face Space and optional result-dataset publication have not yet been
  performed.
- The final copyright holder still requires confirmation before the first formal
  release.

## Near-term priorities

1. Confirm the copyright holder and update release metadata if necessary.
2. Publish the already prepared Hugging Face Space after account/repository authority
   is available.
3. Optionally publish the aggregate result-only Hugging Face dataset; do not upload
   restricted benchmark source, reference, glossary, or prediction text.
4. Add or refine experiments only when they answer a clear research or adoption
   question and preserve the paired evaluation protocol.
5. Keep documentation usable for translation companies and organizations with their
   own terminology standards.
6. Complete the declared two-GPU BPE-merge ordered run and preserve phase-level predictions:
   Gemma4 stage 1, Qwen4 stage 1, Gemma4 remaining data, then Qwen4 remaining data.

## Starting a new OMX session

Start the session from this repository root and use:

> Read `AGENTS.md`, `docs/PROJECT_CONTEXT.md`, and `docs/DECISIONS.md` first. Treat
> them and the current Git history as the project source of truth, summarize the
> current state and remaining work briefly, and then continue with my request.
