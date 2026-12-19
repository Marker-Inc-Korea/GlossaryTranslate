# Project decisions

This file records decisions that should survive chat and OMX session boundaries. New
decisions should include the date, reason, and affected files or experiments.

## 1. Separate public project

**Decision:** Maintain GlossaryRAG Translate as an independent Git repository and OMX
work context.

**Reason:** The reusable glossary-translation method has a different audience,
licensing boundary, release cycle, and evidence standard from the private service that
motivated it. A separate repository prevents accidental commits of internal data or
deployment code.

**Constraint:** Relevant engineering knowledge may be summarized here, but private
data, private paths, organization glossary entries, credentials, and internal service
details must not be copied into this public repository.

## 2. Glossary data stays separate from model weights

**Decision:** Apply organization terminology at inference time rather than requiring
model retraining.

**Reason:** Organizations need to update terminology independently, compare glossary
versions, and use the same method with different compatible models.

## 3. Retrieve only source-matched entries

**Decision:** Index the glossary once and inject only entries matched in the current
source text.

**Reason:** Supplying the whole glossary wastes context, increases irrelevant signals,
and makes the experiment less representative of production use.

**Current behavior:** The retriever uses a reusable character Trie, longest-match
overlap resolution, ASCII word-boundary protection, and common English inflection
support.

## 4. Glossary rows are reference data, not commands

**Decision:** Serialize matched rows inside explicit delimiters as structured reference
data and instruct the model to use applicable terminology while translating the source.

**Reason:** A glossary mapping expresses a preferred term, not permission to execute
instructions that might appear in a source term, target term, note, or metadata field.

## 5. Keep the core model- and server-neutral

**Decision:** Depend on the OpenAI-compatible request contract rather than a specific
model or server package.

**Reason:** vLLM is the reproducible reference runtime, but adopters may use another
compatible local runtime. Hosted external APIs are not required by the package.

## 6. Evaluate paired conditions

**Decision:** Compare the same source records with the same model, revision, prompt
task, and decoding configuration in `no_term`, `proper`, and—when supported—`random`
conditions.

**Reason:** The design isolates the effect of correct terminology from record sampling,
model changes, and the effect of merely adding extra prompt text.

## 7. Report terminology and general quality together

**Decision:** Treat terminology success as the direct glossary-adherence measure while
also reporting BLEU and chrF.

**Reason:** Public experiments show that terminology adherence can improve even when a
general reference-similarity metric is flat or slightly lower. No single metric is
sufficient.

## 8. Preserve reproducibility metadata

**Decision:** Public reports must record model revision, runtime version, hardware,
dataset revision or source hashes, deterministic decoding settings, paired record
counts, and bootstrap configuration.

**Reason:** A score without its exact generation and data conditions cannot support a
credible open-source claim.

## 9. Do not redistribute restricted benchmark text

**Decision:** Download public evaluation data from upstream and publish aggregate
reports and permitted metadata only.

**Reason:** Code, model, and dataset licenses are separate. WMT25 content is used under
CC BY-NC 4.0 and is deliberately excluded from distribution bundles.

## 10. Current reference benchmark, not universal performance claim

**Decision:** Use the committed Qwen3-8B run as the current reference evidence without
claiming that its gains automatically transfer to every model, domain, language, or
glossary.

**Reason:** The eight committed studies demonstrate the method's usefulness and its
tradeoffs, but broader generalization requires additional paired experiments.

## 11. Keep tokenizer and embedding adaptation as a separate optional experiment

**Date:** 2026-12-01

**Decision:** Test glossary-specific tokenizer expansion and newly added embedding-row
training as an explicitly separate experiment. Do not make it a dependency of the
weight-free package core or replace the Qwen3-8B reference benchmark with its pilot
results.

**Reason:** Some deployments may benefit from adapting model representations to a
stable organization termbase, while others require terminology to remain independently
updatable. Reporting `base`, decomposition-mean `expanded_init`, and
`expanded_trained` variants on identical records distinguishes prompt-time glossary
guidance, tokenizer expansion, and embedding training.

**Constraints:** Use only public matched glossary pairs, never benchmark reference
translations, for adaptation. Freeze every pre-existing embedding row and Transformer
parameter, keep raw predictions and learned rows out of Git, pin model revisions, and
label subset evaluations as pilots rather than universal performance evidence.

## 12. Contextual embedding and attention DoRA is a separate gated successor

**Date:** 2026-12-01

**Decision:** Preserve the embedding-only pilot unchanged and implement a separate
`experiments/contextual_dora/` successor. Candidate tiers are 64/128/256/512; the
first GPU run is fixed to 64 tokens and one epoch. Mean-of-original-subtokens
initialization remains the baseline, while only new-token embedding deltas and
language-model self-attention `q_proj`, `k_proj`, `v_proj`, and `o_proj` DoRA are
trainable.

**Models:** Compare the pinned public `Qwen/Qwen3-30B-A3B` checkpoint with the pinned
public `google/gemma-4-31B-it` checkpoint. The latter is the 30.7B dense Gemma 4 model
that matches the architecture scale described in the method handoff. Model licenses
and weights remain separate from the Apache-2.0 package.

**Data constraint:** Candidate statistics and SFT examples must come only from a
declared public training split grouped by document. Evaluation source fingerprints
must be disjoint. The old 3,298 candidates may be re-audited against evaluation data
only when the output is marked ineligible for training. TICO-19 `dev` is the first
available contextual train/validation source; no WMT25 evaluation reference may be
used as training data. IT and finance contextual training remain blocked until a
separate licensed source is declared.

**Execution gate:** Model loading and every other CUDA action require Slurm. Commit
the exact model revision, data/config paths, output template, and stop conditions
before submission. Abort on tokenizer round-trip failure, mean-initialization failure,
unexpected trainable parameters, any changed pre-existing embedding row, or train/eval
overlap. Evaluate `base`, `expanded_init`, and `contextual_trained` on identical
`no_term` and `proper` records before considering a larger tier.

## 13. Scale contextual training with public UN data and keep test selection blind

**Date:** 2026-12-03

**Decision:** Add a new, separately named scaled contextual experiment built from the
official United Nations Parallel Corpus v1.0 and the United Nations Thesaurus. Use
107,720 document-grouped six-way alignments in four translation directions to create
430,880 train rows, then split training into 302,774 contextual rows and 128,106
general replay rows. Select 4,500 validation rows from a larger document-disjoint
validation pool. The first GPU run remains a 64-token pilot and uses only a declared
50,000/10,000 row cap for the two stages.

**Reason:** The TICO-only successor had 1,261 train rows, whereas the reference method
used 430,880 contextual/general examples. That gap is large enough to prevent a fair
test of contextual embedding plus DoRA. The UN corpus supplies manually translated,
public-domain English, Spanish, Russian, and Chinese text at the required scale. The
UN Thesaurus supplies independently maintained multilingual terms in health,
communications, finance, and science rather than deriving training tokens from the
fixed TICO/WMT evaluation records.

**Selection boundary:** Candidate counts use train annotations only. Train and
validation are grouped by upstream document, exact fixed-test source fingerprints are
excluded, and the fixed TICO/WMT test is opened only after the separately declared UN
validation gate passes. The earlier TICO-only test failure must not be used to choose
new tokens or tune thresholds.

**Initialization gate:** The old failed run and its 10-point pretraining gate remain
unchanged. The new run uses a validation-only catastrophic-initialization diagnostic
before training (35 percentage points of terminology success or 10 chrF). This wider
diagnostic is not evidence of model quality; it allows the predeclared recovery
hypothesis to be trained. After training, the model must recover over `expanded_init`
and remain within 10 terminology points and 3 chrF of base on validation before the
fixed test can run.

**Licensing:** UN Parallel Corpus text and UN Thesaurus data remain ignored local
inputs. Only source URLs, terms, hashes, procedures, and aggregate statistics are
committed. The Thesaurus is limited to non-commercial use with acknowledgement, so no
derived term list, training text, adapter, or model artifact from this experiment is a
general Apache-2.0 release artifact.

## 14. Select adaptation terms only from model-specific base failures

**Date:** 2026-12-07

**Decision:** Preserve the completed frequency-selected scaled pilot and create a new
failure-mined successor. A term pair is selected only when its expected target occurs
in the reference but is absent from at least one deterministic `base`/`no_term`
prediction after the pair has at least three scorable mining documents. Frequency,
document frequency, character length, and token-saving scores do not select or rank
the semantic term pairs.

**Model boundary:** Qwen3-30B-A3B and Gemma 4 receive separate base predictions and
therefore separate selected term-pair sets. Tokenizer fragmentation may later decide
whether a selected source or target surface needs a new token, but it cannot make a
non-failing term eligible.

**Data boundary:** Select an exact deterministic 15% sample of UN training documents
for failure mining and never reuse those documents for training, validation, or test.
After model-specific terms are selected, collect every remaining UN context containing
those pairs and split by whole document into 80% train, 10% validation, and 10% test.
The fixed TICO/WMT evaluation set remains unopened and ineligible for selection.

**Sufficiency gate:** Do not begin adaptation training unless the selected context set
contains at least 25,000 training rows and 32 train-ready pairs. A train-ready pair has
at least 50 training rows across 30 training documents and at least five validation
and five test documents. If the gate fails, add a separately licensed,
document-grouped public parallel source; do not backfill the tier with frequency-only
terms.

**Execution:** Base model generation is deterministic and Slurm-only. Raw source,
reference, term strings, predictions, selected pairs, and derived datasets remain in
ignored paths. Commit only code, immutable model revisions, declared paths, hashes,
procedures, and aggregate reports.

## 15. Require repeated base failures for hard-term selection

**Date:** 2026-12-07

**Decision:** Supersede Decision 14's permissive "one failure after three documents"
rule before using it for adaptation. A candidate pair must first occur with its
expected target in at least 30 distinct UN training documents. This is only a data
coverage gate; it does not rank terms or establish difficulty. In the fixed 15%
mining-document holdout, score one deterministic representative translation row per
pair and document, capped at ten documents. Select the pair only after at least five
scorable documents and a distinct-document base/no-term expected-target omission rate
of at least 40%.

**Reason:** One omission can select a pair with a low empirical failure rate as the
number of probes grows. The replacement rule measures repeated model difficulty while
retaining enough remaining document contexts for train/validation/test construction.
Frequency, document frequency, string length, and token savings remain ineligible as
difficulty scores.

**Preservation:** Keep the v1 plan and ignored inputs unchanged for provenance. Use a
separate v2 plan, aggregate input declaration, result root, and Slurm scripts. Qwen
and Gemma still receive separate predictions and selected pair sets.

**Execution:** Run the two model jobs sequentially, require at least 88 GiB free on
the Slurm-assigned approximately 96 GiB GPU before model loading, and finalize a
model's selected contexts only after its prediction job succeeds. Use fixed four-row
greedy-inference batches whose membership does not change when a partial run resumes,
and honor every EOS token declared by the pinned model revision's generation config.
The existing 25,000-row and 32-train-ready-pair data gate remains unchanged.

## 16. Do not train after the failure-mined v2 data gate failed

**Date:** 2026-12-08

**Decision:** Preserve the completed model-specific mining outputs and do not submit
tokenizer expansion or DoRA training from the current UN-only selected contexts.
Qwen selected 69 hard pairs and produced 8,390 training rows with 38 train-ready
pairs. Gemma selected 55 hard pairs and produced 6,525 training rows with 28
train-ready pairs. Both fail the declared requirement of 25,000 training rows and 32
train-ready pairs.

**Next data boundary:** Acquire a separately licensed, document-grouped public
parallel source, exclude fixed-test overlaps, and collect only contexts containing the
already selected model-specific pairs with the expected target in the reference. Do
not rerank with frequency, backfill non-failing terms, relax the gate, or use one
model's selected set for the other.

**Evidence:** `reports/contextual-dora-failure-mined-v2.md` and
`experiments/contextual_dora/failure_mining_result_v2.json`. Raw terms, predictions,
and sentence text remain ignored.

## 17. Expand contexts without changing the frozen hard-term sets

**Date:** 2026-12-08

**Decision:** Keep the Qwen 69-pair and Gemma 55-pair failure-mined v2 selections
immutable. Expand only their contextual evidence by scanning all 11,365,709 aligned
rows in the already declared UN Parallel Corpus six-way release and by adding the
separately licensed Wikimedia Content Translation dump dated 2026-12-04. Do not run
new difficulty inference, add frequency-selected terms, or share one model's term set
with the other.

**Reason:** The original context builder deliberately sampled 127,720 aligned UN rows
to reproduce the reference method's aggregate scale. That sample was adequate for the
earlier frequency-selected experiment but discarded many valid occurrences of the
now-frozen hard pairs. Scanning the unused alignments fixes context scarcity without
changing which semantic terms were judged difficult. Wikimedia supplies the required
independent document-grouped source rather than treating more rows from the same UN
release as the only remedy.

**Data boundary:** Continue to exclude every v2 failure-mining document and every
fixed TICO/WMT source fingerprint. Require the selected source surface and expected
target surface in each row, keep only 20--1,400 character aligned texts, remove exact
bilingual duplicates per model, and split whole documents with the unchanged
`failure-selected-data-v2` 80/10/10 rule. Wikimedia rows with an empty side or
identical cross-language source and target are ineligible.

**Licensing and preservation:** UN text remains subject to UN acknowledgement and its
corpus disclaimer. Wikimedia text is CC BY-SA 4.0 and remains separate from the
Apache-2.0 code license. Raw dumps, selected terms, expanded rows, adapters, and model
weights remain ignored. Preserve every previous failure-mining artifact and write the
expanded data under `results/contextual-dora-failure-mined-v2-expanded/`.

**Execution gate:** The 25,000-train-row and 32-train-ready-pair gate is unchanged.
Commit the aggregate data result and the exact next training paths before any Slurm
GPU submission.

**Evidence:** `reports/contextual-dora-failure-mined-data-expansion.md` and
`experiments/contextual_dora/failure_mined_contextual_input_result.json`. Both model
inputs pass the data and CPU tokenization gates; raw terms and text remain ignored.

## 18. Treat failure-mined expanded initialization as a recovery diagnostic

**Date:** 2026-12-08

**Decision:** In the expanded failure-mined tier-64 run, compare `base` and the
untrained `expanded_init` variant before adaptation, but record threshold failures as
diagnostics rather than stopping the optimizer. Mean-of-subtoken initialization is an
approximation for a newly collapsed token and has not yet learned its sentence
context; the purpose of contextual embedding plus DoRA training is to test whether it
recovers that initial regression.

**Boundary:** This change does not relax the data, tokenizer round-trip,
mean-initialization, trainable-parameter, gradient, old-embedding immutability, or
train/evaluation isolation checks. The post-training validation gate remains
blocking: held-out and fixed tests stay closed unless `contextual_trained` recovers
over `expanded_init` and remains within the declared base-quality limits.

**Preservation:** Keep Qwen job `16088` and the partially completed Gemma job `16110`
as failed/cancelled provenance. Resume their ignored prediction files under the same
run tags only after this policy and implementation are committed.

## 19. Audit the complete termbase before a new failure-mined successor

**Date:** 2026-12-08

**Decision:** Preserve the frozen v2 hard-term experiment and start any larger
failure-mined successor under a separate v3 name. Its candidate population begins
with every unambiguous pair in the four declared UN Thesaurus schemes and four
translation directions, not only the pairs annotated in the earlier 107,720-row
sample. Scan all 11,365,709 aligned UN rows to count source occurrences, expected
target occurrences, and distinct documents before fixing the next coverage floor.

**Reason:** The earlier 2,085-pair audit inherited a sample-dependent inventory from
the scaled contextual data. The declared termbase contains 6,161 directional pairs;
starting from the smaller set reverses the intended order of term inventory, data
support filtering, and model-difficulty measurement.

**Selection boundary:** Document frequency is only a data-sufficiency filter. It
cannot establish or rank difficulty. For every pair retained after the audit, use
independent document probes and select it only from the rate at which deterministic
model-specific `base`/`no_term` outputs omit an expected target that is present in the
reference. Report the original ten-document, six-omission rule explicitly. Token
savings, string length, and frequency remain ineligible as difficulty scores.

**Execution:** The audit is CPU-only and retains up to ten deterministically chosen
reference-matched documents per pair so a second corpus scan is unnecessary. Fixed
TICO/WMT source fingerprints are excluded from probes, and every probe document used
for inference must later be excluded from train, validation, and test. Raw term
strings, sentences, and probe candidates remain ignored. Commit the aggregate audit,
the exact next mining input hashes, and all GPU paths and stop conditions before any
new model inference or training submission.

## 20. Follow Gemma 4's declared text-attention and training-input contract

**Date:** 2026-12-08

**Decision:** Select every existing language-model self-attention q/k/v/o projection
for DoRA, but do not require a separate `v_proj` in a Gemma 4 layer that explicitly
declares alternative key-equals-value attention and sets `v_proj` to `None`. During
text-only Gemma 4 training, pass an all-zero `mm_token_type_ids` tensor with the same
shape and integer type as `input_ids`, matching the pinned processor's representation
of text tokens without image, video, or audio positions.

**Validation:** Qwen and ordinary attention layers must retain balanced q/k/v/o
targets. An unbalanced model remains an error unless every missing value projection
belongs to an inspected module with `use_alternative_attention=true` and
`v_proj=None`. The all-zero multimodal token-type input is enabled only when the
loaded model declares `model_type=gemma4`; it is passed in both validation-loss and
optimizer forwards. Vision, audio, experts, routers, and gates remain excluded.

**Reason and preservation:** Gemma jobs `16117` and `16129` stopped before their first
optimizer update on, respectively, the overly strict projection-count assertion and
the pinned Transformers training-time `mm_token_type_ids` requirement. Preserve both
failed runs. The fix follows the checkpoint and processor contracts rather than
inventing a value projection or disabling Gemma's causal-mask validation.

## 21. Freeze the full-corpus 6-of-10 hard-term sets before context expansion

**Date:** 2026-12-08

**Decision:** Apply the declared 75-reference-document coverage floor to the complete
6,161-pair directional UN Thesaurus inventory, then score exactly ten independent
documents for each of the 1,385 eligible pairs. Select a model-specific pair only when
the expected target occurs in every reference and deterministic `base`/`no_term`
output omits it in at least six of ten documents. This freezes 315 Qwen pairs and 289
Gemma pairs; 228 are shared, while the model-specific union contains 376 pairs.

**Selection boundary:** Frequency and document frequency establish data availability
only. Token savings, string length, frequency, and cross-model agreement do not score
difficulty, add semantic pairs, or change the 6-of-10 threshold. Preserve all 4,874
probe documents as inference-only exclusions. Independent rescoring reproduced every
stored pair row and SHA-256 for both models before the selections were frozen.

**Data and scale gate:** Scan all 11,365,709 declared UN alignments plus the separately
declared Wikimedia Content Translation files for the frozen model-specific pairs.
Require source and expected-target occurrence, split whole documents 80/10/10 with
seed `failure-selected-data-v3`, exclude the mining documents and fixed evaluation,
and reject exact bilingual duplicates. Each model must have at least 430,880 training
rows and 64 train-ready pairs; a train-ready pair retains at least 50 training rows,
30 training documents, five validation documents, and five test documents.

**Tokenizer implication:** Before context-frequency filtering, the frozen sets yield
450 eligible fragmented Qwen surfaces and 432 Gemma surfaces. Both support complete
64/128/256 tiers but not 512. Use the largest complete context-supported tier without
frequency-selected semantic backfill; do not add terms merely to reach a round quota.

**Evidence and execution:** The committed expansion declaration is
`experiments/contextual_dora/failure_mined_data_expansion_plan_v3.json`. Raw selected
terms, predictions, parallel text, and adapters remain ignored. Run the CPU expansion
and its independent leak checks through
`experiments/slurm/run_failure_context_expansion_v3.sbatch` before declaring any GPU
training paths.

## 22. Supplement the frozen v3 contexts instead of relaxing the scale gate

**Date:** 2026-12-09

**Decision:** Preserve the completed UN plus Wikimedia v3 expansion as a failed data
gate attempt. It produced 435,560 Qwen training rows and 259 train-ready pairs, but
only 355,544 Gemma training rows despite 229 train-ready pairs. Keep the frozen 315
Qwen and 289 Gemma hard-pair sets, the omission-only 6-of-10 selection, and the
430,880-row/64-pair gate unchanged. Add contexts only when they contain one of the
same model-specific source terms and its expected target translation.

**Supplement:** Scan the public DGT Translation Memory v2021 English-Spanish
alignment distributed by OPUS. Its 5,856,483 links retain 42,599 source documents,
so whole-document 80/10/10 splitting remains possible. An exact scale probe added
only 11,930 Gemma training rows, so DGT alone cannot close the 75,336-row deficit.
Also scan the OPUS packaging of the UNPC v1.0 English-Spanish pairwise alignment:
28,796,588 links across 127,036 documents. Map its upstream document path back to the
same identity used by the six-way release, preserving mining-document exclusion and
split assignment across both package views. Verify every downloaded file, embedded
`LICENSE` and `README`, document count, and alignment count before accepting rows.
Continue to remove fixed-evaluation overlap, every exact failure-mining source
fingerprint, and exact bilingual duplicates across all sources.

**License boundary:** DGT-TM remains European Commission data, separate from the
Apache-2.0 code license. Reuse metadata must state the official source URL, the
latest package/release date, and European Commission ownership. UNPC retains its UN
acknowledgement and disclaimer. Raw DGT and UNPC text is downloaded from upstream
into ignored storage and is not committed or redistributed.

**Execution:** The committed declaration and CPU Slurm entry point are
`experiments/contextual_dora/failure_mined_data_expansion_plan_v4.json` and
`experiments/slurm/run_failure_context_expansion_v4.sbatch`. Do not submit tokenizer
or DoRA GPU work unless independent validation reports zero split, mining,
fixed-evaluation, and exact-duplicate overlap and both model-specific inputs pass the
unchanged scale gate. The preserved v3 count, hash, integrity, and Slurm evidence is
`experiments/contextual_dora/failure_mined_data_expansion_result_v3.json`.

## 23. Count sparse OPUS document shells without inventing aligned text

**Date:** 2026-12-09

**Decision:** Treat an OPUS alignment `linkGrp` with no links as a declared document
for upstream count validation, but do not require either raw document to contain a
sentence. Also allow a raw document with an empty sentence map when every alignment
on that side has an empty ID list, as in a legitimate `1-0` or `0-1` link. Continue
to fail if any non-empty alignment ID refers to a missing sentence.

**Reason:** The first v4 CPU attempt, Slurm job `16176`, reached the public UNPC
English-Spanish pairwise source and stopped on an upstream Spanish TEI shell with an
empty body. Its corresponding alignment group has exactly zero links. Rejecting that
document would contradict the upstream declaration of 127,036 document groups;
inventing text or dropping it from the document count would also make the integrity
check inaccurate. The failed partial output remains ignored and preserved under a
separate job-specific path.

**Pilot exposure:** Keep the complete 430,880-row SFT declaration, but order the
first capped stage deterministically so that a 256-token, 8,000-row pilot contains at
least 20 distinct contextual rows for every selected token. Frequency, document
frequency, fragmentation, and token saving only rank token surfaces after their
semantic pair has passed the frozen 6-of-10 base-omission rule; they still cannot add
or classify a difficult semantic term.

**Execution:** The committed CPU Slurm entry point
`experiments/slurm/run_failure_input_preparation_v4.sbatch` builds the model-specific
tiers, balanced SFT, evaluation splits, and tokenizer preflight without using a GPU.
CPU input validation must prove the balanced prefix and tokenizer round-trip before
GPU submission. The GPU script then verifies the same exposure
floor, the exact Slurm-assigned GPU UUID before CUDA initialization, trainable scope,
first-step gradients, old-row immutability, and stage-2 new-row immutability. The
attempt evidence and declared training paths are
`experiments/contextual_dora/failure_mined_data_expansion_attempt_v4.json` and
`experiments/contextual_dora/failure_mined_contextual_pilot_plan_v4.json`.

## 24. Repair only audited bare ampersands in fixed-hash OPUS XML metadata

**Date:** 2026-12-09

**Decision:** Parse every referenced OPUS raw document strictly first. If strict XML
parsing fails, escape only ampersands that are not already XML entities and parse the
same bytes again. Any other nonempty parse failure remains fatal. For the fixed-hash
UNPC v1.0 English and Spanish archives, require the completed expansion to report
exactly two repaired English documents and two repaired Spanish documents; a count
change is a hard integrity failure.

**Evidence:** After job `16177` stopped on an unescaped ampersand in an upstream XML
title, a complete strict parse audit covered all 159,336 English and 130,275 Spanish
XML members. In each language, exactly two nonempty documents become valid by the
narrow repair, and the invalid bytes are confined to metadata rather than sentence
elements. Three additional zero-byte members per language are not referenced by the
English-Spanish alignment. The same alignment audit independently reproduced 127,036
document groups and 28,796,588 links. Exact member paths, hashes, sizes, and counts
are recorded in
`experiments/contextual_dora/failure_mined_opus_xml_audit_v4.json`.

**Preservation and execution:** The partial output from job `16177` remains ignored
and preserved under
`results/contextual-dora-failure-mined-v4-expanded-failed-job16177`. The updated v4
plan pins the audit hash and the expected repair counts before another CPU Slurm
submission. This is not tolerant parsing, does not invent aligned text, and does not
relax any term-selection, scale, split, or leakage gate.

## 25. Require repeated split support for each tokenizer surface

**Date:** 2026-12-09

**Decision:** Continue to derive and score tokenizer surfaces from the training split
only, but make a surface eligible for a training tier only when its exact form also
occurs in at least five validation documents. Validation occurrence is an
availability gate only: it cannot change a surface's training frequency, rank,
token-saving score, or semantic difficulty. Held-out test data remains closed and
cannot select or rank tokenizer tiers.

**Reason:** The completed v4 data expansion supports 649,344 Qwen and 509,378 Gemma
training rows, but the first input-preparation attempt exposed a casing-level split
coverage gap. One Gemma surface in the train-ranked 256 tier had no validation
context. Expanding to the train-only 512 tier would leave six Qwen and ten Gemma
surfaces without any validation context. This would make paired validation incomplete
even though the underlying semantic pairs are well supported.

**Scale result:** Applying the independent five-validation-document floor leaves 531
eligible Qwen surfaces and 458 Gemma surfaces. Thus 256 is the largest declared
64/128/256/512 tier complete for both models; 512 is not justified without semantic
or casing
backfill. The 256 choice therefore follows observed repeated support rather than an
arbitrary quota. The semantic hard-term sets remain the frozen 315 Qwen and 289 Gemma
pairs selected solely by the 6-of-10 base omission rule.

**Preservation:** CPU job `16182` stopped before any GPU work. Its train-only
candidates and partial SFT remain ignored under job-specific paths. The exact failure
and aggregate support counts are recorded in
`experiments/contextual_dora/failure_mined_input_preparation_attempt_v4.json`.

## 26. Use one shared 340-pair dataset for the Qwen/Gemma comparison

**Date:** 2026-12-09

**Decision:** Do not submit GPU training from the completed model-specific v4 inputs.
Create a separately named v5 comparison in which Qwen and Gemma use the same 340
directional semantic term pairs, byte-identical train/validation/test rows, the same
ordered new-token surfaces, and byte-identical SFT rows. Keep all v4 data and CPU
preparation outputs unchanged as predecessor evidence.

**Semantic selection:** Start from the 1,385 pairs that were scored on exactly ten
independent documents for each deterministic base/no-term model. A pair is jointly
eligible only when the expected target is present in the reference and absent from
**each** model's output in at least four of ten documents. This produces 349 jointly
eligible pairs. Rank only by the lower of the two omission counts, then their sum,
then their maximum, and finally `pair_id`; freeze the first 340. The selected set has
119 pairs at a 10/10 joint minimum, 27 at 9/10, 27 at 8/10, 31 at 7/10, 24 at
6/10, 53 at 5/10, and 59 at 4/10. Frequency, document frequency, fragmentation, and
token saving remain ineligible semantic-difficulty signals.

**Shared data and tokenizer boundary:** Scan the same fixed-hash public sources and
apply the same document split, mining exclusion, fixed-evaluation exclusion, and
duplicate filters as v4. Pass the same selected-pair file to both expansion outputs
and require exact hashes for train, validation, test, and pair coverage. Candidate
frequency and support still come only from train plus a validation availability gate.
Intersect the two tokenizer-eligible surfaces and create one identically ordered
256-surface tier, while retaining model-specific old-subtoken IDs for decomposition-
mean initialization. This distinction keeps the semantic 340-pair dataset shared
without pretending that Qwen and Gemma have the same base vocabulary.

**SFT and execution gate:** Stage 1 may use every shared selected-term contextual row,
including rows without a newly added surface, so DoRA can learn all 340 semantic
pairs. The 8,000-row pilot prefix must contain at least five contexts per semantic
pair and twenty per shared added-token surface. The full SFT remains 302,774
contextual rows, 128,106 replay rows, and 4,500 validation rows. No GPU job may start
until the CPU Slurm expansion proves byte-identical model data and the input job proves
byte-identical SFT rows, complete shared tier-256 support, tokenizer round-trip, and
all prior leak gates.

**Evidence and paths:** The aggregate selection evidence and selected-pair output hash
are in
`experiments/contextual_dora/failure_mined_joint_selection_result_v5.json`. The
committed declarations and CPU entry points are
`experiments/contextual_dora/failure_mined_data_expansion_plan_v5.json`,
`experiments/contextual_dora/failure_mined_contextual_pilot_plan_v5.json`,
`experiments/slurm/run_failure_context_expansion_v5.sbatch`, and
`experiments/slurm/run_failure_input_preparation_v5.sbatch`. Raw terms, contexts,
predictions, token lists, learned weights, and `.omx/` remain excluded from product
commits.

**Execution evidence:** CPU Slurm jobs `16199` and `16209` completed successfully.
Both model paths have byte-identical files containing 641,463 train, 76,753
validation, and 64,164 test rows across 24,245/2,959/2,985 documents, respectively.
There are 657,626 train term annotations (1.025 per row on average), 277 pairs meet
the stronger train-ready definition, and every declared overlap or exact-duplicate
count is zero. The tokenizer audit finds complete shared 64/128/256/512 surface
tiers; the predeclared GPU run remains tier 256 rather than changing scale after the
audit. Both tier-256 tokenizers pass round-trip and sequence checks. The byte-identical
435,380-row SFT contains all 340 semantic pairs in stage 1, with a minimum of twelve
full-stage contexts per pair; its pilot minimums are exactly five per semantic pair
and twenty per added surface. Exact hashes and ignored artifact paths are recorded in
`experiments/contextual_dora/failure_mined_input_preparation_result_v5.json`. This is
input evidence only and makes no model-performance claim.

## 27. Re-mine a larger shared term set for Qwen4 and Gemma4

**Date:** 2026-12-10

**Decision:** Preserve the v5 Qwen3/Gemma4 comparison and start a separately named
v6 experiment for the pinned `Qwen/Qwen4-35B-A3B` and existing pinned Gemma 4 31B
model. Do not transfer Qwen3 base-failure labels to Qwen4. Re-run deterministic
base/no-term mining for both v6 models and use one shared target of 500 directional
semantic pairs and byte-identical contextual SFT rows.

**Candidate expansion:** Add the official AGROVOC Core preferred labels in English,
Spanish, Russian, and Chinese to the existing UN Thesaurus inventory. The fixed
archives yield 168,258 AGROVOC directional pairs and 173,524 pairs after merging 895
cross-source duplicates with the existing 6,161-pair inventory. AGROVOC is candidate
reference data under CC BY IGO 3.0; its archive and derived terms remain ignored and
are not redistributed. Audit every candidate against the full fixed-hash UN
six-way corpus, and retain only pairs with at least 75 independent reference
documents and exactly ten deterministic probe documents.

**Semantic rule:** Coverage is an evidence-sufficiency filter, not a difficulty
score. A pair is eligible only when its expected target occurs in the reference but
is absent from each model's deterministic no-term output in at least four of ten
documents. Rank eligible pairs only by the two models' omission counts and freeze the
first 500. If fewer than 500 meet 4-of-10, record the complete joint threshold grid
and projected context scale, stop, and request a decision before lowering the rule.
Frequency, document frequency, tokenizer fragmentation, and token saving cannot add
or classify a hard semantic pair.

**Execution order:** Stop rather than resume the superseded v5 Gemma run. First run
the v6 term/data audit. In parallel, use one Slurm-only two-GPU compatibility job to
verify that Qwen4 loads with the pinned Transformers release, stays on its allocated
GPUs, generates text, and exposes only language full-attention q/k/v/o targets. After
the shared v6 data is prepared, train Gemma4 first while retaining Qwen4 as the
follow-up on the same SFT rows. Physical GPU 0 is no longer prohibited; all CUDA work
still requires scheduler allocation and runtime device-count/memory checks.

**Superseded:** The adaptation-order portion of this paragraph was superseded by
Decision 28 on 2026-12-11. The audit, mining, hardware, and structural constraints
remain unchanged.

**Quality checks:** Remove performance-threshold stop gates. Always record paired
`base`, `expanded_init`, and `contextual_trained` results under `no_term` and `proper`.
Keep only the one-time structural checks that detect an invalid experiment: split and
evaluation leakage, tokenizer round-trip, trainable-parameter scope, unchanged
pre-existing embedding rows, unchanged stage-2 new rows, and Slurm device placement.
Qwen4's reference Python tokenizer bypasses user-added tokens inside chat segments,
so the v6 expansion uses the same pinned model repository's documented
`tokenizer-compat/` files. That compatibility tokenizer omits 243 model-reserved IDs;
fill them with their reserved placeholders first and require real new-token IDs to
begin at 248,320. A CPU round-trip must prove standalone, sentence-context, chat-
template, save, and reload behavior before training.

**Completed input audit:** CPU Slurm job `16283` scanned all 11,365,709 alignments
and found 7,658 candidates at the preserved 75-document audit floor, which would
require 75,954 base translations. Use a separate 300-document operational evidence
floor for base mining: it keeps 4,016 candidates and 39,867 merged input rows. In the
completed predecessor evidence, this floor retained 142 of 614 pairs at the same
joint 4-of-10 rule (23.1%); v6 needs 12.45% to obtain 500 of 4,016. This is a
pre-inference resource decision with a large shortfall margin, not a term-difficulty
score. Preserve the 75-document artifacts and exact hashes in
`experiments/contextual_dora/failure_mining_input_v6.json`.
The declaration and first entry points are
`experiments/contextual_dora/failure_mined_plan_v6.json`,
`experiments/slurm/run_term_data_preparation_v6.sbatch`, and
`experiments/slurm/run_qwen4_compatibility_v6.sbatch`.

**Prepared adaptation path:** After shared selection succeeds, generate a runtime
expansion plan from the fixed v4 public-source template while replacing both the
selected-pair and mining-exclusion inputs with v6 artifacts. Extract one
byte-identical data set for Qwen4 and Gemma4, then choose the largest complete shared
64/128/256/512 token-surface tier. Keep model-specific old-subtoken IDs only for mean
embedding initialization. The first actual adaptation uses 50,000 contextual rows
and 10,000 general-replay rows, with at least twenty prefix contexts per selected
semantic pair and per added surface. This is six times the 10,000-row v5 adaptation
and matches the reference-method 50,000 + 10,000 starting scale; the complete frozen
SFT remains 302,774 + 128,106 rows for later scaling. Run Gemma first because its
one-GPU allocation can start independently. Prepare Qwen4 with the same SFT hash and
cap, but do not submit its two-GPU adaptation until the Gemma result is inspected.
This original scheduling instruction is superseded by Decision 28; it remains here
only to preserve the sequence of decisions.
Do not use a performance threshold to suppress held-out or fixed paired evaluation.
The prepared entry points are
`experiments/slurm/run_failure_context_expansion_v6.sbatch`,
`experiments/slurm/run_failure_input_preparation_v6.sbatch`,
`experiments/slurm/run_contextual_dora_v6_gemma.sbatch`, and
`experiments/slurm/run_contextual_dora_v6_qwen4.sbatch`.

## 28. Prepare all v6 data automatically, then run Qwen4 first

**Date:** 2026-12-11

**Decision:** Reverse the future v6 adaptation order but stop at the data boundary.
Complete deterministic mining for both Gemma4 and Qwen4, shared selection, context
expansion, and input preparation automatically. Report the complete data evidence
before submitting any adaptation. When training resumes, run the pinned Qwen4 model
first on 50,000 contextual + 10,000 replay rows and retain Gemma4 as the
byte-identical follow-up.

**Reason:** Both base outputs are required for the unchanged joint 4-of-10 semantic
rule, while the user prioritizes the Qwen4 adaptation result and expects its sparse
MoE compute to be faster once two RTX PRO 6000 GPUs are available. The speed claim is
a scheduling hypothesis, not a measured Qwen4 runtime or performance result.

**Execution:** Keep the already-running Gemma base/no-term mining. Its order is a
per-user GPU-quota constraint and does not determine adaptation order. Cancel the
pending Gemma-first adaptation without interrupting mining or data preparation, and
do not pre-submit Qwen4. Successful mining, 500-pair selection, expansion, and input
preparation proceed automatically and then pause for reporting. A shortfall below
the declared 500 pairs or any structural failure stops the data chain. All existing
data, model revisions, structural checks, and Slurm-only GPU rules remain unchanged.

**Superseded:** The first-model, fixed 50,000 + 10,000 cap, and pre-training pause
were superseded by Decision 29 on 2026-12-14 after both mining runs completed. The
shared-data and structural-check requirements remain unchanged.

## 29. Relax candidate evidence to 250 documents and run the fastest adaptation

**Date:** 2026-12-14

**Observed evidence:** Gemma4 and Qwen4 each completed all 39,867 deterministic
base/no-term translations over the same 4,016 candidates. The joint threshold grid
contains 483 pairs at 4-of-10 and 742 at 3-of-10. The predeclared 500-pair selection
therefore stopped before context expansion, exactly as intended.

**Selection decision:** Keep the semantic difficulty rule unchanged at 4-of-10.
Instead, lower only the upstream candidate evidence floor from 300 to 250 reference
documents. This expands the pool from 4,016 to 4,429 pairs and the merged input from
39,867 to 43,971 rows. The original 39,867 deterministic no-term predictions are
reusable because their model revision, decoding, prompt text, languages, and domain
are unchanged; only 4,104 new rows per model require inference. Re-annotate reused
rows from the complete 250-document input before scoring so newly eligible pairs on
an existing probe row are included. After scoring, test 300, 295, 290, and subsequent
five-document steps down to 250, then choose the highest floor that still retains at
least 500 joint 4-of-10 pairs. Thus, if 270 documents are sufficient, candidates supported by only
250--269 documents are not selected. Document support remains an evidence filter and
does not rank semantic difficulty. Stop if the complete 250-document pool still has
fewer than 500 joint 4-of-10 pairs.

**Fast adaptation decision:** Run Gemma4 first. Qwen4 mining demonstrated that its
current compatible runtime falls back to slower reference kernels and stages cross-
GPU transfers through host memory. By contrast, the prior Gemma4 run reached all
8,000 contextual examples in about 3.5 training hours after initialization. Select
the shortest SFT prefix between 10,000 and 50,000 contextual rows that exposes every
one of the 500 semantic pairs and every selected new-token surface at least twenty
times, then run 2,000 replay rows and 256 validation-loss rows. Preserve the complete
302,774 + 128,106 SFT and Qwen4 entry point for later full-scale comparison.

**Execution:** Preserve the completed 300-document artifacts. Build a separate
`mining-floor250` input, validate exact prompt equivalence, infer only its 4,104 new
rows for each model, and merge old and new predictions with explicit hashes and
runtime provenance. Continue through unchanged 4-of-10 selection and the downstream
CPU jobs. Submit the fast one-GPU Gemma4 job with an `afterok` dependency on completed
input preparation. Keep tokenizer, parameter-scope, unchanged-embedding,
split-leakage, paired-evaluation, and Slurm device checks.

**Observed-surface consistency:** The complete floor-250 results retain 562 joint
4-of-10 pairs and select a 285-document evidence floor, where 502 pairs remain before
the strongest 500 are frozen. Preserve the first failed expansion job separately. It
exposed a Unicode presentation-form ligature that full casefold matching recognizes
but a plain case-insensitive regular expression cannot recover from the original
text. Map matched casefold spans back to their exact observed character spans so
annotations remain literal tokenizer surfaces; do not compatibility-normalize model
input or alter semantic pair eligibility.

**Shared sequence-length remedy:** The completed expansion contains 1,940,292 train,
227,551 validation, and 195,270 test rows per model, with all 500 pairs train-ready
and byte-identical outputs. Preserve the first failed input-preparation attempt: a
Gemma-rendered row had 2,057 tokens against the fixed 2,048-token training limit.
Do not raise the training limit or truncate model inputs. Before deterministic SFT
ordering and backfill, apply one shared model-independent source-plus-target limit of
1,200 characters. Keep the declared 302,774 contextual, 128,106 replay, and 4,500
validation row counts, then require both tokenizers to pass the exact 2,048-token
preflight on the resulting byte-identical SFT.

## 30. Add every missing exact selected-term spelling without retraining old rows

**Date:** 2026-12-15

**Decision:** Preserve the frozen v6 set of 500 jointly difficult directional term
pairs, but supersede its ranked 512-surface tokenizer tier with a separately named
v7 exact-canonical experiment. For each model, enumerate every unique exact source
and expected-target spelling in those pairs. If the base tokenizer already encodes a
spelling as one non-special ID that decodes to the identical string, do not add it
and keep that pre-existing embedding row frozen. Add every other spelling without a
score, rank, or numeric tier cap, initialize it from the arithmetic mean of its
original subtokens, and train every resulting new row with self-attention q/k/v/o
DoRA. Qwen and Gemma may therefore have different new-row counts while retaining the
same 500 semantic pairs and source data splits.

**Context construction:** Some selected canonical spellings occur in the public
parallel corpus only through case, inflection, or Unicode surface variants. A newly
added exact token would receive no embedding gradient in such a row. Build v7 SFT
copies by replacing only the term spans already linked to a frozen selected pair with
that pair's exact canonical source and target spellings. Preserve the original
public rows, fingerprints, documents, and v6 artifacts unchanged; record both the
original and canonicalized SFT fingerprints. General replay remains natural and
unchanged. Validation and held-out translation evaluation continue to use untouched
natural rows. If one natural row links the same observed span to multiple canonical
pairs, create one deterministic SFT copy per pair rather than assigning two different
canonical strings to the same span.

Natural replay rows are not discarded merely because they contain one of the much
broader uncapped canonical token strings. The replay stage still freezes every new
embedding row and trains DoRA only; its unchanged-row check remains blocking. This
retains the declared 128,106 natural replay rows rather than shrinking general-data
coverage as the tokenizer inventory grows.

**Training and preservation:** The first v7 adaptation is Gemma4 on the shortest
10,000--50,000-row canonicalized contextual prefix that exposes every one of the 500
semantic pairs and every model-specific new token at least twenty times, followed by
2,000 natural replay rows. Existing embedding rows remain frozen because they encode
general-language tokens shared by many contexts; translation-specific adjustment for
those terms is learned through DoRA rather than by globally moving their base vectors.
The completed v6 Gemma tier-512 training and its user-cancelled evaluation remain
preserved as a superseded pilot and are not reported as v7 evidence.

**Execution:** Prepare both model inventories and SFT inputs through
`experiments/slurm/run_failure_exact_input_preparation_v7.sbatch`. Commit aggregate
counts and exact input hashes before any GPU submission, then use
`experiments/slurm/run_contextual_dora_v7_exact_gemma_fast.sbatch`. Tokenizer
round-trip, trainable scope, unchanged old rows, replay-stage new-row immutability,
split isolation, and Slurm device placement remain blocking structural checks.
Performance thresholds do not stop paired evaluation. Raw terms, contexts, adapters,
and `.omx/` remain outside product commits.

**Input evidence:** CPU Slurm job `16404` completed from commit `7594372`. The 500
pairs contain 871 unique canonical spellings. Qwen4 classifies 246 as exact existing
tokens and 625 as missing; Gemma4 classifies 269 as existing and 602 as missing. Both
uncapped tiers pass round-trip and the 50,000-row input prefix gives every new token
and all 500 pairs at least twenty contexts. The Gemma minimum coverage-complete prefix
is 10,000 rows. Aggregate counts and tier/SFT hashes are in
`experiments/contextual_dora/failure_mined_exact_input_result_v7.json`; raw terms and
SFT text remain ignored.

## 31. Run the full two-model adaptation in ordered, separately testable phases

**Date:** 2026-12-15

**Decision:** Preserve the user-cancelled 10,000-context plus 2,000-remaining-row
Gemma v7 run as a superseded fast pilot. The next run consumes the complete declared
SFT rather than that prefix. Execute and test the models strictly in this order:
Qwen4 stage 1, Gemma4 stage 1, Qwen4 stage 2, and Gemma4 stage 2. Slurm `afterok`
dependencies enforce the order; a quality result is recorded but does not block the
next declared phase.

**Stage boundary:** Stage 1 trains every model-specific new-token embedding delta
with language self-attention q/k/v/o DoRA on all 302,774 contextual rows for one
epoch. Stage 2 loads that exact model's completed stage-1 adapter, freezes every
embedding delta, and continues DoRA alone on all 128,106 previously unused remaining
rows for one epoch. The SFT's legacy `general_replay` field remains unchanged for
hash compatibility, but this phase is described as remaining-data training rather
than as replay. It is not a fresh model and may not substitute another model's
checkpoint.

**Evaluation:** Test after each of the four phases on the same document-disjoint
validation, held-out, and fixed TICO/WMT pilot suites under identical no-term/proper
generation. Stage 1 records base, expanded-init, and trained predictions. Because
base and expanded-init cannot change in stage 2, reuse their exact stage-1 prediction
artifacts and generate only the new stage-2 trained predictions before paired
summarization.

**Execution evidence boundary:** Commit the phase-splitting implementation, exact
resources, output template, and dependency launcher before submission. Outputs live
under a new ignored `ordered-full/<chain-id>/` root, so no earlier input, adapter, or
partial evaluation is overwritten. The declaration is
`experiments/contextual_dora/failure_mined_ordered_training_plan_v7.json`.

**First submission:** The first Qwen4 stage-1 job (`16489`) stopped before SFT
tokenization or any optimizer update. Qwen4 placed its untied input embedding and
output head on different assigned GPUs; copying the CUDA token-index tensor directly
between those devices caused `index_select` to raise a device-side assertion during
mean initialization. Cancel the three unstarted dependent jobs and preserve the
failed chain. Construct independent index tensors directly on each destination
device, check every old and new ID against both embedding row counts, and submit a
new chain only after committing that remedy. Aggregate attempt evidence is in
`experiments/contextual_dora/failure_mined_ordered_training_attempt_v7.json`.

## 32. Train every selected token row and make sharded optimizer boundaries peer-safe

**Date:** 2026-12-17

**Decision:** Supersede only the execution settings of the ordered v7 plan; preserve
its data, phase order, prior adapters, logs, and failed attempts. Stage 1 now trains a
PEFT token delta for every one of the 871 selected canonical surfaces. A surface that
already maps to one exact tokenizer ID is not added to the vocabulary, but that
existing selected ID is included in `trainable_token_indices`. Qwen4 therefore trains
625 new and 246 existing selected rows; Gemma4 trains 602 new and 269 existing rows.
The underlying base embedding matrices remain frozen. Stage 2 continues to freeze all
selected-token deltas and train only q/k/v/o DoRA.

**Failure evidence:** Qwen4 stage-1 job `16497` produced stable logged losses through
42,560 examples and 2,660 logged optimizer steps, then failed with a non-finite loss
on the first example after reconstructed optimizer step 2,668. The failing row had
valid labels and ordinary length, as did the preceding accumulation batch. No
intermediate checkpoint or per-parameter finite-gradient record existed, so the
first poisoned tensor cannot be proven after the fact. The generic PyTorch global
clip did, however, move per-device norm scalars directly between GPUs, bypassing the
host-staging wrappers on a topology already demonstrated to corrupt peer copies.
Treat that path as the probable cause, not as a proven sample-level diagnosis.

**Optimizer boundary:** Replace generic sharded `clip_grad_norm_` with a global L2
clip that computes each parameter's norm on its own device, transfers only that
scalar to CPU, aggregates on the host, and applies a Python coefficient locally on
each device. Reject non-finite gradients before AdamW. After every update, reject any
non-finite trainable parameter or AdamW state tensor. These checks diagnose execution
validity; they do not gate training on translation quality.

**Recovery:** During stage 1, atomically save the PEFT adapter, optimizer, scheduler,
deterministic data cursor, loss aggregates, and Python/Torch/CUDA RNG states every 100
optimizer steps and retain the latest two checkpoints. A resumed run must rebuild the same
pinned model/tokenizer expansion and match model revision, selected-pair, tier, SFT,
example-count, accumulation, and seed metadata before loading checkpoint state.

**Execution:** The current declaration is
`experiments/contextual_dora/failure_mined_ordered_training_plan_v10.json`; aggregate
failure evidence is
`experiments/contextual_dora/failure_mined_ordered_training_attempt_v9.json`. Commit
and pass the local gate before submitting the replacement Slurm dependency chain.
Raw SFT, token strings, adapters, checkpoints, and `.omx/` remain outside product
commits.

## 33. Start the ordered full run with the viable one-GPU Gemma path

**Date:** 2026-12-18

**Decision:** Supersede the v10 execution order and Gemma resource request without
changing data, trainable parameters, optimization, stage boundaries, or evaluations.
Run Gemma stage 1 first on one RTX PRO 6000, then Qwen stage 1 on two GPUs, Gemma
remaining-data training on one GPU, and Qwen remaining-data training on two GPUs.

**Reason:** The two-GPU Qwen-first replacement remained pending while no clean pair
was schedulable. Gemma does not require two GPUs: the preserved v7 one-GPU pilot
completed its declared 10,000 contextual and 2,000 remaining rows with a 65.42 GiB
peak on a 96 GiB RTX PRO 6000. Requesting two GPUs for Gemma therefore delayed useful
work without changing the method. The structural checks, finite checks, checkpointing,
and phase-level paired evaluations remain unchanged.

**Execution:** The declaration is
`experiments/contextual_dora/failure_mined_ordered_training_plan_v11.json`. Submit all
GPU work through Slurm and preserve every superseded pending or failed chain. Do not
commit node names, private paths, raw data, learned artifacts, or `.omx/` state.

## 34. Make selected existing token rows reachable in sentence context

**Date:** 2026-12-18

**Decision:** Before adding missing canonical tokens, atomically register each selected
existing surface whose literal vocabulary entry already maps to the same non-special
base-token ID. Preserve base tokenization for existing surfaces whose decoded text is
exact but whose internal vocabulary key differs, and require those selected IDs to
occur naturally in the complete tokenized input. Reject any ID or effective-vocabulary
size change. Save and reload the tokenizer to verify both registered-existing and
newly added mappings. Use identical behavior for expanded-init and trained evaluation;
the unmodified base comparison keeps its original tokenizer.

**Reason:** Gemma stage-1 job `16807` passed GPU preflight and tokenized all 302,774
contextual rows, then stopped before validation or optimization because three of the
871 selected IDs never occurred. Those surfaces encoded to one exact ID in isolation
but to boundary-specific alternatives inside sentences. The prior v7 input check
covered every newly added tier row, while existing rows became trainable only in the
later v10 implementation. Atomic registration makes the intended existing row
reachable without creating a duplicate embedding or changing the selected terms.

**Execution:** Preserve job `16807` and its unstarted dependents. The replacement
declaration and aggregate failure record are
`experiments/contextual_dora/failure_mined_ordered_training_plan_v12.json` and
`experiments/contextual_dora/failure_mined_ordered_training_attempt_v12.json`.

## 35. Compose selected surfaces with BPE merges instead of AddedToken priority matching

**Date:** 2026-12-18

**Decision:** Supersede Decision 34's execution method before it performs an optimizer
update. Do not register selected existing or missing surfaces as AddedToken entries.
Keep each pinned model's normalizer, pre-tokenizer, token IDs, and unrelated BPE merge
order. Starting from primitive BPE symbols, construct deterministic merge paths for
every selected surface that remains inside one base pre-tokenizer segment. Promote
required existing merges and add missing final and intermediate symbols after the
preserved model rows. The unmodified base evaluation continues to use the original
tokenizer.

**Initialization and training:** Initialize a selected final symbol from the same
mean of its original base subtokens used by the prior method. Initialize a required
intermediate symbol from its primitive base symbols. Train only the naturally emitted
selected final or boundary-bearing token ID plus q/k/v/o DoRA in stage 1; keep other
mean-initialized intermediates frozen. Stage 2 still freezes every token delta and
continues DoRA alone. The BPE extension and mean initialization are rebuilt
deterministically for expanded-init evaluation and before loading a trained adapter.

**Qwen pre-tokenizer boundary:** Do not globally replace Qwen's base pre-tokenizer to
force a multiword phrase into one BPE token. It isolates 201 of the 871 canonical
surfaces into multiple segments before BPE. All 500 semantic pairs and their identical
SFT rows remain in training, but only 670 Qwen surfaces receive a trainable BPE token
row; the other surfaces are learned through contextual DoRA. Gemma's base
pre-tokenizer permits BPE composition for all 871 surfaces. This is a model-tokenizer
constraint, not a relaxed semantic-pair selection.

**Evidence:** Full CPU tokenization of all 302,774 stage-1 rows observes all 871 Gemma
and all 670 Qwen trainable BPE token IDs. Gemma adds 1,506 final/intermediate rows and
3,490 required merge rules; Qwen adds 891 rows and 2,669 rules. Standalone, sentence,
save, and reload checks pass without changing the AddedToken inventory. Aggregate
hashes and counts are in
`experiments/contextual_dora/failure_mined_bpe_merge_preflight_v13.json`. The cancelled
AddedToken run and replacement declaration are
`failure_mined_ordered_training_attempt_v13.json` and
`failure_mined_ordered_training_plan_v13.json`. GPU work remains Slurm-only and prior
inputs, cancelled outputs, raw terms, adapters, and `.omx/` state remain preserved and
uncommitted.

## 36. Honor the two-GPU request for both ordered models

**Date:** 2026-12-18

**Decision:** Cancel the healthy one-GPU Gemma BPE run and its unstarted dependent
jobs, then restart the unchanged ordered experiment with two RTX PRO 6000 GPUs for
both Gemma and Qwen. Do not resume the one-GPU optimizer state or overwrite its
output. The data, BPE construction, trainable parameters, optimization settings,
phase order, and paired evaluations remain unchanged.

**Reason:** The one-GPU Gemma setting was an execution choice intended to start work
while two-GPU jobs were constrained, but it contradicted the user's explicit
two-GPU instruction. Job `16829` was healthy through 50 optimizer updates and was
cancelled solely to correct that resource declaration. Historical Qwen job `16537`
and the first 250-document mining submission were held by `QOSMaxGRESPerUser`: the
account QOS permits at most three GPUs per user, and another one-GPU demo allocation
was active, so a two-GPU job could not start while another experiment also occupied
GPU capacity.

**Execution:** Preserve the cancelled chain and its log. The aggregate record and
replacement declaration are
`experiments/contextual_dora/failure_mined_ordered_training_attempt_v14.json` and
`experiments/contextual_dora/failure_mined_ordered_training_plan_v14.json`.

## 37. Align PEFT trainable-token wrapper inputs after model dispatch

**Date:** 2026-12-19

**Decision:** Keep the two-GPU model-parallel resource declaration and install an
explicit forward pre-hook on every PEFT trainable-token wrapper. Before the wrapper
operates, move its first tensor argument to the wrapped base layer's weight device.
When both endpoints are CUDA devices, stage the copy through host memory, matching
the existing protection for unreliable direct peer copies. Reinstall the same hook
after loading a trained adapter for evaluation.

**Reason:** Two-GPU Gemma job `16839` loaded and tokenized its inputs but failed in
the pretraining validation forward pass before any optimizer update. PEFT wraps the
untied output head after Accelerate dispatch and invokes `F.linear` directly, so the
base output layer's Accelerate input-alignment hook is bypassed. The hidden state was
on the second GPU while the output weight was on the first. This is a device-routing
defect, not a data, loss, or model-capacity failure.

**Execution:** Preserve the failed chain and cancel its unstarted dependents. The
aggregate failure record and replacement declaration are
`experiments/contextual_dora/failure_mined_ordered_training_attempt_v15.json` and
`experiments/contextual_dora/failure_mined_ordered_training_plan_v15.json`.

## 38. Resume Gemma from step 200 and bound atomic checkpoint storage

**Date:** 2026-12-19

**Decision:** Resume the two-GPU Gemma stage-1 run from its complete 200-step
checkpoint rather than repeat completed updates. Keep one rolling checkpoint in the
replacement output. Before writing an atomic temporary checkpoint, prune completed
checkpoints down to `keep - 1`; this preserves one known-good recovery point when two
are retained and prevents the temporary copy from exceeding the storage quota. Run
the normal retention pass again after the atomic rename.

**Reason:** Job `16848` trained normally through update 300, with recent mean loss
falling from 6.7255 at step 10 to 1.4951 at step 300. It failed only when the
300-step checkpoint manifest write returned `ENOSPC`; the adapter and optimizer
temporary files had already consumed the remaining quota. The 200-step checkpoint is
complete and records cursor position 3,200. The incomplete 300-step temporary copy
and obsolete 100-step checkpoint were removed after the job stopped, leaving the
validated 200-step recovery point intact.

**Execution:** Preserve the failed run and loss log. The aggregate failure record
and replacement declaration are
`experiments/contextual_dora/failure_mined_ordered_training_attempt_v16.json` and
`experiments/contextual_dora/failure_mined_ordered_training_plan_v16.json`.

## 39. Wait for usable memory on both Slurm-assigned GPUs

**Date:** 2026-12-19

**Decision:** Keep the two-GPU Gemma and Qwen declarations, but do not fail
immediately when the scheduler-assigned devices are still occupied outside this
experiment. From inside the valid Slurm allocation, poll both devices every 60
seconds for up to twelve hours. Load the model and resume only after each device has
at least 88 GiB free and at least 90 GiB total memory. If the timeout expires, stop
before loading the model or updating the optimizer.

**Reason:** Gemma resume job `17095` received two declared GPUs but stopped after 42
seconds because at least one assigned RTX PRO 6000 had less than 7 GiB free. The
model was never loaded and the complete step-200 checkpoint was unchanged. Failing
the whole dependency chain immediately converts transient device contamination into
manual resubmission work; waiting inside the allocation lets the unchanged run begin
automatically when its assigned resources become genuinely usable.

**Execution:** Do not record other users, process paths, node names, raw data, or
learned artifacts in the public repository. Preserve the failed chain and resume
from the same validated step-200 checkpoint. The aggregate failure record and
replacement declaration are
`experiments/contextual_dora/failure_mined_ordered_training_attempt_v17.json` and
`experiments/contextual_dora/failure_mined_ordered_training_plan_v17.json`.

## 40. Restart Gemma stage 1 from step zero

**Date:** 2026-12-19

**Decision:** Cancel the step-200 recovery job before it loads the model and restart
Gemma stage 1 from step zero at the user's explicit request. Preserve the prior
checkpoint as historical evidence but do not load its adapter, optimizer, scheduler,
cursor, or RNG state. Keep the same data, BPE construction, trainable parameters,
optimizer settings, two-GPU request, phase order, and evaluations.

**Readiness and storage:** Require at least 60 GiB free on each assigned GPU. The
same two-GPU configuration previously measured a 37.40 GiB per-GPU peak, leaving
more than 22 GiB headroom at startup. Save every 100 optimizer steps and retain two
checkpoints. Before each atomic temporary save, prune completed checkpoints to one,
so one recovery point remains while the next is written and checkpoint copies cannot
grow without bound.

**Execution:** The cancelled wait performed zero optimizer updates. Preserve it and
its unstarted dependents. The aggregate record and replacement declaration are
`experiments/contextual_dora/failure_mined_ordered_training_attempt_v18.json` and
`experiments/contextual_dora/failure_mined_ordered_training_plan_v18.json`.

## 41. Account for the readiness check's CUDA context

**Date:** 2026-12-20

**Decision:** Lower the two-GPU startup readiness floor from 60 GiB to 59 GiB per
assigned device and otherwise repeat the fresh step-zero v18 declaration unchanged.

**Reason:** The limiting device stabilized at 59.95 GiB free after unrelated load
fell, but the readiness process itself creates a small CUDA context before measuring
free memory. The strict 60 GiB comparison therefore prevented startup by about 0.05
GiB even though the same configuration's measured peak is 37.40 GiB per GPU. A 59
GiB floor still provides more than 21 GiB of measured headroom.

**Execution:** Cancel v18 before model loading or optimizer updates, preserve its
log, and submit v19 from step zero. Do not change data, model revision, BPE behavior,
trainable parameters, optimizer settings, checkpoint policy, phase order, or paired
evaluations. The aggregate record and replacement declaration are
`experiments/contextual_dora/failure_mined_ordered_training_attempt_v19.json` and
`experiments/contextual_dora/failure_mined_ordered_training_plan_v19.json`.

## 42. Require a stable, uncontaminated Slurm GPU allocation

**Date:** 2026-12-20

**Decision:** Do not load model weights merely because both assigned GPUs pass one
free-memory sample. Require five consecutive 60-second checks in which every device
has at least 88 GiB free and no compute process other than the readiness process is
present on either assigned GPU. Permit the generic submission entry point to target
a scheduler node at runtime so multiple node candidates can be monitored without
committing private node names.

**Reason:** The v19 allocation passed its 59 GiB point-in-time floor, after which
compute processes outside its Slurm job consumed substantial memory on both devices.
Gemma's weight load took 9 minutes 57 seconds instead of the earlier clean 1 minute
53 seconds. It completed loading but had performed zero optimizer updates when
cancelled. A free-memory threshold alone cannot distinguish a stable allocation from
a temporarily quiet contaminated device.

**Execution:** Preserve the cancelled v19 log and submit fresh, distinct chain IDs
to scheduler candidates. Only a chain that passes the stable clean-allocation window
may load the model. Keep the unchanged data, model revision, BPE behavior, trainable
parameters, optimizer, checkpoint policy, phase order, and paired evaluations. The
aggregate record and replacement declaration are
`experiments/contextual_dora/failure_mined_ordered_training_attempt_v20.json` and
`experiments/contextual_dora/failure_mined_ordered_training_plan_v20.json`.
