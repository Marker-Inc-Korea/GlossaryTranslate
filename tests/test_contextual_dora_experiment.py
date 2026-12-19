import gzip
import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path

import pytest

from experiments.contextual_dora.agrovoc import parse_agrovoc_core
from experiments.contextual_dora.audit_full_un_terms import (
    audit_corpus,
    build_agrovoc_pair_inventory,
    build_pair_inventory,
    merge_pair_inventories,
)
from experiments.contextual_dora.build_failure_expansion_plan import (
    build_expansion_plan,
)
from experiments.contextual_dora.build_failure_sft import (
    _annotation_tokens,
    _bilingual_dedup_key,
    _original_bilingual_key,
    _within_combined_character_limit,
    build_failure_sft,
    canonicalize_context_row,
    canonicalize_context_rows,
)
from experiments.contextual_dora.build_full_failure_mining_input import (
    build_failure_mining_input,
)
from experiments.contextual_dora.build_joint_candidate_tiers import build_joint_tiers
from experiments.contextual_dora.build_joint_expansion_plan import (
    build_joint_expansion_plan,
)
from experiments.contextual_dora.build_scaled_sft import build_scaled_sft
from experiments.contextual_dora.build_sft import build_sft_rows
from experiments.contextual_dora.candidate_analysis import (
    _encoding_ids,
    _glossary_strings,
    _tier_document_floors,
    _validation_support_rows,
    analyze_annotated_candidates,
    analyze_candidates,
    annotated_support_document_frequencies,
    build_nested_tiers,
)
from experiments.contextual_dora.check_failure_inputs import check_failure_inputs
from experiments.contextual_dora.check_gate import check_gate
from experiments.contextual_dora.check_gate import main as check_gate_main
from experiments.contextual_dora.check_scaled_inputs import check_scaled_inputs
from experiments.contextual_dora.common import (
    Candidate,
    assert_training_rows,
    candidate_is_eligible,
    candidate_score,
    count_exact_literal,
    count_literal,
    read_jsonl,
    sha256_file,
    text_fingerprint,
)
from experiments.contextual_dora.evaluate import generation_eos_token_ids
from experiments.contextual_dora.exact_term_inventory import (
    build_exact_inventory,
    canonical_surfaces,
    is_exact_existing_token,
)
from experiments.contextual_dora.expand_failure_contexts import (
    PairMatcher,
    _matched_surface,
    _opus_document_id,
    _opus_raw_member,
    _validate_opus_repair_counts,
    _wikimedia_document_id,
    expand_from_plan,
    iter_json_array,
    iter_opus_document_alignments,
    load_selected_pairs,
)
from experiments.contextual_dora.failure_mining import (
    build_selected_contexts,
    choose_mining_documents,
    pair_document_coverage,
    pair_id,
    prepare_mining_rows,
    score_failure_predictions,
    split_for_document,
)
from experiments.contextual_dora.incremental_failure_mining import (
    build_incremental_input,
    merge_predictions,
)
from experiments.contextual_dora.modeling import (
    attention_target_names,
    extend_bpe_model_payload,
    install_cuda_peer_staged_loss,
    install_cuda_peer_staging,
    install_trainable_token_input_alignment,
    load_model_and_tokenizer,
    load_model_spec,
    register_existing_tokens,
    token_training_config,
    tokenizer_effective_vocab_size,
    trainable_parameter_manifest,
)
from experiments.contextual_dora.predict_base_failures import (
    completion_length,
    eos_token_ids,
    fixed_batches,
)
from experiments.contextual_dora.prepare_contexts import (
    _split_for,
    prepare_tico19_contexts,
)
from experiments.contextual_dora.prepare_un_contexts import (
    _document_key,
    parse_un_thesaurus,
)
from experiments.contextual_dora.select_joint_failures import (
    MODEL_KEYS,
    select_joint_failures,
)
from experiments.contextual_dora.select_joint_failures import (
    main as select_joint_failures_main,
)
from experiments.contextual_dora.select_training_prefix import minimum_coverage_prefix
from experiments.contextual_dora.select_training_tier import select_training_tier
from experiments.contextual_dora.train import (
    _prune_training_checkpoints,
    host_staged_clip_grad_norm,
    masked_sft_example,
    selected_token_inventory,
    text_only_forward_inputs,
    validate_sft_manifest,
    validate_stage1_output,
    validate_training_checkpoint,
)
from experiments.contextual_dora.validate_failure_data import validate_failure_data


def _failure_sft_context(
    row_id: str,
    split: str,
    document_id: str,
    source: str,
    target: str,
    term_source: str,
    term_target: str,
) -> dict:
    return {
        "id": row_id,
        "split": split,
        "document_id": document_id,
        "source_lang": "English",
        "target_lang": "Spanish",
        "source": source,
        "target": target,
        "source_sha256": text_fingerprint(source),
        "target_sha256": text_fingerprint(target),
        "proper_terms": [
            {
                "pair_id": f"{term_source}->{term_target}",
                "source": term_source,
                "target": term_target,
            }
        ],
    }


def test_failure_sft_shared_character_limit_excludes_long_rows() -> None:
    assert _within_combined_character_limit(
        {"source": "short", "target": "row"}, 8
    )
    assert not _within_combined_character_limit(
        {"source": "too long", "target": "row"}, 8
    )
    with pytest.raises(ValueError, match="must be positive"):
        _within_combined_character_limit({"source": "a", "target": "b"}, 0)


def test_exact_literal_matching_preserves_case_and_ascii_boundaries() -> None:
    assert count_exact_literal("Use Alpha here.", "Alpha") == 1
    assert count_exact_literal("Use alpha here.", "Alpha") == 0
    assert count_exact_literal("AlphaBeta", "Alpha") == 0


def test_pair_linked_annotation_requires_exact_canonical_surface() -> None:
    lookup = {"Alpha": "Alpha"}
    pair_tokens = {"pair-a": ("Alpha",)}
    exact = {
        "source": "Use Alpha here.",
        "target": "Traducción.",
        "proper_terms": [{"pair_id": "pair-a", "source": "alpha"}],
    }
    case_variant = {**exact, "source": "Use alpha here."}

    assert _annotation_tokens(exact, lookup, pair_tokens) == ["Alpha"]
    assert _annotation_tokens(case_variant, lookup, pair_tokens) == []


def test_context_canonicalization_inserts_exact_selected_spellings() -> None:
    row = _failure_sft_context(
        "train-a",
        "train",
        "doc-a",
        "Use alpha here.",
        "Use alfa aquí.",
        "alpha",
        "alfa",
    )
    row["proper_terms"][0]["pair_id"] = "pair-a"

    canonical = canonicalize_context_row(row, {"pair-a": ("Alpha", "Alfa")})

    assert canonical["source"] == "Use Alpha here."
    assert canonical["target"] == "Use Alfa aquí."
    assert canonical["source_sha256"] == text_fingerprint(canonical["source"])
    assert canonical["original_source_sha256"] == row["source_sha256"]
    assert canonical["proper_terms"][0]["source"] == "Alpha"
    assert _original_bilingual_key(canonical) == (
        row["source_sha256"],
        row["target_sha256"],
    )


def test_context_canonicalization_splits_conflicting_pair_targets() -> None:
    row = _failure_sft_context(
        "train-a",
        "train",
        "doc-a",
        "Use alpha here.",
        "Use alfa aquí.",
        "alpha",
        "alfa",
    )
    row["proper_terms"] = [
        {"pair_id": "pair-a", "source": "alpha", "target": "alfa"},
        {"pair_id": "pair-b", "source": "alpha", "target": "alfa"},
    ]

    canonical = canonicalize_context_rows(
        row,
        {
            "pair-a": ("Alpha", "Alfa"),
            "pair-b": ("Alpha", "Álfa"),
        },
    )

    assert len(canonical) == 2
    assert {item["target"] for item in canonical} == {
        "Use Alfa aquí.",
        "Use Álfa aquí.",
    }
    assert len({item["id"] for item in canonical}) == 2
    assert all(len(item["proper_terms"]) == 1 for item in canonical)
    assert _bilingual_dedup_key(canonical[0]) != _bilingual_dedup_key(canonical[1])


def test_exact_inventory_keeps_every_missing_canonical_surface() -> None:
    class FakeTokenizer:
        all_special_ids: list[int] = []

        def encode(self, token: str, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            return {"Alpha": [1], "Alfa": [2, 3], "Beta": [4, 5], "Béta": [6, 7]}[
                token
            ]

        def decode(self, ids: list[int], **_kwargs: object) -> str:
            return "Alpha" if ids == [1] else ""

    selected = [
        {"joint_rank": 1, "pair_id": "a", "source": "Alpha", "target": "Alfa"},
        {"joint_rank": 2, "pair_id": "b", "source": "Beta", "target": "Béta"},
    ]
    train = [
        _failure_sft_context(
            "train-a", "train", "doc-a", "Alpha", "Alfa", "Alpha", "Alfa"
        ),
        _failure_sft_context(
            "train-b", "train", "doc-b", "Beta", "Béta", "Beta", "Béta"
        ),
    ]
    train[0]["proper_terms"][0]["pair_id"] = "a"
    train[1]["proper_terms"][0]["pair_id"] = "b"
    validation = [dict(row, split="validation") for row in train]

    rows, summary = build_exact_inventory(
        selected_pairs=selected,
        train_rows=train,
        validation_rows=validation,
        tokenizer=FakeTokenizer(),
        minimum_train_contexts=1,
        minimum_validation_contexts=1,
    )

    assert [row["token"] for row in canonical_surfaces(selected)] == [
        "Alpha",
        "Alfa",
        "Beta",
        "Béta",
    ]
    assert is_exact_existing_token(FakeTokenizer(), "Alpha") == (True, [1])
    assert {row["token"] for row in rows} == {"Alfa", "Beta", "Béta"}
    assert summary["exact_existing_surfaces"] == 1
    assert summary["missing_exact_surfaces"] == 3
    assert summary["complete"] is True


def test_build_failure_sft_keeps_document_boundary_and_two_stages() -> None:
    focused_train = [
        _failure_sft_context(
            "train-a",
            "train",
            "doc-a",
            "Alpha appears here.",
            "Alfa aparece.",
            "Alpha",
            "Alfa",
        ),
        _failure_sft_context(
            "train-b",
            "train",
            "doc-b",
            "Beta appears here.",
            "Beta aparece.",
            "Beta",
            "Beta",
        ),
        _failure_sft_context(
            "train-too-long",
            "train",
            "doc-c",
            f"Alpha {'x' * 100}",
            "Alfa aparece.",
            "Alpha",
            "Alfa",
        ),
    ]
    validation = [
        _failure_sft_context(
            "val-a",
            "validation",
            "doc-v1",
            "Alpha validation.",
            "Alfa validación.",
            "Alpha",
            "Alfa",
        ),
        _failure_sft_context(
            "val-b",
            "validation",
            "doc-v2",
            "Beta validation.",
            "Beta validación.",
            "Beta",
            "Beta",
        ),
        _failure_sft_context(
            "val-too-long",
            "validation",
            "doc-v3",
            f"Alpha {'x' * 100}",
            "Alfa validación.",
            "Alpha",
            "Alfa",
        ),
    ]
    replay = [
        {
            "id": "replay-a",
            "split": "train",
            "document_id": "doc-a",
            "source_lang": "English",
            "target_lang": "Spanish",
            "source": "A general sentence.",
            "target": "Una oración general.",
        },
        {
            "id": "replay-b",
            "split": "train",
            "document_id": "doc-b",
            "source_lang": "English",
            "target_lang": "Spanish",
            "source": "Another general sentence.",
            "target": "Otra oración general.",
        },
        {
            "id": "wrong-document",
            "split": "train",
            "document_id": "doc-v1",
            "source_lang": "English",
            "target_lang": "Spanish",
            "source": "This row must not be replayed.",
            "target": "Esta fila no debe usarse.",
        },
        {
            "id": "replay-too-long",
            "split": "train",
            "document_id": "doc-c",
            "source_lang": "English",
            "target_lang": "Spanish",
            "source": "x" * 100,
            "target": "Una oración general.",
        },
    ]
    rows = build_failure_sft(
        focused_train,
        replay,
        validation,
        ["Alpha", "Beta"],
        stage1_rows=2,
        stage2_rows=2,
        validation_count=2,
        fixed_evaluation_hashes=set(),
        seed=17,
        max_combined_characters=80,
    )
    assert [row["stage"] for row in rows].count("contextual") == 2
    assert [row["stage"] for row in rows].count("general_replay") == 2
    assert [row["stage"] for row in rows].count("validation") == 2
    assert {row["document_id"] for row in rows if row["split"] == "train"} == {
        "doc-a",
        "doc-b",
    }
    assert not any(row["id"].endswith("too-long") for row in rows)


def test_failure_sft_can_keep_natural_replay_with_frozen_tier_token() -> None:
    train = [
        _failure_sft_context(
            "train-a", "train", "doc-a", "Alpha source.", "Alfa.", "Alpha", "Alfa"
        )
    ]
    validation = [
        _failure_sft_context(
            "val-a",
            "validation",
            "doc-v",
            "Alpha validation.",
            "Alfa.",
            "Alpha",
            "Alfa",
        )
    ]
    replay = [
        {
            "id": "replay-a",
            "split": "train",
            "document_id": "doc-a",
            "source_lang": "English",
            "target_lang": "Spanish",
            "source": "Alpha also occurs naturally.",
            "target": "Alfa también aparece naturalmente.",
        }
    ]

    with pytest.raises(ValueError, match="eligible replay"):
        build_failure_sft(
            train,
            replay,
            validation,
            ["Alpha"],
            stage1_rows=1,
            stage2_rows=1,
            validation_count=1,
            fixed_evaluation_hashes=set(),
            seed=17,
        )

    rows = build_failure_sft(
        train,
        replay,
        validation,
        ["Alpha"],
        stage1_rows=1,
        stage2_rows=1,
        validation_count=1,
        fixed_evaluation_hashes=set(),
        seed=17,
        allow_tier_tokens_in_replay=True,
    )
    replay_rows = [row for row in rows if row["stage"] == "general_replay"]
    assert [row["id"] for row in replay_rows] == ["replay-a"]


def test_build_failure_sft_can_keep_all_shared_selected_term_contexts() -> None:
    focused_train = [
        _failure_sft_context(
            "train-added",
            "train",
            "doc-a",
            "Alpha appears here.",
            "Alfa aparece aquí.",
            "Alpha",
            "Alfa",
        ),
        _failure_sft_context(
            "train-dora-only",
            "train",
            "doc-b",
            "Beta appears here.",
            "Beta aparece aquí.",
            "Beta",
            "Beta",
        ),
    ]
    validation = [
        _failure_sft_context(
            "validation-added",
            "validation",
            "doc-v",
            "Alpha validation.",
            "Alfa validación.",
            "Alpha",
            "Alfa",
        )
    ]
    replay = [
        {
            "id": "replay",
            "split": "train",
            "document_id": "doc-a",
            "source_lang": "English",
            "target_lang": "Spanish",
            "source": "A general sentence.",
            "target": "Una oración general.",
        }
    ]

    rows = build_failure_sft(
        focused_train,
        replay,
        validation,
        ["Alpha"],
        stage1_rows=2,
        stage2_rows=1,
        validation_count=1,
        fixed_evaluation_hashes=set(),
        seed=17,
        pilot_prefix_rows=2,
        pilot_min_contexts_per_token=1,
        pilot_min_contexts_per_pair=1,
        include_all_focused_contexts=True,
    )

    stage1 = [row for row in rows if row["stage"] == "contextual"]
    assert {row["id"] for row in stage1} == {"train-added", "train-dora-only"}
    assert next(row for row in stage1 if row["id"] == "train-dora-only")[
        "matched_new_tokens"
    ] == []
    assert {
        pair_id for row in stage1 for pair_id in row["matched_term_pair_ids"]
    } == {"Alpha->Alfa", "Beta->Beta"}


def _joint_failure_row(pair_number: int, failures: int) -> dict:
    return {
        "pair_id": f"pair-{pair_number:03d}",
        "source": f"source {pair_number}",
        "target": f"target {pair_number}",
        "source_lang": "English",
        "target_lang": "Spanish",
        "scored_documents": 10,
        "failed_documents": failures,
    }


def test_joint_failure_selection_requires_both_models_and_ranks_deterministically() -> None:
    qwen = {
        row["pair_id"]: row
        for row in (
            _joint_failure_row(1, 10),
            _joint_failure_row(2, 8),
            _joint_failure_row(3, 4),
            _joint_failure_row(4, 7),
        )
    }
    gemma = {
        row["pair_id"]: row
        for row in (
            _joint_failure_row(1, 9),
            _joint_failure_row(2, 4),
            _joint_failure_row(3, 4),
            _joint_failure_row(4, 3),
        )
    }

    selected, stats = select_joint_failures(
        {MODEL_KEYS[0]: qwen, MODEL_KEYS[1]: gemma},
        minimum_failed_documents=4,
        selected_pairs=2,
    )

    assert [row["pair_id"] for row in selected] == ["pair-001", "pair-002"]
    assert selected[1]["model_failed_documents"] == {
        MODEL_KEYS[0]: 8,
        MODEL_KEYS[1]: 4,
    }
    assert stats["jointly_eligible_pairs"] == 3
    assert stats["selected_pairs"] == 2


def test_joint_failure_selection_filters_to_evidence_supported_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_keys = ("qwen4-35b-a3b", "gemma4-31b")
    arguments = ["select_joint_failures"]
    for model_key in model_keys:
        all_pairs = tmp_path / f"{model_key}.jsonl"
        all_pairs.write_text(
            "".join(
                json.dumps(_joint_failure_row(pair_number, failures)) + "\n"
                for pair_number, failures in ((1, 8), (2, 7))
            ),
            encoding="utf-8",
        )
        manifest = tmp_path / f"{model_key}.manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "outputs": {"all_pairs": {"sha256": sha256_file(all_pairs)}},
                    "uses_frequency_or_token_saving_score": False,
                    "min_scorable_documents": 10,
                    "counts": {"scored_pairs": 2},
                }
            ),
            encoding="utf-8",
        )
        arguments.extend(
            (
                "--model-key",
                model_key,
                f"--{model_key}-all-pairs",
                str(all_pairs),
                f"--{model_key}-selection-manifest",
                str(manifest),
            )
        )

    eligible = tmp_path / "eligible.jsonl"
    eligible.write_text('{"pair_id": "pair-002"}\n', encoding="utf-8")
    output = tmp_path / "selected.jsonl"
    manifest = tmp_path / "selected.manifest.json"
    arguments.extend(
        (
            "--eligible-pairs",
            str(eligible),
            "--minimum-failed-documents",
            "4",
            "--selected-pairs",
            "1",
            "--output",
            str(output),
            "--manifest",
            str(manifest),
        )
    )
    monkeypatch.setattr(sys, "argv", arguments)

    assert select_joint_failures_main() == 0
    assert [row["pair_id"] for row in read_jsonl(output)] == ["pair-002"]
    selection = json.loads(manifest.read_text(encoding="utf-8"))
    assert selection["eligibility_filter"]["pairs"] == 1
    assert selection["counts"]["scored_pairs"] == 1


def test_minimum_coverage_prefix_uses_shortest_bounded_contextual_prefix() -> None:
    rows = [
        {
            "split": "train",
            "stage": "contextual",
            "matched_new_tokens": ["alpha"],
            "matched_term_pair_ids": ["pair-a"],
        },
        {
            "split": "validation",
            "stage": "validation",
            "matched_new_tokens": ["beta"],
            "matched_term_pair_ids": ["pair-b"],
        },
        {
            "split": "train",
            "stage": "contextual",
            "matched_new_tokens": ["beta"],
            "matched_term_pair_ids": ["pair-b"],
        },
        {
            "split": "train",
            "stage": "contextual",
            "matched_new_tokens": ["alpha"],
            "matched_term_pair_ids": ["pair-a"],
        },
        {
            "split": "train",
            "stage": "contextual",
            "matched_new_tokens": ["beta"],
            "matched_term_pair_ids": ["pair-b"],
        },
    ]

    assert minimum_coverage_prefix(
        rows,
        tokens={"alpha", "beta"},
        pair_ids={"pair-a", "pair-b"},
        minimum_contexts=2,
        minimum_rows=3,
        maximum_rows=4,
    ) == 4


def test_incremental_failure_input_reuses_only_identical_prompts(
    tmp_path: Path,
) -> None:
    old_input = tmp_path / "old.jsonl"
    new_input = tmp_path / "new.jsonl"
    output = tmp_path / "incremental.jsonl"
    old_manifest = tmp_path / "old.manifest.json"
    new_manifest = tmp_path / "new.manifest.json"
    output_manifest = tmp_path / "incremental.manifest.json"
    shared = {
        "id": "shared",
        "document_id": "doc-1",
        "source_lang": "English",
        "target_lang": "Spanish",
        "source": "Shared source",
        "reference": "Referencia",
        "domain": "public policy",
        "proper_terms": [{"pair_id": "pair-a"}],
    }
    added = {**shared, "id": "added", "document_id": "doc-2"}
    old_input.write_text(json.dumps(shared) + "\n", encoding="utf-8")
    new_input.write_text(
        "".join(json.dumps(row) + "\n" for row in (shared, added)),
        encoding="utf-8",
    )
    old_manifest.write_text(
        json.dumps({"outputs": {"input": {"sha256": sha256_file(old_input)}}}),
        encoding="utf-8",
    )
    new_manifest.write_text(
        json.dumps({"outputs": {"input": {"sha256": sha256_file(new_input)}}}),
        encoding="utf-8",
    )

    manifest = build_incremental_input(
        old_input_path=old_input,
        old_manifest_path=old_manifest,
        new_input_path=new_input,
        new_manifest_path=new_manifest,
        output_path=output,
        manifest_path=output_manifest,
    )

    assert manifest["counts"] == {
        "old_rows": 1,
        "relaxed_floor_rows": 2,
        "reused_rows": 1,
        "new_rows": 1,
    }
    assert [json.loads(line)["id"] for line in output.read_text().splitlines()] == [
        "added"
    ]


def test_incremental_failure_merge_reannotates_reused_predictions(
    tmp_path: Path,
) -> None:
    old_input = tmp_path / "old.jsonl"
    new_input = tmp_path / "new.jsonl"
    incremental_input = tmp_path / "incremental.jsonl"
    old_predictions = tmp_path / "old.predictions.jsonl"
    incremental_predictions = tmp_path / "incremental.predictions.jsonl"
    output = tmp_path / "merged.predictions.jsonl"
    output_manifest = tmp_path / "merged.manifest.json"
    base = {
        "document_id": "doc-1",
        "source_lang": "English",
        "target_lang": "Spanish",
        "source": "Source",
        "reference": "Referencia",
        "domain": "public policy",
    }
    old_row = {**base, "id": "old", "proper_terms": [{"pair_id": "pair-a"}]}
    reused_row = {
        **old_row,
        "proper_terms": [{"pair_id": "pair-a"}, {"pair_id": "pair-new"}],
    }
    added_row = {
        **base,
        "id": "new",
        "document_id": "doc-2",
        "proper_terms": [{"pair_id": "pair-new"}],
    }
    old_input.write_text(json.dumps(old_row) + "\n", encoding="utf-8")
    new_input.write_text(
        json.dumps(reused_row) + "\n" + json.dumps(added_row) + "\n",
        encoding="utf-8",
    )
    incremental_input.write_text(json.dumps(added_row) + "\n", encoding="utf-8")

    def prediction(row: dict) -> dict:
        return {
            **row,
            "prediction": "Prediccion",
            "mode": "no_term",
            "variant": "base",
        }

    old_predictions.write_text(
        json.dumps(prediction(old_row)) + "\n", encoding="utf-8"
    )
    incremental_predictions.write_text(
        json.dumps(prediction(added_row)) + "\n", encoding="utf-8"
    )
    model = {"model_id": "model", "revision": "revision", "key": "model-key"}
    decoding = {"do_sample": False, "mode": "no_term"}
    runtime = {"prediction_seconds": 1.0}
    old_prediction_manifest = tmp_path / "old.predictions.manifest.json"
    incremental_prediction_manifest = tmp_path / "new.predictions.manifest.json"
    incremental_input_manifest = tmp_path / "incremental.input.manifest.json"
    old_prediction_manifest.write_text(
        json.dumps(
            {
                "model": model,
                "decoding": decoding,
                "runtime": runtime,
                "output": {"sha256": sha256_file(old_predictions)},
            }
        ),
        encoding="utf-8",
    )
    incremental_prediction_manifest.write_text(
        json.dumps(
            {
                "model": model,
                "decoding": decoding,
                "runtime": runtime,
                "output": {"sha256": sha256_file(incremental_predictions)},
            }
        ),
        encoding="utf-8",
    )
    incremental_input_manifest.write_text(
        json.dumps({"output": {"sha256": sha256_file(incremental_input)}}),
        encoding="utf-8",
    )

    manifest = merge_predictions(
        old_input_path=old_input,
        old_predictions_path=old_predictions,
        old_prediction_manifest_path=old_prediction_manifest,
        new_input_path=new_input,
        incremental_input_path=incremental_input,
        incremental_input_manifest_path=incremental_input_manifest,
        incremental_predictions_path=incremental_predictions,
        incremental_prediction_manifest_path=incremental_prediction_manifest,
        output_path=output,
        manifest_path=output_manifest,
    )

    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert manifest["counts"] == {
        "rows": 2,
        "reused_predictions": 1,
        "new_predictions": 1,
    }
    assert [term["pair_id"] for term in rows[0]["proper_terms"]] == [
        "pair-a",
        "pair-new",
    ]


def test_joint_expansion_plan_uses_one_exact_selection_for_both_models(
    tmp_path: Path,
) -> None:
    selected = tmp_path / "selected.jsonl"
    rows = []
    for rank in range(1, 341):
        row = _joint_failure_row(rank, 4)
        row.update(
            {
                "scored_documents_per_model": 10,
                "model_failed_documents": {key: 4 for key in MODEL_KEYS},
                "joint_minimum_failed_documents": 4,
                "joint_total_failed_documents": 8,
                "joint_maximum_failed_documents": 4,
                "joint_rank": rank,
                "selected": True,
            }
        )
        rows.append(row)
    selected.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    selection_manifest = tmp_path / "selection-manifest.json"
    selection_manifest.write_text(
        json.dumps(
            {
                "difficulty_uses_frequency_or_token_saving": False,
                "models": list(MODEL_KEYS),
                "documents_per_pair_per_model": 10,
                "minimum_failed_documents_per_model": 4,
                "ranking": ["joint omission rank"],
                "counts": {"selected_pairs": 340},
                "output": {"sha256": sha256_file(selected)},
            }
        ),
        encoding="utf-8",
    )
    source_template = tmp_path / "v4-plan.json"
    source_template.write_text(
        json.dumps(
            {
                "inputs": {"selected_pairs": {}, "public_source": {"fixed": True}},
                "quality_filters": {"minimum_characters": 20},
                "split": {"seed": "fixed"},
                "data_sufficiency_gate": {"minimum_train_rows": 430880},
                "stop_conditions": ["any selected-pair mismatch", "any leak"],
            }
        ),
        encoding="utf-8",
    )

    plan = build_joint_expansion_plan(
        source_template_path=source_template,
        selection_path=selected,
        selection_manifest_path=selection_manifest,
        output_root="results/joint/data",
    )

    specs = plan["inputs"]["selected_pairs"]
    assert specs[MODEL_KEYS[0]] == specs[MODEL_KEYS[1]]
    assert specs[MODEL_KEYS[0]]["pairs"] == 340
    assert plan["selection"]["shared_across_models"] is True
    assert plan["output_identity_gate"]["exact_same_train_validation_test_rows"]


def test_joint_expansion_plan_supports_qwen4_shared_500_and_mining_overrides(
    tmp_path: Path,
) -> None:
    model_keys = ("qwen4-35b-a3b", "gemma4-31b")
    selected = tmp_path / "selected.jsonl"
    rows = []
    for rank in range(1, 501):
        row = _joint_failure_row(rank, 4)
        row.update(
            {
                "model_failed_documents": {key: 4 for key in model_keys},
                "joint_rank": rank,
                "selected": True,
            }
        )
        rows.append(row)
    selected.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    manifest = tmp_path / "selection.json"
    manifest.write_text(
        json.dumps(
            {
                "difficulty_uses_frequency_or_token_saving": False,
                "models": list(model_keys),
                "documents_per_pair_per_model": 10,
                "minimum_failed_documents_per_model": 4,
                "ranking": ["joint omission rank"],
                "counts": {"selected_pairs": 500},
                "output": {"sha256": sha256_file(selected)},
            }
        ),
        encoding="utf-8",
    )
    template = tmp_path / "template.json"
    template.write_text(
        json.dumps(
            {
                "inputs": {"selected_pairs": {}},
                "quality_filters": {},
                "split": {},
                "data_sufficiency_gate": {},
                "stop_conditions": [],
            }
        ),
        encoding="utf-8",
    )
    mining_documents = tmp_path / "documents.txt"
    mining_documents.write_text("doc-a\ndoc-b\n", encoding="utf-8")
    mining_rows = tmp_path / "mining.jsonl"
    mining_rows.write_text(
        '{"source":"alpha"}\n{"source":"alpha"}\n{"source":"beta"}\n',
        encoding="utf-8",
    )

    plan = build_joint_expansion_plan(
        source_template_path=template,
        selection_path=selected,
        selection_manifest_path=manifest,
        output_root="results/v6/data",
        model_keys=model_keys,
        expected_pairs=500,
        minimum_failed_documents=4,
        selection_source="joint_base_failure_mining_v6",
        mining_documents_path=mining_documents,
        mining_rows_path=mining_rows,
    )

    assert plan["selection"]["pairs"] == 500
    assert plan["output_identity_gate"]["models"] == list(model_keys)
    assert plan["inputs"]["mining_documents"]["count"] == 2
    assert plan["inputs"]["mining_rows"]["rows"] == 3
    assert plan["inputs"]["mining_rows"]["unique_source_fingerprints"] == 2


def _candidate_row(token: str, *, score: float, old_ids: list[int]) -> dict:
    return {
        "token": token,
        "count": 100,
        "doc_count": 80,
        "sides": ["src", "trans"],
        "source_count": 50,
        "target_count": 50,
        "char_len": len(token),
        "old_subtoken_count": len(old_ids),
        "old_subtoken_ids": old_ids,
        "token_saving": len(old_ids) - 1,
        "score": score,
        "support_document_frequencies": {"validation.jsonl": 10},
    }


def _candidate_summary() -> dict:
    return {
        "eligible_for_training": True,
        "counting_method": "proper_terms annotations",
        "support_filter": {"minimum_documents_per_input": 5},
        "filters": {
            "min_frequency": 10,
            "min_doc_frequency": 10,
            "char_length": [2, 32],
            "old_subtoken_count": [2, 16],
            "tier_min_doc_frequency": {
                "64": 50,
                "128": 30,
                "256": 20,
                "512": 10,
            },
        },
    }


def test_joint_candidate_tiers_keep_identical_surface_order() -> None:
    shared = [
        _candidate_row(f"term-{index:03d}", score=1000 - index, old_ids=[1, 2])
        for index in range(70)
    ]
    qwen = shared + [_candidate_row("qwen-only", score=2000, old_ids=[3, 4])]
    gemma = [
        {**row, "old_subtoken_ids": [5, 6, 7], "old_subtoken_count": 3}
        for row in shared
    ] + [_candidate_row("gemma-only", score=2000, old_ids=[8, 9])]

    tiers, by_model = build_joint_tiers(
        {MODEL_KEYS[0]: qwen, MODEL_KEYS[1]: gemma},
        {MODEL_KEYS[0]: _candidate_summary(), MODEL_KEYS[1]: _candidate_summary()},
    )

    assert len(tiers[64]) == 64
    assert "qwen-only" not in tiers[64]
    assert "gemma-only" not in tiers[64]
    assert [by_model[MODEL_KEYS[0]][token]["token"] for token in tiers[64]] == [
        by_model[MODEL_KEYS[1]][token]["token"] for token in tiers[64]
    ]


def test_failure_sft_balances_a_capped_pilot_prefix() -> None:
    tokens = ["Alpha", "Beta", "Gamma"]
    focused_train = [
        _failure_sft_context(
            f"train-{token}-{index}",
            "train",
            f"doc-{token}-{index}",
            f"{token} source {index}.",
            f"{token} target {index}.",
            token,
            token,
        )
        for token in tokens
        for index in range(3)
    ]
    validation = [
        _failure_sft_context(
            f"validation-{token}",
            "validation",
            f"validation-doc-{token}",
            f"{token} validation source.",
            f"{token} validation target.",
            token,
            token,
        )
        for token in tokens
    ]
    replay = [
        {
            "id": "replay",
            "split": "train",
            "document_id": focused_train[0]["document_id"],
            "source_lang": "English",
            "target_lang": "Spanish",
            "source": "A general sentence.",
            "target": "Una oración general.",
        }
    ]

    rows = build_failure_sft(
        focused_train,
        replay,
        validation,
        tokens,
        stage1_rows=9,
        stage2_rows=1,
        validation_count=3,
        fixed_evaluation_hashes=set(),
        seed=17,
        pilot_prefix_rows=6,
        pilot_min_contexts_per_token=2,
    )

    pilot = [row for row in rows if row["stage"] == "contextual"][:6]
    counts = {
        token: sum(token in row["matched_new_tokens"] for row in pilot)
        for token in tokens
    }
    assert counts == {"Alpha": 2, "Beta": 2, "Gamma": 2}

    with pytest.raises(ValueError, match="balanced pilot core needs"):
        build_failure_sft(
            focused_train,
            replay,
            validation,
            tokens,
            stage1_rows=9,
            stage2_rows=1,
            validation_count=3,
            fixed_evaluation_hashes=set(),
            seed=17,
            pilot_prefix_rows=5,
            pilot_min_contexts_per_token=2,
        )


def test_expanded_annotation_preserves_observed_token_casing() -> None:
    assert _matched_surface("The Central Bank responded.", "central bank") == "Central Bank"


def test_expanded_annotation_maps_casefolded_ligature_to_observed_span() -> None:
    assert _matched_surface("No serious conﬂicts remain.", "conflicts") == "conﬂicts"


def _context(
    row_id: str,
    document_id: str,
    source: str,
    target: str,
    *,
    split: str = "train",
) -> dict:
    return {
        "id": row_id,
        "split": split,
        "document_id": document_id,
        "source": source,
        "target": target,
        "source_sha256": text_fingerprint(source),
        "target_sha256": text_fingerprint(target),
    }


def test_candidate_score_matches_reference_formula() -> None:
    actual = candidate_score(
        count=9,
        token_saving=3,
        character_length=8,
        seen_on_both_sides=True,
    )

    expected = math.log1p(9) * 4 * math.sqrt(8) * 1.10
    assert actual == pytest.approx(expected)


def test_literal_count_protects_ascii_word_boundaries() -> None:
    assert count_literal("central bank and CENTRAL BANK", "central bank") == 2
    assert count_literal("central banking", "central bank") == 0
    assert count_literal("xrate rate ratey", "rate") == 1


def _term(source: str = "source term", target: str = "target term") -> dict:
    return {
        "source": source,
        "target": target,
        "source_lang": "English",
        "target_lang": "Spanish",
    }


def _failure_context(
    row_id: str,
    document_id: str,
    *,
    source: str = "A source term appears.",
    target: str = "A target term appears.",
    split: str = "train",
    terms: list[dict] | None = None,
) -> dict:
    return {
        **_context(row_id, document_id, source, target, split=split),
        "source_lang": "English",
        "target_lang": "Spanish",
        "proper_terms": terms if terms is not None else [_term()],
    }


def test_failure_mining_uses_exact_document_sample_and_pair_evidence() -> None:
    documents = [f"doc-{index}" for index in range(10)]
    selected = choose_mining_documents(documents, ratio=0.3, salt="seed")

    assert len(selected) == 3
    assert selected == choose_mining_documents(documents, ratio=0.3, salt="seed")

    rows = [
        _failure_context(str(index), document_id)
        for index, document_id in enumerate(sorted(selected))
    ]
    rows.append(_failure_context("outside", "not-mined"))
    prepared, summary = prepare_mining_rows(
        rows,
        mining_documents=selected,
        min_pair_documents=3,
    )

    assert len(prepared) == 3
    assert summary["eligible_pairs"] == 1
    assert all(row["selection_role"] == "base_failure_mining_only" for row in prepared)


def test_failure_selection_requires_base_omission_not_frequency() -> None:
    failed_term = _term("rare source", "required target")
    familiar_term = _term("common source", "common target")
    rows = []
    for index in range(3):
        rows.append(
            {
                **_failure_context(
                    f"rare-{index}",
                    f"rare-doc-{index}",
                    source="rare source",
                    target="required target",
                    terms=[failed_term],
                ),
                "reference": "required target",
                "prediction": "a paraphrase" if index == 0 else "required target",
            }
        )
    for index in range(20):
        rows.append(
            {
                **_failure_context(
                    f"common-{index}",
                    f"common-doc-{index}",
                    source="common source",
                    target="common target",
                    terms=[familiar_term],
                ),
                "reference": "common target",
                "prediction": "common target",
            }
        )

    all_pairs, selected = score_failure_predictions(
        rows, min_scorable_documents=3
    )

    assert len(all_pairs) == 2
    assert [row["pair_id"] for row in selected] == [
        pair_id("English", "Spanish", "rare source", "required target")
    ]
    assert selected[0]["failed_rows"] == 1
    assert selected[0]["scored_documents"] == 3


def test_failure_mining_v2_applies_coverage_gate_and_one_probe_per_document() -> None:
    rows = []
    for document_index in range(6):
        for row_index in range(2):
            rows.append(
                _failure_context(
                    f"row-{document_index}-{row_index}",
                    f"doc-{document_index}",
                )
            )
    coverage = pair_document_coverage(rows)
    expected_pair = pair_id(
        "English", "Spanish", "source term", "target term"
    )

    assert coverage == {expected_pair: 6}

    prepared, summary = prepare_mining_rows(
        rows,
        mining_documents={f"doc-{index}" for index in range(6)},
        min_pair_documents=5,
        eligible_pair_ids={expected_pair},
        max_pair_documents=5,
        seed="v2-test",
    )
    prepared_again, _ = prepare_mining_rows(
        reversed(rows),
        mining_documents={f"doc-{index}" for index in range(6)},
        min_pair_documents=5,
        eligible_pair_ids={expected_pair},
        max_pair_documents=5,
        seed="v2-test",
    )

    assert len(prepared) == 5
    assert len({row["document_id"] for row in prepared}) == 5
    assert summary["pair_document_probes"] == 5
    assert summary["one_representative_row_per_pair_document"] is True
    assert {row["id"] for row in prepared} == {row["id"] for row in prepared_again}


def test_failure_selection_v2_requires_five_documents_and_forty_percent() -> None:
    selected_term = _term("difficult source", "required target")
    below_threshold_term = _term("easier source", "expected target")
    insufficient_term = _term("short source", "short target")
    rows = []
    for index in range(5):
        for term, prefix, failures in (
            (selected_term, "selected", 2),
            (below_threshold_term, "below", 1),
        ):
            rows.append(
                {
                    **_failure_context(
                        f"{prefix}-{index}",
                        f"{prefix}-doc-{index}",
                        source=term["source"],
                        target=term["target"],
                        terms=[term],
                    ),
                    "reference": term["target"],
                    "prediction": (
                        "a paraphrase" if index < failures else term["target"]
                    ),
                }
            )
    for index in range(4):
        rows.append(
            {
                **_failure_context(
                    f"short-{index}",
                    f"short-doc-{index}",
                    source=insufficient_term["source"],
                    target=insufficient_term["target"],
                    terms=[insufficient_term],
                ),
                "reference": insufficient_term["target"],
                "prediction": "a paraphrase",
            }
        )

    all_pairs, selected = score_failure_predictions(
        rows,
        min_scorable_documents=5,
        min_failure_rate=0.4,
    )

    assert len(all_pairs) == 3
    assert [row["pair_id"] for row in selected] == [
        pair_id(
            "English", "Spanish", "difficult source", "required target"
        )
    ]
    assert selected[0]["document_failure_rate"] == pytest.approx(0.4)


def test_failure_prediction_batches_stay_fixed_for_resume() -> None:
    rows = list(range(10))

    assert fixed_batches(rows, 4) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert eos_token_ids(2) == [2]
    assert eos_token_ids([1, 106, 50]) == [1, 106, 50]
    assert completion_length(_FakeTokenIds([10, 106, 2, 2]), [1, 106, 50]) == 2
    assert completion_length(_FakeTokenIds([10, 11]), 2) == 2


class _FakeTokenIds:
    def __init__(self, values: list[int]) -> None:
        self._values = values

    def tolist(self) -> list[int]:
        return list(self._values)


def test_contextual_evaluation_honors_all_generation_stops() -> None:
    class FakeModel:
        class generation_config:
            eos_token_id = [1, 106, 50]

    class FakeTokenizer:
        eos_token_id = 1

    assert generation_eos_token_ids(FakeModel(), FakeTokenizer()) == [1, 106, 50]


def test_selected_context_split_excludes_mining_documents() -> None:
    selected_id = pair_id("English", "Spanish", "source term", "target term")
    documents_by_split = {}
    candidate = 0
    while set(documents_by_split) != {"train", "validation", "test"}:
        document_id = f"candidate-{candidate}"
        split = split_for_document(
            document_id,
            salt="split-seed",
            validation_ratio=0.2,
            test_ratio=0.2,
        )
        documents_by_split.setdefault(split, document_id)
        candidate += 1
    rows = [
        _failure_context(split, document_id)
        for split, document_id in documents_by_split.items()
    ]
    rows.append(_failure_context("mining", "mining-document"))

    by_split, summary = build_selected_contexts(
        rows,
        selected_pair_ids={selected_id},
        excluded_document_ids={"mining-document"},
        split_salt="split-seed",
        validation_ratio=0.2,
        test_ratio=0.2,
    )

    assert {split: len(values) for split, values in by_split.items()} == {
        "train": 1,
        "validation": 1,
        "test": 1,
    }
    assert sum(summary["rows"].values()) == 3
    assert all(
        row["document_id"] != "mining-document"
        for values in by_split.values()
        for row in values
    )


def test_streaming_json_array_handles_objects_across_small_chunks(tmp_path: Path) -> None:
    path = tmp_path / "records.json.gz"
    expected = [
        {"id": "article-1/segment-1", "nested": {"text": "alpha"}},
        {"id": "article-1/segment-2", "nested": {"text": "beta"}},
    ]
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(expected, handle, ensure_ascii=False, indent=2)

    with gzip.open(path, "rt", encoding="utf-8") as handle:
        actual = list(iter_json_array(handle, chunk_size=7))

    assert actual == expected


def test_expansion_matcher_requires_source_and_expected_target(tmp_path: Path) -> None:
    selected = tmp_path / "selected.jsonl"
    selected.write_text(
        json.dumps(
            {
                "source": "central bank",
                "target": "banco central",
                "source_lang": "English",
                "target_lang": "Spanish",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pairs, _ = load_selected_pairs({"model": selected})
    matcher = PairMatcher(pairs)

    matched = matcher.match(
        {
            "en": "The central bank published a report.",
            "es": "El banco central publicó un informe.",
        }
    )
    missing_target = matcher.match(
        {
            "en": "The central bank published a report.",
            "es": "La institución publicó un informe.",
        }
    )

    assert len(matched[("English", "Spanish")]) == 1
    assert missing_target == {}


def test_expansion_matcher_keeps_overlapping_selected_sources(tmp_path: Path) -> None:
    selected = tmp_path / "selected.jsonl"
    rows = [
        {
            "source": "central bank",
            "target": "banco central",
            "source_lang": "English",
            "target_lang": "Spanish",
        },
        {
            "source": "bank",
            "target": "banco",
            "source_lang": "English",
            "target_lang": "Spanish",
        },
    ]
    selected.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    pairs, _ = load_selected_pairs({"model": selected})

    matched = PairMatcher(pairs).match(
        {"en": "The central bank acts.", "es": "El banco central actúa."}
    )

    assert len(matched[("English", "Spanish")]) == 2


def test_wikimedia_document_grouping_uses_article_not_segment_or_direction() -> None:
    first = _wikimedia_document_id("article-17/segment-a")
    second = _wikimedia_document_id("article-17/segment-b")

    assert first == second
    assert first != _wikimedia_document_id("article-18/segment-a")


def test_opus_document_grouping_and_raw_member_mapping() -> None:
    assert _opus_raw_member("DGT", "en/32020R0001.xml.gz") == (
        "DGT/raw/en/32020R0001.xml"
    )
    first = _opus_document_id("DGT", "v2021", "en/32020R0001.xml.gz")
    second = _opus_document_id("DGT", "v2021", "en/32020R0001.xml.gz")

    assert first == second
    assert first != _opus_document_id("DGT", "v2021", "en/32020R0002.xml.gz")
    assert _opus_raw_member(
        "UNPC", "en/1994/s/res/918_1994_.xml.gz"
    ) == "UNPC/raw/en/1994/s/res/918_1994_.xml"
    assert _opus_document_id(
        "UNPC", "v1.0", "en/1994/s/res/918_1994_.xml.gz"
    ) == _opus_document_id(
        "UNPC", "v1.0", "zh/1994/s/res/918_1994_.xml.gz"
    )


def test_iter_opus_document_alignments_joins_multi_sentence_links(
    tmp_path: Path,
) -> None:
    source_archive = tmp_path / "en.zip"
    target_archive = tmp_path / "es.zip"
    source_xml = (
        '<text><s id="1">A central</s><s id="2">bank report.</s></text>'
    )
    target_xml = (
        '<text><s id="1">Un informe del</s><s id="2">banco central.</s></text>'
    )
    with zipfile.ZipFile(source_archive, "w") as archive:
        archive.writestr("DGT/raw/en/doc.xml", source_xml)
    with zipfile.ZipFile(target_archive, "w") as archive:
        archive.writestr("DGT/raw/es/doc.xml", target_xml)
    alignment = tmp_path / "en-es.xml.gz"
    with gzip.open(alignment, "wt", encoding="utf-8") as handle:
        handle.write(
            '<cesAlign><linkGrp fromDoc="en/doc.xml.gz" '
            'toDoc="es/doc.xml.gz"><link id="L1" '
            'xtargets="1 2;1 2" /></linkGrp></cesAlign>'
        )

    rows = list(
        iter_opus_document_alignments(
            alignment_path=alignment,
            source_archive_path=source_archive,
            target_archive_path=target_archive,
            corpus="DGT",
            expected_documents=1,
            expected_alignment_pairs=1,
        )
    )

    assert rows == [
        {
            "link_id": "L1",
            "source_document": "en/doc.xml.gz",
            "target_document": "es/doc.xml.gz",
            "source": "A central bank report.",
            "target": "Un informe del banco central.",
            "xtargets": "1 2;1 2",
        }
    ]


def test_iter_opus_document_alignments_repairs_bare_ampersand_in_metadata(
    tmp_path: Path,
) -> None:
    source_archive = tmp_path / "en.zip"
    target_archive = tmp_path / "es.zip"
    source_xml = (
        "<TEI.2><teiHeader><title>CCPR/C/107/D/1835&1837/2008</title>"
        '</teiHeader><text><body><s id="1">Central bank.</s></body></text></TEI.2>'
    )
    target_xml = (
        "<TEI.2><teiHeader><title>CCPR/C/107/D/1835&1837/2008</title>"
        '</teiHeader><text><body><s id="1">Banco central.</s></body></text></TEI.2>'
    )
    with zipfile.ZipFile(source_archive, "w") as archive:
        archive.writestr("UNPC/raw/en/doc.xml", source_xml)
    with zipfile.ZipFile(target_archive, "w") as archive:
        archive.writestr("UNPC/raw/es/doc.xml", target_xml)
    alignment = tmp_path / "en-es.xml.gz"
    with gzip.open(alignment, "wt", encoding="utf-8") as handle:
        handle.write(
            '<cesAlign><linkGrp fromDoc="en/doc.xml.gz" '
            'toDoc="es/doc.xml.gz"><link id="L1" '
            'xtargets="1;1" /></linkGrp></cesAlign>'
        )

    stats: Counter[str] = Counter()
    rows = list(
        iter_opus_document_alignments(
            alignment_path=alignment,
            source_archive_path=source_archive,
            target_archive_path=target_archive,
            corpus="UNPC",
            expected_documents=1,
            expected_alignment_pairs=1,
            stats=stats,
        )
    )

    assert rows[0]["source"] == "Central bank."
    assert rows[0]["target"] == "Banco central."
    assert stats == {
        "opus_unpc_source_documents_bare_ampersand_repaired": 1,
        "opus_unpc_target_documents_bare_ampersand_repaired": 1,
    }

    _validate_opus_repair_counts(
        stats,
        {
            "opus_xml_parser_policy": {
                "expected_bare_ampersand_repaired_documents": stats
            }
        },
    )
    with pytest.raises(ValueError, match="expected 2"):
        _validate_opus_repair_counts(
            stats,
            {
                "opus_xml_parser_policy": {
                    "expected_bare_ampersand_repaired_documents": {
                        "opus_unpc_source_documents_bare_ampersand_repaired": 2
                    }
                }
            },
        )


def test_iter_opus_document_alignments_accepts_empty_unlinked_group(
    tmp_path: Path,
) -> None:
    source_archive = tmp_path / "en.zip"
    target_archive = tmp_path / "es.zip"
    with zipfile.ZipFile(source_archive, "w") as archive:
        archive.writestr(
            "UNPC/raw/en/1995/s/1995/292.xml",
            '<TEI.2><text><body><s id="1:1">Source only.</s></body></text></TEI.2>',
        )
    with zipfile.ZipFile(target_archive, "w") as archive:
        archive.writestr(
            "UNPC/raw/es/1995/s/1995/292.xml",
            "<TEI.2><text><body /></text></TEI.2>",
        )
    alignment = tmp_path / "en-es.xml.gz"
    with gzip.open(alignment, "wt", encoding="utf-8") as handle:
        handle.write(
            '<cesAlign><linkGrp fromDoc="en/1995/s/1995/292.xml.gz" '
            'toDoc="es/1995/s/1995/292.xml.gz"></linkGrp></cesAlign>'
        )

    rows = list(
        iter_opus_document_alignments(
            alignment_path=alignment,
            source_archive_path=source_archive,
            target_archive_path=target_archive,
            corpus="UNPC",
            expected_documents=1,
            expected_alignment_pairs=0,
        )
    )

    assert rows == []


def test_iter_opus_document_alignments_accepts_unaligned_empty_side(
    tmp_path: Path,
) -> None:
    source_archive = tmp_path / "en.zip"
    target_archive = tmp_path / "es.zip"
    with zipfile.ZipFile(source_archive, "w") as archive:
        archive.writestr(
            "UNPC/raw/en/doc.xml",
            '<TEI.2><text><body><s id="1:1">Source only.</s></body></text></TEI.2>',
        )
    with zipfile.ZipFile(target_archive, "w") as archive:
        archive.writestr(
            "UNPC/raw/es/doc.xml",
            "<TEI.2><text><body /></text></TEI.2>",
        )
    alignment = tmp_path / "en-es.xml.gz"
    with gzip.open(alignment, "wt", encoding="utf-8") as handle:
        handle.write(
            '<cesAlign><linkGrp fromDoc="en/doc.xml.gz" '
            'toDoc="es/doc.xml.gz"><link id="L1" '
            'xtargets="1:1;" /></linkGrp></cesAlign>'
        )

    rows = list(
        iter_opus_document_alignments(
            alignment_path=alignment,
            source_archive_path=source_archive,
            target_archive_path=target_archive,
            corpus="UNPC",
            expected_documents=1,
            expected_alignment_pairs=1,
        )
    )

    assert rows[0]["source"] == "Source only."
    assert rows[0]["target"] == ""


def test_failure_context_expansion_builds_model_specific_ignored_data(
    tmp_path: Path,
) -> None:
    selected = tmp_path / "selected.jsonl"
    selected.write_text(
        json.dumps(
            {
                "source": "central bank",
                "target": "banco central",
                "source_lang": "English",
                "target_lang": "Spanish",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    mining = tmp_path / "mining.txt"
    mining.write_text("", encoding="utf-8")
    mining_rows = tmp_path / "mining.jsonl"
    mining_rows.write_text(
        json.dumps({"source": "A different failure-mining sentence."}) + "\n",
        encoding="utf-8",
    )
    evaluation_rows = tmp_path / "evaluation.jsonl"
    evaluation_rows.write_text(
        json.dumps({"source": "An unrelated fixed evaluation sentence."}) + "\n",
        encoding="utf-8",
    )
    evaluation_config = tmp_path / "studies.json"
    evaluation_config.write_text(
        json.dumps([{"path": str(evaluation_rows)}]), encoding="utf-8"
    )

    un_values = {
        "ids": "doc-a en:1:1 es:1:1 ru:1:1 zh:1:1\n",
        "en": "The central bank published a detailed annual report.\n",
        "es": "El banco central publicó un informe anual detallado.\n",
        "ru": "Центральный банк опубликовал подробный годовой отчет.\n",
        "zh": "中央银行发布了详细的年度报告。\n",
    }
    un_files = {}
    for language, content in un_values.items():
        path = tmp_path / f"un.{language}"
        path.write_text(content, encoding="utf-8")
        un_files[language] = {
            "path": str(path),
            "sha256": sha256_file(path),
        }

    wiki_files = []
    for direction in ("en-es", "en-ru", "en-zh", "zh-en"):
        path = tmp_path / f"{direction}.json.gz"
        records = []
        if direction == "en-es":
            records.append(
                {
                    "id": "article-9/segment-1",
                    "sourceLanguage": "en",
                    "targetLanguage": "es",
                    "source": {
                        "content": "A central bank can publish another policy report."
                    },
                    "target": {
                        "content": "Un banco central puede publicar otro informe de política."
                    },
                }
            )
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            json.dump(records, handle)
        wiki_files.append(
            {
                "direction": direction,
                "path": str(path),
                "sha256": sha256_file(path),
            }
        )

    opus_source = tmp_path / "opus-en.zip"
    opus_target = tmp_path / "opus-es.zip"
    with zipfile.ZipFile(opus_source, "w") as archive:
        archive.writestr(
            "DGT/raw/en/doc.xml",
            '<text><s id="1">The central bank issued a third public report.</s></text>',
        )
    with zipfile.ZipFile(opus_target, "w") as archive:
        archive.writestr(
            "DGT/raw/es/doc.xml",
            '<text><s id="1">El banco central emitió un tercer informe público.</s></text>',
        )
    opus_alignment = tmp_path / "opus-en-es.xml.gz"
    with gzip.open(opus_alignment, "wt", encoding="utf-8") as handle:
        handle.write(
            '<cesAlign><linkGrp fromDoc="en/doc.xml.gz" '
            'toDoc="es/doc.xml.gz"><link id="L1" '
            'xtargets="1;1" /></linkGrp></cesAlign>'
        )

    selected_sha = sha256_file(selected)
    plan = {
        "selection_source": "frozen_model_specific_base_failure_mining_v3",
        "inputs": {
            "selected_pairs": {
                "qwen": {"path": str(selected), "sha256": selected_sha},
                "gemma": {"path": str(selected), "sha256": selected_sha},
            },
            "mining_documents": {
                "path": str(mining),
                "sha256": sha256_file(mining),
            },
            "mining_rows": {
                "path": str(mining_rows),
                "sha256": sha256_file(mining_rows),
                "unique_source_fingerprints": 1,
            },
            "evaluation_config": {
                "path": str(evaluation_config),
                "sha256": sha256_file(evaluation_config),
            },
            "unpc": {"expected_aligned_rows": 1, "files": un_files},
            "wikimedia": {"files": wiki_files},
            "opus_sources": [
                {
                    "corpus": "DGT",
                    "version": "test",
                    "source_name": "opus-dgt-test-en-es",
                    "source_language": "en",
                    "target_language": "es",
                    "directions": ["en-es"],
                    "expected_documents": 1,
                    "expected_alignment_pairs": 1,
                    "source_url": "https://example.invalid/dgt",
                    "latest_update": "test fixture",
                    "owner": "fixture",
                    "license": "test fixture",
                    "files": {
                        "alignment": {
                            "path": str(opus_alignment),
                            "sha256": sha256_file(opus_alignment),
                        },
                        "source_archive": {
                            "path": str(opus_source),
                            "sha256": sha256_file(opus_source),
                        },
                        "target_archive": {
                            "path": str(opus_target),
                            "sha256": sha256_file(opus_target),
                        },
                    },
                }
            ],
        },
        "quality_filters": {"minimum_characters": 20, "maximum_characters": 1400},
        "split": {
            "seed": "failure-selected-data-v2",
            "train_ratio": 0.8,
            "validation_ratio": 0.1,
            "test_ratio": 0.1,
        },
        "data_sufficiency_gate": {
            "minimum_train_rows": 2,
            "minimum_train_ready_pairs": 1,
            "train_ready_pair": {
                "minimum_train_rows": 1,
                "minimum_train_documents": 1,
                "minimum_validation_documents": 0,
                "minimum_test_documents": 0,
            },
        },
        "output_root": str(tmp_path / "expanded"),
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    aggregate = expand_from_plan(plan_path, root=tmp_path)

    for model in ("qwen", "gemma"):
        assert sum(aggregate["models"][model]["rows"].values()) == 3
        assert aggregate["models"][model]["selected_pairs"] == 1
        manifest = json.loads(
            (tmp_path / "expanded" / model / "manifest.json").read_text()
        )
        assert manifest["selected_pair_input"]["sha256"] == selected_sha
        assert manifest["selected_pairs"] == 1
        assert manifest["fixed_evaluation_overlap_count"] == 0
        assert sum(manifest["rows"].values()) == 3
        output_rows = [
            row
            for split in ("train", "validation", "test")
            for row in read_jsonl(tmp_path / "expanded" / model / f"{split}.jsonl")
        ]
        assert {
            row["selection_source"] for row in output_rows
        } == {"frozen_model_specific_base_failure_mining_v3"}
        assert manifest["data_sufficiency"]["minimum_train_rows"] == 2
        assert manifest["data_sufficiency"]["train_ready_pair"] == {
            "minimum_train_rows": 1,
            "minimum_train_documents": 1,
            "minimum_validation_documents": 0,
            "minimum_test_documents": 0,
        }
        preflight = validate_failure_data(
            manifest_path=tmp_path / "expanded" / model / "manifest.json",
            selected_pairs_path=selected,
            mining_documents_path=mining,
            evaluation_config_path=evaluation_config,
            mining_rows_path=mining_rows,
        )
        assert preflight["passed"] is True
        assert preflight["mining_source_overlap_count"] == 0
        assert preflight["data_sufficiency"] == manifest["data_sufficiency"]["status"]


def test_candidate_analysis_counts_frequency_documents_and_sides() -> None:
    rows = [
        _context("1", "doc-a", "Use central bank guidance.", "central bank guidance"),
        _context("2", "doc-a", "The central bank acts.", "otra frase"),
        _context("3", "doc-b", "A central bank report.", "central bank report"),
    ]

    candidates = analyze_candidates({"central bank": (10, 11, 12)}, rows)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.count == 5
    assert candidate.doc_count == 2
    assert candidate.source_count == 3
    assert candidate.target_count == 2
    assert candidate.sides == ("src", "trans")
    assert candidate.token_saving == 2


def test_annotated_candidate_analysis_uses_term_matched_rows() -> None:
    rows = [
        {
            **_context(
                "1",
                "doc-a",
                "A central bank acts.",
                "El banco central actúa.",
            ),
            "proper_terms": [
                {"source": "central bank", "target": "banco central"}
            ],
        },
        {
            **_context(
                "2",
                "doc-b",
                "The central bank reports.",
                "Otro banco central informa.",
            ),
            "proper_terms": [
                {"source": "central bank", "target": "banco central"}
            ],
        },
    ]

    candidates = analyze_annotated_candidates(
        {"central bank": (1, 2), "banco central": (3, 4)},
        rows,
    )

    by_token = {row.token: row for row in candidates}
    assert by_token["central bank"].source_count == 2
    assert by_token["central bank"].doc_count == 2
    assert by_token["banco central"].target_count == 2


def test_annotated_support_counts_documents_without_rescoring() -> None:
    rows = [
        {
            **_context("1", "doc-a", "Central bank.", "Banco central."),
            "proper_terms": [
                {"source": "central bank", "target": "banco central"}
            ],
        },
        {
            **_context("2", "doc-a", "Central bank again.", "Banco central."),
            "proper_terms": [
                {"source": "central bank", "target": "banco central"}
            ],
        },
        {
            **_context("3", "doc-b", "Central bank.", "Otra frase."),
            "proper_terms": [{"source": "central bank", "target": "otro"}],
        },
    ]

    counts = annotated_support_document_frequencies(
        {"central bank": (1, 2), "banco central": (3, 4)}, rows
    )

    assert counts == {"central bank": 2, "banco central": 1}

    validation_rows = [dict(row, split="validation") for row in rows]
    assert len(_validation_support_rows(validation_rows)) == 3
    with pytest.raises(ValueError, match="unsupported split"):
        _validation_support_rows([dict(rows[0], split="test")])


def test_glossary_candidate_strings_normalize_whitespace() -> None:
    rows = [
        {
            "proper_terms": [
                {"source": "  central   bank ", "target": " banco central "},
                {"source": "central bank", "target": "banco central"},
            ]
        }
    ]

    assert _glossary_strings(rows) == {"central bank", "banco central"}


def test_candidate_eligibility_uses_document_frequency_gate() -> None:
    candidate = Candidate(
        token="central bank",
        old_subtoken_ids=(1, 2, 3),
        count=5,
        doc_count=1,
        sides=("src",),
        source_count=5,
        target_count=0,
    )

    assert not candidate_is_eligible(
        candidate,
        min_frequency=2,
        min_doc_frequency=2,
    )


def test_nested_tiers_raise_exposure_floor_for_smaller_pilots() -> None:
    candidates = [
        Candidate(
            token=f"term-{index:03d}",
            old_subtoken_ids=(1, 2),
            count=600 - index,
            doc_count=600 - index,
            sides=("src",),
            source_count=600 - index,
            target_count=0,
        )
        for index in range(520)
    ]
    floors = _tier_document_floors(
        ["64:500", "128:400", "256:250", "512:10"],
        default=10,
    )

    tiers = build_nested_tiers(
        candidates,
        min_frequency=10,
        min_doc_frequency=10,
        document_floors=floors,
    )

    assert [len(tiers[size]) for size in (64, 128, 256, 512)] == [64, 128, 256, 512]
    assert min(row.doc_count for row in tiers[64]) >= 500
    assert {row.token for row in tiers[64]} <= {row.token for row in tiers[128]}
    assert {row.token for row in tiers[128]} <= {row.token for row in tiers[256]}

    supported = {row.token for row in candidates[:300]}
    supported_tiers = build_nested_tiers(
        candidates,
        min_frequency=10,
        min_doc_frequency=10,
        document_floors=floors,
        allowed_tokens=supported,
    )
    assert len(supported_tiers[256]) == 256
    assert len(supported_tiers[512]) == 300
    assert all(
        row.token in supported for rows in supported_tiers.values() for row in rows
    )


def test_training_rows_require_split_document_and_fingerprints() -> None:
    valid = _context("1", "doc-a", "source", "target")
    assert assert_training_rows([valid]) == [valid]

    invalid = dict(valid, source_sha256="wrong")
    with pytest.raises(ValueError, match="source_sha256"):
        assert_training_rows([invalid])


def test_document_split_is_group_stable() -> None:
    first = _split_for("tico19-document-a", validation_ratio=0.1, seed=17)
    second = _split_for("tico19-document-a", validation_ratio=0.1, seed=17)

    assert first == second
    assert first in {"train", "validation"}


def test_context_builder_keeps_unmatched_rows_for_replay(tmp_path: Path) -> None:
    archive = tmp_path / "tico.zip"
    member = "tico19-testset/dev/dev.en-ru.tsv"
    content = (
        "sourceString\ttargetString\tstringID\turl\tlicense\n"
        "central bank acts\tцентральный банк действует\tdoc:1\thttps://example/doc\tCC0\n"
        "ordinary sentence\tобычное предложение\tdoc:2\thttps://example/doc\tCC0\n"
    )
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(member, content)
    terminology = tmp_path / "terms.csv"
    terminology.write_text(
        "sourceString,targetString,description\n"
        "central bank,центральный банк,finance term\n",
        encoding="utf-8",
    )
    output = tmp_path / "contexts.jsonl"

    manifest = prepare_tico19_contexts(
        archive,
        terminology,
        output,
        target_lang="ru",
        validation_ratio=0.1,
        seed=17,
    )
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert manifest["rows"] == 2
    assert manifest["documents"] == 1
    assert {row["document_id"] for row in rows} == {rows[0]["document_id"]}
    assert sorted(len(row["proper_terms"]) for row in rows) == [0, 1]


def test_un_thesaurus_parser_keeps_language_labels_and_scheme(tmp_path: Path) -> None:
    termbase = tmp_path / "terms.ttl"
    termbase.write_text(
        ':1001 skos:inScheme :10 .\n'
        ':1001 skos:prefLabel "MEDICINE"@en, "MEDICINA"@es,\n'
        '    "Медицина"@ru, "医学"@zh .\n',
        encoding="utf-8",
    )

    concepts = parse_un_thesaurus(termbase)

    assert len(concepts) == 1
    assert concepts[0].scheme == "10"
    assert concepts[0].domain == "medical and public health"
    assert concepts[0].labels["zh"] == "医学"


def test_agrovoc_parser_resolves_skos_xl_labels_and_merges_provenance(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "agrovoc_core.nt.zip"
    pref = "http://www.w3.org/2008/05/skos-xl#prefLabel"
    literal = "http://www.w3.org/2008/05/skos-xl#literalForm"
    concept = "http://aims.fao.org/aos/agrovoc/c_1"
    labels = {
        "en": ("xl_en_1", "central bank"),
        "es": ("xl_es_1", "banco central"),
        "ru": ("xl_ru_1", "центральный банк"),
        "zh": ("xl_zh_1", "中央银行"),
    }
    lines = [
        f"<{concept}> <{pref}> <http://aims.fao.org/aos/agrovoc/{uri}> .\n"
        for uri, _value in labels.values()
    ]
    lines.extend(
        f'<http://aims.fao.org/aos/agrovoc/{uri}> <{literal}> '
        f'{json.dumps(value, ensure_ascii=True)}@{language} .\n'
        for language, (uri, value) in labels.items()
    )
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("agrovoc_core.nt", "".join(lines))

    concepts = parse_agrovoc_core(archive_path)
    agrovoc = build_agrovoc_pair_inventory(
        archive_path,
        directions=("en-es",),
    )
    agrovoc_pair = next(iter(agrovoc.values()))
    duplicate = {
        agrovoc_pair.pair_id: type(agrovoc_pair)(
            **{
                **agrovoc_pair.to_dict(),
                "provenance_sources": ("un_thesaurus",),
            }
        )
    }
    merged = merge_pair_inventories(duplicate, agrovoc)

    assert concepts[0].labels == {key: value[1] for key, value in labels.items()}
    assert agrovoc_pair.domain == "agriculture and food"
    assert merged[agrovoc_pair.pair_id].provenance_sources == (
        "agrovoc",
        "un_thesaurus",
    )


def test_full_un_audit_starts_from_termbase_and_keeps_independent_probes(
    tmp_path: Path,
) -> None:
    termbase = tmp_path / "terms.ttl"
    termbase.write_text(
        ':1001 skos:inScheme :10 .\n'
        ':1001 skos:prefLabel "BANK"@en, "BANCO"@es .\n'
        ':1002 skos:inScheme :10 .\n'
        ':1002 skos:prefLabel "CENTRAL BANK"@en, "BANCO CENTRAL"@es .\n',
        encoding="utf-8",
    )
    inventory = build_pair_inventory(
        termbase,
        directions=("en-es",),
        schemes=("10",),
    )
    rows = [
        (
            "doc-a.xml#s1",
            "The central bank published a report.",
            "El banco central publicó un informe.",
        ),
        (
            "doc-a.xml#s2",
            "The central bank acted again.",
            "El banco central volvió a actuar.",
        ),
        (
            "doc-b.xml#s1",
            "The central bank changed policy.",
            "La institución cambió su política.",
        ),
        (
            "doc-c.xml#s1",
            "A central bank can intervene.",
            "Un banco central puede intervenir.",
        ),
    ]
    ids = tmp_path / "ids"
    ids.write_text("".join(f"{row[0]}\n" for row in rows), encoding="utf-8")
    paths = {}
    for language, index in {"en": 1, "es": 2}.items():
        path = tmp_path / language
        path.write_text("".join(f"{row[index]}\n" for row in rows), encoding="utf-8")
        paths[language] = path
    for language in ("ru", "zh"):
        path = tmp_path / language
        path.write_text("Текст.\n" * len(rows), encoding="utf-8")
        paths[language] = path

    output_root = tmp_path / "audit"
    summary = audit_corpus(
        ids=ids,
        language_paths=paths,
        pairs=inventory,
        evaluation_hashes=set(),
        output_root=output_root,
        min_characters=1,
        max_characters=1_400,
        probe_documents=1,
        probe_seed="test-seed",
        progress_rows=100,
    )
    coverage = {
        row["pair_id"]: row
        for row in (
            json.loads(line)
            for line in (output_root / "full-un-pair-coverage.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
    }
    by_source = {row.source.casefold(): coverage[row.pair_id] for row in inventory.values()}
    probes = [
        json.loads(line)
        for line in (output_root / "probe-candidates.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]

    assert summary["pair_inventory"] == 2
    assert by_source["central bank"]["source_rows"] == 4
    assert by_source["central bank"]["reference_rows"] == 3
    assert by_source["central bank"]["reference_documents"] == 2
    assert by_source["central bank"]["probe_documents"] == 1
    assert by_source["bank"]["source_rows"] == 0
    assert len(probes) == 1
    assert len(probes[0]["proper_terms"]) == 1


def test_full_failure_input_applies_coverage_only_and_exact_probe_count(
    tmp_path: Path,
) -> None:
    pair_rows = [
        {
            "pair_id": "eligible",
            "source": "central bank",
            "target": "banco central",
            "source_lang": "English",
            "target_lang": "Spanish",
        },
        {
            "pair_id": "low-coverage",
            "source": "policy",
            "target": "política",
            "source_lang": "English",
            "target_lang": "Spanish",
        },
    ]
    inventory = tmp_path / "inventory.jsonl"
    inventory.write_text(
        "".join(json.dumps(row) + "\n" for row in pair_rows), encoding="utf-8"
    )
    coverage = tmp_path / "coverage.jsonl"
    coverage.write_text(
        json.dumps({"pair_id": "eligible", "reference_documents": 75})
        + "\n"
        + json.dumps({"pair_id": "low-coverage", "reference_documents": 74})
        + "\n",
        encoding="utf-8",
    )
    probes = tmp_path / "probes.jsonl"
    probe_rows = []
    for index in range(2):
        probe_rows.append(
            {
                "id": f"row-{index}",
                "document_id": f"doc-{index}",
                "source_lang": "English",
                "target_lang": "Spanish",
                "source": "A central bank makes policy.",
                "target": "Un banco central formula política.",
                "proper_terms": pair_rows,
            }
        )
    probes.write_text(
        "".join(json.dumps(row) + "\n" for row in probe_rows), encoding="utf-8"
    )

    manifest = build_failure_mining_input(
        inventory_path=inventory,
        coverage_path=coverage,
        probe_candidates_path=probes,
        output_path=tmp_path / "input.jsonl",
        eligible_pairs_path=tmp_path / "eligible.jsonl",
        mining_documents_path=tmp_path / "documents.txt",
        manifest_path=tmp_path / "manifest.json",
        minimum_reference_documents=75,
        required_probe_documents=2,
    )
    output_rows = [
        json.loads(line)
        for line in (tmp_path / "input.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert manifest["coverage_filter"]["eligible_pairs"] == 1
    assert manifest["probes"]["pair_document_probes"] == 2
    assert manifest["semantic_difficulty_used"] is False
    assert all(
        [term["pair_id"] for term in row["proper_terms"]] == ["eligible"]
        for row in output_rows
    )


def test_failure_expansion_plan_freezes_only_6_of_10_model_selections(
    tmp_path: Path,
) -> None:
    source_template = tmp_path / "source-plan.json"
    source_template.write_text(
        json.dumps(
            {
                "inputs": {
                    "evaluation_config": {"path": "studies.json", "sha256": "e" * 64},
                    "unpc": {"expected_aligned_rows": 1, "files": {}},
                    "wikimedia": {"files": []},
                },
                "quality_filters": {
                    "minimum_characters": 20,
                    "maximum_characters": 1400,
                },
            }
        ),
        encoding="utf-8",
    )
    selection_plan = tmp_path / "selection-plan.json"
    selection_plan.write_text(
        json.dumps(
            {
                "selection": {
                    "minimum_scorable_documents": 10,
                    "minimum_failed_documents": 6,
                    "minimum_document_failure_rate": 0.6,
                    "frequency_score": False,
                }
            }
        ),
        encoding="utf-8",
    )
    mining_documents = tmp_path / "mining-documents.txt"
    mining_documents.write_text("doc-a\ndoc-b\n", encoding="utf-8")
    selected_paths = {}
    manifest_paths = {}
    for model_key in ("qwen3-30b-a3b", "gemma4-31b"):
        model_root = tmp_path / model_key
        model_root.mkdir()
        selected = model_root / "selected_pairs.jsonl"
        selected.write_text(
            json.dumps(
                {
                    "pair_id": f"{model_key}-pair",
                    "selected": True,
                    "scored_documents": 10,
                    "failed_documents": 6,
                    "document_failure_rate": 0.6,
                    "selection_reason": (
                        "base_expected_target_omission_rate_meets_threshold"
                    ),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        manifest = model_root / "selection_manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "uses_frequency_or_token_saving_score": False,
                    "min_scorable_documents": 10,
                    "min_document_failure_rate": 0.6,
                    "counts": {"scored_pairs": 1, "selected_pairs": 1},
                    "outputs": {
                        "selected_pairs": {"sha256": sha256_file(selected)}
                    },
                }
            ),
            encoding="utf-8",
        )
        selected_paths[model_key] = selected
        manifest_paths[model_key] = manifest

    plan = build_expansion_plan(
        source_template_path=source_template,
        selection_plan_path=selection_plan,
        selected_paths=selected_paths,
        selection_manifest_paths=manifest_paths,
        mining_documents_path=mining_documents,
        output_root="results/v3/data",
        root=tmp_path,
        expected_scored_pairs=1,
    )

    assert plan["selection"]["model_specific_pairs"] == {
        "qwen3-30b-a3b": 1,
        "gemma4-31b": 1,
    }
    assert plan["selection"]["frequency_or_token_saving_difficulty_score"] is False
    assert plan["data_sufficiency_gate"]["minimum_train_rows"] == 430_880
    assert plan["data_sufficiency_gate"]["minimum_train_ready_pairs"] == 64
    assert plan["inputs"]["mining_documents"]["count"] == 2


@pytest.mark.parametrize(
    ("alignment_id", "expected"),
    [
        ("A-55-1.xml#s123", "A-55-1.xml"),
        ("A-55-1.xml:s123", "A-55-1.xml"),
        ("A-55-1.xml.seg12", "A-55-1.xml"),
    ],
)
def test_un_document_key_removes_sentence_anchor(
    alignment_id: str, expected: str
) -> None:
    assert _document_key(alignment_id) == expected


def test_build_sft_uses_real_context_and_deterministic_replay() -> None:
    contexts = [
        _context("term", "doc-a", "A central bank acts.", "El banco central actúa."),
        _context("replay", "doc-b", "General sentence.", "Frase general."),
    ]

    rows = build_sft_rows(contexts, ["central bank"], replay_ratio=1.0, seed=17)

    assert [row["id"] for row in rows] == ["term", "replay"]
    assert rows[0]["messages"][1]["content"] == "A central bank acts."
    assert rows[0]["messages"][2]["content"] == "El banco central actúa."
    assert rows[0]["matched_new_tokens"] == ["central bank"]
    assert rows[1]["is_replay"] is True


def test_scaled_sft_has_fixed_two_stages_and_coverage_first() -> None:
    contexts = [
        _context(
            "term-a",
            "doc-a",
            "A central bank acts.",
            "El banco central actúa.",
        ),
        _context(
            "term-b",
            "doc-b",
            "A health system works.",
            "El sistema de salud funciona.",
        ),
        _context("replay", "doc-c", "General text.", "Texto general."),
        _context(
            "validation",
            "doc-v",
            "A central bank reports.",
            "El banco central informa.",
            split="validation",
        ),
    ]

    rows = build_scaled_sft(
        contexts,
        ["central bank", "health system"],
        stage1_rows=2,
        stage2_rows=1,
        seed=17,
    )

    assert [row["stage"] for row in rows] == [
        "contextual",
        "contextual",
        "general_replay",
        "validation",
    ]
    assert {
        token for row in rows[:2] for token in row["matched_new_tokens"]
    } == {"central bank", "health system"}


def test_attention_targets_exclude_vision_and_experts() -> None:
    class FakeModel:
        def named_modules(self):
            names = [
                "model.layers.0.self_attn.q_proj",
                "model.layers.0.self_attn.k_proj",
                "model.layers.0.self_attn.v_proj",
                "model.layers.0.self_attn.o_proj",
                "vision.layers.0.self_attn.q_proj",
                "model.experts.0.self_attn.q_proj",
            ]
            return [(name, object()) for name in names]

    assert attention_target_names(FakeModel()) == [
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.v_proj",
    ]


def test_attention_targets_require_balanced_qkvo() -> None:
    class FakeModel:
        def named_modules(self):
            return [("model.layers.0.self_attn.q_proj", object())]

    with pytest.raises(ValueError, match="unbalanced"):
        attention_target_names(FakeModel())


def test_attention_targets_allow_declared_gemma_key_value_tying() -> None:
    class StandardAttention:
        use_alternative_attention = False
        v_proj = object()

    class KeyValueTiedAttention:
        use_alternative_attention = True
        v_proj = None

    class FakeModel:
        def named_modules(self):
            modules = []
            for layer, attention in (
                ("model.layers.0.self_attn", StandardAttention()),
                ("model.layers.1.self_attn", KeyValueTiedAttention()),
            ):
                modules.append((layer, attention))
                suffixes = ("q_proj", "k_proj", "o_proj")
                if attention.v_proj is not None:
                    suffixes += ("v_proj",)
                modules.extend((f"{layer}.{suffix}", object()) for suffix in suffixes)
            return modules

    targets = attention_target_names(FakeModel())

    assert len(targets) == 7
    assert "model.layers.1.self_attn.v_proj" not in targets
    assert "model.layers.1.self_attn.k_proj" in targets


def test_text_only_gemma_training_uses_all_zero_multimodal_token_types() -> None:
    class Config:
        model_type = "gemma4"

    class Model:
        config = Config()

    class Torch:
        @staticmethod
        def zeros_like(value):
            return [0 for _ in value]

    inputs = text_only_forward_inputs(
        Model(),
        input_ids=[11, 12, 13],
        attention_mask=[1, 1, 1],
        labels=[-100, 12, 13],
        torch=Torch(),
    )

    assert inputs["mm_token_type_ids"] == [0, 0, 0]


def test_text_only_non_gemma_training_does_not_add_multimodal_inputs() -> None:
    class Config:
        model_type = "qwen3_moe"

    class Model:
        config = Config()

    inputs = text_only_forward_inputs(
        Model(),
        input_ids=[11],
        attention_mask=[1],
        labels=[11],
        torch=object(),
    )

    assert "mm_token_type_ids" not in inputs


def test_host_staged_gradient_clip_aggregates_cpu_scalars() -> None:
    class Scalar:
        def __init__(self, value: float):
            self.value = value
            self.on_cpu = False

        def cpu(self):
            self.on_cpu = True
            return self

        def __float__(self):
            assert self.on_cpu
            return self.value

    class Gradient:
        def __init__(self, norm: float):
            self.local_norm = Scalar(norm)
            self.coefficient = None

        def detach(self):
            return self

        def float(self):
            return self

        def norm(self):
            return self.local_norm

        def mul_(self, coefficient: float):
            self.coefficient = coefficient

    class Parameter:
        def __init__(self, norm: float):
            self.grad = Gradient(norm)

    first = Parameter(3.0)
    second = Parameter(4.0)

    total = host_staged_clip_grad_norm(
        [("first", first), ("second", second)], max_norm=1.0
    )

    assert total == pytest.approx(5.0)
    assert first.grad.local_norm.on_cpu is True
    assert second.grad.local_norm.on_cpu is True
    assert first.grad.coefficient == pytest.approx(1.0 / (5.0 + 1e-6))
    assert second.grad.coefficient == first.grad.coefficient


def test_host_staged_gradient_clip_rejects_nonfinite_before_update() -> None:
    class Gradient:
        def detach(self):
            return self

        def float(self):
            return self

        def norm(self):
            return self

        def cpu(self):
            return self

        def __float__(self):
            return float("nan")

        def mul_(self, _coefficient: float):
            raise AssertionError("a non-finite gradient must never be applied")

    class Parameter:
        grad = Gradient()

    with pytest.raises(RuntimeError, match="non-finite gradients"):
        host_staged_clip_grad_norm([("bad", Parameter())], max_norm=1.0)


def test_selected_inventory_includes_existing_and_missing_surfaces(tmp_path: Path) -> None:
    selected = tmp_path / "selected.jsonl"
    tier = tmp_path / "tier.jsonl"
    selected.write_text(
        json.dumps({"pair_id": "p1", "joint_rank": 1, "source": "known", "target": "new"})
        + "\n",
        encoding="utf-8",
    )
    tier.write_text(json.dumps({"token": "new"}) + "\n", encoding="utf-8")

    class Tokenizer:
        all_special_ids = []

        def encode(self, token: str, add_special_tokens: bool = False):
            assert add_special_tokens is False
            return {"known": [7], "new": [8, 9]}[token]

        def decode(self, token_ids, **_kwargs):
            return "known" if token_ids == [7] else "different"

    inventory = selected_token_inventory(
        Tokenizer(), selected_pairs_path=selected, tier_path=tier
    )

    assert inventory["semantic_pairs"] == 1
    assert inventory["canonical_surfaces"] == 2
    assert inventory["existing"] == [{"token": "known", "token_id": 7}]
    assert inventory["missing_tokens"] == ["new"]


def test_register_existing_tokens_preserves_rows_and_makes_atomic() -> None:
    class Tokenizers:
        @staticmethod
        def AddedToken(token, **_kwargs):
            return token

    class Tokenizer:
        def __init__(self):
            self.vocab = {"known": 7, "other": 9}
            self.added = {}

        def get_vocab(self):
            return self.vocab

        def get_added_vocab(self):
            return self.added

        def add_tokens(self, tokens):
            for token in tokens:
                self.added[str(token)] = self.vocab[str(token)]
            return len(tokens)

        def convert_tokens_to_ids(self, token):
            return self.vocab[token]

        def encode(self, token, add_special_tokens=False):
            assert add_special_tokens is False
            return [self.vocab[token]]

    tokenizer = Tokenizer()
    result = register_existing_tokens(
        tokenizer,
        [{"token": "known", "token_id": 7}],
        Tokenizers(),
    )

    assert result == {
        "selected_existing_tokens": 1,
        "atomically_registered_tokens": 1,
        "unchanged_base_tokenization_tokens": 0,
        "newly_registered_tokens": 1,
        "vocabulary_rows_before": 10,
        "vocabulary_rows_after": 10,
    }
    assert tokenizer.get_added_vocab() == {"known": 7}


def test_extend_bpe_model_payload_preserves_ids_and_prepends_merge_path() -> None:
    payload = {
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "c": 2, "ab": 3},
            "merges": [["a", "b"]],
        }
    }
    result = extend_bpe_model_payload(
        payload,
        [
            {
                "token": "ab",
                "token_hash": "existing",
                "origin": "existing",
                "primitive_tokens": ["a", "b"],
                "primitive_ids": [0, 1],
                "old_subtoken_ids": [3],
                "expected_id": 3,
            },
            {
                "token": "abc",
                "token_hash": "missing",
                "origin": "missing",
                "primitive_tokens": ["a", "b", "c"],
                "primitive_ids": [0, 1, 2],
                "old_subtoken_ids": [3, 2],
                "expected_id": None,
            },
        ],
        first_new_id=4,
    )

    assert payload["model"]["vocab"] == {"a": 0, "b": 1, "c": 2, "ab": 3}
    assert result["payload"]["model"]["vocab"] == {
        "a": 0,
        "b": 1,
        "c": 2,
        "ab": 3,
        "abc": 4,
    }
    assert result["payload"]["model"]["merges"][:2] == [
        ["a", "b"],
        ["ab", "c"],
    ]
    assert result["promoted_existing_merge_count"] == 1
    assert result["initialization_plan"] == [
        {
            "token": "abc",
            "model_token": "abc",
            "new_id": 4,
            "old_subtoken_ids": [3, 2],
            "old_subtoken_count": 2,
            "kind": "selected_bpe_token",
            "selected_surface_hashes": ["missing"],
        }
    ]
    assert {row["token_hash"]: row["token_id"] for row in result["selected"]} == {
        "existing": 3,
        "missing": 4,
    }


def test_extend_bpe_model_payload_adds_intermediate_rows_contiguously() -> None:
    result = extend_bpe_model_payload(
        {
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "c": 2},
                "merges": [],
            }
        },
        [
            {
                "token": "abc",
                "token_hash": "candidate",
                "origin": "missing",
                "primitive_tokens": ["a", "b", "c"],
                "primitive_ids": [0, 1, 2],
                "old_subtoken_ids": [0, 1, 2],
                "expected_id": None,
            }
        ],
        first_new_id=10,
    )

    assert [row["new_id"] for row in result["initialization_plan"]] == [10, 11]
    assert [row["kind"] for row in result["initialization_plan"]] == [
        "bpe_intermediate",
        "selected_bpe_token",
    ]
    assert result["payload"]["model"]["vocab"]["ab"] == 10
    assert result["payload"]["model"]["vocab"]["abc"] == 11


def test_trainable_scope_allows_only_token_delta_and_dora() -> None:
    class FakeParameter:
        requires_grad = True
        shape = (2, 3)

        def numel(self):
            return 6

    class FakeModel:
        def named_parameters(self):
            return [
                ("base.trainable_tokens_delta", FakeParameter()),
                ("base.self_attn.q_proj.lora_A.default.weight", FakeParameter()),
                ("base.self_attn.q_proj.lora_magnitude_vector.default.weight", FakeParameter()),
            ]

    manifest = trainable_parameter_manifest(FakeModel())

    assert manifest["counts_by_kind"] == {
        "selected_token_embedding": 1,
        "attention_dora": 2,
    }
    assert manifest["total"] == 18


def test_trainable_scope_rejects_base_weights() -> None:
    class FakeParameter:
        requires_grad = True
        shape = (1,)

        def numel(self):
            return 1

    class FakeModel:
        def named_parameters(self):
            return [
                ("base.trainable_tokens_delta", FakeParameter()),
                ("base.self_attn.q_proj.lora_A.default.weight", FakeParameter()),
                ("base.layers.0.mlp.weight", FakeParameter()),
            ]

    with pytest.raises(ValueError, match="unexpected trainable"):
        trainable_parameter_manifest(FakeModel())


def test_trainable_scope_allows_dora_only_for_remaining_stage() -> None:
    class FakeParameter:
        requires_grad = True
        shape = (2, 3)

        def numel(self):
            return 6

    class FakeModel:
        def named_parameters(self):
            return [
                ("base.self_attn.q_proj.lora_A.default.weight", FakeParameter()),
                (
                    "base.self_attn.q_proj.lora_magnitude_vector.default.weight",
                    FakeParameter(),
                ),
            ]

    manifest = trainable_parameter_manifest(
        FakeModel(), require_new_token_embedding=False
    )

    assert manifest["counts_by_kind"] == {"attention_dora": 2}


def test_untied_model_trains_input_and_output_new_token_rows() -> None:
    input_module = object()
    output_module = object()

    class FakeModel:
        def get_input_embeddings(self):
            return input_module

        def get_output_embeddings(self):
            return output_module

        def named_modules(self):
            return [
                ("model.embed_tokens", input_module),
                ("lm_head", output_module),
            ]

    assert token_training_config(FakeModel(), [100, 101], tied=False) == {
        "model.embed_tokens": [100, 101],
        "lm_head": [100, 101],
    }


def test_tied_model_uses_peft_tied_token_training() -> None:
    input_module = object()

    class FakeModel:
        def get_input_embeddings(self):
            return input_module

        def get_output_embeddings(self):
            return input_module

        def named_modules(self):
            return [("model.embed_tokens", input_module)]

    assert token_training_config(FakeModel(), [100, 101], tied=True) == [100, 101]


def test_masked_sft_example_supervises_only_assistant_tokens() -> None:
    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["tokenize"] is True
            if len(messages) == 2:
                assert kwargs["add_generation_prompt"] is True
                return [1, 2, 3]
            assert kwargs["add_generation_prompt"] is False
            return [1, 2, 3, 4, 5]

    row = {
        "id": "row-1",
        "messages": [
            {"role": "system", "content": "translate"},
            {"role": "user", "content": "source"},
            {"role": "assistant", "content": "target"},
        ],
    }

    assert masked_sft_example(FakeTokenizer(), row, 8) == {
        "id": "row-1",
        "input_ids": [1, 2, 3, 4, 5],
        "labels": [-100, -100, -100, 4, 5],
    }


def test_masked_sft_example_accepts_transformers_batch_encoding_shape() -> None:
    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            if len(messages) == 2:
                return {"input_ids": [1, 2], "attention_mask": [1, 1]}
            return {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}

    row = {
        "id": "row-batch-encoding",
        "messages": [
            {"role": "system", "content": "translate"},
            {"role": "user", "content": "source"},
            {"role": "assistant", "content": "target"},
        ],
    }

    assert masked_sft_example(FakeTokenizer(), row, 8)["labels"] == [-100, -100, 3]


def test_masked_sft_example_uses_offsets_when_generation_prefix_differs() -> None:
    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            if kwargs["tokenize"] is False:
                return "prefix ANSWER end"
            if len(messages) == 2:
                return [1, 9]
            return [1, 2, 3]

        def __call__(self, text, **kwargs):
            assert text == "prefix ANSWER end"
            assert kwargs["return_offsets_mapping"] is True
            return {
                "input_ids": [1, 2, 3],
                "offset_mapping": [(0, 7), (7, 13), (13, 17)],
            }

    row = {
        "id": "row-offset-fallback",
        "messages": [
            {"role": "system", "content": "translate"},
            {"role": "user", "content": "source"},
            {"role": "assistant", "content": "ANSWER"},
        ],
    }

    assert masked_sft_example(FakeTokenizer(), row, 8)["labels"] == [-100, 2, 3]


def test_model_matrix_pins_qwen4_and_gemma4_revisions() -> None:
    config = Path("experiments/contextual_dora/models.json")

    qwen = load_model_spec(config, "qwen4-35b-a3b")
    gemma = load_model_spec(config, "gemma4-31b")
    gemma_ordered = load_model_spec(config, "gemma4-31b-2gpu")

    assert qwen["model_id"] == "Qwen/Qwen4-35B-A3B"
    assert qwen["gpu_count"] == 2
    assert qwen["device_map"] == "balanced"
    assert qwen["stage_cuda_peer_copies"] is True
    assert qwen["tokenizer_subfolder"] == "tokenizer-compat"
    assert gemma["model_id"] == "google/gemma-4-31B-it"
    assert gemma_ordered["model_id"] == gemma["model_id"]
    assert gemma_ordered["revision"] == gemma["revision"]
    assert gemma_ordered["gpu_count"] == 2
    assert gemma_ordered["device_map"] == "balanced"
    assert len(qwen["revision"]) == len(gemma["revision"]) == 40


def test_model_loading_disables_optional_hub_kernels_by_default() -> None:
    calls = {}

    class FakeCuda:
        @staticmethod
        def device_count() -> int:
            return 1

    class FakeTorch:
        bfloat16 = "bfloat16"
        cuda = FakeCuda()

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["tokenizer"] = (model_id, kwargs)
            return object()

    class FakeModel:
        config = type("Config", (), {"_commit_hash": "a" * 40})()

    class FakeModelLoader:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["model"] = (model_id, kwargs)
            return FakeModel()

    class FakeTransformers:
        AutoTokenizer = FakeTokenizer
        AutoModelForCausalLM = FakeModelLoader
        AutoModelForMultimodalLM = FakeModelLoader

    load_model_and_tokenizer(
        {
            "model_id": "example/model",
            "revision": "a" * 40,
            "auto_class": "causal_lm",
            "gpu_count": 1,
            "device_map": {"": 0},
        },
        torch=FakeTorch(),
        transformers=FakeTransformers(),
        cache_dir=None,
    )

    assert calls["model"][1]["attn_implementation"] == "sdpa"
    assert calls["model"][1]["use_kernels"] is False


def test_cuda_peer_staging_routes_cross_gpu_tensors_through_cpu(monkeypatch) -> None:
    import types

    class FakeDevice:
        def __init__(self, value):
            text = f"cuda:{value}" if isinstance(value, int) else str(value)
            self.type, _, index = text.partition(":")
            self.index = int(index) if index else None

        def __str__(self):
            return self.type if self.index is None else f"{self.type}:{self.index}"

    class FakeTensor:
        def __init__(self, device, transfers=()):
            self.device = FakeDevice(device)
            self.transfers = transfers

        def to(self, device, non_blocking=False):
            target = FakeDevice(device)
            return FakeTensor(target, self.transfers + (str(target),))

    class FakeTorch:
        @staticmethod
        def is_tensor(value):
            return isinstance(value, FakeTensor)

        device = FakeDevice

    operations = types.ModuleType("accelerate.utils.operations")
    hooks = types.ModuleType("accelerate.hooks")
    utils = types.ModuleType("accelerate.utils")
    accelerate = types.ModuleType("accelerate")

    def original_send_to_device(tensor, device, non_blocking=False, skip_keys=None):
        if isinstance(tensor, tuple):
            return tuple(
                operations.send_to_device(value, device, non_blocking, skip_keys)
                for value in tensor
            )
        if FakeTorch.is_tensor(tensor):
            return tensor.to(device, non_blocking=non_blocking)
        return tensor

    operations.send_to_device = original_send_to_device
    hooks.send_to_device = original_send_to_device
    utils.operations = operations
    accelerate.hooks = hooks
    accelerate.utils = utils
    monkeypatch.setitem(sys.modules, "accelerate", accelerate)
    monkeypatch.setitem(sys.modules, "accelerate.hooks", hooks)
    monkeypatch.setitem(sys.modules, "accelerate.utils", utils)
    monkeypatch.setitem(sys.modules, "accelerate.utils.operations", operations)

    install_cuda_peer_staging(FakeTorch())
    result = hooks.send_to_device((FakeTensor("cuda:0"),), 1)[0]

    assert result.device.type == "cuda"
    assert result.device.index == 1
    assert result.transfers == ("cpu", "cuda:1")


def test_cuda_peer_staged_loss_routes_labels_through_cpu() -> None:
    class FakeDevice:
        def __init__(self, value):
            text = str(value)
            self.type, _, index = text.partition(":")
            self.index = int(index) if index else None

        def __eq__(self, other):
            return (
                isinstance(other, FakeDevice)
                and self.type == other.type
                and self.index == other.index
            )

        def __str__(self):
            return self.type if self.index is None else f"{self.type}:{self.index}"

    class FakeTensor:
        def __init__(self, device, transfers=()):
            self.device = device if isinstance(device, FakeDevice) else FakeDevice(device)
            self.transfers = transfers

        def to(self, device, non_blocking=False):
            target = FakeDevice(device)
            return FakeTensor(target, self.transfers + (str(target),))

    class FakeTorch:
        @staticmethod
        def is_tensor(value):
            return isinstance(value, FakeTensor)

    captured = {}

    class FakeModel:
        def loss_function(self, **kwargs):
            captured.update(kwargs)
            return "loss"

    model = FakeModel()
    install_cuda_peer_staged_loss(model, FakeTorch())
    labels = FakeTensor("cuda:0")

    result = model.loss_function(
        logits=FakeTensor("cuda:1"), labels=labels, vocab_size=10
    )

    assert result == "loss"
    assert captured["labels"].transfers == ("cpu", "cuda:1")
    assert captured["labels"].device == FakeDevice("cuda:1")


def test_trainable_token_wrapper_alignment_stages_hidden_state_through_cpu() -> None:
    class FakeDevice:
        def __init__(self, value):
            text = str(value)
            self.type, _, index = text.partition(":")
            self.index = int(index) if index else None

        def __eq__(self, other):
            return (
                isinstance(other, FakeDevice)
                and self.type == other.type
                and self.index == other.index
            )

        def __str__(self):
            return self.type if self.index is None else f"{self.type}:{self.index}"

    class FakeTensor:
        def __init__(self, device, transfers=()):
            self.device = device if isinstance(device, FakeDevice) else FakeDevice(device)
            self.transfers = transfers

        def to(self, device, non_blocking=False):
            target = FakeDevice(device)
            return FakeTensor(target, self.transfers + (str(target),))

    class FakeTorch:
        @staticmethod
        def is_tensor(value):
            return isinstance(value, FakeTensor)

    class FakeWrapper:
        def __init__(self):
            base_layer = type("BaseLayer", (), {"weight": FakeTensor("cuda:1")})()
            self.token_adapter = type("TokenAdapter", (), {"base_layer": base_layer})()
            self.hook = None

        def register_forward_pre_hook(self, hook, *, with_kwargs):
            assert with_kwargs is True
            self.hook = hook
            return object()

    wrapper = FakeWrapper()

    class FakeModel:
        def named_modules(self):
            return [("lm_head", wrapper)]

    metadata = install_trainable_token_input_alignment(
        FakeModel(), FakeTorch(), stage_cuda_peer_copies=True
    )
    args, kwargs = wrapper.hook(wrapper, (FakeTensor("cuda:0"), "other"), {})

    assert metadata["installed"] == ["lm_head"]
    assert kwargs == {}
    assert args[0].device == FakeDevice("cuda:1")
    assert args[0].transfers == ("cpu", "cuda:1")
    assert args[1] == "other"


def test_candidate_encoding_ids_accepts_hf_lists_and_tokenizers_encodings() -> None:
    class FakeEncoding:
        ids = [3, 4]

    assert _encoding_ids([1, 2]) == [1, 2]
    assert _encoding_ids(FakeEncoding()) == [3, 4]


def test_training_tier_uses_largest_complete_shared_tier(tmp_path: Path) -> None:
    model_keys = ("qwen4-35b-a3b", "gemma4-31b")
    model_outputs = {}
    shared_counts = {}
    for model_key in model_keys:
        tiers = {}
        for size in (64, 128, 256, 512):
            count = size if size <= 256 else 300
            path = tmp_path / f"{model_key}-{size}.jsonl"
            path.write_text("{}\n" * count, encoding="utf-8")
            tiers[str(size)] = {
                "count": count,
                "complete": count == size,
                "path": str(path),
                "sha256": sha256_file(path),
                "minimum_train_documents": 20,
                "minimum_validation_documents": 5,
            }
            shared_counts[str(size)] = count
        model_outputs[model_key] = {"tiers": tiers}
    manifest = tmp_path / "joint.json"
    manifest.write_text(
        json.dumps(
            {
                "models": list(model_keys),
                "shared_surface_order": True,
                "shared_surface_counts": shared_counts,
                "model_outputs": model_outputs,
            }
        ),
        encoding="utf-8",
    )

    selected = select_training_tier(manifest, model_keys=model_keys)

    assert selected["selected_tier_size"] == 256
    assert set(selected["tiers"]) == set(model_keys)


def test_effective_vocab_size_includes_custom_tokenizer_added_ids() -> None:
    class FakeTokenizer:
        def __len__(self):
            return 4

        def get_vocab(self):
            return {"a": 0, "b": 1, "c": 2, "d": 3}

        def get_added_vocab(self):
            return {"new": 4, "newer": 5}

    assert tokenizer_effective_vocab_size(FakeTokenizer()) == 6


def test_sft_manifest_validation_checks_data_and_tier_hashes(tmp_path: Path) -> None:
    tier = tmp_path / "tier.jsonl"
    sft = tmp_path / "sft.jsonl"
    manifest = tmp_path / "manifest.json"
    tier.write_text('{"token":"term"}\n', encoding="utf-8")
    sft.write_text('{"id":"row"}\n', encoding="utf-8")
    from experiments.contextual_dora.common import sha256_file

    manifest.write_text(
        json.dumps(
            {
                "assistant_only_loss": True,
                "evaluation_overlap_count": 0,
                "tier": {"sha256": sha256_file(tier)},
                "output": {"sha256": sha256_file(sft)},
            }
        ),
        encoding="utf-8",
    )

    assert validate_sft_manifest(manifest, sft_path=sft, tier_path=tier)

    sft.write_text('{"id":"changed"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="output hash mismatch"):
        validate_sft_manifest(manifest, sft_path=sft, tier_path=tier)


def test_stage1_output_validation_requires_matching_completed_phase(
    tmp_path: Path,
) -> None:
    from experiments.contextual_dora.common import sha256_file

    tier = tmp_path / "tier.jsonl"
    sft = tmp_path / "sft.jsonl"
    output = tmp_path / "stage1"
    adapter = output / "adapter"
    adapter.mkdir(parents=True)
    tier.write_text('{"token":"term"}\n', encoding="utf-8")
    sft.write_text('{"id":"row"}\n', encoding="utf-8")
    (adapter / "adapter_config.json").write_text("{}\n", encoding="utf-8")
    manifest = {
        "model": {"model_id": "example/model", "revision": "a" * 40},
        "new_token_count": 1,
        "training": {
            "phase": "stage1",
            "stage1_embedding_and_dora_examples": 10,
            "stage2_dora_only_examples": 0,
        },
        "data": {
            "tier": {"sha256": sha256_file(tier)},
            "sft": {"sha256": sha256_file(sft)},
        },
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    validated = validate_stage1_output(
        output,
        model_spec={"model_id": "example/model", "revision": "a" * 40},
        tier_path=tier,
        sft_path=sft,
    )
    assert validated["training"]["phase"] == "stage1"

    manifest["training"]["phase"] = "combined"
    (output / "run_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="not a completed stage-1"):
        validate_stage1_output(
            output,
            model_spec={"model_id": "example/model", "revision": "a" * 40},
            tier_path=tier,
            sft_path=sft,
        )


def test_checkpoint_preprune_keeps_newest_recovery_point(tmp_path: Path) -> None:
    stage_root = tmp_path / "contextual"
    for step in (100, 200, 300):
        checkpoint = stage_root / f"step-{step:08d}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "marker").write_text(str(step), encoding="utf-8")

    _prune_training_checkpoints(stage_root, 1)

    assert [path.name for path in stage_root.iterdir()] == ["step-00000300"]


def test_training_checkpoint_requires_matching_inputs_and_settings(tmp_path: Path) -> None:
    from experiments.contextual_dora.common import sha256_file

    tier = tmp_path / "tier.jsonl"
    selected = tmp_path / "selected.jsonl"
    sft = tmp_path / "sft.jsonl"
    checkpoint = tmp_path / "checkpoint"
    adapter = checkpoint / "adapter"
    adapter.mkdir(parents=True)
    tier.write_text('{"token":"term"}\n', encoding="utf-8")
    selected.write_text('{"pair_id":"p1"}\n', encoding="utf-8")
    sft.write_text('{"id":"row"}\n', encoding="utf-8")
    (adapter / "adapter_config.json").write_text("{}\n", encoding="utf-8")
    (checkpoint / "training_state.pt").write_bytes(b"state")
    training_config = {"dora_rank": 16, "max_length": 2048}
    manifest = {
        "stage": "contextual",
        "model_id": "example/model",
        "revision": "a" * 40,
        "tier_sha256": sha256_file(tier),
        "selected_pairs_sha256": sha256_file(selected),
        "sft_sha256": sha256_file(sft),
        "training_config": training_config,
    }
    (checkpoint / "checkpoint_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    validated = validate_training_checkpoint(
        checkpoint,
        model_spec={"model_id": "example/model", "revision": "a" * 40},
        tier_path=tier,
        selected_pairs_path=selected,
        sft_path=sft,
        training_config=training_config,
    )
    assert validated["stage"] == "contextual"

    with pytest.raises(ValueError, match="training_config"):
        validate_training_checkpoint(
            checkpoint,
            model_spec={"model_id": "example/model", "revision": "a" * 40},
            tier_path=tier,
            selected_pairs_path=selected,
            sft_path=sft,
            training_config={"dora_rank": 8, "max_length": 2048},
        )


def test_failure_input_check_accepts_arbitrary_positive_tier(tmp_path: Path) -> None:
    tier = tmp_path / "tier.jsonl"
    sft = tmp_path / "sft.jsonl"
    validation = tmp_path / "validation.json"
    heldout = tmp_path / "heldout.json"
    tier.write_text(
        "".join(json.dumps({"token": f"term-{index}"}) + "\n" for index in range(73)),
        encoding="utf-8",
    )
    sft.write_text('{"id":"row"}\n', encoding="utf-8")
    validation.write_text("[]\n", encoding="utf-8")
    heldout.write_text("[]\n", encoding="utf-8")
    focused_train_hash = "a" * 64
    data_manifest = tmp_path / "data.json"
    data_manifest.write_text(
        json.dumps(
            {
                "data_sufficiency": {"status": "PASS"},
                "fixed_evaluation_overlap_count": 0,
                "split": {"document_overlap": 0},
                "outputs": {"train": {"sha256": focused_train_hash}},
            }
        ),
        encoding="utf-8",
    )
    data_preflight = tmp_path / "data-preflight.json"
    data_preflight.write_text(
        json.dumps(
            {
                "passed": True,
                "manifest": {"sha256": sha256_file(data_manifest)},
            }
        ),
        encoding="utf-8",
    )
    sft_manifest = tmp_path / "sft-manifest.json"
    sft_manifest.write_text(
        json.dumps(
            {
                "focused_data": {"train": {"sha256": focused_train_hash}},
                "tier": {"sha256": sha256_file(tier)},
                "tier_size": 73,
                "output": {"sha256": sha256_file(sft)},
                "evaluation_overlap_count": 0,
                "document_overlap_count": 0,
                "stages": {
                    "contextual": 50_000,
                    "general_replay": 10_000,
                    "validation": 512,
                },
                "validation_evaluation": {
                    "config_sha256": sha256_file(validation)
                },
                "heldout_evaluation": {"config_sha256": sha256_file(heldout)},
                "pilot_prefix": {
                    "rows": 8_000,
                    "required_min_contexts_per_token": 20,
                    "observed_min_contexts_per_token": 20,
                },
            }
        ),
        encoding="utf-8",
    )
    tokenization = tmp_path / "tokenization.json"
    tokenization.write_text(
        json.dumps(
            {
                "passed": True,
                "tier": {"sha256": sha256_file(tier)},
                "sft": {"sha256": sha256_file(sft)},
                "new_token_count": 73,
                "new_tokens_observed_in_stage1": 73,
                "selected": {"contextual": 8_000},
                "stage1_context_coverage": {
                    "required_min_per_token": 20,
                    "observed": {"min": 20},
                },
            }
        ),
        encoding="utf-8",
    )

    result = check_failure_inputs(
        data_manifest_path=data_manifest,
        data_preflight_path=data_preflight,
        tier_path=tier,
        sft_path=sft,
        sft_manifest_path=sft_manifest,
        tokenization_preflight_path=tokenization,
        validation_config_path=validation,
        heldout_config_path=heldout,
        expected_tier_size=73,
        expected_stage1_rows=50_000,
        expected_stage2_rows=10_000,
        expected_validation_rows=512,
        expected_pilot_stage1_rows=8_000,
        expected_min_stage1_contexts_per_token=20,
    )

    assert result["passed"] is True
    assert result["checks"]["tier_rows"] is True
    assert result["checks"]["tokenization_observed_contexts"] is True


def test_scaled_input_check_links_all_ignored_manifests(tmp_path: Path) -> None:
    from experiments.contextual_dora.common import sha256_file

    tier = tmp_path / "tier.jsonl"
    sft = tmp_path / "sft.jsonl"
    validation = tmp_path / "studies.json"
    tier.write_text("{}\n" * 64, encoding="utf-8")
    sft.write_text('{"id":"row"}\n', encoding="utf-8")
    validation.write_text("[]\n", encoding="utf-8")
    data_hash = "a" * 64
    data_manifest = tmp_path / "data.json"
    data_manifest.write_text(
        json.dumps(
            {
                "output": {"sha256": data_hash},
                "evaluation_overlap_count": 0,
                "document_overlap": 0,
            }
        ),
        encoding="utf-8",
    )
    sft_manifest = tmp_path / "sft-manifest.json"
    sft_manifest.write_text(
        json.dumps(
            {
                "input": {"sha256": data_hash},
                "tier": {"sha256": sha256_file(tier)},
                "output": {"sha256": sha256_file(sft)},
                "evaluation_overlap_count": 0,
                "stages": {
                    "contextual": 302_774,
                    "general_replay": 128_106,
                    "validation": 4_500,
                },
                "validation_evaluation": {
                    "config_sha256": sha256_file(validation)
                },
            }
        ),
        encoding="utf-8",
    )
    tokenization = tmp_path / "tokenization.json"
    tokenization.write_text(
        json.dumps(
            {
                "passed": True,
                "tier": {"sha256": sha256_file(tier)},
                "sft": {"sha256": sha256_file(sft)},
                "new_token_count": 64,
                "new_tokens_observed_in_stage1": 64,
            }
        ),
        encoding="utf-8",
    )

    result = check_scaled_inputs(
        data_manifest_path=data_manifest,
        tier_path=tier,
        sft_path=sft,
        sft_manifest_path=sft_manifest,
        tokenization_preflight_path=tokenization,
        validation_config_path=validation,
    )

    assert result["passed"] is True


def test_pilot_plan_records_ignored_data_and_output_paths() -> None:
    payload = json.loads(
        Path("experiments/contextual_dora/pilot_plan.json").read_text(encoding="utf-8")
    )

    assert payload["pilot"]["tier"] == 64
    assert payload["pilot"]["epochs"] == 1
    assert payload["evaluation_config"] == "experiments/tokenizer_embedding/studies.json"
    assert payload["artifacts"]["run_template"].startswith("results/contextual-dora/")


def test_pretrain_gate_rejects_large_expanded_init_regression(tmp_path: Path) -> None:
    def evaluation(term_success: float, chrf: float) -> dict:
        return {
            "results": {
                "Synthetic": {
                    "metrics": {
                        "modes": {
                            "proper": {
                                "term_success_rate": term_success,
                                "chrf": chrf,
                            }
                        }
                    }
                }
            }
        }

    (tmp_path / "evaluation-base.json").write_text(
        json.dumps(evaluation(0.80, 60.0)), encoding="utf-8"
    )
    (tmp_path / "evaluation-expanded_init.json").write_text(
        json.dumps(evaluation(0.60, 58.0)), encoding="utf-8"
    )

    gate = check_gate(
        tmp_path,
        stage="pretrain",
        max_term_drop_pp=10.0,
        max_chrf_drop=3.0,
    )

    assert gate["passed"] is False
    assert any("term success" in failure for failure in gate["failures"])


def test_pretrain_diagnostic_only_records_failure_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def evaluation(term_success: float, chrf: float) -> dict:
        return {
            "results": {
                "Synthetic": {
                    "metrics": {
                        "modes": {
                            "proper": {
                                "term_success_rate": term_success,
                                "chrf": chrf,
                            }
                        }
                    }
                }
            }
        }

    (tmp_path / "evaluation-base.json").write_text(
        json.dumps(evaluation(0.80, 60.0)), encoding="utf-8"
    )
    (tmp_path / "evaluation-expanded_init.json").write_text(
        json.dumps(evaluation(0.20, 50.0)), encoding="utf-8"
    )
    output = tmp_path / "pretrain-diagnostic.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_gate.py",
            "--results",
            str(tmp_path),
            "--stage",
            "pretrain",
            "--max-term-drop-pp",
            "35",
            "--max-chrf-drop",
            "10",
            "--diagnostic-only",
            "--output",
            str(output),
        ],
    )

    assert check_gate_main() == 0
    diagnostic = json.loads(output.read_text(encoding="utf-8"))
    assert diagnostic["passed"] is False
    assert diagnostic["enforcement"] == "diagnostic_only"


def test_posttrain_gate_requires_recovery_over_expanded_init(tmp_path: Path) -> None:
    def evaluation(term_success: float, chrf: float) -> dict:
        return {
            "results": {
                "Synthetic": {
                    "metrics": {
                        "modes": {
                            "proper": {
                                "term_success_rate": term_success,
                                "chrf": chrf,
                            }
                        }
                    }
                }
            }
        }

    for variant, values in {
        "base": (0.80, 60.0),
        "expanded_init": (0.72, 58.0),
        "contextual_trained": (0.75, 57.5),
    }.items():
        (tmp_path / f"evaluation-{variant}.json").write_text(
            json.dumps(evaluation(*values)), encoding="utf-8"
        )

    gate = check_gate(
        tmp_path,
        stage="posttrain",
        max_term_drop_pp=10.0,
        max_chrf_drop=3.0,
    )

    assert gate["passed"] is False
    assert any("expanded-init chrF" in failure for failure in gate["failures"])
