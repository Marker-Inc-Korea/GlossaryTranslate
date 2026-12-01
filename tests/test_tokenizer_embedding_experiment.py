import json
from pathlib import Path

from experiments.tokenizer_embedding.common import (
    TermPair,
    collect_term_pairs,
    load_studies,
    slugify,
)
from experiments.tokenizer_embedding.train_embeddings import _masked_example, _training_text


def test_collect_term_pairs_uses_only_source_matched_entries(tmp_path: Path) -> None:
    dataset = tmp_path / "records.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "record-1",
                "domain": "finance",
                "source_lang": "English",
                "target_lang": "Spanish",
                "source": "The central bank changed the rate.",
                "reference": "El banco central modificó el tipo.",
                "proper_terms": [
                    {"source": "central bank", "target": "banco central"},
                    {"source": "deposit insurance", "target": "seguro de depósitos"},
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    config = tmp_path / "studies.json"
    config.write_text(
        json.dumps(
            [
                {
                    "label": "Synthetic",
                    "path": str(dataset),
                    "modes": ["no_term", "proper"],
                    "max_new_tokens": 32,
                    "toy_limit": 1,
                    "pilot_limit": 1,
                }
            ]
        ),
        encoding="utf-8",
    )

    pairs = collect_term_pairs(load_studies(config))

    assert [(pair.source, pair.target, pair.occurrences) for pair in pairs] == [
        ("central bank", "banco central", 1)
    ]


def test_slugify_produces_stable_result_filename_component() -> None:
    assert slugify("Medical en-es-LA") == "medical-en-es-la"


def test_training_text_contains_only_glossary_reference_data() -> None:
    pair = TermPair(
        source="central bank",
        target="banco central",
        source_lang="English",
        target_lang="Spanish",
        domain="finance",
        occurrences=2,
    )

    prefix, continuation = _training_text(pair)
    text = prefix + continuation

    assert "Source term: central bank" in text
    assert "Preferred target term: banco central" in text
    assert "reference translation" not in text.casefold()


def test_masked_example_supervises_the_complete_target_continuation() -> None:
    class FakeTokenizer:
        eos_token_id = 99

        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            assert add_special_tokens is False
            if text.startswith("Glossary reference data."):
                return [1, 10, 2]
            assert text == "banco central\n"
            return [3, 4, 5]

    pair = TermPair(
        source="central bank",
        target="banco central",
        source_lang="English",
        target_lang="Spanish",
        domain="finance",
        occurrences=2,
    )
    example = _masked_example(FakeTokenizer(), pair, {10}, max_length=8)

    assert example == {
        "input_ids": [1, 10, 2, 3, 4, 5, 99],
        "labels": [-100, -100, -100, 3, 4, 5, 99],
    }
