from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import read_json, sha256_file, write_json
from experiments.contextual_dora.modeling import (
    expand_bpe_tokenizer,
    initialize_mean_embeddings,
    install_trainable_token_input_alignment,
    load_model_and_tokenizer,
    load_model_spec,
    require_slurm_cuda,
    tokenizer_effective_vocab_size,
    verify_mean_embeddings,
)
from experiments.contextual_dora.predict_base_failures import (
    encoded_chat_batch,
    eos_token_ids,
)
from experiments.contextual_dora.train import selected_token_inventory
from experiments.tokenizer_embedding.common import load_studies, slugify
from glossaryrag.io import append_jsonl, read_jsonl
from glossaryrag.metrics import term_success
from glossaryrag.models import BenchmarkRecord
from glossaryrag.prompt import PromptBuilder, PromptConfig
from glossaryrag.runner import _entries_for_mode, score_predictions

VARIANTS = ("base", "expanded_init", "contextual_trained")
MODES = ("no_term", "proper")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a contextual embedding + DoRA model variant"
    )
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--study-config", type=Path, required=True)
    parser.add_argument("--tier", type=Path, required=True)
    parser.add_argument("--selected-pairs", type=Path)
    parser.add_argument("--training-output", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--limit-key", choices=("toy_limit", "pilot_limit", "full"), default="pilot_limit"
    )
    parser.add_argument("--max-context-tokens", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=17)
    return parser


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _limit(study: Any, key: str) -> int | None:
    return None if key == "full" else int(getattr(study, key))


def generation_eos_token_ids(model: Any, tokenizer: Any) -> list[int]:
    configured = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if configured is None:
        configured = tokenizer.eos_token_id
    return eos_token_ids(configured)


def _prepare_variant(
    args: argparse.Namespace,
    spec: dict[str, Any],
    torch: Any,
    transformers: Any,
    tokenizers: Any,
) -> tuple[Any, Any, dict[str, Any] | None]:
    model, tokenizer = load_model_and_tokenizer(
        spec,
        torch=torch,
        transformers=transformers,
        cache_dir=args.cache_dir,
    )
    if args.variant == "base":
        return model, tokenizer, None

    base_embedding_rows = int(model.get_input_embeddings().weight.shape[0])
    if args.selected_pairs is None:
        raise ValueError("--selected-pairs is required for BPE-expanded variants")
    inventory = selected_token_inventory(
        tokenizer,
        selected_pairs_path=args.selected_pairs,
        tier_path=args.tier,
    )
    expansion = expand_bpe_tokenizer(
        tokenizer,
        args.tier,
        inventory["existing"],
        tokenizers,
        base_vocab_size=base_embedding_rows,
    )
    plan = list(expansion["initialization_plan"])
    required_rows = max(
        tokenizer_effective_vocab_size(tokenizer),
        base_embedding_rows,
    )
    if required_rows != int(model.get_input_embeddings().weight.shape[0]):
        model.resize_token_embeddings(required_rows, mean_resizing=False)
    initialize_mean_embeddings(model, plan, torch)
    verify_mean_embeddings(model, plan, torch)
    manifest = None
    if args.variant == "contextual_trained":
        if args.training_output is None:
            raise ValueError("--training-output is required for contextual_trained")
        manifest = read_json(args.training_output / "run_manifest.json")
        if manifest["model"]["model_id"] != spec["model_id"]:
            raise ValueError("training artifact model ID does not match evaluation model")
        if manifest["model"]["revision"] != spec["revision"]:
            raise ValueError("training artifact model revision does not match evaluation model")
        if manifest["data"]["tier"]["sha256"] != sha256_file(args.tier):
            raise ValueError("training artifact tier does not match evaluation tier")
        import peft

        model = peft.PeftModel.from_pretrained(
            model,
            args.training_output / "adapter",
            is_trainable=False,
        )
        install_trainable_token_input_alignment(
            model,
            torch,
            stage_cuda_peer_copies=bool(spec.get("stage_cuda_peer_copies", False)),
        )
    return model, tokenizer, manifest


def main() -> int:
    args = _parser().parse_args()
    import tokenizers
    import torch
    import transformers

    require_slurm_cuda(torch)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    spec = load_model_spec(args.model_config, args.model_key)
    studies = load_studies(args.study_config)
    args.output.mkdir(parents=True, exist_ok=True)

    load_started = time.time()
    model, tokenizer, training_manifest = _prepare_variant(
        args, spec, torch, transformers, tokenizers
    )
    model.config.use_cache = True
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    generation_eos = generation_eos_token_ids(model, tokenizer)
    builder = PromptBuilder()
    device = model.get_input_embeddings().weight.device
    print(
        json.dumps(
            {
                "event": "loaded",
                "variant": args.variant,
                "seconds": time.time() - load_started,
            }
        ),
        flush=True,
    )

    result_files = {}
    for study in studies:
        records = [BenchmarkRecord.from_dict(row) for row in read_jsonl(study.path)]
        limit = _limit(study, args.limit_key)
        if limit is not None:
            records = records[:limit]
        output_path = args.output / f"{slugify(study.label)}.{args.variant}.predictions.jsonl"
        completed = set()
        if output_path.exists():
            completed = {
                (str(row.get("id")), str(row.get("mode"))) for row in read_jsonl(output_path)
            }
        for record in records:
            for mode in MODES:
                if (record.record_id, mode) in completed:
                    continue
                supplied = _entries_for_mode(record, mode)
                expected = _entries_for_mode(record, "proper")
                messages = builder.build(
                    record.source,
                    supplied,
                    PromptConfig(
                        source_language=record.source_lang,
                        target_language=record.target_lang,
                        domain=record.domain,
                    ),
                )
                encoded = encoded_chat_batch(tokenizer, [messages])
                input_tokens = int(encoded["input_ids"].shape[1])
                if input_tokens + study.max_new_tokens > args.max_context_tokens:
                    raise RuntimeError(
                        f"{study.label}/{record.record_id}/{mode} exceeds context limit"
                    )
                encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(
                        **encoded,
                        max_new_tokens=study.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=generation_eos,
                    )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                completion_ids = generated[0, input_tokens:]
                prediction = tokenizer.decode(
                    completion_ids, skip_special_tokens=True
                ).strip()
                score = term_success(prediction, expected)
                append_jsonl(
                    output_path,
                    {
                        "id": record.record_id,
                        "mode": mode,
                        "variant": args.variant,
                        "domain": record.domain,
                        "source_lang": record.source_lang,
                        "target_lang": record.target_lang,
                        "source": record.source,
                        "reference": record.reference,
                        "prediction": prediction,
                        "proper_terms": [entry.to_dict() for entry in expected],
                        "provided_terms": [entry.to_dict() for entry in supplied],
                        "term_matched": score.matched,
                        "term_total": score.total,
                        "elapsed_seconds": elapsed,
                        "prompt_tokens": input_tokens,
                        "completion_tokens": int(completion_ids.shape[0]),
                        "model": spec["model_id"],
                        "model_revision": spec["revision"],
                    },
                )
        metrics = score_predictions(output_path)
        write_json(output_path.with_suffix(".metrics.json"), metrics)
        result_files[study.label] = {
            "path": str(output_path),
            "sha256": sha256_file(output_path),
            "records": len(records),
            "modes": list(MODES),
            "metrics": metrics,
        }

    runtime = {
        "schema_version": 1,
        "variant": args.variant,
        "model": spec,
        "study_config": {
            "path": str(args.study_config),
            "sha256": sha256_file(args.study_config),
        },
        "tier": {"path": str(args.tier), "sha256": sha256_file(args.tier)},
        "training_manifest_sha256": (
            sha256_file(args.training_output / "run_manifest.json")
            if training_manifest and args.training_output
            else None
        ),
        "limit_key": args.limit_key,
        "modes": list(MODES),
        "eos_token_ids": generation_eos,
        "seed": args.seed,
        "results": result_files,
        "runtime": {
            "python": platform.python_version(),
            "torch": _version("torch"),
            "transformers": _version("transformers"),
            "peft": _version("peft"),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "gpu_peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "slurm_job_id": os.environ["SLURM_JOB_ID"],
        },
    }
    write_json(args.output / f"evaluation-{args.variant}.json", runtime)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
