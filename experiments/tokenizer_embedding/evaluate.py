from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

from experiments.tokenizer_embedding.common import (
    load_studies,
    read_json,
    sha256_file,
    slugify,
    write_json,
)
from glossaryrag.io import append_jsonl, read_jsonl
from glossaryrag.metrics import term_success
from glossaryrag.models import BenchmarkRecord
from glossaryrag.prompt import PromptBuilder, PromptConfig
from glossaryrag.runner import _entries_for_mode, score_predictions

VARIANTS = ("base", "expanded_init", "expanded_trained")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a tokenizer/embedding experiment variant"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--study-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--limit-key", choices=("toy_limit", "pilot_limit", "full"), default="full")
    parser.add_argument("--max-context-tokens", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=17)
    return parser


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _load_model_and_tokenizer(args: argparse.Namespace, torch: Any, transformers: Any) -> tuple:
    cache_dir = str(args.cache_dir) if args.cache_dir else None
    model_kwargs = {
        "revision": args.revision,
        "cache_dir": cache_dir,
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
        "device_map": {"": 0},
    }
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    resolved_revision = str(getattr(model.config, "_commit_hash", "") or args.revision)
    if args.variant == "base":
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            args.model,
            revision=args.revision,
            cache_dir=cache_dir,
            use_fast=True,
        )
        return model, tokenizer, resolved_revision, None

    if args.adapter is None:
        raise SystemExit("--adapter is required for expanded variants")
    from safetensors.torch import load_file

    manifest = read_json(args.adapter / "manifest.json")
    if manifest["base_model"] != args.model:
        raise SystemExit(
            f"adapter model mismatch: {manifest['base_model']!r} != requested {args.model!r}"
        )
    if manifest["resolved_revision"] != resolved_revision:
        raise SystemExit(
            "adapter revision mismatch: "
            f"{manifest['resolved_revision']!r} != loaded {resolved_revision!r}"
        )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.adapter / "tokenizer", use_fast=True
    )
    expanded_vocab_size = int(manifest["expanded_vocab_size"])
    if len(tokenizer) != expanded_vocab_size:
        raise SystemExit("adapter tokenizer size does not match its manifest")
    adapted_model_embedding_rows = int(manifest["adapted_model_embedding_rows"])
    current_model_embedding_rows = int(model.get_input_embeddings().weight.shape[0])
    if current_model_embedding_rows != adapted_model_embedding_rows:
        model.resize_token_embeddings(adapted_model_embedding_rows, mean_resizing=False)
    rows = load_file(args.adapter / "embedding_rows.safetensors", device="cpu")
    prefix = "initial" if args.variant == "expanded_init" else "trained"
    token_ids = torch.tensor(
        [int(row["token_id"]) for row in manifest["added_tokens"]],
        device=model.get_input_embeddings().weight.device,
    )
    input_rows = rows[f"{prefix}_input_rows"]
    output_rows = rows[f"{prefix}_output_rows"]
    if len(token_ids) != input_rows.shape[0] or len(token_ids) != output_rows.shape[0]:
        raise SystemExit("adapter row count does not match its manifest")
    if int(token_ids.max()) >= adapted_model_embedding_rows:
        raise SystemExit("adapter token ID exceeds the model embedding rows")
    with torch.no_grad():
        model.get_input_embeddings().weight.index_copy_(
            0,
            token_ids,
            input_rows.to(
                device=model.get_input_embeddings().weight.device,
                dtype=model.get_input_embeddings().weight.dtype,
            ),
        )
        output_weight = model.get_output_embeddings().weight
        output_weight.index_copy_(
            0,
            token_ids.to(output_weight.device),
            output_rows.to(device=output_weight.device, dtype=output_weight.dtype),
        )
    return model, tokenizer, resolved_revision, manifest


def _limit_for(study: Any, limit_key: str) -> int | None:
    if limit_key == "full":
        return None
    return int(getattr(study, limit_key))


def main() -> int:
    args = _parser().parse_args()
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for model evaluation")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    studies = load_studies(args.study_config)

    load_started = time.time()
    model, tokenizer, resolved_revision, adapter_manifest = _load_model_and_tokenizer(
        args, torch, transformers
    )
    model.config.use_cache = True
    model.eval()
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompt_builder = PromptBuilder()
    device = model.get_input_embeddings().weight.device
    print(
        json.dumps(
            {
                "event": "loaded",
                "variant": args.variant,
                "revision": resolved_revision,
                "seconds": time.time() - load_started,
            }
        ),
        flush=True,
    )

    result_files = {}
    for study in studies:
        rows = [BenchmarkRecord.from_dict(row) for row in read_jsonl(study.path)]
        limit = _limit_for(study, args.limit_key)
        if limit is not None:
            rows = rows[:limit]
        output_path = args.output / f"{slugify(study.label)}.{args.variant}.predictions.jsonl"
        completed: set[tuple[str, str]] = set()
        if output_path.is_file():
            completed = {
                (str(row.get("id")), str(row.get("mode"))) for row in read_jsonl(output_path)
            }
        for record in rows:
            for mode in study.modes:
                if (record.record_id, mode) in completed:
                    continue
                terms = _entries_for_mode(record, mode)
                expected_terms = _entries_for_mode(record, "proper")
                messages = prompt_builder.build(
                    record.source,
                    terms,
                    PromptConfig(
                        source_language=record.source_lang,
                        target_language=record.target_lang,
                        domain=record.domain,
                    ),
                )
                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
                input_tokens = int(encoded["input_ids"].shape[1])
                if input_tokens + study.max_new_tokens > args.max_context_tokens:
                    raise RuntimeError(
                        f"{study.label}/{record.record_id}/{mode} needs {input_tokens} input + "
                        f"{study.max_new_tokens} output tokens, over context limit "
                        f"{args.max_context_tokens}"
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
                        eos_token_id=tokenizer.eos_token_id,
                    )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                completion_ids = generated[0, input_tokens:]
                prediction = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
                score = term_success(prediction, expected_terms)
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
                        "proper_terms": [entry.to_dict() for entry in expected_terms],
                        "provided_terms": [entry.to_dict() for entry in terms],
                        "term_matched": score.matched,
                        "term_total": score.total,
                        "elapsed_seconds": elapsed,
                        "prompt_tokens": input_tokens,
                        "completion_tokens": int(completion_ids.shape[0]),
                        "model": args.model,
                        "model_revision": resolved_revision,
                    },
                )
                print(
                    json.dumps(
                        {
                            "event": "prediction",
                            "study": study.label,
                            "variant": args.variant,
                            "id": record.record_id,
                            "mode": mode,
                            "elapsed_seconds": elapsed,
                        }
                    ),
                    flush=True,
                )
        metrics = score_predictions(output_path)
        write_json(output_path.with_suffix(".metrics.json"), metrics)
        result_files[study.label] = {
            "path": str(output_path),
            "sha256": sha256_file(output_path),
            "records": len(rows),
            "metrics": metrics,
        }

    runtime = {
        "variant": args.variant,
        "model": args.model,
        "requested_revision": args.revision,
        "resolved_revision": resolved_revision,
        "adapter_manifest_sha256": (
            sha256_file(args.adapter / "manifest.json") if args.adapter else None
        ),
        "limit_key": args.limit_key,
        "seed": args.seed,
        "max_context_tokens": args.max_context_tokens,
        "results": result_files,
        "runtime": {
            "python": platform.python_version(),
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "gpu_peak_gib": torch.cuda.max_memory_allocated() / (1024**3),
            "slurm_job_id": os.getenv("SLURM_JOB_ID", ""),
        },
        "adapter_training": adapter_manifest["training"] if adapter_manifest else None,
    }
    write_json(args.output / f"evaluation-{args.variant}.json", runtime)
    print(json.dumps({"event": "complete", "variant": args.variant}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
