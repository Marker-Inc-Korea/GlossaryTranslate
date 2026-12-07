from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import read_jsonl, sha256_file, write_json
from experiments.contextual_dora.modeling import (
    git_state,
    load_model_and_tokenizer,
    load_model_spec,
    require_slurm_cuda,
)
from glossaryrag.io import append_jsonl
from glossaryrag.prompt import PromptBuilder, PromptConfig


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate resumable base no-term predictions for failure mining"
    )
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-context-tokens", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=17)
    return parser


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _apply_chat_template(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, **kwargs, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def main() -> int:
    args = _parser().parse_args()
    import torch
    import transformers

    require_slurm_cuda(torch)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    spec = load_model_spec(args.model_config, args.model_key)
    rows = list(read_jsonl(args.input))
    if not rows:
        raise SystemExit("failure-mining input is empty")
    completed: set[str] = set()
    if args.output.exists():
        completed = {str(row["id"]) for row in read_jsonl(args.output)}
    if args.manifest.exists() and len(completed) != len(rows):
        raise SystemExit("completed manifest exists but predictions are incomplete")

    loaded_at = time.time()
    model, tokenizer = load_model_and_tokenizer(
        spec,
        torch=torch,
        transformers=transformers,
        cache_dir=args.cache_dir,
    )
    model.config.use_cache = True
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = model.get_input_embeddings().weight.device
    builder = PromptBuilder()
    started_at = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for index, row in enumerate(rows, 1):
        row_id = str(row["id"])
        if row_id in completed:
            continue
        messages = builder.build(
            str(row["source"]),
            (),
            PromptConfig(
                source_language=str(row["source_lang"]),
                target_language=str(row["target_lang"]),
                domain=str(row.get("domain") or "United Nations and public policy"),
            ),
        )
        prompt = _apply_chat_template(tokenizer, messages)
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_tokens = int(encoded["input_ids"].shape[1])
        if input_tokens + args.max_new_tokens > args.max_context_tokens:
            raise RuntimeError(f"{row_id} exceeds the declared context limit")
        encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
        torch.cuda.synchronize()
        generated_at = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        completion_ids = generated[0, input_tokens:]
        append_jsonl(
            args.output,
            {
                "id": row_id,
                "document_id": row["document_id"],
                "source_lang": row["source_lang"],
                "target_lang": row["target_lang"],
                "source": row["source"],
                "reference": row["reference"],
                "prediction": tokenizer.decode(
                    completion_ids, skip_special_tokens=True
                ).strip(),
                "proper_terms": row["proper_terms"],
                "mode": "no_term",
                "variant": "base",
                "model": spec["model_id"],
                "model_revision": spec["revision"],
                "prompt_tokens": input_tokens,
                "completion_tokens": int(completion_ids.shape[0]),
                "elapsed_seconds": time.perf_counter() - generated_at,
            },
        )
        if index % 100 == 0 or index == len(rows):
            print(
                json.dumps(
                    {"event": "progress", "row": index, "total": len(rows)},
                    ensure_ascii=False,
                ),
                flush=True,
            )

    prediction_rows = list(read_jsonl(args.output))
    prediction_ids = {str(row["id"]) for row in prediction_rows}
    expected_ids = {str(row["id"]) for row in rows}
    if prediction_ids != expected_ids or len(prediction_rows) != len(rows):
        raise RuntimeError("base prediction coverage is incomplete or duplicated")
    write_json(
        args.manifest,
        {
            "schema_version": 1,
            "purpose": "model-specific base no-term failure mining",
            "model": spec,
            "git": git_state(Path(__file__).resolve().parents[2]),
            "plan": {"path": str(args.plan), "sha256": sha256_file(args.plan)},
            "input": {"path": str(args.input), "sha256": sha256_file(args.input)},
            "output": {"path": str(args.output), "sha256": sha256_file(args.output)},
            "rows": len(rows),
            "decoding": {
                "do_sample": False,
                "max_new_tokens": args.max_new_tokens,
                "max_context_tokens": args.max_context_tokens,
                "seed": args.seed,
                "mode": "no_term",
            },
            "runtime": {
                "load_seconds": started_at - loaded_at,
                "prediction_seconds": time.time() - started_at,
                "python": platform.python_version(),
                "torch": _version("torch"),
                "transformers": _version("transformers"),
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
                "gpu_peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
                "slurm_job_id": os.environ["SLURM_JOB_ID"],
            },
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
