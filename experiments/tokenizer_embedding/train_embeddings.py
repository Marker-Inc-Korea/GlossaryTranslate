from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import random
import time
from pathlib import Path
from typing import Any

from experiments.tokenizer_embedding.common import (
    collect_term_pairs,
    load_studies,
    repository_root,
    sha256_file,
    write_json,
)
from glossaryrag.io import write_jsonl


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Expand a tokenizer and train only newly added embedding rows"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--study-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--max-pairs", type=int)
    parser.add_argument("--min-frequency", type=int, default=1)
    parser.add_argument("--max-original-tokens", type=int, default=16)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--log-every", type=int, default=25)
    return parser


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _single_word(text: str) -> bool:
    return bool(
        text
        and text[0].isascii()
        and text[-1].isascii()
        and text[0].isalnum()
        and text[-1].isalnum()
    )


def _training_text(pair: Any) -> tuple[str, str]:
    prefix = (
        "Glossary reference data.\n"
        f"Domain: {pair.domain or 'general'}\n"
        f"Source language: {pair.source_lang or 'unspecified'}\n"
        f"Target language: {pair.target_lang or 'unspecified'}\n"
        f"Source term: {pair.source}\n"
        "Preferred target term: "
    )
    return prefix, f"{pair.target}\n"


def _masked_example(
    tokenizer: Any,
    pair: Any,
    new_ids: set[int],
    max_length: int,
) -> dict:
    prefix, continuation = _training_text(pair)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    continuation_ids = tokenizer.encode(continuation, add_special_tokens=False)
    token_ids = [*prefix_ids, *continuation_ids]
    labels = [-100] * len(prefix_ids) + continuation_ids.copy()
    if tokenizer.eos_token_id is not None:
        token_ids.append(tokenizer.eos_token_id)
        labels.append(tokenizer.eos_token_id)
    if len(token_ids) > max_length:
        raise ValueError(
            f"training template has {len(token_ids)} tokens, over --max-length={max_length}: "
            f"{(prefix + continuation)[:120]!r}"
        )
    if not new_ids.intersection(token_ids):
        raise ValueError("training example does not contain a newly added token")
    return {"input_ids": token_ids, "labels": labels}


def _mask_unselected_rows(gradient: Any, trainable_ids: Any) -> Any:
    selected = gradient.index_select(0, trainable_ids).clone()
    gradient.zero_()
    gradient.index_copy_(0, trainable_ids, selected)
    return gradient


def _load_model(args: argparse.Namespace, torch: Any, transformers: Any) -> Any:
    kwargs = {
        "revision": args.revision,
        "cache_dir": str(args.cache_dir) if args.cache_dir else None,
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
    }
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
    return transformers.AutoModelForCausalLM.from_pretrained(args.model, **kwargs)


def main() -> int:
    args = _parser().parse_args()
    if args.epochs < 1:
        raise SystemExit("--epochs must be positive")
    if args.gradient_accumulation < 1:
        raise SystemExit("--gradient-accumulation must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"output directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    import torch
    import transformers
    from safetensors.torch import save_file
    from tokenizers import AddedToken

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for embedding training")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    studies = load_studies(args.study_config)
    missing = [str(study.path) for study in studies if not study.path.is_file()]
    if missing:
        raise SystemExit(f"missing prepared datasets: {missing}")
    all_pairs = [
        pair
        for pair in collect_term_pairs(studies)
        if pair.occurrences >= args.min_frequency
    ]
    if args.max_pairs is not None:
        all_pairs = all_pairs[: args.max_pairs]
    if not all_pairs:
        raise SystemExit("no matched glossary pairs selected for training")

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model,
        revision=args.revision,
        cache_dir=str(args.cache_dir) if args.cache_dir else None,
        use_fast=True,
    )
    base_vocab_size = len(tokenizer)
    base_vocab = tokenizer.get_vocab()
    candidate_old_ids: dict[str, list[int]] = {}
    for pair in all_pairs:
        for text in (pair.source, pair.target):
            if text in candidate_old_ids:
                continue
            old_ids = tokenizer.encode(text, add_special_tokens=False)
            if (
                text not in base_vocab
                and 1 < len(old_ids) <= args.max_original_tokens
                and len(text) <= 256
            ):
                candidate_old_ids[text] = old_ids
    if not candidate_old_ids:
        raise SystemExit("no fragmented glossary strings qualified as added tokens")

    added_tokens = [
        AddedToken(text, single_word=_single_word(text), normalized=False)
        for text in sorted(candidate_old_ids)
    ]
    added_count = tokenizer.add_tokens(added_tokens)
    added_vocab = tokenizer.get_added_vocab()
    added_rows = []
    for text in sorted(candidate_old_ids):
        token_id = added_vocab.get(text)
        if token_id is None or token_id < base_vocab_size:
            continue
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if encoded != [token_id]:
            raise RuntimeError(
                f"added token does not round-trip as one token: {text!r} -> {encoded}"
            )
        added_rows.append(
            {
                "text": text,
                "token_id": token_id,
                "old_token_ids": candidate_old_ids[text],
                "old_token_count": len(candidate_old_ids[text]),
            }
        )
    added_rows.sort(key=lambda row: row["token_id"])
    if len(added_rows) != added_count:
        raise RuntimeError(f"expected {added_count} added rows, resolved {len(added_rows)}")
    expanded_vocab_size = len(tokenizer)
    new_ids = {int(row["token_id"]) for row in added_rows}

    selected_texts = set(candidate_old_ids)
    training_pairs = [
        pair for pair in all_pairs if pair.source in selected_texts or pair.target in selected_texts
    ]
    examples = [
        _masked_example(tokenizer, pair, new_ids, args.max_length)
        for pair in training_pairs
    ]
    write_jsonl(args.output / "training_pairs.jsonl", (pair.to_dict() for pair in training_pairs))

    print(
        json.dumps(
            {
                "event": "prepared",
                "pairs": len(training_pairs),
                "examples": len(examples),
                "base_vocab_size": base_vocab_size,
                "expanded_vocab_size": expanded_vocab_size,
                "added_tokens": len(added_rows),
            }
        ),
        flush=True,
    )

    started = time.time()
    model = _load_model(args, torch, transformers)
    resolved_revision = str(getattr(model.config, "_commit_hash", "") or args.revision)
    base_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    base_model_embedding_rows = int(model.get_input_embeddings().weight.shape[0])
    adapted_model_embedding_rows = max(base_model_embedding_rows, expanded_vocab_size)
    if adapted_model_embedding_rows != base_model_embedding_rows:
        model.resize_token_embeddings(adapted_model_embedding_rows, mean_resizing=False)
    expanded_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    input_weight = model.get_input_embeddings().weight
    output_module = model.get_output_embeddings()
    if output_module is None:
        raise RuntimeError("model does not expose output embeddings")
    output_weight = output_module.weight
    if (
        input_weight.shape[0] != adapted_model_embedding_rows
        or output_weight.shape[0] != adapted_model_embedding_rows
    ):
        raise RuntimeError("model embedding rows do not cover the expanded tokenizer")

    with torch.no_grad():
        for row in added_rows:
            token_id = int(row["token_id"])
            old_ids = torch.tensor(row["old_token_ids"], device=input_weight.device)
            input_weight[token_id].copy_(input_weight.index_select(0, old_ids).mean(dim=0))
            old_output_ids = old_ids.to(output_weight.device)
            output_weight[token_id].copy_(output_weight.index_select(0, old_output_ids).mean(dim=0))

    added_id_tensor = torch.tensor(
        [int(row["token_id"]) for row in added_rows], device=input_weight.device
    )
    initial_input_rows = input_weight.index_select(0, added_id_tensor).detach().cpu().contiguous()
    initial_output_rows = (
        output_weight.index_select(0, added_id_tensor.to(output_weight.device))
        .detach()
        .cpu()
        .contiguous()
    )
    sample_old_ids = sorted({0, base_vocab_size // 2, base_vocab_size - 1})
    old_id_tensor = torch.tensor(sample_old_ids, device=input_weight.device)
    old_input_before = input_weight.index_select(0, old_id_tensor).detach().cpu().float()
    old_output_before = (
        output_weight.index_select(0, old_id_tensor.to(output_weight.device)).detach().cpu().float()
    )

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable = []
    seen_parameters: set[int] = set()
    for weight in (input_weight, output_weight):
        if id(weight) in seen_parameters:
            continue
        seen_parameters.add(id(weight))
        weight.requires_grad_(True)
        trainable_ids = added_id_tensor.to(weight.device)
        weight.register_hook(
            lambda grad, ids=trainable_ids: _mask_unselected_rows(grad, ids)
        )
        trainable.append(weight)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.config.use_cache = False
    model.train()
    optimizer = torch.optim.SGD(trainable, lr=args.learning_rate)

    losses: list[float] = []
    processed_examples = 0
    optimizer_steps = 0
    optimizer.zero_grad(set_to_none=True)
    stop = False
    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        random.Random(args.seed + epoch).shuffle(order)
        for position, example_index in enumerate(order, 1):
            if args.max_examples is not None and processed_examples >= args.max_examples:
                stop = True
                break
            example = examples[example_index]
            input_ids = torch.tensor([example["input_ids"]], device=input_weight.device)
            labels = torch.tensor([example["labels"]], device=input_weight.device)
            attention_mask = torch.ones_like(input_ids)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"non-finite training loss at example {processed_examples}: {loss}"
                )
            losses.append(float(loss.detach().cpu()))
            (loss / args.gradient_accumulation).backward()
            processed_examples += 1
            update = processed_examples % args.gradient_accumulation == 0
            final_in_epoch = position == len(order)
            final_overall = (
                args.max_examples is not None and processed_examples >= args.max_examples
            )
            if update or final_in_epoch or final_overall:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            if processed_examples % args.log_every == 0:
                window = losses[-args.log_every :]
                print(
                    json.dumps(
                        {
                            "event": "train",
                            "epoch": epoch + 1,
                            "examples": processed_examples,
                            "optimizer_steps": optimizer_steps,
                            "mean_recent_loss": sum(window) / len(window),
                            "gpu_peak_gib": torch.cuda.max_memory_allocated() / (1024**3),
                        }
                    ),
                    flush=True,
                )
        if stop:
            break

    model.eval()
    with torch.no_grad():
        trained_input_rows = (
            input_weight.index_select(0, added_id_tensor).detach().cpu().contiguous()
        )
        trained_output_rows = (
            output_weight.index_select(0, added_id_tensor.to(output_weight.device))
            .detach()
            .cpu()
            .contiguous()
        )
        old_input_after = input_weight.index_select(0, old_id_tensor).detach().cpu().float()
        old_output_after = (
            output_weight.index_select(0, old_id_tensor.to(output_weight.device))
            .detach()
            .cpu()
            .float()
        )

    old_input_max_change = float((old_input_after - old_input_before).abs().max())
    old_output_max_change = float((old_output_after - old_output_before).abs().max())
    if old_input_max_change != 0.0 or old_output_max_change != 0.0:
        raise RuntimeError(
            "gradient mask failed: old embedding rows changed "
            f"(input={old_input_max_change}, output={old_output_max_change})"
        )
    input_delta = float(
        (trained_input_rows.float() - initial_input_rows.float()).norm(dim=1).mean()
    )
    output_delta = float(
        (trained_output_rows.float() - initial_output_rows.float()).norm(dim=1).mean()
    )
    if not math.isfinite(input_delta + output_delta):
        raise RuntimeError("non-finite embedding delta")

    embedding_rows_path = args.output / "embedding_rows.safetensors"
    save_file(
        {
            "initial_input_rows": initial_input_rows,
            "initial_output_rows": initial_output_rows,
            "trained_input_rows": trained_input_rows,
            "trained_output_rows": trained_output_rows,
        },
        embedding_rows_path,
    )
    tokenizer.save_pretrained(args.output / "tokenizer")
    dataset_hashes = {
        str(study.path.relative_to(repository_root())): sha256_file(study.path)
        for study in studies
    }
    duration = time.time() - started
    manifest = {
        "schema_version": 1,
        "method": (
            "raw-token expansion with decomposition-mean initialization and "
            "new-row-only causal LM training on glossary target continuations"
        ),
        "base_model": args.model,
        "requested_revision": args.revision,
        "resolved_revision": resolved_revision,
        "base_parameter_count": base_parameter_count,
        "expanded_parameter_count": expanded_parameter_count,
        "base_vocab_size": base_vocab_size,
        "expanded_vocab_size": expanded_vocab_size,
        "base_model_embedding_rows": base_model_embedding_rows,
        "adapted_model_embedding_rows": adapted_model_embedding_rows,
        "added_token_count": len(added_rows),
        "added_tokens": added_rows,
        "training": {
            "uses_reference_translations": False,
            "selected_pair_count": len(training_pairs),
            "training_example_count": len(examples),
            "processed_examples": processed_examples,
            "epochs": args.epochs,
            "optimizer": "SGD without momentum or weight decay",
            "learning_rate": args.learning_rate,
            "gradient_accumulation": args.gradient_accumulation,
            "optimizer_steps": optimizer_steps,
            "max_length": args.max_length,
            "min_frequency": args.min_frequency,
            "max_pairs": args.max_pairs,
            "max_examples": args.max_examples,
            "max_original_tokens": args.max_original_tokens,
            "seed": args.seed,
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "mean_loss": sum(losses) / len(losses),
            "mean_input_row_delta_l2": input_delta,
            "mean_output_row_delta_l2": output_delta,
            "old_input_sample_max_change": old_input_max_change,
            "old_output_sample_max_change": old_output_max_change,
            "duration_seconds": duration,
        },
        "data": {
            "study_config": str(args.study_config),
            "study_config_sha256": sha256_file(args.study_config),
            "dataset_sha256": dataset_hashes,
            "training_pairs_sha256": sha256_file(args.output / "training_pairs.jsonl"),
            "embedding_rows_sha256": sha256_file(embedding_rows_path),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "safetensors": _package_version("safetensors"),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "slurm_job_id": os.getenv("SLURM_JOB_ID", ""),
            "gpu_peak_gib": torch.cuda.max_memory_allocated() / (1024**3),
        },
    }
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps({"event": "complete", **manifest["training"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
