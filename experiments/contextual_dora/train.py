from __future__ import annotations

import argparse
import importlib.metadata
import math
import os
import platform
import random
import time
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import (
    read_json,
    read_jsonl,
    repository_root,
    sha256_file,
    write_json,
)
from experiments.contextual_dora.modeling import (
    attention_target_names,
    dump_json_stdout,
    embedding_prefix_sha256,
    expand_tokenizer,
    git_state,
    initialize_mean_embeddings,
    load_model_and_tokenizer,
    load_model_spec,
    require_slurm_cuda,
    token_training_config,
    trainable_parameter_manifest,
    verify_mean_embeddings,
    verify_tokenizer_reload,
    write_initialization_plan,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train new token embeddings and language attention q/k/v/o DoRA"
    )
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--tier", type=Path, required=True)
    parser.add_argument("--sft", type=Path, required=True)
    parser.add_argument("--sft-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--dora-rank", type=int, default=16)
    parser.add_argument("--dora-alpha", type=int, default=32)
    parser.add_argument("--dora-dropout", type=float, default=0.05)
    parser.add_argument("--dora-learning-rate", type=float, default=6e-5)
    parser.add_argument("--embedding-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--min-lr-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-train-examples", type=int)
    return parser


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _chat_ids(tokenizer: Any, messages: list[dict[str, str]], **kwargs: Any) -> list[int]:
    try:
        return tokenizer.apply_chat_template(messages, **kwargs, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def masked_sft_example(tokenizer: Any, row: dict[str, Any], max_length: int) -> dict[str, Any]:
    messages = list(row["messages"])
    if [message.get("role") for message in messages] != ["system", "user", "assistant"]:
        raise ValueError(f"invalid SFT message roles for {row.get('id')}")
    prefix_ids = _chat_ids(
        tokenizer,
        messages[:-1],
        tokenize=True,
        add_generation_prompt=True,
    )
    full_ids = _chat_ids(
        tokenizer,
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )
    if full_ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError(f"chat template prefix mismatch for {row.get('id')}")
    if len(full_ids) > max_length:
        raise ValueError(
            f"SFT row {row.get('id')} has {len(full_ids)} tokens over max_length={max_length}"
        )
    return {
        "id": row.get("id"),
        "input_ids": full_ids,
        "labels": [-100] * len(prefix_ids) + full_ids[len(prefix_ids) :],
    }


def _cosine_lambda(step: int, *, total: int, warmup: int, minimum: float) -> float:
    if warmup and step < warmup:
        return max(step / warmup, 1 / max(warmup, 1))
    progress = (step - warmup) / max(total - warmup, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return minimum + (1.0 - minimum) * cosine


def _gradient_norm(parameters: list[Any]) -> float:
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(parameter.grad.detach().float().norm().cpu()) ** 2
    return math.sqrt(total)


def _mean_loss(model: Any, examples: list[dict[str, Any]], torch: Any) -> float:
    if not examples:
        raise ValueError("validation split has no examples")
    losses = []
    model.eval()
    device = model.get_input_embeddings().weight.device
    with torch.inference_mode():
        for example in examples:
            input_ids = torch.tensor([example["input_ids"]], device=device)
            labels = torch.tensor([example["labels"]], device=device)
            outputs = model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                labels=labels,
            )
            if not torch.isfinite(outputs.loss):
                raise RuntimeError(f"non-finite validation loss at SFT row {example['id']}")
            losses.append(float(outputs.loss.detach().cpu()))
    return sum(losses) / len(losses)


def validate_sft_manifest(
    manifest_path: Path,
    *,
    sft_path: Path,
    tier_path: Path,
) -> dict[str, Any]:
    payload = read_json(manifest_path)
    if payload.get("assistant_only_loss") is not True:
        raise ValueError("SFT manifest does not declare assistant-only loss")
    if payload.get("evaluation_overlap_count") != 0:
        raise ValueError("SFT manifest reports train/evaluation overlap")
    if payload.get("tier", {}).get("sha256") != sha256_file(tier_path):
        raise ValueError("SFT manifest tier hash mismatch")
    if payload.get("output", {}).get("sha256") != sha256_file(sft_path):
        raise ValueError("SFT manifest output hash mismatch")
    return payload


def main() -> int:
    args = _parser().parse_args()
    if args.epochs != 1:
        raise SystemExit("the first contextual pilot is fixed to exactly one epoch")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"output directory is not empty: {args.output}")
    if args.gradient_accumulation < 1:
        raise SystemExit("--gradient-accumulation must be positive")

    import peft
    import tokenizers
    import torch
    import transformers

    require_slurm_cuda(torch)
    state = git_state(repository_root())
    if state["tracked_tree_dirty"]:
        raise SystemExit("tracked Git files are dirty; commit the run configuration first")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    spec = load_model_spec(args.model_config, args.model_key)
    sft_manifest_payload = validate_sft_manifest(
        args.sft_manifest,
        sft_path=args.sft,
        tier_path=args.tier,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    model, tokenizer = load_model_and_tokenizer(
        spec,
        torch=torch,
        transformers=transformers,
        cache_dir=args.cache_dir,
    )
    base_vocab_size = len(tokenizer)
    base_embedding_rows = int(model.get_input_embeddings().weight.shape[0])
    base_output_rows = int(model.get_output_embeddings().weight.shape[0])
    plan = expand_tokenizer(tokenizer, args.tier, tokenizers)
    expanded_vocab_size = len(tokenizer)
    required_rows = max(expanded_vocab_size, base_embedding_rows)
    if required_rows != base_embedding_rows:
        model.resize_token_embeddings(required_rows, mean_resizing=False)
    initialization = initialize_mean_embeddings(model, plan, torch)
    verify_mean_embeddings(model, plan, torch)
    verify_tokenizer_reload(tokenizer, plan, args.output / "tokenizer")
    write_initialization_plan(args.output / "embedding_init_plan.jsonl", plan)

    base_input_weight = model.get_input_embeddings().weight
    base_output_weight = model.get_output_embeddings().weight
    old_embedding_hash_before = embedding_prefix_sha256(
        base_input_weight, base_embedding_rows
    )
    old_output_hash_before = (
        old_embedding_hash_before
        if initialization["tied"]
        else embedding_prefix_sha256(base_output_weight, base_output_rows)
    )
    targets = attention_target_names(model)
    new_ids = [int(row["new_id"]) for row in plan]
    trainable_token_indices = token_training_config(
        model,
        new_ids,
        tied=bool(initialization["tied"]),
    )
    config = peft.LoraConfig(
        task_type=peft.TaskType.CAUSAL_LM,
        use_dora=True,
        r=args.dora_rank,
        lora_alpha=args.dora_alpha,
        lora_dropout=args.dora_dropout,
        bias="none",
        target_modules=targets,
        trainable_token_indices=trainable_token_indices,
        ensure_weight_tying=bool(initialization["tied"]),
    )
    model = peft.get_peft_model(model, config)
    trainable_manifest = trainable_parameter_manifest(model)
    write_json(args.output / "trainable_parameters.json", trainable_manifest)

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.config.use_cache = False
    model.train()

    all_sft_rows = list(read_jsonl(args.sft))
    train_rows = [row for row in all_sft_rows if row.get("split") == "train"]
    validation_rows = [row for row in all_sft_rows if row.get("split") == "validation"]
    if args.max_train_examples is not None:
        train_rows = train_rows[: args.max_train_examples]
    examples = [masked_sft_example(tokenizer, row, args.max_length) for row in train_rows]
    validation_examples = [
        masked_sft_example(tokenizer, row, args.max_length) for row in validation_rows
    ]
    if not examples:
        raise SystemExit("no train SFT examples")
    new_id_set = set(new_ids)
    observed_new_ids = {
        token_id
        for example in examples
        for token_id in example["input_ids"]
        if token_id in new_id_set
    }
    missing_new_ids = sorted(new_id_set - observed_new_ids)
    if missing_new_ids:
        raise RuntimeError(
            f"{len(missing_new_ids)} selected token IDs do not occur in tokenized train SFT"
        )

    embedding_parameters = []
    dora_parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "trainable_tokens" in name:
            embedding_parameters.append(parameter)
        else:
            dora_parameters.append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": dora_parameters, "lr": args.dora_learning_rate},
            {"params": embedding_parameters, "lr": args.embedding_learning_rate},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )
    optimizer_steps_total = math.ceil(len(examples) / args.gradient_accumulation)
    warmup_steps = round(optimizer_steps_total * args.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: _cosine_lambda(
            step,
            total=optimizer_steps_total,
            warmup=warmup_steps,
            minimum=args.min_lr_ratio,
        ),
    )

    validation_loss_before = _mean_loss(model, validation_examples, torch)
    model.train()
    losses = []
    optimizer_steps = 0
    optimizer.zero_grad(set_to_none=True)
    order = list(range(len(examples)))
    random.Random(args.seed).shuffle(order)
    first_step_checks = None
    for position, example_index in enumerate(order, 1):
        example = examples[example_index]
        device = model.get_input_embeddings().weight.device
        input_ids = torch.tensor([example["input_ids"]], device=device)
        labels = torch.tensor([example["labels"]], device=device)
        attention_mask = torch.ones_like(input_ids)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at SFT row {example['id']}")
        losses.append(float(loss.detach().cpu()))
        (loss / args.gradient_accumulation).backward()
        should_step = position % args.gradient_accumulation == 0 or position == len(order)
        if not should_step:
            continue
        if first_step_checks is None:
            embedding_gradient_norm = _gradient_norm(embedding_parameters)
            dora_gradient_norm = _gradient_norm(dora_parameters)
            if embedding_gradient_norm <= 0 or dora_gradient_norm <= 0:
                raise RuntimeError(
                    "first-step gradient check failed: "
                    f"embedding={embedding_gradient_norm}, dora={dora_gradient_norm}"
                )
            first_step_checks = {
                "embedding_gradient_norm": embedding_gradient_norm,
                "dora_gradient_norm": dora_gradient_norm,
            }
        torch.nn.utils.clip_grad_norm_(embedding_parameters + dora_parameters, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_steps += 1
        if optimizer_steps == 1:
            after_first = embedding_prefix_sha256(base_input_weight, base_embedding_rows)
            output_after_first = (
                after_first
                if initialization["tied"]
                else embedding_prefix_sha256(base_output_weight, base_output_rows)
            )
            if (
                after_first != old_embedding_hash_before
                or output_after_first != old_output_hash_before
            ):
                raise RuntimeError(
                    "a pre-existing input/output embedding row changed after the first step"
                )
            first_step_checks["old_input_output_embedding_rows_unchanged"] = True
        if optimizer_steps % args.log_every == 0:
            dump_json_stdout(
                {
                    "event": "train",
                    "optimizer_steps": optimizer_steps,
                    "examples": position,
                    "recent_mean_loss": sum(losses[-args.log_every :])
                    / len(losses[-args.log_every :]),
                    "gpu_peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
                }
            )

    old_embedding_hash_after = embedding_prefix_sha256(
        base_input_weight, base_embedding_rows
    )
    old_output_hash_after = (
        old_embedding_hash_after
        if initialization["tied"]
        else embedding_prefix_sha256(base_output_weight, base_output_rows)
    )
    if (
        old_embedding_hash_after != old_embedding_hash_before
        or old_output_hash_after != old_output_hash_before
    ):
        raise RuntimeError("pre-existing input/output embedding rows changed during training")
    validation_loss_after = _mean_loss(model, validation_examples, torch)
    model.save_pretrained(args.output / "adapter", save_embedding_layers=False)
    duration = time.time() - started
    metrics = {
        "epochs": 1,
        "train_examples": len(examples),
        "optimizer_steps": optimizer_steps,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "mean_loss": sum(losses) / len(losses),
        "validation_examples": len(validation_examples),
        "validation_loss_before": validation_loss_before,
        "validation_loss_after": validation_loss_after,
        "first_step_checks": first_step_checks,
        "old_embedding_sha256_before": old_embedding_hash_before,
        "old_embedding_sha256_after": old_embedding_hash_after,
        "old_output_sha256_before": old_output_hash_before,
        "old_output_sha256_after": old_output_hash_after,
        "duration_seconds": duration,
    }
    write_json(args.output / "training_metrics.json", metrics)
    manifest = {
        "schema_version": 1,
        "method": "contextual translation SFT with new-token embeddings and q/k/v/o DoRA",
        "git": state,
        "model": spec,
        "base_vocab_size": base_vocab_size,
        "base_embedding_rows": base_embedding_rows,
        "base_output_rows": base_output_rows,
        "expanded_vocab_size": expanded_vocab_size,
        "new_token_count": len(plan),
        "added_token_policy": (
            "single_word=true only for strings bounded by ASCII alphanumerics; "
            "lstrip=false, rstrip=false, normalized=false"
        ),
        "initialization": {"method": "mean of original subtokens", **initialization},
        "trainable_token_indices": trainable_token_indices,
        "attention_targets": {
            "count": len(targets),
            "first_20": targets[:20],
            "suffixes": list(("q_proj", "k_proj", "v_proj", "o_proj")),
        },
        "training": {
            "epochs": 1,
            "max_length": args.max_length,
            "gradient_accumulation": args.gradient_accumulation,
            "optimizer": "AdamW",
            "dora_rank": args.dora_rank,
            "dora_alpha": args.dora_alpha,
            "dora_dropout": args.dora_dropout,
            "dora_learning_rate": args.dora_learning_rate,
            "embedding_learning_rate": args.embedding_learning_rate,
            "warmup_ratio": args.warmup_ratio,
            "min_lr_ratio": args.min_lr_ratio,
            "seed": args.seed,
        },
        "data": {
            "tier": {"path": str(args.tier), "sha256": sha256_file(args.tier)},
            "sft": {"path": str(args.sft), "sha256": sha256_file(args.sft)},
            "sft_manifest": {
                "path": str(args.sft_manifest),
                "sha256": sha256_file(args.sft_manifest),
                "rows": sft_manifest_payload["rows"],
                "splits": sft_manifest_payload["splits"],
            },
        },
        "verification": {
            "tokenizer_round_trip": True,
            "mean_initialization": True,
            "trainable_scope": True,
            "old_embedding_rows_unchanged": True,
        },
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
        "artifacts": {
            "adapter": str(args.output / "adapter"),
            "tokenizer": str(args.output / "tokenizer"),
            "embedding_init_plan": str(args.output / "embedding_init_plan.jsonl"),
        },
    }
    write_json(args.output / "run_manifest.json", manifest)
    dump_json_stdout({"event": "complete", "output": str(args.output)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
