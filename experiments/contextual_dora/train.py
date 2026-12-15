from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import math
import os
import platform
import random
import time
from collections import Counter
from collections.abc import Mapping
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
    tokenizer_effective_vocab_size,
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
    parser.add_argument("--two-stage", action="store_true")
    parser.add_argument("--max-stage1-examples", type=int)
    parser.add_argument("--max-stage2-examples", type=int)
    parser.add_argument("--max-validation-examples", type=int)
    parser.add_argument("--min-stage1-contexts-per-token", type=int, default=1)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument(
        "--stop-after-stage1",
        action="store_true",
        help="Train and save only the contextual embedding+DoRA stage.",
    )
    phase.add_argument(
        "--resume-stage1-output",
        type=Path,
        help=(
            "Load a completed stage-1 adapter, freeze its new-token embeddings, "
            "and train only the remaining-data DoRA stage."
        ),
    )
    return parser


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _chat_ids(tokenizer: Any, messages: list[dict[str, str]], **kwargs: Any) -> list[int]:
    try:
        result = tokenizer.apply_chat_template(messages, **kwargs, enable_thinking=False)
    except TypeError:
        result = tokenizer.apply_chat_template(messages, **kwargs)
    if isinstance(result, Mapping):
        result = result["input_ids"]
    if result and isinstance(result[0], list):
        if len(result) != 1:
            raise ValueError("batched chat-template output is not supported")
        result = result[0]
    return [int(value) for value in result]


def _chat_text(tokenizer: Any, messages: list[dict[str, str]], **kwargs: Any) -> str:
    try:
        result = tokenizer.apply_chat_template(messages, **kwargs, enable_thinking=False)
    except TypeError:
        result = tokenizer.apply_chat_template(messages, **kwargs)
    if not isinstance(result, str):
        raise ValueError("chat template did not return rendered text")
    return result


def _assistant_labels_from_offsets(
    tokenizer: Any,
    messages: list[dict[str, str]],
    full_ids: list[int],
) -> list[int]:
    rendered = _chat_text(
        tokenizer,
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    assistant_text = str(messages[-1]["content"])
    assistant_start = rendered.rfind(assistant_text)
    if assistant_start < 0:
        raise ValueError("assistant content is absent from rendered chat template")
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    encoded_ids = encoded["input_ids"]
    if encoded_ids and isinstance(encoded_ids[0], list):
        encoded_ids = encoded_ids[0]
    encoded_ids = [int(value) for value in encoded_ids]
    if encoded_ids != full_ids:
        raise ValueError("rendered chat tokenization differs from apply_chat_template")
    offsets = encoded["offset_mapping"]
    if offsets and isinstance(offsets[0], list):
        offsets = offsets[0]
    first_assistant_token = next(
        (
            index
            for index, (_start, end) in enumerate(offsets)
            if int(end) > assistant_start
        ),
        None,
    )
    if first_assistant_token is None:
        raise ValueError("assistant content produced no supervised token")
    return [-100] * first_assistant_token + full_ids[first_assistant_token:]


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
    if full_ids[: len(prefix_ids)] == prefix_ids:
        labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids) :]
    else:
        labels = _assistant_labels_from_offsets(tokenizer, messages, full_ids)
    if len(full_ids) > max_length:
        raise ValueError(
            f"SFT row {row.get('id')} has {len(full_ids)} tokens over max_length={max_length}"
        )
    return {
        "id": row.get("id"),
        "input_ids": full_ids,
        "labels": labels,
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


def _parameter_collection_sha256(parameters: list[Any], torch: Any) -> str:
    digest = hashlib.sha256()
    for parameter in parameters:
        payload = (
            parameter.detach()
            .cpu()
            .contiguous()
            .view(torch.uint8)
            .view(-1)
            .numpy()
            .tobytes()
        )
        digest.update(payload)
    return digest.hexdigest()


def text_only_forward_inputs(
    model: Any,
    *,
    input_ids: Any,
    attention_mask: Any,
    labels: Any,
    torch: Any,
) -> dict[str, Any]:
    inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
    model_type = str(getattr(getattr(model, "config", None), "model_type", ""))
    if model_type.casefold() == "gemma4":
        inputs["mm_token_type_ids"] = torch.zeros_like(input_ids)
    return inputs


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
                **text_only_forward_inputs(
                    model,
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    labels=labels,
                    torch=torch,
                )
            )
            if not torch.isfinite(outputs.loss):
                raise RuntimeError(f"non-finite validation loss at SFT row {example['id']}")
            losses.append(float(outputs.loss.detach().cpu()))
    return sum(losses) / len(losses)


def _optimizer_scheduler(
    torch: Any,
    parameter_groups: list[dict[str, Any]],
    *,
    example_count: int,
    gradient_accumulation: int,
    warmup_ratio: float,
    min_lr_ratio: float,
) -> tuple[Any, Any, int]:
    optimizer = torch.optim.AdamW(
        parameter_groups,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )
    optimizer_steps_total = math.ceil(example_count / gradient_accumulation)
    warmup_steps = round(optimizer_steps_total * warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: _cosine_lambda(
            step,
            total=optimizer_steps_total,
            warmup=warmup_steps,
            minimum=min_lr_ratio,
        ),
    )
    return optimizer, scheduler, optimizer_steps_total


def _train_stage(
    model: Any,
    examples: list[dict[str, Any]],
    *,
    stage: str,
    torch: Any,
    optimizer: Any,
    scheduler: Any,
    trainable_parameters: list[Any],
    gradient_accumulation: int,
    log_every: int,
    seed: int,
    first_step_parameter_groups: dict[str, list[Any]] | None = None,
    first_step_callback: Any | None = None,
) -> dict[str, Any]:
    if not examples:
        raise ValueError(f"training stage {stage} has no examples")
    model.train()
    losses = []
    optimizer_steps = 0
    optimizer.zero_grad(set_to_none=True)
    order = list(range(len(examples)))
    random.Random(f"{seed}:{stage}").shuffle(order)
    first_step_checks = None
    for position, example_index in enumerate(order, 1):
        example = examples[example_index]
        device = model.get_input_embeddings().weight.device
        input_ids = torch.tensor([example["input_ids"]], device=device)
        labels = torch.tensor([example["labels"]], device=device)
        attention_mask = torch.ones_like(input_ids)
        outputs = model(
            **text_only_forward_inputs(
                model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                torch=torch,
            )
        )
        loss = outputs.loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at SFT row {example['id']}")
        losses.append(float(loss.detach().cpu()))
        (loss / gradient_accumulation).backward()
        should_step = position % gradient_accumulation == 0 or position == len(order)
        if not should_step:
            continue
        if first_step_checks is None and first_step_parameter_groups is not None:
            first_step_checks = {
                f"{name}_gradient_norm": _gradient_norm(parameters)
                for name, parameters in first_step_parameter_groups.items()
            }
            if any(value <= 0 for value in first_step_checks.values()):
                raise RuntimeError(
                    f"first-step gradient check failed for {stage}: {first_step_checks}"
                )
        torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_steps += 1
        if optimizer_steps == 1 and first_step_callback is not None:
            callback_result = first_step_callback()
            if first_step_checks is None:
                first_step_checks = {}
            first_step_checks.update(callback_result)
        if optimizer_steps % log_every == 0:
            recent = losses[-log_every * gradient_accumulation :]
            dump_json_stdout(
                {
                    "event": "train",
                    "stage": stage,
                    "optimizer_steps": optimizer_steps,
                    "examples": position,
                    "recent_mean_loss": sum(recent) / len(recent),
                    "gpu_peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
                }
            )
    return {
        "stage": stage,
        "examples": len(examples),
        "optimizer_steps": optimizer_steps,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "mean_loss": sum(losses) / len(losses),
        "first_step_checks": first_step_checks,
    }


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


def validate_stage1_output(
    output: Path,
    *,
    model_spec: Mapping[str, Any],
    tier_path: Path,
    sft_path: Path,
) -> dict[str, Any]:
    manifest_path = output / "run_manifest.json"
    adapter_config = output / "adapter" / "adapter_config.json"
    if not manifest_path.is_file() or not adapter_config.is_file():
        raise ValueError(f"incomplete stage-1 training output: {output}")
    manifest = read_json(manifest_path)
    if manifest.get("model", {}).get("model_id") != model_spec["model_id"]:
        raise ValueError("stage-1 model ID does not match the requested model")
    if manifest.get("model", {}).get("revision") != model_spec["revision"]:
        raise ValueError("stage-1 model revision does not match the requested model")
    if manifest.get("data", {}).get("tier", {}).get("sha256") != sha256_file(tier_path):
        raise ValueError("stage-1 tokenizer tier hash does not match")
    if manifest.get("data", {}).get("sft", {}).get("sha256") != sha256_file(sft_path):
        raise ValueError("stage-1 SFT hash does not match")
    training = manifest.get("training", {})
    if training.get("phase") != "stage1" or not training.get(
        "stage1_embedding_and_dora_examples"
    ):
        raise ValueError("the initial training output is not a completed stage-1 run")
    if training.get("stage2_dora_only_examples") != 0:
        raise ValueError("the initial training output already includes stage 2")
    return manifest


def main() -> int:
    args = _parser().parse_args()
    if args.epochs != 1:
        raise SystemExit("the first contextual pilot is fixed to exactly one epoch")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"output directory is not empty: {args.output}")
    if args.gradient_accumulation < 1:
        raise SystemExit("--gradient-accumulation must be positive")
    if args.min_stage1_contexts_per_token < 1:
        raise SystemExit("--min-stage1-contexts-per-token must be positive")
    if (args.stop_after_stage1 or args.resume_stage1_output) and not args.two_stage:
        raise SystemExit("separate training phases require --two-stage")
    if args.stop_after_stage1 and args.max_stage2_examples is not None:
        raise SystemExit("--stop-after-stage1 cannot set --max-stage2-examples")
    if args.resume_stage1_output and args.max_stage1_examples is not None:
        raise SystemExit("--resume-stage1-output cannot set --max-stage1-examples")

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
    stage1_manifest = None
    if args.resume_stage1_output:
        stage1_manifest = validate_stage1_output(
            args.resume_stage1_output,
            model_spec=spec,
            tier_path=args.tier,
            sft_path=args.sft,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    model, tokenizer = load_model_and_tokenizer(
        spec,
        torch=torch,
        transformers=transformers,
        cache_dir=args.cache_dir,
    )
    base_embedding_rows = int(model.get_input_embeddings().weight.shape[0])
    base_output_rows = int(model.get_output_embeddings().weight.shape[0])
    base_vocab_size = base_embedding_rows
    plan = expand_tokenizer(
        tokenizer,
        args.tier,
        tokenizers,
        base_vocab_size=base_embedding_rows,
    )
    expanded_vocab_size = tokenizer_effective_vocab_size(tokenizer)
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
    tier_tokens = {str(row["token"]) for row in plan}
    if stage1_manifest:
        if int(stage1_manifest.get("new_token_count", -1)) != len(plan):
            raise ValueError("stage-1 new-token count does not match")
        previous_training = stage1_manifest["training"]
        expected_adapter_settings = {
            "dora_rank": args.dora_rank,
            "dora_alpha": args.dora_alpha,
            "dora_dropout": args.dora_dropout,
            "dora_learning_rate": args.dora_learning_rate,
            "embedding_learning_rate": args.embedding_learning_rate,
        }
        mismatched = sorted(
            key
            for key, value in expected_adapter_settings.items()
            if previous_training.get(key) != value
        )
        if mismatched:
            raise ValueError(
                f"stage-1 training settings do not match: {mismatched}"
            )
    trainable_token_indices = token_training_config(
        model,
        new_ids,
        tied=bool(initialization["tied"]),
    )
    if args.resume_stage1_output:
        model = peft.PeftModel.from_pretrained(
            model,
            args.resume_stage1_output / "adapter",
            is_trainable=True,
        )
    else:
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

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.config.use_cache = False
    model.train()

    all_sft_rows = list(read_jsonl(args.sft))
    validation_rows = [row for row in all_sft_rows if row.get("split") == "validation"]
    if args.max_validation_examples is not None:
        validation_rows = validation_rows[: args.max_validation_examples]
    if args.two_stage:
        if args.max_train_examples is not None:
            raise SystemExit("--max-train-examples cannot be combined with --two-stage")
        contextual_rows = [
            row
            for row in all_sft_rows
            if row.get("split") == "train" and row.get("stage") == "contextual"
        ]
        remaining_rows = [
            row
            for row in all_sft_rows
            if row.get("split") == "train" and row.get("stage") == "general_replay"
        ]
        stage1_rows = [] if args.resume_stage1_output else contextual_rows
        stage2_rows = [] if args.stop_after_stage1 else remaining_rows
        if args.max_stage1_examples is not None:
            stage1_rows = stage1_rows[: args.max_stage1_examples]
        if args.max_stage2_examples is not None:
            stage2_rows = stage2_rows[: args.max_stage2_examples]
    else:
        if args.max_stage1_examples is not None or args.max_stage2_examples is not None:
            raise SystemExit("stage-specific limits require --two-stage")
        stage1_rows = [row for row in all_sft_rows if row.get("split") == "train"]
        stage2_rows = []
        if args.max_train_examples is not None:
            stage1_rows = stage1_rows[: args.max_train_examples]
    stage1_examples = [
        masked_sft_example(tokenizer, row, args.max_length) for row in stage1_rows
    ]
    stage2_examples = [
        masked_sft_example(tokenizer, row, args.max_length) for row in stage2_rows
    ]
    validation_examples = [
        masked_sft_example(tokenizer, row, args.max_length) for row in validation_rows
    ]
    if not stage1_examples and not args.resume_stage1_output:
        raise SystemExit("no stage-1 train SFT examples")
    if args.two_stage and not args.stop_after_stage1 and not stage2_examples:
        raise SystemExit("no stage-2 general replay examples")
    stage1_context_counts = Counter({token: 0 for token in tier_tokens})
    for row in stage1_rows:
        stage1_context_counts.update(
            tier_tokens.intersection(row.get("matched_new_tokens") or ())
        )
    if stage1_examples:
        underexposed = sorted(
            token
            for token, count in stage1_context_counts.items()
            if count < args.min_stage1_contexts_per_token
        )
        if underexposed:
            raise RuntimeError(
                f"{len(underexposed)} selected tokens have fewer than "
                f"{args.min_stage1_contexts_per_token} stage-1 contexts"
            )
        new_id_set = set(new_ids)
        observed_new_ids = {
            token_id
            for example in stage1_examples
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
    if args.resume_stage1_output:
        for parameter in embedding_parameters:
            parameter.requires_grad_(False)
            parameter.grad = None
    trainable_manifest = trainable_parameter_manifest(
        model,
        require_new_token_embedding=not bool(args.resume_stage1_output),
    )
    write_json(args.output / "trainable_parameters.json", trainable_manifest)
    validation_loss_before = _mean_loss(model, validation_examples, torch)

    def verify_old_rows_after_first_step() -> dict[str, bool]:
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
        return {"old_input_output_embedding_rows_unchanged": True}

    stage1_steps_total = 0
    stage_metrics = []
    validation_loss_after_stage1 = None
    if stage1_examples:
        stage1_optimizer, stage1_scheduler, stage1_steps_total = _optimizer_scheduler(
            torch,
            [
                {"params": dora_parameters, "lr": args.dora_learning_rate},
                {"params": embedding_parameters, "lr": args.embedding_learning_rate},
            ],
            example_count=len(stage1_examples),
            gradient_accumulation=args.gradient_accumulation,
            warmup_ratio=args.warmup_ratio,
            min_lr_ratio=args.min_lr_ratio,
        )
        stage_metrics.append(
            _train_stage(
                model,
                stage1_examples,
                stage="contextual",
                torch=torch,
                optimizer=stage1_optimizer,
                scheduler=stage1_scheduler,
                trainable_parameters=embedding_parameters + dora_parameters,
                gradient_accumulation=args.gradient_accumulation,
                log_every=args.log_every,
                seed=args.seed,
                first_step_parameter_groups={
                    "embedding": embedding_parameters,
                    "dora": dora_parameters,
                },
                first_step_callback=verify_old_rows_after_first_step,
            )
        )
        validation_loss_after_stage1 = _mean_loss(
            model, validation_examples, torch
        )

    stage2_steps_total = 0
    stage2_embedding_hash_before = None
    stage2_embedding_hash_after = None
    if stage2_examples:
        stage2_embedding_hash_before = _parameter_collection_sha256(
            embedding_parameters, torch
        )
        for parameter in embedding_parameters:
            parameter.requires_grad_(False)
            parameter.grad = None
        stage2_optimizer, stage2_scheduler, stage2_steps_total = _optimizer_scheduler(
            torch,
            [{"params": dora_parameters, "lr": args.dora_learning_rate}],
            example_count=len(stage2_examples),
            gradient_accumulation=args.gradient_accumulation,
            warmup_ratio=args.warmup_ratio,
            min_lr_ratio=args.min_lr_ratio,
        )
        stage_metrics.append(
            _train_stage(
                model,
                stage2_examples,
                stage="general_replay",
                torch=torch,
                optimizer=stage2_optimizer,
                scheduler=stage2_scheduler,
                trainable_parameters=dora_parameters,
                gradient_accumulation=args.gradient_accumulation,
                log_every=args.log_every,
                seed=args.seed,
                first_step_parameter_groups={"dora": dora_parameters},
            )
        )
        stage2_embedding_hash_after = _parameter_collection_sha256(
            embedding_parameters, torch
        )
        if stage2_embedding_hash_after != stage2_embedding_hash_before:
            raise RuntimeError("new-token embeddings changed during DoRA-only replay")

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
    if args.resume_stage1_output:
        phase = "stage2"
    elif args.stop_after_stage1:
        phase = "stage1"
    else:
        phase = "combined"
    observed_min_stage1_contexts = (
        min(stage1_context_counts.values()) if stage1_examples else None
    )
    metrics = {
        "phase": phase,
        "epochs": 1,
        "train_examples": len(stage1_examples) + len(stage2_examples),
        "optimizer_steps": sum(row["optimizer_steps"] for row in stage_metrics),
        "stages": stage_metrics,
        "stage1_optimizer_steps_declared": stage1_steps_total,
        "stage2_optimizer_steps_declared": stage2_steps_total,
        "stage2_embedding_sha256_before": stage2_embedding_hash_before,
        "stage2_embedding_sha256_after": stage2_embedding_hash_after,
        "stage2_embedding_rows_unchanged": (
            stage2_embedding_hash_before == stage2_embedding_hash_after
            if stage2_examples
            else None
        ),
        "validation_examples": len(validation_examples),
        "min_stage1_contexts_per_token": observed_min_stage1_contexts,
        "validation_loss_before": validation_loss_before,
        "validation_loss_after_stage1": validation_loss_after_stage1,
        "validation_loss_after": validation_loss_after,
        "first_step_checks": stage_metrics[0]["first_step_checks"],
        "old_embedding_sha256_before": old_embedding_hash_before,
        "old_embedding_sha256_after": old_embedding_hash_after,
        "old_output_sha256_before": old_output_hash_before,
        "old_output_sha256_after": old_output_hash_after,
        "initial_stage1_manifest_sha256": (
            sha256_file(args.resume_stage1_output / "run_manifest.json")
            if args.resume_stage1_output
            else None
        ),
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
            "phase": phase,
            "epochs": 1,
            "two_stage": args.two_stage,
            "stage1_embedding_and_dora_examples": len(stage1_examples),
            "stage2_dora_only_examples": len(stage2_examples),
            "validation_examples": len(validation_examples),
            "max_stage1_examples": args.max_stage1_examples,
            "max_stage2_examples": args.max_stage2_examples,
            "max_validation_examples": args.max_validation_examples,
            "required_min_stage1_contexts_per_token": (
                args.min_stage1_contexts_per_token
            ),
            "observed_min_stage1_contexts_per_token": observed_min_stage1_contexts,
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
            "stage2_new_embedding_rows_unchanged": (
                stage2_embedding_hash_before == stage2_embedding_hash_after
                if stage2_examples
                else None
            ),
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
            "initial_stage1_output": (
                str(args.resume_stage1_output)
                if args.resume_stage1_output
                else None
            ),
        },
    }
    write_json(args.output / "run_manifest.json", manifest)
    dump_json_stdout({"event": "complete", "output": str(args.output)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
