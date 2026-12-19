from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import math
import os
import platform
import random
import shutil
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
from experiments.contextual_dora.exact_term_inventory import (
    canonical_surfaces,
    is_exact_existing_token,
)
from experiments.contextual_dora.modeling import (
    attention_target_names,
    dump_json_stdout,
    embedding_prefix_sha256,
    expand_bpe_tokenizer,
    git_state,
    initialize_mean_embeddings,
    install_trainable_token_input_alignment,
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
    parser.add_argument("--selected-pairs", type=Path, required=True)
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
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--keep-checkpoints", type=int, default=2)
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        help="Resume an interrupted stage from a periodic training checkpoint.",
    )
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


def host_staged_clip_grad_norm(
    named_parameters: list[tuple[str, Any]],
    max_norm: float,
) -> float:
    """Clip a sharded model without any direct CUDA-to-CUDA scalar copies.

    PyTorch's generic ``clip_grad_norm_`` gathers per-device norms on the first
    parameter device. That is unsafe on the scheduler topology used by this
    experiment, where peer copies have already corrupted tensors. Each local
    norm is therefore copied to the host before aggregation, and the resulting
    Python scalar is applied independently on every parameter's own device.
    """
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    total_norm = 0.0
    nonfinite = []
    gradients = []
    for name, parameter in named_parameters:
        gradient = parameter.grad
        if gradient is None:
            continue
        local_norm = float(gradient.detach().float().norm().cpu())
        if not math.isfinite(local_norm):
            nonfinite.append(name)
        else:
            total_norm = math.hypot(total_norm, local_norm)
        gradients.append(gradient)
    if nonfinite:
        preview = nonfinite[:10]
        raise RuntimeError(f"non-finite gradients before optimizer step: {preview}")
    coefficient = min(1.0, max_norm / (total_norm + 1e-6))
    if coefficient < 1.0:
        for gradient in gradients:
            gradient.mul_(coefficient)
    return total_norm


def _assert_finite_parameters(
    named_parameters: list[tuple[str, Any]],
    *,
    torch: Any,
    context: str,
) -> None:
    checks = {}
    for _name, parameter in named_parameters:
        check = torch.isfinite(parameter.detach()).all()
        key = str(check.device)
        checks[key] = check if key not in checks else torch.logical_and(checks[key], check)
    if all(bool(check.cpu()) for check in checks.values()):
        return
    nonfinite = []
    for name, parameter in named_parameters:
        if not bool(torch.isfinite(parameter.detach()).all().cpu()):
            nonfinite.append(name)
    if nonfinite:
        raise RuntimeError(f"non-finite trainable parameters {context}: {nonfinite[:10]}")


def _assert_finite_optimizer_state(optimizer: Any, *, torch: Any, context: str) -> None:
    states = []
    checks = {}
    for group_index, group in enumerate(optimizer.param_groups):
        for parameter_index, parameter in enumerate(group["params"]):
            for state_name, value in optimizer.state.get(parameter, {}).items():
                if not torch.is_tensor(value):
                    continue
                name = f"{group_index}:{parameter_index}:{state_name}"
                states.append((name, value))
                check = torch.isfinite(value).all()
                key = str(check.device)
                checks[key] = (
                    check if key not in checks else torch.logical_and(checks[key], check)
                )
    if all(bool(check.cpu()) for check in checks.values()):
        return
    nonfinite = [
        name for name, value in states if not bool(torch.isfinite(value).all().cpu())
    ]
    if nonfinite:
        raise RuntimeError(f"non-finite optimizer state {context}: {nonfinite[:10]}")


def selected_token_inventory(
    tokenizer: Any,
    *,
    selected_pairs_path: Path,
    tier_path: Path,
) -> dict[str, Any]:
    """Map all selected canonical surfaces to existing or newly added rows."""
    selected_pairs = list(read_jsonl(selected_pairs_path))
    surfaces = canonical_surfaces(selected_pairs)
    tier_tokens = {str(row["token"]) for row in read_jsonl(tier_path)}
    existing = []
    missing = []
    for row in surfaces:
        token = str(row["token"])
        exact, old_ids = is_exact_existing_token(tokenizer, token)
        if exact:
            existing.append({"token": token, "token_id": int(old_ids[0])})
        else:
            missing.append(token)
    missing_set = set(missing)
    if missing_set != tier_tokens:
        raise ValueError(
            "selected-pair surfaces and tokenizer tier disagree: "
            f"missing_from_tier={len(missing_set - tier_tokens)}, "
            f"extra_in_tier={len(tier_tokens - missing_set)}"
        )
    return {
        "semantic_pairs": len(selected_pairs),
        "canonical_surfaces": len(surfaces),
        "existing": existing,
        "missing_tokens": sorted(missing),
    }


def _checkpoint_step(path: Path) -> int:
    try:
        return int(path.name.removeprefix("step-"))
    except ValueError:
        return -1


def _prune_training_checkpoints(stage_root: Path, retain: int) -> None:
    completed = sorted(
        (path for path in stage_root.glob("step-*") if path.is_dir()),
        key=_checkpoint_step,
    )
    for old in completed[: max(0, len(completed) - retain)]:
        shutil.rmtree(old)


def save_training_checkpoint(
    checkpoint_root: Path,
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    torch: Any,
    state: Mapping[str, Any],
    provenance: Mapping[str, Any],
    keep: int,
) -> Path:
    """Atomically save the adapter, optimizer, scheduler, cursor, and RNG state."""
    optimizer_steps = int(state["optimizer_steps"])
    stage = str(state["stage"])
    stage_root = checkpoint_root / stage
    final = stage_root / f"step-{optimizer_steps:08d}"
    temporary = stage_root / f".step-{optimizer_steps:08d}.tmp"
    if final.exists() or temporary.exists():
        raise RuntimeError(f"checkpoint path already exists: {final}")
    # Preserve one known-good checkpoint while freeing enough room for the next
    # atomic temporary copy. Without this pre-prune, writing the temporary copy can
    # exceed a user quota before the post-rename retention pass gets a chance to run.
    _prune_training_checkpoints(stage_root, max(0, keep - 1))
    temporary.mkdir(parents=True)
    model.save_pretrained(temporary / "adapter", save_embedding_layers=False)
    training_state = {
        **dict(state),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "python_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
    }
    torch.save(training_state, temporary / "training_state.pt")
    write_json(
        temporary / "checkpoint_manifest.json",
        {
            "schema_version": 1,
            **dict(provenance),
            "stage": stage,
            "position": int(state["position"]),
            "optimizer_steps": optimizer_steps,
            "example_count": int(state["example_count"]),
            "gradient_accumulation": int(state["gradient_accumulation"]),
            "seed": int(state["seed"]),
        },
    )
    temporary.rename(final)
    _prune_training_checkpoints(stage_root, keep)
    dump_json_stdout(
        {
            "event": "checkpoint",
            "stage": stage,
            "optimizer_steps": optimizer_steps,
            "examples": int(state["position"]),
            "path": str(final),
        }
    )
    return final


def validate_training_checkpoint(
    checkpoint: Path,
    *,
    model_spec: Mapping[str, Any],
    tier_path: Path,
    selected_pairs_path: Path,
    sft_path: Path,
    training_config: Mapping[str, Any],
) -> dict[str, Any]:
    manifest_path = checkpoint / "checkpoint_manifest.json"
    adapter_config = checkpoint / "adapter" / "adapter_config.json"
    training_state = checkpoint / "training_state.pt"
    if not manifest_path.is_file() or not adapter_config.is_file() or not training_state.is_file():
        raise ValueError(f"incomplete training checkpoint: {checkpoint}")
    manifest = read_json(manifest_path)
    if manifest.get("stage") != "contextual":
        raise ValueError("only contextual stage checkpoints can be resumed")
    expected = {
        "model_id": model_spec["model_id"],
        "revision": model_spec["revision"],
        "tier_sha256": sha256_file(tier_path),
        "selected_pairs_sha256": sha256_file(selected_pairs_path),
        "sft_sha256": sha256_file(sft_path),
    }
    mismatched = [key for key, value in expected.items() if manifest.get(key) != value]
    if manifest.get("training_config") != dict(training_config):
        mismatched.append("training_config")
    if mismatched:
        raise ValueError(f"training checkpoint provenance mismatch: {mismatched}")
    return manifest


def checkpoint_training_config(args: Any) -> dict[str, Any]:
    return {
        "max_length": args.max_length,
        "dora_rank": args.dora_rank,
        "dora_alpha": args.dora_alpha,
        "dora_dropout": args.dora_dropout,
        "dora_learning_rate": args.dora_learning_rate,
        "embedding_learning_rate": args.embedding_learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "min_lr_ratio": args.min_lr_ratio,
    }


def restore_training_checkpoint(
    checkpoint: Path,
    *,
    optimizer: Any,
    scheduler: Any,
    torch: Any,
) -> dict[str, Any]:
    state = torch.load(
        checkpoint / "training_state.pt",
        map_location="cpu",
        weights_only=False,
    )
    optimizer.load_state_dict(state.pop("optimizer"))
    scheduler.load_state_dict(state.pop("scheduler"))
    random.setstate(state.pop("python_rng_state"))
    torch.set_rng_state(state.pop("torch_rng_state"))
    torch.cuda.set_rng_state_all(state.pop("cuda_rng_state_all"))
    return state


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
    trainable_parameters: list[tuple[str, Any]],
    gradient_accumulation: int,
    log_every: int,
    seed: int,
    first_step_parameter_groups: dict[str, list[Any]] | None = None,
    first_step_callback: Any | None = None,
    checkpoint_every: int = 0,
    checkpoint_callback: Any | None = None,
    resume_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not examples:
        raise ValueError(f"training stage {stage} has no examples")
    model.train()
    recent_losses = []
    optimizer_steps = int(resume_state.get("optimizer_steps", 0)) if resume_state else 0
    start_position = int(resume_state.get("position", 0)) if resume_state else 0
    loss_count = int(resume_state.get("loss_count", 0)) if resume_state else 0
    loss_sum = float(resume_state.get("loss_sum", 0.0)) if resume_state else 0.0
    initial_loss = resume_state.get("initial_loss") if resume_state else None
    final_loss = resume_state.get("final_loss") if resume_state else None
    optimizer.zero_grad(set_to_none=True)
    order = list(range(len(examples)))
    random.Random(f"{seed}:{stage}").shuffle(order)
    if not 0 <= start_position < len(order):
        raise ValueError(
            f"invalid resume position {start_position} for {len(order)} {stage} examples"
        )
    first_step_checks = resume_state.get("first_step_checks") if resume_state else None
    accumulated_row_ids = []
    for position in range(start_position + 1, len(order) + 1):
        example_index = order[position - 1]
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
        loss_value = float(loss.detach().cpu())
        recent_losses.append(loss_value)
        loss_count += 1
        loss_sum += loss_value
        initial_loss = loss_value if initial_loss is None else initial_loss
        final_loss = loss_value
        accumulated_row_ids.append(example["id"])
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
        try:
            gradient_norm = host_staged_clip_grad_norm(trainable_parameters, 1.0)
        except RuntimeError:
            dump_json_stdout(
                {
                    "event": "nonfinite_gradient",
                    "stage": stage,
                    "optimizer_steps": optimizer_steps,
                    "examples": position,
                    "accumulated_row_ids": accumulated_row_ids,
                }
            )
            raise
        optimizer.step()
        try:
            _assert_finite_parameters(
                trainable_parameters,
                torch=torch,
                context=f"after {stage} optimizer step {optimizer_steps + 1}",
            )
            _assert_finite_optimizer_state(
                optimizer,
                torch=torch,
                context=f"after {stage} optimizer step {optimizer_steps + 1}",
            )
        except RuntimeError:
            dump_json_stdout(
                {
                    "event": "nonfinite_optimizer_update",
                    "stage": stage,
                    "optimizer_steps": optimizer_steps + 1,
                    "examples": position,
                    "gradient_norm": gradient_norm,
                    "accumulated_row_ids": accumulated_row_ids,
                }
            )
            raise
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_steps += 1
        accumulated_row_ids = []
        if optimizer_steps == 1 and first_step_callback is not None:
            callback_result = first_step_callback()
            if first_step_checks is None:
                first_step_checks = {}
            first_step_checks.update(callback_result)
        if optimizer_steps % log_every == 0:
            recent = recent_losses[-log_every * gradient_accumulation :]
            dump_json_stdout(
                {
                    "event": "train",
                    "stage": stage,
                    "optimizer_steps": optimizer_steps,
                    "examples": position,
                    "recent_mean_loss": sum(recent) / len(recent),
                    "gradient_norm": gradient_norm,
                    "gpu_peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
                }
            )
        if (
            checkpoint_callback is not None
            and checkpoint_every > 0
            and optimizer_steps % checkpoint_every == 0
        ):
            checkpoint_callback(
                {
                    "stage": stage,
                    "position": position,
                    "optimizer_steps": optimizer_steps,
                    "example_count": len(examples),
                    "gradient_accumulation": gradient_accumulation,
                    "seed": seed,
                    "loss_count": loss_count,
                    "loss_sum": loss_sum,
                    "initial_loss": initial_loss,
                    "final_loss": final_loss,
                    "first_step_checks": first_step_checks,
                }
            )
    return {
        "stage": stage,
        "examples": len(examples),
        "optimizer_steps": optimizer_steps,
        "resumed_from_position": start_position,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "mean_loss": loss_sum / loss_count,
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
    selected_pairs_path: Path | None = None,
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
    if selected_pairs_path is not None and manifest.get("data", {}).get(
        "selected_pairs", {}
    ).get("sha256") != sha256_file(selected_pairs_path):
        raise ValueError("stage-1 selected-pair hash does not match")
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
    if args.checkpoint_every < 0:
        raise SystemExit("--checkpoint-every cannot be negative")
    if args.keep_checkpoints < 1:
        raise SystemExit("--keep-checkpoints must be positive")
    if args.min_stage1_contexts_per_token < 1:
        raise SystemExit("--min-stage1-contexts-per-token must be positive")
    if (args.stop_after_stage1 or args.resume_stage1_output) and not args.two_stage:
        raise SystemExit("separate training phases require --two-stage")
    if args.stop_after_stage1 and args.max_stage2_examples is not None:
        raise SystemExit("--stop-after-stage1 cannot set --max-stage2-examples")
    if args.resume_stage1_output and args.max_stage1_examples is not None:
        raise SystemExit("--resume-stage1-output cannot set --max-stage1-examples")
    if args.resume_checkpoint and args.resume_stage1_output:
        raise SystemExit("--resume-checkpoint cannot be combined with --resume-stage1-output")
    if args.resume_checkpoint and not args.stop_after_stage1:
        raise SystemExit("--resume-checkpoint currently requires --stop-after-stage1")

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
    checkpoint_manifest = None
    if args.resume_stage1_output:
        stage1_manifest = validate_stage1_output(
            args.resume_stage1_output,
            model_spec=spec,
            tier_path=args.tier,
            sft_path=args.sft,
            selected_pairs_path=args.selected_pairs,
        )
    if args.resume_checkpoint:
        checkpoint_manifest = validate_training_checkpoint(
            args.resume_checkpoint,
            model_spec=spec,
            tier_path=args.tier,
            selected_pairs_path=args.selected_pairs,
            sft_path=args.sft,
            training_config=checkpoint_training_config(args),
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
    token_inventory = selected_token_inventory(
        tokenizer,
        selected_pairs_path=args.selected_pairs,
        tier_path=args.tier,
    )
    existing_token_ids = sorted(
        {int(row["token_id"]) for row in token_inventory["existing"]}
    )
    bpe_expansion = expand_bpe_tokenizer(
        tokenizer,
        args.tier,
        token_inventory["existing"],
        tokenizers,
        base_vocab_size=base_embedding_rows,
    )
    plan = list(bpe_expansion["initialization_plan"])
    selected_bpe_rows = list(bpe_expansion["selected"])
    expanded_vocab_size = tokenizer_effective_vocab_size(tokenizer)
    required_rows = max(expanded_vocab_size, base_embedding_rows)
    if required_rows != base_embedding_rows:
        model.resize_token_embeddings(required_rows, mean_resizing=False)
    initialization = initialize_mean_embeddings(model, plan, torch)
    verify_mean_embeddings(model, plan, torch)
    verify_tokenizer_reload(
        tokenizer,
        plan,
        args.output / "tokenizer",
        selected=selected_bpe_rows,
    )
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
    selected_token_ids = sorted(
        {int(row["token_id"]) for row in selected_bpe_rows}
    )
    tier_tokens = {
        str(row["token"])
        for row in selected_bpe_rows
        if row["origin"] == "missing"
    }
    if stage1_manifest:
        if int(stage1_manifest.get("new_token_count", -1)) != len(plan):
            raise ValueError("stage-1 new-token count does not match")
        if int(stage1_manifest.get("selected_token_count", -1)) != len(
            selected_token_ids
        ):
            raise ValueError("stage-1 selected-token count does not match")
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
        selected_token_ids,
        tied=bool(initialization["tied"]),
    )
    if args.resume_stage1_output:
        model = peft.PeftModel.from_pretrained(
            model,
            args.resume_stage1_output / "adapter",
            is_trainable=True,
        )
    elif args.resume_checkpoint:
        model = peft.PeftModel.from_pretrained(
            model,
            args.resume_checkpoint / "adapter",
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

    token_input_alignment = install_trainable_token_input_alignment(
        model,
        torch,
        stage_cuda_peer_copies=bool(spec.get("stage_cuda_peer_copies", False)),
    )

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
        selected_id_set = set(selected_token_ids)
        observed_selected_ids = {
            token_id
            for example in stage1_examples
            for token_id in example["input_ids"]
            if token_id in selected_id_set
        }
        missing_selected_ids = sorted(selected_id_set - observed_selected_ids)
        if missing_selected_ids:
            raise RuntimeError(
                f"{len(missing_selected_ids)} selected token IDs do not occur in tokenized "
                "train SFT"
            )

    embedding_named_parameters = []
    dora_named_parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "trainable_tokens" in name:
            embedding_named_parameters.append((name, parameter))
        else:
            dora_named_parameters.append((name, parameter))
    embedding_parameters = [parameter for _, parameter in embedding_named_parameters]
    dora_parameters = [parameter for _, parameter in dora_named_parameters]
    if args.resume_stage1_output:
        for parameter in embedding_parameters:
            parameter.requires_grad_(False)
            parameter.grad = None
    trainable_manifest = trainable_parameter_manifest(
        model,
        require_new_token_embedding=not bool(args.resume_stage1_output),
    )
    write_json(args.output / "trainable_parameters.json", trainable_manifest)
    if checkpoint_manifest:
        validation_loss_before = float(checkpoint_manifest["validation_loss_before"])
    else:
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
        stage1_resume_state = None
        if args.resume_checkpoint:
            expected_checkpoint = {
                "example_count": len(stage1_examples),
                "gradient_accumulation": args.gradient_accumulation,
                "seed": args.seed,
            }
            mismatched_checkpoint = [
                key
                for key, value in expected_checkpoint.items()
                if int(checkpoint_manifest.get(key, -1)) != value
            ]
            if mismatched_checkpoint:
                raise ValueError(
                    f"training checkpoint settings mismatch: {mismatched_checkpoint}"
                )
            stage1_resume_state = restore_training_checkpoint(
                args.resume_checkpoint,
                optimizer=stage1_optimizer,
                scheduler=stage1_scheduler,
                torch=torch,
            )

        checkpoint_provenance = {
            "model_id": spec["model_id"],
            "revision": spec["revision"],
            "tier_sha256": sha256_file(args.tier),
            "selected_pairs_sha256": sha256_file(args.selected_pairs),
            "sft_sha256": sha256_file(args.sft),
            "validation_loss_before": validation_loss_before,
            "git_commit": state["commit"],
            "training_config": checkpoint_training_config(args),
        }

        def save_stage1_checkpoint(checkpoint_state: Mapping[str, Any]) -> None:
            save_training_checkpoint(
                args.output / "checkpoints",
                model=model,
                optimizer=stage1_optimizer,
                scheduler=stage1_scheduler,
                torch=torch,
                state=checkpoint_state,
                provenance=checkpoint_provenance,
                keep=args.keep_checkpoints,
            )

        stage_metrics.append(
            _train_stage(
                model,
                stage1_examples,
                stage="contextual",
                torch=torch,
                optimizer=stage1_optimizer,
                scheduler=stage1_scheduler,
                trainable_parameters=(
                    embedding_named_parameters + dora_named_parameters
                ),
                gradient_accumulation=args.gradient_accumulation,
                log_every=args.log_every,
                seed=args.seed,
                first_step_parameter_groups={
                    "embedding": embedding_parameters,
                    "dora": dora_parameters,
                },
                first_step_callback=verify_old_rows_after_first_step,
                checkpoint_every=args.checkpoint_every,
                checkpoint_callback=save_stage1_checkpoint,
                resume_state=stage1_resume_state,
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
                trainable_parameters=dora_named_parameters,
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
        "method": (
            "contextual translation SFT with selected BPE-merge token embeddings and "
            "q/k/v/o DoRA"
        ),
        "git": state,
        "model": spec,
        "base_vocab_size": base_vocab_size,
        "base_embedding_rows": base_embedding_rows,
        "base_output_rows": base_output_rows,
        "expanded_vocab_size": expanded_vocab_size,
        "new_token_count": len(plan),
        "existing_selected_token_count": len(existing_token_ids),
        "bpe_merge_expansion": {
            key: value
            for key, value in bpe_expansion.items()
            if key not in {"initialization_plan", "selected", "unsupported"}
        },
        "bpe_supported_surface_count": len(selected_bpe_rows),
        "bpe_unsupported_surface_count": len(bpe_expansion["unsupported"]),
        "selected_token_count": len(selected_token_ids),
        "tokenizer_expansion_policy": (
            "preserve the base pre-tokenizer and token IDs; prepend only the BPE "
            "merge paths required to compose selected single-segment surfaces; do "
            "not register selected surfaces as AddedToken entries"
        ),
        "initialization": {"method": "mean of original subtokens", **initialization},
        "trainable_token_indices": trainable_token_indices,
        "trainable_token_input_alignment": token_input_alignment,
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
            "gradient_clip": "host-staged global L2 norm, max 1.0",
            "finite_gradient_and_optimizer_checks": True,
            "checkpoint_every_optimizer_steps": args.checkpoint_every,
            "kept_periodic_checkpoints": args.keep_checkpoints,
        },
        "data": {
            "tier": {"path": str(args.tier), "sha256": sha256_file(args.tier)},
            "selected_pairs": {
                "path": str(args.selected_pairs),
                "sha256": sha256_file(args.selected_pairs),
                "semantic_pairs": token_inventory["semantic_pairs"],
                "canonical_surfaces": token_inventory["canonical_surfaces"],
            },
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
            "finite_gradient_and_optimizer_state": True,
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
            "resumed_checkpoint": (
                str(args.resume_checkpoint) if args.resume_checkpoint else None
            ),
        },
    }
    write_json(args.output / "run_manifest.json", manifest)
    dump_json_stdout({"event": "complete", "output": str(args.output)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
