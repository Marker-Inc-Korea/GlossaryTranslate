from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import read_json, read_jsonl, write_jsonl

ATTENTION_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
)
FORBIDDEN_TARGET_PARTS = (
    "vision",
    "audio",
    "encoder",
    "router",
    "expert",
    "gate",
)


def load_model_spec(path: str | Path, key: str) -> dict[str, Any]:
    payload = read_json(path)
    try:
        spec = dict(payload["models"][key])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"unknown model key {key!r} in {path}") from exc
    revision = str(spec.get("revision") or "")
    if len(revision) != 40 or any(ch not in "0123456789abcdef" for ch in revision):
        raise ValueError(f"model {key!r} must use an immutable 40-character revision")
    if spec.get("auto_class") not in {"causal_lm", "multimodal_lm"}:
        raise ValueError(f"model {key!r} has unsupported auto_class")
    gpu_count = int(spec.get("gpu_count", 1))
    if gpu_count < 1:
        raise ValueError(f"model {key!r} must request at least one GPU")
    device_map = spec.get("device_map", {"": 0})
    if gpu_count == 1 and device_map != {"": 0}:
        raise ValueError(f"single-GPU model {key!r} must use device 0")
    if gpu_count > 1 and device_map not in {"auto", "balanced", "balanced_low_0"}:
        raise ValueError(f"multi-GPU model {key!r} needs an Accelerate device map")
    spec["gpu_count"] = gpu_count
    spec["device_map"] = device_map
    spec["key"] = key
    return spec


def require_slurm_cuda(torch: Any) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("GPU execution is allowed only inside a Slurm allocation")
    if not os.getenv("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Slurm did not expose an allocated GPU")


def git_state(root: Path) -> dict[str, Any]:
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    tracked_status = subprocess.check_output(
        ["git", "status", "--short", "--untracked-files=no"], cwd=root, text=True
    ).strip()
    return {"commit": commit, "tracked_tree_dirty": bool(tracked_status)}


def install_cuda_peer_staging(torch: Any) -> None:
    """Stage cross-GPU Accelerate transfers through host memory.

    The current RTX PRO 6000 node advertises CUDA peer access, but direct peer copies
    return corrupted tensors. Accelerate resolves ``send_to_device`` from both its
    hooks and operations modules, so both references must use the same recursive
    wrapper.
    """
    import accelerate.hooks as accelerate_hooks
    import accelerate.utils.operations as accelerate_operations

    if getattr(accelerate_operations.send_to_device, "_glossaryrag_peer_staging", False):
        accelerate_hooks.send_to_device = accelerate_operations.send_to_device
        return

    original = accelerate_operations.send_to_device

    def staged_send_to_device(tensor, device, non_blocking=False, skip_keys=None):
        if torch.is_tensor(tensor):
            if isinstance(device, int):
                target = torch.device(f"cuda:{device}")
            else:
                try:
                    target = torch.device(device)
                except (TypeError, RuntimeError):
                    target = None
            source = tensor.device
            if (
                target is not None
                and source.type == "cuda"
                and target.type == "cuda"
                and source.index != target.index
            ):
                return tensor.to("cpu", non_blocking=False).to(target, non_blocking=False)
        return original(
            tensor,
            device,
            non_blocking=non_blocking,
            skip_keys=skip_keys,
        )

    staged_send_to_device._glossaryrag_peer_staging = True
    accelerate_operations.send_to_device = staged_send_to_device
    accelerate_hooks.send_to_device = staged_send_to_device


def install_cuda_peer_staged_loss(model: Any, torch: Any) -> None:
    """Stage labels through host memory before a cross-GPU causal-LM loss.

    Accelerate's device-map hooks use :func:`install_cuda_peer_staging`, but the
    Transformers causal-LM loss moves labels to the logits device with a direct
    ``Tensor.to`` call.  On a topology where peer copies are unreliable, that
    transfer can corrupt token IDs before cross entropy sees them.
    """
    original_loss = model.loss_function

    def staged_loss(logits, labels, vocab_size, **kwargs):
        if (
            torch.is_tensor(logits)
            and torch.is_tensor(labels)
            and logits.device.type == "cuda"
            and labels.device.type == "cuda"
            and logits.device != labels.device
        ):
            labels = labels.to("cpu", non_blocking=False).to(
                logits.device, non_blocking=False
            )
        shift_labels = kwargs.get("shift_labels")
        if (
            torch.is_tensor(logits)
            and torch.is_tensor(shift_labels)
            and logits.device.type == "cuda"
            and shift_labels.device.type == "cuda"
            and logits.device != shift_labels.device
        ):
            kwargs["shift_labels"] = shift_labels.to(
                "cpu", non_blocking=False
            ).to(logits.device, non_blocking=False)
        return original_loss(
            logits=logits,
            labels=labels,
            vocab_size=vocab_size,
            **kwargs,
        )

    model.loss_function = staged_loss


def load_model_and_tokenizer(
    spec: Mapping[str, Any],
    *,
    torch: Any,
    transformers: Any,
    cache_dir: Path | None,
) -> tuple[Any, Any]:
    gpu_count = int(spec.get("gpu_count", 1))
    visible_gpus = int(torch.cuda.device_count())
    if visible_gpus != gpu_count:
        raise RuntimeError(
            f"model requires exactly {gpu_count} visible GPU(s), found {visible_gpus}"
        )
    cache = str(cache_dir) if cache_dir else None
    tokenizer_kwargs = {
        "revision": spec["revision"],
        "cache_dir": cache,
        "use_fast": True,
        "trust_remote_code": bool(spec.get("tokenizer_trust_remote_code", False)),
    }
    if spec.get("tokenizer_subfolder"):
        tokenizer_kwargs["subfolder"] = str(spec["tokenizer_subfolder"])
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        spec["model_id"],
        **tokenizer_kwargs,
    )
    if gpu_count > 1 and bool(spec.get("stage_cuda_peer_copies", False)):
        install_cuda_peer_staging(torch)
    kwargs = {
        "revision": spec["revision"],
        "cache_dir": cache,
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "device_map": spec.get("device_map", {"": 0}),
        "attn_implementation": "sdpa",
        "use_kernels": bool(spec.get("use_kernels", False)),
    }
    if gpu_count > 1:
        kwargs["max_memory"] = {
            index: "88GiB" for index in range(gpu_count)
        }
    if spec["auto_class"] == "causal_lm":
        model_class = transformers.AutoModelForCausalLM
    else:
        model_class = transformers.AutoModelForMultimodalLM
    model = model_class.from_pretrained(spec["model_id"], **kwargs)
    if gpu_count > 1 and bool(spec.get("stage_cuda_peer_copies", False)):
        install_cuda_peer_staged_loss(model, torch)
    resolved = str(getattr(model.config, "_commit_hash", "") or "")
    if resolved and resolved != spec["revision"]:
        raise RuntimeError(
            f"resolved model revision {resolved!r} differs from configured {spec['revision']!r}"
        )
    return model, tokenizer


def attention_target_names(model: Any) -> list[str]:
    named_modules = list(model.named_modules())
    modules = dict(named_modules)
    targets = []
    for name, _module in named_modules:
        lowered = name.casefold()
        if not name.endswith(ATTENTION_SUFFIXES):
            continue
        if any(part in lowered for part in FORBIDDEN_TARGET_PARTS):
            continue
        targets.append(name)
    targets.sort()
    if not targets:
        raise ValueError("no language-model self-attention q/k/v/o modules matched")
    suffix_counts = Counter(
        next(suffix for suffix in ATTENTION_SUFFIXES if name.endswith(suffix))
        for name in targets
    )
    target_parents = {
        suffix: {
            name.rsplit(".", 1)[0]
            for name in targets
            if name.endswith(suffix)
        }
        for suffix in ATTENTION_SUFFIXES
    }
    q_parents = target_parents["self_attn.q_proj"]
    k_parents = target_parents["self_attn.k_proj"]
    v_parents = target_parents["self_attn.v_proj"]
    o_parents = target_parents["self_attn.o_proj"]
    balanced = q_parents == k_parents == v_parents == o_parents
    missing_v_parents = q_parents - v_parents
    gemma_key_value_tying = (
        q_parents == k_parents == o_parents
        and v_parents < q_parents
        and all(
            getattr(modules.get(parent), "use_alternative_attention", False)
            and getattr(modules.get(parent), "v_proj", object()) is None
            for parent in missing_v_parents
        )
    )
    if not balanced and not gemma_key_value_tying:
        raise ValueError(f"unbalanced q/k/v/o target counts: {dict(suffix_counts)}")
    return targets


def trainable_token_modules(model: Any, *, tied: bool) -> list[str] | dict[str, list[int]]:
    """Resolve embedding module names; token IDs are attached by the caller."""
    input_module = model.get_input_embeddings()
    output_module = model.get_output_embeddings()
    names_by_identity = {id(module): name for name, module in model.named_modules()}
    input_name = names_by_identity.get(id(input_module))
    output_name = names_by_identity.get(id(output_module)) if output_module is not None else None
    if not input_name:
        raise ValueError("could not resolve the input embedding module name")
    if tied:
        return [input_name]
    if not output_name:
        raise ValueError("could not resolve the untied output embedding module name")
    if output_name == input_name:
        raise ValueError("model reports untied weights but input/output modules are identical")
    return {input_name: [], output_name: []}


def token_training_config(model: Any, new_ids: list[int], *, tied: bool) -> Any:
    modules = trainable_token_modules(model, tied=tied)
    if isinstance(modules, list):
        return new_ids
    return {name: list(new_ids) for name in modules}


def _added_token(tokenizers: Any, token: str) -> Any:
    single_word = bool(
        token
        and token[0].isascii()
        and token[-1].isascii()
        and token[0].isalnum()
        and token[-1].isalnum()
    )
    return tokenizers.AddedToken(
        token,
        single_word=single_word,
        lstrip=False,
        rstrip=False,
        normalized=False,
    )


def register_existing_tokens(
    tokenizer: Any,
    existing: Iterable[Mapping[str, Any]],
    tokenizers: Any,
) -> dict[str, int]:
    """Make selected existing rows atomic in context without adding model rows."""
    rows = [dict(row) for row in existing]
    vocabulary = tokenizer.get_vocab()
    registerable = [
        row
        for row in rows
        if vocabulary.get(str(row["token"])) == int(row["token_id"])
    ]
    before = tokenizer_effective_vocab_size(tokenizer)
    requested = [_added_token(tokenizers, str(row["token"])) for row in registerable]
    newly_registered = int(tokenizer.add_tokens(requested)) if requested else 0
    after = tokenizer_effective_vocab_size(tokenizer)
    if after != before:
        raise ValueError("registering existing tokens changed the vocabulary size")
    added_vocab = tokenizer.get_added_vocab()
    for row in registerable:
        token = str(row["token"])
        expected_id = int(row["token_id"])
        actual_id = int(tokenizer.convert_tokens_to_ids(token))
        encoded = [
            int(value)
            for value in tokenizer.encode(token, add_special_tokens=False)
        ]
        if actual_id != expected_id or encoded != [expected_id]:
            raise ValueError(
                f"existing token registration changed token ID {expected_id}"
            )
        if int(added_vocab.get(token, -1)) != expected_id:
            raise ValueError(
                f"existing token ID {expected_id} was not registered atomically"
            )
    return {
        "selected_existing_tokens": len(rows),
        "atomically_registered_tokens": len(registerable),
        "unchanged_base_tokenization_tokens": len(rows) - len(registerable),
        "newly_registered_tokens": newly_registered,
        "vocabulary_rows_before": before,
        "vocabulary_rows_after": after,
    }


def tokenizer_effective_vocab_size(tokenizer: Any) -> int:
    """Include added-token IDs even when a custom tokenizer keeps ``len`` fixed."""
    token_ids = [int(value) for value in tokenizer.get_vocab().values()]
    token_ids.extend(int(value) for value in tokenizer.get_added_vocab().values())
    if not token_ids:
        raise ValueError("tokenizer vocabulary is empty")
    return max(token_ids) + 1


def _fill_reserved_token_ids(
    tokenizer: Any,
    *,
    target_size: int,
    tokenizers: Any,
) -> None:
    current_size = tokenizer_effective_vocab_size(tokenizer)
    if current_size > target_size:
        raise ValueError(
            f"tokenizer has {current_size} IDs but the model has only {target_size} rows"
        )
    if current_size == target_size:
        return
    placeholders = [
        tokenizers.AddedToken(
            f"<|reserved_token_{token_id}|>",
            single_word=False,
            lstrip=False,
            rstrip=False,
            normalized=False,
            special=True,
        )
        for token_id in range(current_size, target_size)
    ]
    added = tokenizer.add_tokens(placeholders, special_tokens=True)
    if added != len(placeholders):
        raise ValueError(
            f"requested {len(placeholders)} reserved IDs but added {added}"
        )
    for expected_id, placeholder in zip(
        range(current_size, target_size), placeholders, strict=True
    ):
        actual_id = int(tokenizer.convert_tokens_to_ids(str(placeholder)))
        if actual_id != expected_id:
            raise ValueError(
                f"reserved tokenizer ID mismatch: expected {expected_id}, got {actual_id}"
            )


def expand_tokenizer(
    tokenizer: Any,
    tier_path: Path,
    tokenizers: Any,
    *,
    base_vocab_size: int | None = None,
) -> list[dict[str, Any]]:
    rows = list(read_jsonl(tier_path))
    if not rows:
        raise ValueError("tokenizer expansion tier must not be empty")
    tokens = [str(row["token"]) for row in rows]
    if len(tokens) != len(set(tokens)):
        raise ValueError("tokenizer expansion tier contains duplicate tokens")
    if base_vocab_size is not None:
        _fill_reserved_token_ids(
            tokenizer,
            target_size=base_vocab_size,
            tokenizers=tokenizers,
        )
    requested = [_added_token(tokenizers, token) for token in tokens]
    base_vocab_size = tokenizer_effective_vocab_size(tokenizer)
    added_count = tokenizer.add_tokens(requested)
    if added_count != len(rows):
        raise ValueError(f"requested {len(rows)} tokens but tokenizer added {added_count}")
    plan = []
    for row in rows:
        token = str(row["token"])
        token_id = int(tokenizer.convert_tokens_to_ids(token))
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if token_id < base_vocab_size or encoded != [token_id]:
            raise ValueError(f"tokenizer round-trip failed for candidate hash {hash_token(token)}")
        sentence_ids = tokenizer.encode(f"Prefix ({token}), suffix.", add_special_tokens=False)
        if token_id not in sentence_ids:
            raise ValueError(
                f"added token does not match in sentence context: {hash_token(token)}"
            )
        single_word = bool(
            token
            and token[0].isascii()
            and token[-1].isascii()
            and token[0].isalnum()
            and token[-1].isalnum()
        )
        if single_word:
            internal_ids = tokenizer.encode(f"x{token}y", add_special_tokens=False)
            if token_id in internal_ids:
                raise ValueError(
                    f"ASCII token overmatched inside a larger word: {hash_token(token)}"
                )
        plan.append(
            {
                "token": token,
                "new_id": token_id,
                "old_subtoken_ids": [int(value) for value in row["old_subtoken_ids"]],
                "old_subtoken_count": int(row["old_subtoken_count"]),
                "added_token": {
                    "single_word": single_word,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                },
            }
        )
    plan.sort(key=lambda row: row["new_id"])
    expected_ids = list(range(base_vocab_size, base_vocab_size + len(plan)))
    if [row["new_id"] for row in plan] != expected_ids:
        raise ValueError("new token IDs are not contiguous after the original vocabulary")
    return plan


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]


def initialize_mean_embeddings(model: Any, plan: Iterable[Mapping[str, Any]], torch: Any) -> dict:
    plan_rows = list(plan)
    input_weight = model.get_input_embeddings().weight
    output_module = model.get_output_embeddings()
    if output_module is None:
        raise ValueError("model has no output embedding module")
    output_weight = output_module.weight
    tied = input_weight.data_ptr() == output_weight.data_ptr()
    maximum_old_id = max(
        int(value) for row in plan_rows for value in row["old_subtoken_ids"]
    )
    maximum_new_id = max(int(row["new_id"]) for row in plan_rows)
    for name, weight in (("input", input_weight), ("output", output_weight)):
        if maximum_old_id >= int(weight.shape[0]):
            raise ValueError(
                f"{name} embedding has {weight.shape[0]} rows but initialization "
                f"references old token ID {maximum_old_id}"
            )
        if maximum_new_id >= int(weight.shape[0]):
            raise ValueError(
                f"{name} embedding has {weight.shape[0]} rows but initialization "
                f"writes new token ID {maximum_new_id}"
            )
    with torch.no_grad():
        for row in plan_rows:
            new_id = int(row["new_id"])
            old_subtoken_ids = [int(value) for value in row["old_subtoken_ids"]]
            old_ids = torch.tensor(
                old_subtoken_ids,
                device=input_weight.device,
            )
            input_weight[new_id].copy_(input_weight.index_select(0, old_ids).mean(dim=0))
            if not tied:
                # Construct indices on the destination device. A direct GPU-to-GPU
                # tensor copy is not reliable on every scheduler-assigned topology.
                output_ids = torch.tensor(
                    old_subtoken_ids,
                    device=output_weight.device,
                )
                output_weight[new_id].copy_(
                    output_weight.index_select(0, output_ids).mean(dim=0)
                )
    return {
        "tied": tied,
        "input_rows": int(input_weight.shape[0]),
        "output_rows": int(output_weight.shape[0]),
    }


def verify_mean_embeddings(
    model: Any,
    plan: Iterable[Mapping[str, Any]],
    torch: Any,
    *,
    atol: float = 1e-5,
) -> None:
    input_weight = model.get_input_embeddings().weight
    output_weight = model.get_output_embeddings().weight
    tied = input_weight.data_ptr() == output_weight.data_ptr()
    with torch.no_grad():
        for row in plan:
            new_id = int(row["new_id"])
            old_subtoken_ids = [int(value) for value in row["old_subtoken_ids"]]
            old_ids = torch.tensor(old_subtoken_ids, device=input_weight.device)
            expected_input = input_weight.index_select(0, old_ids).mean(dim=0)
            if not torch.allclose(input_weight[new_id], expected_input, atol=atol, rtol=0):
                raise ValueError(f"input mean initialization failed at token ID {new_id}")
            if not tied:
                output_ids = torch.tensor(
                    old_subtoken_ids,
                    device=output_weight.device,
                )
                expected_output = output_weight.index_select(0, output_ids).mean(dim=0)
                if not torch.allclose(
                    output_weight[new_id], expected_output, atol=atol, rtol=0
                ):
                    raise ValueError(f"output mean initialization failed at token ID {new_id}")


def embedding_prefix_sha256(weight: Any, rows: int, *, chunk_rows: int = 4096) -> str:
    """Hash every pre-existing row without retaining a second full embedding matrix."""
    import torch

    digest = hashlib.sha256()
    for start in range(0, rows, chunk_rows):
        chunk = weight[start : min(start + chunk_rows, rows)]
        payload = (
            chunk.detach().cpu().contiguous().view(torch.uint8).view(-1).numpy().tobytes()
        )
        digest.update(payload)
    return digest.hexdigest()


def trainable_parameter_manifest(
    model: Any,
    *,
    require_new_token_embedding: bool = True,
) -> dict[str, Any]:
    rows = []
    unexpected = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        kind = None
        if "trainable_tokens" in name:
            kind = "selected_token_embedding"
        elif any(marker in name for marker in ("lora_A", "lora_B", "lora_magnitude_vector")):
            kind = "attention_dora"
        else:
            unexpected.append(name)
            kind = "unexpected"
        lowered = name.casefold()
        if any(part in lowered for part in ("router", "expert", "gate")):
            unexpected.append(name)
        rows.append(
            {
                "name": name,
                "shape": list(parameter.shape),
                "parameters": int(parameter.numel()),
                "kind": kind,
            }
        )
    if unexpected:
        raise ValueError(f"unexpected trainable parameters: {sorted(set(unexpected))[:10]}")
    kinds = Counter(row["kind"] for row in rows)
    if not kinds["attention_dora"] or (
        require_new_token_embedding and not kinds["selected_token_embedding"]
    ):
        raise ValueError(f"incomplete trainable parameter scope: {dict(kinds)}")
    return {
        "parameters": rows,
        "counts_by_kind": dict(kinds),
        "total": sum(row["parameters"] for row in rows),
    }


def verify_tokenizer_reload(
    tokenizer: Any,
    plan: list[dict[str, Any]],
    output: Path,
    *,
    existing: Iterable[Mapping[str, Any]] = (),
) -> None:
    from transformers import AutoTokenizer

    tokenizer.save_pretrained(output)
    reloaded = AutoTokenizer.from_pretrained(
        output,
        use_fast=True,
        trust_remote_code=True,
    )
    for row in plan:
        token = str(row["token"])
        expected = int(row["new_id"])
        if reloaded.encode(token, add_special_tokens=False) != [expected]:
            raise ValueError(f"saved tokenizer round-trip failed for token ID {expected}")
    reloaded_added_vocab = reloaded.get_added_vocab()
    for row in existing:
        token = str(row["token"])
        expected = int(row["token_id"])
        if reloaded.encode(token, add_special_tokens=False) != [expected]:
            raise ValueError(
                f"saved existing-token registration failed for token ID {expected}"
            )
        if token in reloaded_added_vocab and int(reloaded_added_vocab[token]) != expected:
            raise ValueError(
                f"saved tokenizer changed existing token registration {expected}"
            )


def write_initialization_plan(path: Path, plan: Iterable[Mapping[str, Any]]) -> None:
    write_jsonl(path, plan)


def dump_json_stdout(payload: Mapping[str, Any]) -> None:
    print(json.dumps(dict(payload), ensure_ascii=False), flush=True)
