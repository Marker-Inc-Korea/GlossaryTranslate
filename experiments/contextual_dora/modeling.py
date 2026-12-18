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


def install_trainable_token_input_alignment(
    model: Any,
    torch: Any,
    *,
    stage_cuda_peer_copies: bool,
) -> dict[str, Any]:
    """Align PEFT trainable-token wrapper inputs with their base-layer device.

    PEFT installs trainable-token wrappers after Accelerate has dispatched the base
    model. The wrapper calls ``torch.nn.functional.linear`` directly for an untied
    output head, bypassing the base layer's Accelerate input-alignment hook. On a
    sharded model this can leave the final hidden state and output weight on different
    GPUs. Install a pre-hook on every trainable-token wrapper and preserve this
    project's host-staged CUDA-copy policy when the devices differ.
    """

    installed = []
    existing = []

    def align_input(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
        if not args or not torch.is_tensor(args[0]):
            return args, kwargs
        value = args[0]
        weight = module.token_adapter.base_layer.weight
        target = weight.device
        if value.device == target:
            return args, kwargs
        if (
            stage_cuda_peer_copies
            and value.device.type == "cuda"
            and target.type == "cuda"
        ):
            value = value.to("cpu", non_blocking=False).to(
                target, non_blocking=False
            )
        else:
            value = value.to(target)
        return (value, *args[1:]), kwargs

    for name, module in model.named_modules():
        token_adapter = getattr(module, "token_adapter", None)
        base_layer = getattr(token_adapter, "base_layer", None)
        weight = getattr(base_layer, "weight", None)
        if not torch.is_tensor(weight):
            continue
        if getattr(module, "_glossaryrag_token_input_alignment", None) is not None:
            existing.append(name)
            continue
        handle = module.register_forward_pre_hook(align_input, with_kwargs=True)
        module._glossaryrag_token_input_alignment = handle
        installed.append(name)
    if not installed and not existing:
        raise RuntimeError("PEFT trainable-token wrappers were not found")
    return {
        "installed": installed,
        "already_installed": existing,
        "host_staged_cuda_copies": bool(stage_cuda_peer_copies),
    }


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


def extend_bpe_model_payload(
    payload: Mapping[str, Any],
    candidates: Iterable[Mapping[str, Any]],
    *,
    first_new_id: int,
) -> dict[str, Any]:
    """Prepend deterministic BPE merge paths without using ``AddedToken``.

    ``candidates`` must contain the primitive BPE symbols and their base IDs.  The
    helper is deliberately independent from the optional ``tokenizers`` package so
    its ID preservation and merge ordering can be covered by the local unit suite.
    """
    updated = json.loads(json.dumps(dict(payload), ensure_ascii=False))
    model = updated.get("model") or {}
    if model.get("type") != "BPE":
        raise ValueError("BPE merge expansion requires a BPE tokenizer model")
    vocabulary = model.get("vocab")
    merges = model.get("merges")
    if not isinstance(vocabulary, dict) or not isinstance(merges, list):
        raise ValueError("BPE tokenizer JSON is missing vocab or merges")

    old_merges = [tuple(str(part) for part in row) for row in merges]
    old_merge_set = set(old_merges)
    if any(len(row) != 2 for row in old_merges):
        raise ValueError("BPE merge entries must contain exactly two symbols")
    required_merges: list[tuple[str, str]] = []
    required_seen: set[tuple[str, str]] = set()
    new_rows: dict[str, dict[str, Any]] = {}
    selected: list[dict[str, Any]] = []
    next_id = max(
        int(first_new_id),
        max((int(value) for value in vocabulary.values()), default=-1) + 1,
    )

    ordered_candidates = sorted(
        (dict(row) for row in candidates),
        key=lambda row: (str(row["token_hash"]), str(row["origin"])),
    )
    states: list[list[tuple[str, tuple[int, ...]]]] = []
    for candidate in ordered_candidates:
        pieces = [str(value) for value in candidate["primitive_tokens"]]
        piece_ids = [int(value) for value in candidate["primitive_ids"]]
        if not pieces or len(pieces) != len(piece_ids):
            raise ValueError("BPE candidate needs aligned primitive tokens and IDs")
        if any(piece not in vocabulary for piece in pieces):
            raise ValueError("BPE candidate references a primitive outside the vocabulary")
        if any(
            int(vocabulary[piece]) != piece_id
            for piece, piece_id in zip(pieces, piece_ids, strict=True)
        ):
            raise ValueError("BPE primitive token ID changed before extension")
        states.append(
            [
                (piece, (piece_id,))
                for piece, piece_id in zip(pieces, piece_ids, strict=True)
            ]
        )

    old_merge_rank = {pair: rank for rank, pair in enumerate(old_merges)}
    while any(len(state) > 1 for state in states):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for state in states:
            pair_counts.update(
                (state[index][0], state[index + 1][0])
                for index in range(len(state) - 1)
            )
        if not pair_counts:
            raise ValueError("BPE candidate states could not be merged to one token")
        pair = min(
            pair_counts,
            key=lambda value: (
                -pair_counts[value],
                old_merge_rank.get(value, len(old_merges)),
                value,
            ),
        )
        merged_token = pair[0] + pair[1]
        merged_leaf_ids: tuple[int, ...] | None = None
        next_states = []
        for state in states:
            merged_state = []
            index = 0
            while index < len(state):
                if (
                    index + 1 < len(state)
                    and (state[index][0], state[index + 1][0]) == pair
                ):
                    leaf_ids = state[index][1] + state[index + 1][1]
                    merged_leaf_ids = merged_leaf_ids or leaf_ids
                    merged_state.append((merged_token, leaf_ids))
                    index += 2
                else:
                    merged_state.append(state[index])
                    index += 1
            next_states.append(merged_state)
        states = next_states
        if merged_token not in vocabulary:
            if merged_leaf_ids is None:
                raise AssertionError("chosen BPE pair did not occur in candidate states")
            vocabulary[merged_token] = next_id
            new_rows[merged_token] = {
                "token": merged_token,
                "model_token": merged_token,
                "new_id": next_id,
                "old_subtoken_ids": list(merged_leaf_ids),
                "old_subtoken_count": len(merged_leaf_ids),
                "kind": "bpe_intermediate",
                "selected_surface_hashes": [],
            }
            next_id += 1
        if pair not in required_seen:
            required_merges.append(pair)
            required_seen.add(pair)

    for candidate, state in zip(ordered_candidates, states, strict=True):
        if len(state) != 1:
            raise AssertionError("BPE extension left a selected surface fragmented")
        final_token = state[0][0]
        final_id = int(vocabulary[final_token])
        expected_id = candidate.get("expected_id")
        if expected_id is not None and final_id != int(expected_id):
            raise ValueError(
                f"BPE extension changed existing token ID {int(expected_id)}"
            )
        if final_token in new_rows:
            final_row = new_rows[final_token]
            final_row["old_subtoken_ids"] = [
                int(value) for value in candidate["old_subtoken_ids"]
            ]
            final_row["old_subtoken_count"] = len(final_row["old_subtoken_ids"])
            final_row["kind"] = "selected_bpe_token"
            hashes = final_row["selected_surface_hashes"]
            if str(candidate["token_hash"]) not in hashes:
                hashes.append(str(candidate["token_hash"]))
        selected.append(
            {
                "token": str(candidate["token"]),
                "token_hash": str(candidate["token_hash"]),
                "origin": str(candidate["origin"]),
                "model_token": final_token,
                "token_id": final_id,
                "new_vocabulary_row": final_token in new_rows,
            }
        )

    required_set = set(required_merges)
    model["merges"] = [list(row) for row in required_merges] + [
        list(row) for row in old_merges if row not in required_set
    ]
    initialization_plan = sorted(
        new_rows.values(), key=lambda row: int(row["new_id"])
    )
    expected_new_ids = list(range(int(first_new_id), next_id))
    actual_new_ids = [int(row["new_id"]) for row in initialization_plan]
    if actual_new_ids != expected_new_ids:
        raise ValueError("new BPE vocabulary IDs are not contiguous")
    return {
        "payload": updated,
        "initialization_plan": initialization_plan,
        "selected": selected,
        "required_merge_count": len(required_merges),
        "promoted_existing_merge_count": sum(
            merge in old_merge_set for merge in required_merges
        ),
        "new_vocabulary_rows": len(initialization_plan),
    }


def expand_bpe_tokenizer(
    tokenizer: Any,
    tier_path: Path,
    existing: Iterable[Mapping[str, Any]],
    tokenizers: Any,
    *,
    base_vocab_size: int | None = None,
) -> dict[str, Any]:
    """Extend a fast BPE tokenizer through merge paths, never AddedToken matching."""
    tier_rows = list(read_jsonl(tier_path))
    if not tier_rows:
        raise ValueError("tokenizer expansion tier must not be empty")
    tier_tokens = [str(row["token"]) for row in tier_rows]
    if len(tier_tokens) != len(set(tier_tokens)):
        raise ValueError("tokenizer expansion tier contains duplicate tokens")
    existing_rows = [dict(row) for row in existing]
    existing_tokens = [str(row["token"]) for row in existing_rows]
    if set(existing_tokens) & set(tier_tokens):
        raise ValueError("existing and missing BPE token inventories overlap")
    if base_vocab_size is not None:
        _fill_reserved_token_ids(
            tokenizer,
            target_size=base_vocab_size,
            tokenizers=tokenizers,
        )

    before_effective = tokenizer_effective_vocab_size(tokenizer)
    added_vocab_before = dict(tokenizer.get_added_vocab())
    backend = tokenizer.backend_tokenizer
    payload = json.loads(backend.to_str())
    model_payload = payload.get("model") or {}
    if model_payload.get("type") != "BPE":
        raise ValueError("tokenizer backend is not BPE")
    materialized_added_tokens = 0
    model_vocabulary = model_payload.get("vocab") or {}
    for content, token_id in added_vocab_before.items():
        if content in model_vocabulary:
            if int(model_vocabulary[content]) != int(token_id):
                raise ValueError("AddedToken ID conflicts with the BPE vocabulary")
            continue
        if int(token_id) >= before_effective:
            raise ValueError("AddedToken ID falls outside the preserved base rows")
        model_vocabulary[content] = int(token_id)
        materialized_added_tokens += 1
    primitive_payload = json.loads(json.dumps(payload, ensure_ascii=False))
    primitive_payload["model"]["merges"] = []
    primitive_payload["model"]["ignore_merges"] = False
    primitive_backend = tokenizers.Tokenizer.from_str(
        json.dumps(primitive_payload, ensure_ascii=False)
    )
    base_vocabulary = {
        str(key): int(value) for key, value in model_payload["vocab"].items()
    }

    candidate_inputs = [
        {
            "token": str(row["token"]),
            "origin": "existing",
            "expected_id": int(row["token_id"]),
            "old_subtoken_ids": [int(row["token_id"])],
        }
        for row in existing_rows
    ] + [
        {
            "token": str(row["token"]),
            "origin": "missing",
            "expected_id": None,
            "old_subtoken_ids": [int(value) for value in row["old_subtoken_ids"]],
        }
        for row in tier_rows
    ]
    candidates = []
    unsupported = []
    for candidate in candidate_inputs:
        surface = str(candidate["token"])
        normalized = (
            backend.normalizer.normalize_str(surface)
            if backend.normalizer is not None
            else surface
        )
        pretokenized = (
            backend.pre_tokenizer.pre_tokenize_str(normalized)
            if backend.pre_tokenizer is not None
            else [(normalized, (0, len(surface)))]
        )
        token_hash = hash_token(surface)
        if len(pretokenized) != 1:
            unsupported.append(
                {
                    "token": surface,
                    "token_hash": token_hash,
                    "origin": candidate["origin"],
                    "reason": "crosses_pre_tokenizer_segments",
                    "pre_tokenizer_segments": len(pretokenized),
                }
            )
            continue
        primitive = primitive_backend.encode(surface, add_special_tokens=False)
        primitive_tokens = [str(value) for value in primitive.tokens]
        primitive_ids = [int(value) for value in primitive.ids]
        if not primitive_tokens or any(value not in base_vocabulary for value in primitive_tokens):
            unsupported.append(
                {
                    "token": surface,
                    "token_hash": token_hash,
                    "origin": candidate["origin"],
                    "reason": "missing_primitive_bpe_symbol",
                    "pre_tokenizer_segments": 1,
                }
            )
            continue
        model_token = "".join(primitive_tokens)
        if model_token != str(pretokenized[0][0]):
            unsupported.append(
                {
                    "token": surface,
                    "token_hash": token_hash,
                    "origin": candidate["origin"],
                    "reason": "primitive_symbol_concatenation_mismatch",
                    "pre_tokenizer_segments": 1,
                }
            )
            continue
        expected_id = candidate["expected_id"]
        if expected_id is not None:
            expected_model_token = str(tokenizer.convert_ids_to_tokens(expected_id))
            if expected_model_token != model_token:
                unsupported.append(
                    {
                        "token": surface,
                        "token_hash": token_hash,
                        "origin": candidate["origin"],
                        "reason": "existing_model_token_mismatch",
                        "pre_tokenizer_segments": 1,
                    }
                )
                continue
        candidates.append(
            {
                **candidate,
                "token_hash": token_hash,
                "primitive_tokens": primitive_tokens,
                "primitive_ids": primitive_ids,
            }
        )

    extension = extend_bpe_model_payload(
        payload,
        candidates,
        first_new_id=before_effective,
    )
    tokenizer._tokenizer = tokenizers.Tokenizer.from_str(
        json.dumps(extension["payload"], ensure_ascii=False)
    )
    if tokenizer.get_added_vocab() != added_vocab_before:
        raise ValueError("BPE merge expansion changed the AddedToken inventory")
    context_variant_count = 0
    for row in extension["selected"]:
        expected = int(row["token_id"])
        encoded = [
            int(value)
            for value in tokenizer.encode(str(row["token"]), add_special_tokens=False)
        ]
        if encoded != [expected]:
            raise ValueError(
                f"BPE standalone round-trip failed for candidate hash {row['token_hash']}"
            )
        context_text = f"Prefix {row['token']} suffix."
        start = len("Prefix ")
        end = start + len(str(row["token"]))
        context_encoding = tokenizer(
            context_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        context_ids = [int(value) for value in context_encoding["input_ids"]]
        offsets = [(int(left), int(right)) for left, right in context_encoding["offset_mapping"]]
        overlaps = [
            index
            for index, (left, right) in enumerate(offsets)
            if right > start and left < end
        ]
        context_token_id = expected
        if expected not in context_ids:
            if len(overlaps) == 1:
                overlap = overlaps[0]
                left, right = offsets[overlap]
                left_prefix = context_text[left:start]
                if right == end and (left >= start or left_prefix.isspace()):
                    context_token_id = context_ids[overlap]
                    context_variant_count += 1
        row["standalone_token_id"] = expected
        row["token_id"] = context_token_id
        row["context_verification"] = (
            "space" if context_token_id in context_ids else "punctuation"
        )
        row["context_model_token"] = str(
            tokenizer.convert_ids_to_tokens(context_token_id)
        )
        sentence_ids = tokenizer.encode(
            f"Prefix ({row['token']}), suffix.", add_special_tokens=False
        )
        if expected not in sentence_ids:
            raise ValueError(
                f"BPE sentence round-trip failed for candidate hash {row['token_hash']}"
            )
    after_effective = tokenizer_effective_vocab_size(tokenizer)
    if after_effective != before_effective + int(extension["new_vocabulary_rows"]):
        raise ValueError("BPE effective vocabulary size does not match the extension plan")
    return {
        **{key: value for key, value in extension.items() if key != "payload"},
        "unsupported": unsupported,
        "requested_existing_surfaces": len(existing_rows),
        "requested_missing_surfaces": len(tier_rows),
        "supported_surfaces": len(extension["selected"]),
        "unsupported_surfaces": len(unsupported),
        "vocabulary_rows_before": before_effective,
        "vocabulary_rows_after": after_effective,
        "materialized_added_token_rows": materialized_added_tokens,
        "space_context_variant_surfaces": context_variant_count,
        "added_token_inventory_unchanged": True,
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
    selected: Iterable[Mapping[str, Any]] = (),
) -> None:
    from transformers import AutoTokenizer

    tokenizer.save_pretrained(output)
    reloaded = AutoTokenizer.from_pretrained(
        output,
        use_fast=True,
        trust_remote_code=True,
    )
    for row in plan:
        token = str(row.get("model_token") or row["token"])
        expected = int(row["new_id"])
        if int(reloaded.convert_tokens_to_ids(token)) != expected:
            raise ValueError(f"saved tokenizer vocabulary failed for token ID {expected}")
    for row in selected:
        token = str(row["token"])
        expected = int(row["token_id"])
        standalone = int(row.get("standalone_token_id", expected))
        if reloaded.encode(token, add_special_tokens=False) != [standalone]:
            raise ValueError(f"saved BPE round-trip failed for token ID {expected}")
        if row.get("context_verification") == "space":
            context_ids = reloaded.encode(
                f"Prefix {token} suffix.", add_special_tokens=False
            )
        else:
            context_ids = reloaded.encode(
                f"Prefix ({token}), suffix.", add_special_tokens=False
            )
        if expected not in context_ids:
            raise ValueError(f"saved BPE context match failed for token ID {expected}")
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
