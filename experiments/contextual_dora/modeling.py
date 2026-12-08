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


def load_model_and_tokenizer(
    spec: Mapping[str, Any],
    *,
    torch: Any,
    transformers: Any,
    cache_dir: Path | None,
) -> tuple[Any, Any]:
    cache = str(cache_dir) if cache_dir else None
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        spec["model_id"],
        revision=spec["revision"],
        cache_dir=cache,
        use_fast=True,
    )
    kwargs = {
        "revision": spec["revision"],
        "cache_dir": cache,
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "device_map": {"": 0},
        "attn_implementation": "sdpa",
    }
    if spec["auto_class"] == "causal_lm":
        model_class = transformers.AutoModelForCausalLM
    else:
        model_class = transformers.AutoModelForMultimodalLM
    model = model_class.from_pretrained(spec["model_id"], **kwargs)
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


def expand_tokenizer(tokenizer: Any, tier_path: Path, tokenizers: Any) -> list[dict[str, Any]]:
    rows = list(read_jsonl(tier_path))
    if len(rows) not in {64, 128, 256, 512}:
        raise ValueError(f"unsupported or incomplete tier size: {len(rows)}")
    requested = [_added_token(tokenizers, str(row["token"])) for row in rows]
    base_vocab_size = len(tokenizer)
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
    with torch.no_grad():
        for row in plan_rows:
            new_id = int(row["new_id"])
            old_ids = torch.tensor(
                [int(value) for value in row["old_subtoken_ids"]],
                device=input_weight.device,
            )
            input_weight[new_id].copy_(input_weight.index_select(0, old_ids).mean(dim=0))
            if not tied:
                output_ids = old_ids.to(output_weight.device)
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
            old_ids = torch.tensor(row["old_subtoken_ids"], device=input_weight.device)
            expected_input = input_weight.index_select(0, old_ids).mean(dim=0)
            if not torch.allclose(input_weight[new_id], expected_input, atol=atol, rtol=0):
                raise ValueError(f"input mean initialization failed at token ID {new_id}")
            if not tied:
                output_ids = old_ids.to(output_weight.device)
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


def trainable_parameter_manifest(model: Any) -> dict[str, Any]:
    rows = []
    unexpected = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        kind = None
        if "trainable_tokens" in name:
            kind = "new_token_embedding"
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
    if not kinds["new_token_embedding"] or not kinds["attention_dora"]:
        raise ValueError(f"incomplete trainable parameter scope: {dict(kinds)}")
    return {
        "parameters": rows,
        "counts_by_kind": dict(kinds),
        "total": sum(row["parameters"] for row in rows),
    }


def verify_tokenizer_reload(tokenizer: Any, plan: list[dict[str, Any]], output: Path) -> None:
    from transformers import AutoTokenizer

    tokenizer.save_pretrained(output)
    reloaded = AutoTokenizer.from_pretrained(output, use_fast=True)
    for row in plan:
        token = str(row["token"])
        expected = int(row["new_id"])
        if reloaded.encode(token, add_special_tokens=False) != [expected]:
            raise ValueError(f"saved tokenizer round-trip failed for token ID {expected}")


def write_initialization_plan(path: Path, plan: Iterable[Mapping[str, Any]]) -> None:
    write_jsonl(path, plan)


def dump_json_stdout(payload: Mapping[str, Any]) -> None:
    print(json.dumps(dict(payload), ensure_ascii=False), flush=True)
