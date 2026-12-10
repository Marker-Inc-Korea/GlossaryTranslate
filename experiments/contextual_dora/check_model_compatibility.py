from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

from experiments.contextual_dora.common import write_json
from experiments.contextual_dora.modeling import (
    attention_target_names,
    git_state,
    load_model_and_tokenizer,
    load_model_spec,
    require_slurm_cuda,
)
from experiments.contextual_dora.predict_base_failures import encoded_chat_batch
from glossaryrag.prompt import PromptBuilder, PromptConfig


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load a pinned model on its declared Slurm GPU count and run text generation"
    )
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _chat_messages() -> list[dict[str, str]]:
    return PromptBuilder().build(
        "The central bank published its annual report.",
        (),
        PromptConfig(
            source_language="English",
            target_language="Spanish",
            domain="finance",
        ),
    )
def main() -> int:
    args = _parser().parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite compatibility result: {args.output}")

    import torch
    import transformers

    require_slurm_cuda(torch)
    spec = load_model_spec(args.model_config, args.model_key)
    started = time.time()
    model, tokenizer = load_model_and_tokenizer(
        spec,
        torch=torch,
        transformers=transformers,
        cache_dir=args.cache_dir,
    )
    loaded = time.time()
    targets = attention_target_names(model)
    placements = {
        str(value) for value in (getattr(model, "hf_device_map", {}) or {}).values()
    }
    if any(value in {"cpu", "disk"} for value in placements):
        raise RuntimeError(f"model was offloaded outside the allocated GPUs: {placements}")

    encoded = encoded_chat_batch(tokenizer, [_chat_messages()])
    device = model.get_input_embeddings().weight.device
    encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
    generation_eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=4,
            do_sample=False,
            eos_token_id=generation_eos,
            pad_token_id=model.generation_config.pad_token_id or tokenizer.eos_token_id,
        )
    completion = generated[0, encoded["input_ids"].shape[1] :]
    if completion.numel() < 1:
        raise RuntimeError("compatibility generation returned no completion token")

    gpu_rows = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        gpu_rows.append(
            {
                "index": index,
                "name": properties.name,
                "uuid": str(properties.uuid),
                "total_gib": total_bytes / 1024**3,
                "free_gib_after_load": free_bytes / 1024**3,
                "peak_allocated_gib": torch.cuda.max_memory_allocated(index) / 1024**3,
            }
        )
    output = {
        "schema_version": 1,
        "purpose": "one-time Qwen4 two-GPU local compatibility check before base mining",
        "model": spec,
        "git": git_state(Path(__file__).resolve().parents[2]),
        "attention": {
            "targets": len(targets),
            "q_proj": sum(name.endswith("q_proj") for name in targets),
            "k_proj": sum(name.endswith("k_proj") for name in targets),
            "v_proj": sum(name.endswith("v_proj") for name in targets),
            "o_proj": sum(name.endswith("o_proj") for name in targets),
            "vision_or_expert_targets": sum(
                any(value in name.casefold() for value in ("vision", "expert", "router"))
                for name in targets
            ),
        },
        "device_placements": sorted(placements),
        "generation": {
            "prompt_tokens": int(encoded["attention_mask"].sum()),
            "completion_tokens": int(completion.numel()),
        },
        "runtime": {
            "load_seconds": loaded - started,
            "total_seconds": time.time() - started,
            "python": platform.python_version(),
            "torch": _version("torch"),
            "transformers": _version("transformers"),
            "peft": _version("peft"),
            "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "gpus": gpu_rows,
        },
    }
    if output["attention"]["vision_or_expert_targets"]:
        raise RuntimeError("compatibility target scan included a vision or MoE module")
    write_json(args.output, output)
    print(json.dumps(output, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
