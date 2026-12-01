from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

from experiments.tokenizer_embedding.common import (
    load_studies,
    read_json,
    sha256_file,
    slugify,
    write_json,
)
from glossaryrag.comparison import compare_prediction_modes
from glossaryrag.io import read_jsonl, write_jsonl
from glossaryrag.runner import score_predictions

VARIANTS = ("base", "expanded_init", "expanded_trained")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a tokenizer/embedding experiment report")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--study-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--scope-label", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    return parser


def _prediction_path(results: Path, label: str, variant: str) -> Path:
    return results / f"{slugify(label)}.{variant}.predictions.jsonl"


def _cross_variant_compare(
    baseline_path: Path,
    treatment_path: Path,
    *,
    mode: str,
    baseline_variant: str,
    treatment_variant: str,
    bootstrap_samples: int,
    temporary_directory: Path,
) -> dict[str, Any]:
    rows = []
    for path, variant in (
        (baseline_path, baseline_variant),
        (treatment_path, treatment_variant),
    ):
        for row in read_jsonl(path):
            if row.get("mode") == mode:
                copied = dict(row)
                copied["mode"] = variant
                rows.append(copied)
    combined = temporary_directory / (
        f"{baseline_path.stem}-{mode}-{baseline_variant}-{treatment_variant}.jsonl"
    )
    write_jsonl(combined, rows)
    return compare_prediction_modes(
        combined,
        baseline=baseline_variant,
        treatment=treatment_variant,
        bootstrap_samples=bootstrap_samples,
    )


def _delta(value: dict[str, float], *, percent: bool = False) -> str:
    scale = 100 if percent else 1
    suffix = "%p" if percent else ""
    return (
        f"{value['observed'] * scale:+.2f}{suffix} "
        f"[{value['ci95_low'] * scale:+.2f}, {value['ci95_high'] * scale:+.2f}]"
    )


def main() -> int:
    args = _parser().parse_args()
    studies = load_studies(args.study_config)
    manifest = read_json(args.adapter / "manifest.json")
    evaluations = {
        variant: read_json(args.results / f"evaluation-{variant}.json") for variant in VARIANTS
    }
    payload: dict[str, Any] = {
        "scope": args.scope_label,
        "adapter_manifest": manifest,
        "evaluations": evaluations,
        "studies": [],
    }
    with tempfile.TemporaryDirectory(prefix="glossaryrag-compare-") as temporary:
        temp_path = Path(temporary)
        for study in studies:
            item: dict[str, Any] = {"label": study.label, "variants": {}, "cross": {}}
            paths = {
                variant: _prediction_path(args.results, study.label, variant)
                for variant in VARIANTS
            }
            for variant, path in paths.items():
                metrics = score_predictions(path)
                item["variants"][variant] = {
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "metrics": metrics,
                    "proper_vs_no_term": compare_prediction_modes(
                        path,
                        baseline="no_term",
                        treatment="proper",
                        bootstrap_samples=args.bootstrap_samples,
                    ),
                }
            for mode in ("no_term", "proper"):
                for baseline_variant, treatment_variant in (
                    ("base", "expanded_init"),
                    ("expanded_init", "expanded_trained"),
                    ("base", "expanded_trained"),
                ):
                    name = f"{mode}:{baseline_variant}->{treatment_variant}"
                    item["cross"][name] = _cross_variant_compare(
                        paths[baseline_variant],
                        paths[treatment_variant],
                        mode=mode,
                        baseline_variant=baseline_variant,
                        treatment_variant=treatment_variant,
                        bootstrap_samples=args.bootstrap_samples,
                        temporary_directory=temp_path,
                    )
            payload["studies"].append(item)

    lines = [
        f"# Tokenizer expansion and embedding-only adaptation: {args.scope_label}",
        "",
        "This experiment compares the same base model and source records under three variants:",
        "",
        "- `base`: the unmodified tokenizer and model.",
        "- `expanded_init`: glossary strings are added as tokens and initialized from the mean",
        "  of their original subtoken embeddings; no gradient update is applied.",
        "- `expanded_trained`: the same expanded tokenizer after causal-LM training updates only",
        "  the newly added input/output embedding rows.",
        "",
        "Reference translations are evaluation-only. Training uses public glossary pairs, not",
        "benchmark reference sentences. All comparisons are paired by source record.",
        "",
        "## Runtime and adaptation",
        "",
        f"- Model: `{manifest['base_model']}`",
        f"- Revision: `{manifest['resolved_revision']}`",
        f"- Base parameters: {manifest['base_parameter_count']:,}",
        "- Model embedding rows (base/adapted): "
        f"{manifest['base_model_embedding_rows']:,} / "
        f"{manifest['adapted_model_embedding_rows']:,}",
        f"- Added tokens: {manifest['added_token_count']}",
        f"- Training pairs: {manifest['training']['selected_pair_count']}",
        f"- Processed examples: {manifest['training']['processed_examples']}",
        f"- Training epochs: {manifest['training']['epochs']}",
        f"- Optimizer: {manifest['training']['optimizer']}",
        f"- Learning rate: {manifest['training']['learning_rate']}",
        f"- Gradient accumulation: {manifest['training']['gradient_accumulation']}",
        f"- Maximum training length: {manifest['training']['max_length']} tokens",
        "- Mean trained-row L2 change (input/output): "
        f"{manifest['training']['mean_input_row_delta_l2']:.6f} / "
        f"{manifest['training']['mean_output_row_delta_l2']:.6f}",
        "- Maximum sampled pre-existing-row change (input/output): "
        f"{manifest['training']['old_input_sample_max_change']:.1f} / "
        f"{manifest['training']['old_output_sample_max_change']:.1f}",
        f"- GPU: {manifest['runtime']['gpu']}",
        f"- Peak allocated GPU memory: {manifest['runtime']['gpu_peak_gib']:.2f} GiB",
        f"- Training duration: {manifest['training']['duration_seconds']:.1f}s",
        f"- PyTorch / Transformers / CUDA: {manifest['runtime']['torch']} / "
        f"{manifest['runtime']['transformers']} / {manifest['runtime']['cuda']}",
        f"- Slurm training job: {manifest['runtime']['slurm_job_id']}",
        f"- Evaluation subset: `{evaluations['base']['limit_key']}`",
        f"- Evaluation seed: {evaluations['base']['seed']}",
        f"- Maximum context: {evaluations['base']['max_context_tokens']} tokens",
        "- Decoding: greedy (`do_sample=False`) with Qwen thinking disabled",
        f"- Bootstrap samples: {args.bootstrap_samples}",
        "",
        "## Scores",
        "",
        "Corpus BLEU/chrF are shown with terminology success and mean generation latency.",
        "",
        "| Study | Variant | Mode | Records | BLEU | chrF | Term success | Mean latency |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for study in payload["studies"]:
        for variant in VARIANTS:
            modes = study["variants"][variant]["metrics"]["modes"]
            for mode, metrics in modes.items():
                lines.append(
                    f"| {study['label']} | {variant} | {mode} | {metrics['records']} | "
                    f"{metrics['bleu']:.2f} | {metrics['chrf']:.2f} | "
                    f"{metrics['term_success_rate']:.1%} | "
                    f"{metrics['mean_elapsed_seconds']:.3f}s |"
                )

    lines.extend(
        [
            "",
            "## Correct-glossary effect within each variant",
            "",
            "Values are paired mean per-record deltas with 95% bootstrap confidence intervals.",
            "",
            "| Study | Variant | BLEU delta | chrF delta | Term-success delta |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for study in payload["studies"]:
        for variant in VARIANTS:
            deltas = study["variants"][variant]["proper_vs_no_term"]["deltas"]
            lines.append(
                f"| {study['label']} | {variant} | {_delta(deltas['bleu_delta'])} | "
                f"{_delta(deltas['chrf_delta'])} | "
                f"{_delta(deltas['term_success_delta'], percent=True)} |"
            )

    lines.extend(
        [
            "",
            "## Model-adaptation effect at fixed prompting mode",
            "",
            "These comparisons keep the source record and glossary prompting mode fixed.",
            "",
            "| Study | Mode | Variant comparison | BLEU delta | chrF delta | "
            "Term-success delta |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for study in payload["studies"]:
        for name, comparison in study["cross"].items():
            mode, variants = name.split(":", 1)
            deltas = comparison["deltas"]
            lines.append(
                f"| {study['label']} | {mode} | {variants} | "
                f"{_delta(deltas['bleu_delta'])} | {_delta(deltas['chrf_delta'])} | "
                f"{_delta(deltas['term_success_delta'], percent=True)} |"
            )

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- This is a deterministic subset pilot, not the full public benchmark; each",
            "  finance direction has only two documents.",
            "- The evaluated glossary pairs are intentionally seen during adaptation, so this",
            "  does not test unseen-term generalization.",
            "- Training uses isolated synthetic glossary-mapping continuations without source",
            "  sentence context or benchmark reference translations.",
            "- One pre-declared optimizer/configuration is evaluated without a hyperparameter",
            "  sweep. A negative result applies to this recipe, not every tokenizer or",
            "  embedding-adaptation method.",
        ]
    )

    lines.extend(
        [
            "",
            "## Reproducibility hashes",
            "",
            f"- Study configuration SHA-256: `{manifest['data']['study_config_sha256']}`",
            "- Selected training pairs SHA-256: "
            f"`{manifest['data']['training_pairs_sha256']}`",
            "- Saved embedding rows SHA-256: "
            f"`{manifest['data']['embedding_rows_sha256']}`",
            "",
            "| Prepared public source | SHA-256 |",
            "|---|---|",
        ]
    )
    for source_path, source_hash in manifest["data"]["dataset_sha256"].items():
        lines.append(f"| `{source_path}` | `{source_hash}` |")

    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "This is a separate weight-adaptation experiment, not evidence for the package's",
            "weight-free core method. The report must be labeled toy or pilot unless every",
            "committed public benchmark record is evaluated. Glossary terms are intentionally",
            "seen during embedding training; reference translations are not.",
            "",
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    if args.json_output:
        write_json(args.json_output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
