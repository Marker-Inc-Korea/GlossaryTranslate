from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

from experiments.contextual_dora.common import read_json, write_json
from experiments.contextual_dora.evaluate import MODES, VARIANTS
from glossaryrag.comparison import compare_prediction_modes
from glossaryrag.io import read_jsonl, write_jsonl


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate and summarize paired variant results")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    return parser


def paired_keys(path: Path) -> set[tuple[str, str]]:
    return {(str(row["id"]), str(row["mode"])) for row in read_jsonl(path)}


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


def summarize(results: Path, *, bootstrap_samples: int = 1000) -> dict[str, Any]:
    evaluations = {
        variant: read_json(results / f"evaluation-{variant}.json") for variant in VARIANTS
    }
    baseline = evaluations["base"]
    for variant, payload in evaluations.items():
        if payload["model"] != baseline["model"]:
            raise ValueError(f"model mismatch for {variant}")
        if payload["study_config"]["sha256"] != baseline["study_config"]["sha256"]:
            raise ValueError(f"study config mismatch for {variant}")
        if tuple(payload["modes"]) != MODES:
            raise ValueError(f"mode mismatch for {variant}")

    studies = {}
    with tempfile.TemporaryDirectory(prefix="contextual-dora-compare-") as temporary:
        temporary_directory = Path(temporary)
        for label in baseline["results"]:
            keys = None
            variants = {}
            paths = {}
            for variant in VARIANTS:
                row = evaluations[variant]["results"][label]
                path = Path(row["path"])
                paths[variant] = path
                current_keys = paired_keys(path)
                if keys is None:
                    keys = current_keys
                elif current_keys != keys:
                    raise ValueError(f"paired record mismatch for {label}/{variant}")
                variants[variant] = {
                    "metrics": row["metrics"],
                    "proper_vs_no_term": compare_prediction_modes(
                        path,
                        baseline="no_term",
                        treatment="proper",
                        bootstrap_samples=bootstrap_samples,
                    ),
                }
            cross = {}
            for mode in MODES:
                for baseline_variant, treatment_variant in (
                    ("base", "expanded_init"),
                    ("expanded_init", "contextual_trained"),
                    ("base", "contextual_trained"),
                ):
                    key = f"{mode}:{baseline_variant}->{treatment_variant}"
                    cross[key] = _cross_variant_compare(
                        paths[baseline_variant],
                        paths[treatment_variant],
                        mode=mode,
                        baseline_variant=baseline_variant,
                        treatment_variant=treatment_variant,
                        bootstrap_samples=bootstrap_samples,
                        temporary_directory=temporary_directory,
                    )
            studies[label] = {
                "paired_rows": len(keys or ()),
                "variants": variants,
                "cross_variant": cross,
            }
    return {
        "schema_version": 1,
        "model": baseline["model"],
        "modes": list(MODES),
        "variants": list(VARIANTS),
        "bootstrap_samples": bootstrap_samples,
        "studies": studies,
    }


def main() -> int:
    args = _parser().parse_args()
    write_json(
        args.output,
        summarize(args.results, bootstrap_samples=args.bootstrap_samples),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
