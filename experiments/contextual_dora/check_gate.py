from __future__ import annotations

import argparse
from pathlib import Path

from experiments.contextual_dora.common import read_json, write_json


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apply predeclared contextual pilot gates")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--stage", choices=("pretrain", "posttrain"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-term-drop-pp", type=float, default=10.0)
    parser.add_argument("--max-chrf-drop", type=float, default=3.0)
    parser.add_argument(
        "--diagnostic-only",
        action="store_true",
        help="write failed comparisons without returning a non-zero exit status",
    )
    return parser


def check_gate(
    results: Path,
    *,
    stage: str,
    max_term_drop_pp: float,
    max_chrf_drop: float,
) -> dict:
    baseline = read_json(results / "evaluation-base.json")
    treatment_name = "expanded_init" if stage == "pretrain" else "contextual_trained"
    treatment = read_json(results / f"evaluation-{treatment_name}.json")
    expanded = (
        read_json(results / "evaluation-expanded_init.json") if stage == "posttrain" else None
    )
    failures = []
    studies = {}
    for label, base_row in baseline["results"].items():
        treatment_row = treatment["results"][label]
        base_metrics = base_row["metrics"]["modes"]["proper"]
        treatment_metrics = treatment_row["metrics"]["modes"]["proper"]
        term_delta_pp = 100 * (
            treatment_metrics["term_success_rate"] - base_metrics["term_success_rate"]
        )
        chrf_delta = treatment_metrics["chrf"] - base_metrics["chrf"]
        studies[label] = {
            "proper_term_success_delta_pp": term_delta_pp,
            "proper_chrf_delta": chrf_delta,
        }
        if term_delta_pp < -max_term_drop_pp:
            failures.append(
                f"{label}: term success dropped {term_delta_pp:.2f}pp "
                f"(limit {-max_term_drop_pp:.2f}pp)"
            )
        if chrf_delta < -max_chrf_drop:
            failures.append(
                f"{label}: chrF dropped {chrf_delta:.2f} (limit {-max_chrf_drop:.2f})"
            )
        if expanded is not None:
            expanded_metrics = expanded["results"][label]["metrics"]["modes"]["proper"]
            recovery_term_pp = 100 * (
                treatment_metrics["term_success_rate"]
                - expanded_metrics["term_success_rate"]
            )
            recovery_chrf = treatment_metrics["chrf"] - expanded_metrics["chrf"]
            studies[label]["recovery_from_expanded_term_success_pp"] = recovery_term_pp
            studies[label]["recovery_from_expanded_chrf"] = recovery_chrf
            if recovery_term_pp < 0:
                failures.append(
                    f"{label}: contextual training did not recover expanded-init term success"
                )
            if recovery_chrf < 0:
                failures.append(
                    f"{label}: contextual training did not recover expanded-init chrF"
                )
    return {
        "schema_version": 1,
        "stage": stage,
        "baseline": "base",
        "treatment": treatment_name,
        "thresholds": {
            "max_term_success_drop_pp": max_term_drop_pp,
            "max_chrf_drop": max_chrf_drop,
        },
        "studies": studies,
        "failures": failures,
        "passed": not failures,
    }


def main() -> int:
    args = _parser().parse_args()
    if args.diagnostic_only and args.stage != "pretrain":
        raise SystemExit("--diagnostic-only is valid only for the pretrain stage")
    payload = check_gate(
        args.results,
        stage=args.stage,
        max_term_drop_pp=args.max_term_drop_pp,
        max_chrf_drop=args.max_chrf_drop,
    )
    payload["enforcement"] = "diagnostic_only" if args.diagnostic_only else "blocking"
    write_json(args.output, payload)
    if not payload["passed"] and not args.diagnostic_only:
        raise SystemExit("; ".join(payload["failures"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
