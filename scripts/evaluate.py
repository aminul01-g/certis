"""Full evaluation from cached predictions -> results/metrics.json + RESULTS.md.

Sections mirror the report: capacity, certification, the guarantee experiment,
baselines, ablation, shift, subgroups, latency/cost and the error taxonomy.
Nothing is retrained; nothing touches the network.
"""

from __future__ import annotations

import argparse
import json
import math

from certis.confidence import ConfidenceModel
from certis.config import settings
from certis.eval import analysis
from certis.eval.runner import load_pool
from certis.logging import get_logger
from certis.pipeline import load_controllers

log = get_logger("certis.scripts.evaluate")


def sanitize(value):  # type: ignore[no-untyped-def]
    """Replace NaN/inf with None so metrics.json is valid JSON.

    ``json.dumps`` will happily emit ``NaN``, which Python reads back but most
    parsers (including the browser's) reject. Since the API serves this file,
    it has to be real JSON.
    """
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def markdown_table(rows: list[dict], columns: list[str]) -> str:
    if not rows:
        return "_(no rows)_"
    head = "| " + " | ".join(columns) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    lines = [head, sep]
    for row in rows:
        cells = []
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, float):
                cells.append(f"{value:.4f}" if abs(value) < 10 else f"{value:.1f}")
            elif isinstance(value, bool):
                cells.append("yes" if value else "NO")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=settings.n_guarantee_repeats)
    parser.add_argument("--grid-size", type=int, default=120)
    parser.add_argument(
        "--guarantee-alphas", nargs="+", type=float, default=[0.10, 0.20, 0.25, 0.30]
    )
    parser.add_argument("--cpu-hour-usd", type=float, default=0.10)
    args = parser.parse_args()

    pool_dir = settings.artifacts_dir / "pools"
    model = ConfidenceModel.load(settings.artifacts_dir / "confidence.pkl")
    # Replace the placeholder confidence written by the sweep with the fitted
    # score; every summary below reads record["confidence"].
    calib = analysis.with_scores(load_pool(pool_dir / "calib.jsonl"), model)
    test = analysis.with_scores(load_pool(pool_dir / "test.jsonl"), model)
    controllers = load_controllers(settings.artifacts_dir / "risk_controllers.json")

    report: dict[str, object] = {
        "config": {
            "delta": settings.delta,
            "n_calib": len(calib),
            "n_test": len(test),
            "correct_f1_threshold": settings.correct_f1_threshold,
            "reader_model": settings.reader_model,
            "embedding_model": settings.embedding_model,
            "top_k": settings.fused_top_k,
            "repeats": args.repeats,
        },
        "test_reader": analysis.reader_summary(test),
        "risk_control": analysis.evaluate_controllers(controllers, test, model=model),
        "latency": analysis.latency_and_cost(test, cpu_hour_usd=args.cpu_hour_usd),
        "taxonomy": {
            "certis@default": analysis.error_taxonomy(
                test, controllers[settings.default_alpha].threshold
            )
        },
        "risk_curve": analysis.risk_coverage_points(test, model=model),
    }

    # --- guarantee experiment (the headline claim) -------------------------
    pooled = calib + test
    n_calib, n_test = len(calib), len(test)
    guarantee: dict[str, dict[str, object]] = {}
    for alpha in args.guarantee_alphas:
        for method in ("ltt", "naive"):
            key = f"{method}@{alpha:g}"
            guarantee[key] = analysis.resample_guarantee(
                pooled,
                alpha=alpha,
                delta=settings.delta,
                n_calib=n_calib,
                n_test=n_test,
                repeats=args.repeats,
                seed=13,
                method=method,
                model=model,
            )
            log.info(
                "evaluate.guarantee",
                key=key,
                coverage=round(float(guarantee[key]["guarantee_coverage"]), 3),
            )
    report["guarantee"] = guarantee

    # --- baselines and ablation -------------------------------------------
    report["baselines"] = {
        f"{alpha:g}": analysis.benchmark_scores(
            calib, test, alpha=alpha, delta=settings.delta, model=model
        )
        for alpha in args.guarantee_alphas
    }
    fixed_sequence = analysis.calibrate(
        calib,
        args.guarantee_alphas,
        delta=settings.delta,
        model=model,
        correction="fixed-sequence",
    )
    report["correction_ablation"] = {
        "bonferroni (default)": analysis.evaluate_controllers(controllers, test, model=model),
        "fixed-sequence": analysis.evaluate_controllers(fixed_sequence, test, model=model),
    }
    raw_controllers = analysis.calibrate(
        calib,
        args.guarantee_alphas,
        delta=settings.delta,
        score_fn=analysis.span_prob_scores,
    )
    report["ablation_features"] = analysis.feature_ablation(
        load_pool(pool_dir / "fit.jsonl"),
        calib,
        test,
        alphas=args.guarantee_alphas,
        delta=settings.delta,
    )
    report["ablation_reader_prob"] = analysis.evaluate_controllers(
        raw_controllers, test, score_fn=analysis.span_prob_scores
    )

    # --- shift -------------------------------------------------------------
    answerable = [r for r in test if not r["is_impossible"]]
    impossible = [r for r in test if r["is_impossible"]]
    half = min(len(answerable), len(impossible))
    source = answerable[:half]
    deploy = impossible[:half]
    report["shift"] = analysis.shift_experiment(
        source,
        deploy,
        alpha=settings.default_alpha,
        delta=settings.delta,
        model=model,
        adaptation_size=200,
        seed=11,
    )
    report["groups"] = analysis.group_report(test, controllers[settings.default_alpha], model=model)

    out_json = settings.results_dir / "metrics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(sanitize(report), indent=2), encoding="utf-8")

    md = render_markdown(report)
    (settings.results_dir / "RESULTS.md").write_text(md, encoding="utf-8")
    log.info("evaluate.done", json=str(out_json), md=str(settings.results_dir / "RESULTS.md"))
    print(md)
    return 0


def render_markdown(report: dict) -> str:
    lines = ["# CERTIS evaluation results", ""]
    lines.append(
        "Generated by `scripts/evaluate.py` from cached predictions. "
        "Every number below traces to `results/metrics.json`."
    )
    lines += ["", "## Reader capacity (test pool)", ""]
    lines.append(
        markdown_table(
            [report["test_reader"]],
            [
                "n",
                "n_answerable",
                "n_impossible",
                "exact_match_answerable",
                "f1_answerable",
                "answered_rate",
                "recall_at_k",
                "mrr",
                "confidence_auroc",
                "ece",
                "aurc",
            ],
        )
    )
    lines += ["", "## Certified operating points (test pool)", ""]
    lines.append(
        markdown_table(
            report["risk_control"],
            [
                "alpha",
                "threshold",
                "calib_bound",
                "test_risk",
                "test_risk_ci_low",
                "test_risk_ci_high",
                "test_coverage",
                "n_answered",
                "selective_accuracy",
                "honoured",
            ],
        )
    )
    lines.append("")
    lines.append(
        "`honoured = yes` includes the abstain-all case (coverage 0), which "
        "satisfies the risk constraint vacuously. Read it with the coverage "
        "column, never alone."
    )
    lines += [
        "",
        "## The guarantee experiment",
        "",
        f"Each row repeats calibration on {report['config']['repeats']} fresh disjoint "
        "draws and checks the measured test risk against the budget.",
        "",
    ]
    rows = []
    for key, value in report["guarantee"].items():
        rows.append(
            {
                "method@alpha": key,
                "guarantee_coverage": value["guarantee_coverage"],
                "ci_low": value["ci_low"],
                "ci_high": value["ci_high"],
                "mean_test_risk": value["mean_test_risk"],
                "mean_test_coverage": value["mean_test_coverage"],
                "abstain_all_rate": value["abstain_all_rate"],
            }
        )
    lines.append(
        markdown_table(
            rows,
            [
                "method@alpha",
                "guarantee_coverage",
                "ci_low",
                "ci_high",
                "mean_test_risk",
                "mean_test_coverage",
                "abstain_all_rate",
            ],
        )
    )
    lines += ["", "## Baselines and ablation", ""]
    rows = []
    for alpha, methods in report["baselines"].items():
        for name, row in methods.items():
            if "coverage" not in row:
                continue
            rows.append(
                {
                    "alpha": alpha,
                    "method": name,
                    **{
                        k: row[k]
                        for k in ("threshold", "coverage", "risk", "selective_accuracy", "honoured")
                    },
                }
            )
    for row in report["ablation_reader_prob"]:
        rows.append(
            {
                "alpha": f"{row['alpha']:g}",
                "method": "reader_prob_only_ltt",
                "threshold": row["threshold"],
                "coverage": row["test_coverage"],
                "risk": row["test_risk"],
                "selective_accuracy": row["selective_accuracy"],
                "honoured": row["honoured"],
            }
        )
    lines.append(
        markdown_table(
            rows,
            ["alpha", "method", "threshold", "coverage", "risk", "selective_accuracy", "honoured"],
        )
    )
    lines += ["", "## Feature ablation: do the cross-encoder features pay for themselves?", ""]
    rows = []
    for name, variant in report["ablation_features"]["variants"].items():
        for point in variant["operating_points"]:
            rows.append(
                {
                    "variant": name,
                    "features": variant["n_features"],
                    "auroc": round(variant["auroc"], 4),
                    "aurc": round(variant["aurc"], 4),
                    "alpha": point["alpha"],
                    "coverage": point["coverage"],
                    "risk": point["risk"],
                    "honoured": point["honoured"],
                }
            )
    lines.append(
        markdown_table(
            rows, ["variant", "features", "auroc", "aurc", "alpha", "coverage", "risk", "honoured"]
        )
    )
    lines += ["", "## Conservativeness of the multiplicity correction (test pool)", ""]
    rows = []
    for name, table in report["correction_ablation"].items():
        for row in table:
            rows.append(
                {
                    "correction": name,
                    "alpha": row["alpha"],
                    "threshold": row["threshold"],
                    "coverage": row["test_coverage"],
                    "risk": row["test_risk"],
                    "honoured": row["honoured"],
                }
            )
    lines.append(
        markdown_table(rows, ["correction", "alpha", "threshold", "coverage", "risk", "honoured"])
    )
    lines += ["", "## Shift", ""]
    shift = report["shift"]
    lines.append(
        markdown_table(
            [
                {"phase": "source-calibrated", **shift["before"]},
                {"phase": "recalibrated-on-target", **shift["after"]},
            ],
            ["phase", "threshold", "coverage", "risk", "n_answered", "honoured"],
        )
    )
    lines += ["", "## Latency and cost", ""]
    lines.append(
        markdown_table(
            [report["latency"]],
            [
                "p50_ms",
                "p90_ms",
                "p95_ms",
                "p99_ms",
                "mean_ms",
                "throughput_qps_single_thread",
                "cpu_hours_per_1k",
                "usd_per_1k_at_assumed_rate",
            ],
        )
    )
    lines += ["", "## Error taxonomy at the default alpha", ""]
    lines.append(
        markdown_table(
            [report["taxonomy"]["certis@default"]],
            [
                "committed_correct",
                "committed_wrong_retrieval_miss",
                "committed_wrong_reader",
                "committed_wrong_unanswerable",
                "abstained_below_threshold",
                "abstained_no_span",
            ],
        )
    )
    lines += ["", "## Subgroups at the default alpha (reported, not guaranteed)", ""]
    rows = [{"group": g, **vals} for g, vals in report["groups"].items()]
    lines.append(
        markdown_table(
            rows,
            ["group", "n", "n_answered", "coverage", "risk", "selective_accuracy", "risk_upper_ci"],
        )
    )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
