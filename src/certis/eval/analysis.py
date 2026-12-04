"""Analysis over cached predictions: guarantees, baselines, ablations, shift.

Nothing here runs a model.  Given the JSONL written by ``scripts/run_predictions``
(features per question) and a fitted confidence model, every table in the report
is recomputed in seconds.  That separation is what makes the numbers auditable:
the reader is run once, and the statistics can be re-derived by anyone.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict
from typing import Any

import numpy as np

from certis.confidence import FEATURES, ConfidenceModel
from certis.config import settings
from certis.eval.metrics import (
    answered_risk_ci,
    auroc,
    brier_score,
    expected_calibration_error,
    guarantee_coverage_summary,
    latency_summary,
    risk_at_coverage,
    subgroup_report,
)
from certis.logging import get_logger
from certis.risk_control import (
    RiskController,
    aurc,
    clopper_pearson_ci,
    fixed_threshold,
    naive_threshold,
    operating_point,
    quantile_threshold,
    risk_coverage_curve,
    select_threshold,
)

log = get_logger("certis.eval.analysis")


def scores_from_records(
    records: Sequence[dict[str, Any]], model: ConfidenceModel | None = None
) -> np.ndarray:
    """Confidence per question, recomputed from stored features."""
    if model is None:
        return np.asarray([r["confidence"] for r in records], dtype=np.float64)
    return model.predict_confidence([r["features"] for r in records])


def with_scores(
    records: Sequence[dict[str, Any]], model: ConfidenceModel | None = None
) -> list[dict[str, Any]]:
    """Return records whose ``confidence`` is the fitted score, not the placeholder.

    The cached sweep runs with an unfitted model, so the on-disk confidence is
    0.5 for every question. Any summary that reads ``record["confidence"]`` must
    go through this first, or it silently reports the placeholder.
    """
    scores = scores_from_records(records, model)
    out: list[dict[str, Any]] = []
    for record, score in zip(records, scores, strict=True):
        out.append({**record, "confidence": float(score)})
    return out


def losses_from_records(records: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.asarray([1.0 - float(r["correct"]) for r in records], dtype=np.float64)


def span_prob_scores(records: Sequence[dict[str, Any]]) -> np.ndarray:
    """Ablation score: the reader's own span probability, nothing else."""
    return np.asarray(
        [float(r["features"].get("span_prob", 0.0)) for r in records], dtype=np.float64
    )


# --- headline capacity -----------------------------------------------------


def reader_summary(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    answerable = [r for r in records if not r["is_impossible"]]
    impossible = [r for r in records if r["is_impossible"]]
    answered = [r for r in records if r["answer"]]
    return {
        "n": float(len(records)),
        "n_answerable": float(len(answerable)),
        "n_impossible": float(len(impossible)),
        "exact_match_answerable": float(np.mean([r["em"] for r in answerable]))
        if answerable
        else float("nan"),
        "f1_answerable": float(np.mean([r["f1"] for r in answerable]))
        if answerable
        else float("nan"),
        "em_all": float(np.mean([r["em"] for r in records])),
        "f1_all": float(np.mean([r["f1"] for r in records])),
        "answered_rate": len(answered) / max(len(records), 1),
        "answered_on_impossible_rate": float(np.mean([bool(r["answer"]) for r in impossible]))
        if impossible
        else float("nan"),
        "recall_at_k": float(np.nanmean([r["recall"] for r in records])),
        "mrr": float(np.nanmean([r["rr"] for r in records])),
        "confidence_auroc": auroc(
            np.asarray([r["confidence"] for r in records], dtype=np.float64),
            1.0 - losses_from_records(records),
        ),
        "ece": expected_calibration_error(
            np.asarray([r["confidence"] for r in records], dtype=np.float64),
            1.0 - losses_from_records(records),
        ),
        "brier": brier_score(
            np.asarray([r["confidence"] for r in records], dtype=np.float64),
            1.0 - losses_from_records(records),
        ),
        "aurc": aurc(
            np.asarray([r["confidence"] for r in records], dtype=np.float64),
            losses_from_records(records),
        ),
    }


# --- risk control ----------------------------------------------------------


def calibrate(
    calib_records: Sequence[dict[str, Any]],
    alphas: Iterable[float],
    *,
    delta: float,
    model: ConfidenceModel | None = None,
    score_fn: Callable[[Sequence[dict[str, Any]]], np.ndarray] | None = None,
    correction: str = "bonferroni",
    grid_size: int = settings.lambda_grid_size,
) -> dict[float, RiskController]:
    if score_fn is not None:
        scores = np.asarray(score_fn(calib_records), dtype=np.float64)
    else:
        scores = scores_from_records(calib_records, model)
    losses = losses_from_records(calib_records)
    controllers: dict[float, RiskController] = {}
    for alpha in alphas:
        controllers[float(alpha)] = select_threshold(
            scores,
            losses,
            alpha=float(alpha),
            delta=delta,
            correction=correction,
            grid_size=grid_size,
        )
    return controllers


def evaluate_controllers(
    controllers: dict[float, RiskController],
    test_records: Sequence[dict[str, Any]],
    *,
    model: ConfidenceModel | None = None,
    score_fn: Callable[[Sequence[dict[str, Any]]], np.ndarray] | None = None,
    extra_scores: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    if extra_scores is not None:
        scores = extra_scores
    elif score_fn is not None:
        scores = score_fn(test_records)
    else:
        scores = scores_from_records(test_records, model)
    losses = losses_from_records(test_records)

    rows: list[dict[str, Any]] = []
    for alpha, controller in sorted(controllers.items()):
        point = operating_point(scores, losses, controller.threshold, alpha=alpha)
        lo, hi = (
            answered_risk_ci(point.n_wrong, point.n_answered)
            if point.n_answered
            else (float("nan"), float("nan"))
        )
        rows.append(
            {
                "alpha": alpha,
                "threshold": controller.threshold,
                "calib_bound": controller.upper_bound,
                "calib_risk": controller.calib_risk,
                "calib_coverage": controller.calib_coverage,
                "test_coverage": point.coverage,
                "test_risk": point.risk,
                "test_risk_ci_low": lo,
                "test_risk_ci_high": hi,
                "n_answered": point.n_answered,
                "n_wrong": point.n_wrong,
                "selective_accuracy": point.selective_accuracy,
                # Committing nothing satisfies the risk constraint vacuously;
                # coverage (reported alongside) is what makes that useless.
                "honoured": bool(
                    point.n_answered == 0 or (np.isfinite(point.risk) and point.risk <= alpha)
                ),
            }
        )
    return rows


# --- the guarantee experiment ---------------------------------------------


def resample_guarantee(
    records: Sequence[dict[str, Any]],
    *,
    alpha: float,
    delta: float,
    n_calib: int,
    n_test: int,
    repeats: int,
    seed: int,
    method: str = "ltt",
    model: ConfidenceModel | None = None,
    score_fn: Callable[[Sequence[dict[str, Any]]], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Repeat calibration on fresh disjoint draws and record whether it held.

    Each repeat draws ``n_calib`` and ``n_test`` disjoint questions from the
    pooled records, runs the selection method on the calibration draw, and
    checks the *measured* risk on the test draw.  ``guarantee_coverage`` is the
    fraction of draws that honoured ``alpha`` — theory says at least ``1-delta``.
    """
    if n_calib + n_test > len(records):
        raise ValueError("requested draws exceed the pool size")

    def selector(s: np.ndarray, y: np.ndarray) -> RiskController:
        if method == "ltt":
            return select_threshold(s, y, alpha=alpha, delta=delta)
        if method == "naive":
            return naive_threshold(s, y, alpha=alpha)
        raise ValueError(f"unknown method {method}")

    scores = score_fn(records) if score_fn is not None else scores_from_records(records, model)
    losses = losses_from_records(records)

    rng = np.random.default_rng(seed)
    honoured: list[bool] = []
    risks: list[float] = []
    coverages: list[float] = []
    thresholds: list[float] = []
    for _ in range(repeats):
        perm = rng.permutation(len(records))
        calib_idx = perm[:n_calib]
        test_idx = perm[n_calib : n_calib + n_test]
        controller = selector(scores[calib_idx], losses[calib_idx])
        point = operating_point(
            scores[test_idx], losses[test_idx], controller.threshold, alpha=alpha
        )
        ok = bool(point.n_answered == 0 or (np.isfinite(point.risk) and point.risk <= alpha))
        honoured.append(ok)
        risks.append(point.risk if point.n_answered else float("nan"))
        coverages.append(point.coverage)
        thresholds.append(controller.threshold)

    summary = guarantee_coverage_summary(honoured)
    finite_risks = np.asarray([r for r in risks if np.isfinite(r)])
    return {
        "method": method,
        "alpha": alpha,
        "delta": delta,
        "n_calib": n_calib,
        "n_test": n_test,
        "repeats": repeats,
        **summary,
        "mean_test_risk": float(finite_risks.mean()) if finite_risks.size else float("nan"),
        "mean_test_coverage": float(np.mean(coverages)),
        "mean_threshold": float(np.mean([t for t in thresholds if np.isfinite(t)]))
        if any(np.isfinite(thresholds))
        else float("inf"),
        "abstain_all_rate": float(np.mean([c == 0.0 for c in coverages])),
    }


# --- ablations and baselines ----------------------------------------------


def benchmark_scores(
    calib_records: Sequence[dict[str, Any]],
    test_records: Sequence[dict[str, Any]],
    *,
    alpha: float,
    delta: float,
    model: ConfidenceModel | None = None,
) -> dict[str, Any]:
    """Compare the certificate against the three common shortcuts."""
    learned_calib = scores_from_records(calib_records, model)
    learned_test = scores_from_records(test_records, model)
    raw_calib = span_prob_scores(calib_records)
    raw_test = span_prob_scores(test_records)
    calib_losses = losses_from_records(calib_records)
    test_losses = losses_from_records(test_records)

    rows: dict[str, Any] = {}

    # 1. Our method: learned confidence + finite-sample bound.
    ltt = select_threshold(learned_calib, calib_losses, alpha=alpha, delta=delta)
    rows["certis_ltt"] = _row(ltt, learned_test, test_losses, alpha)

    # 2. Same score, naive empirical threshold (no correction).
    naive = naive_threshold(learned_calib, calib_losses, alpha=alpha)
    rows["naive_threshold"] = _row(naive, learned_test, test_losses, alpha)

    # 3. Reader probability alone, with the same certificate.
    ltt_raw = select_threshold(raw_calib, calib_losses, alpha=alpha, delta=delta)
    rows["reader_prob_ltt"] = _row(ltt_raw, raw_test, test_losses, alpha)

    # 4. A fixed, uncalibrated cutoff.
    fixed = fixed_threshold(0.5, alpha=alpha, delta=delta)
    rows["fixed_0.5"] = _row(fixed, learned_test, test_losses, alpha)

    # 5. Coverage-targeted threshold at the coverage our method achieved.
    achieved = rows["certis_ltt"]["coverage"]
    if np.isfinite(achieved) and achieved > 0:
        q = quantile_threshold(learned_calib, coverage=achieved, alpha=alpha, delta=delta)
        rows["coverage_matched_threshold"] = _row(q, learned_test, test_losses, alpha)

    rows["aurc_certis"] = {"aurc": aurc(learned_test, test_losses)}
    rows["aurc_reader_prob"] = {"aurc": aurc(raw_test, test_losses)}
    return rows


def _row(
    controller: RiskController, scores: np.ndarray, losses: np.ndarray, alpha: float
) -> dict[str, Any]:
    point = operating_point(scores, losses, controller.threshold, alpha=alpha)
    return {
        "threshold": controller.threshold,
        "coverage": point.coverage,
        "risk": point.risk,
        "n_answered": point.n_answered,
        "selective_accuracy": point.selective_accuracy,
        "honoured": bool(
            point.n_answered == 0 or (np.isfinite(point.risk) and point.risk <= alpha)
        ),
        "method": controller.method,
    }


# --- feature ablation ------------------------------------------------------


def feature_ablation(
    fit_records: Sequence[dict[str, Any]],
    calib_records: Sequence[dict[str, Any]],
    test_records: Sequence[dict[str, Any]],
    *,
    alphas: Iterable[float],
    delta: float,
    drop: Sequence[str] = ("ce_top1", "ce_margin"),
    grid_size: int = settings.lambda_grid_size,
) -> dict[str, Any]:
    """Refit the confidence model without a feature group and re-certify.

    Answers one question honestly: do the cross-encoder features buy coverage at
    a fixed risk budget, or are they decoration? Both models are fitted on the
    same pool and certified on the same pool; only the test pool is compared.
    """
    keep_all = set(FEATURES)
    keep_reduced = keep_all - set(drop)
    out: dict[str, Any] = {"dropped": list(drop), "variants": {}}
    for name, keep in (("with_features", keep_all), ("without_features", keep_reduced)):
        model = ConfidenceModel().fit(
            [{k: v for k, v in r["features"].items() if k in keep} for r in fit_records],
            [int(r["loss"]) for r in fit_records],
        )
        scores_calib = model.predict_confidence(
            [{k: v for k, v in r["features"].items() if k in keep} for r in calib_records]
        )
        scores_test = model.predict_confidence(
            [{k: v for k, v in r["features"].items() if k in keep} for r in test_records]
        )
        losses_calib = losses_from_records(calib_records)
        losses_test = losses_from_records(test_records)
        rows: list[dict[str, Any]] = []
        for alpha in alphas:
            controller = select_threshold(
                scores_calib,
                losses_calib,
                alpha=float(alpha),
                delta=delta,
                grid_size=grid_size,
            )
            point = operating_point(
                scores_test, losses_test, controller.threshold, alpha=float(alpha)
            )
            rows.append(
                {
                    "alpha": float(alpha),
                    "threshold": controller.threshold,
                    "calib_bound": controller.upper_bound,
                    "coverage": point.coverage,
                    "risk": point.risk,
                    "n_answered": point.n_answered,
                    "honoured": bool(
                        point.n_answered == 0
                        or (np.isfinite(point.risk) and point.risk <= float(alpha))
                    ),
                }
            )
        out["variants"][name] = {
            "n_features": len(keep),
            "auroc": auroc(scores_test, 1.0 - losses_test),
            "aurc": aurc(scores_test, losses_test),
            "operating_points": rows,
        }
    return out


# --- shift ----------------------------------------------------------------


def shift_experiment(
    calib_records: Sequence[dict[str, Any]],
    deploy_records: Sequence[dict[str, Any]],
    *,
    alpha: float,
    delta: float,
    model: ConfidenceModel | None = None,
    adaptation_size: int = 300,
    seed: int = 7,
) -> dict[str, Any]:
    """What happens when the deployment mix stops matching calibration.

    Calibration is performed on a draw whose answerability mix matches the
    source pool; deployment is a pool with a different mix.  We report the risk
    at the source threshold, then recalibrate on ``adaptation_size`` labelled
    deployment questions and report both again.
    """
    calib_scores = scores_from_records(calib_records, model)
    calib_losses = losses_from_records(calib_records)
    deploy_scores = scores_from_records(deploy_records, model)
    deploy_losses = losses_from_records(deploy_records)

    controller = select_threshold(calib_scores, calib_losses, alpha=alpha, delta=delta)
    before = operating_point(deploy_scores, deploy_losses, controller.threshold, alpha=alpha)

    rng = np.random.default_rng(seed)
    k = min(adaptation_size, len(deploy_records))
    adapt_idx = rng.choice(len(deploy_records), size=k, replace=False)
    adapted = select_threshold(
        deploy_scores[adapt_idx], deploy_losses[adapt_idx], alpha=alpha, delta=delta
    )
    rest_idx = np.setdiff1d(np.arange(len(deploy_records)), adapt_idx)
    after = operating_point(
        deploy_scores[rest_idx], deploy_losses[rest_idx], adapted.threshold, alpha=alpha
    )

    return {
        "alpha": alpha,
        "source_threshold": controller.threshold,
        "source_bound": controller.upper_bound,
        "before": {
            "threshold": controller.threshold,
            "coverage": before.coverage,
            "risk": before.risk,
            "n_answered": before.n_answered,
            "honoured": bool(
                before.n_answered == 0 or (np.isfinite(before.risk) and before.risk <= alpha)
            ),
        },
        "after": {
            "threshold": adapted.threshold,
            "coverage": after.coverage,
            "risk": after.risk,
            "n_answered": after.n_answered,
            "honoured": bool(
                after.n_answered == 0 or (np.isfinite(after.risk) and after.risk <= alpha)
            ),
        },
        "adaptation_size": int(k),
    }


# --- latency and cost ------------------------------------------------------


def latency_and_cost(
    records: Sequence[dict[str, Any]], *, cpu_hour_usd: float = 0.10
) -> dict[str, Any]:
    """Latency percentiles and a published, explicit cost model.

    The dollar figure is a *stated assumption* (a rented vCPU-hour), not a
    measured cloud bill.  It is included because a guarantee with no cost is not
    an engineering decision.
    """
    latencies = [float(r["latency_ms"]) for r in records]
    summary = latency_summary(latencies)
    mean_seconds = float(np.mean(latencies)) / 1000.0 if latencies else float("nan")
    summary["cpu_seconds_per_query"] = mean_seconds
    summary["cpu_hours_per_1k"] = mean_seconds * 1000 / 3600
    summary["usd_per_1k_at_assumed_rate"] = summary["cpu_hours_per_1k"] * cpu_hour_usd
    summary["assumed_cpu_hour_usd"] = cpu_hour_usd
    return summary


def group_report(
    records: Sequence[dict[str, Any]],
    controller: RiskController,
    *,
    model: ConfidenceModel | None = None,
) -> dict[str, dict[str, float]]:
    scores = scores_from_records(records, model)
    losses = losses_from_records(records)
    groups = np.asarray(["unanswerable" if r["is_impossible"] else "answerable" for r in records])
    return subgroup_report(scores, losses, groups, controller.threshold, controller.alpha)


def risk_coverage_points(
    records: Sequence[dict[str, Any]], *, model: ConfidenceModel | None = None, n: int = 60
) -> dict[str, list[float]]:
    scores = scores_from_records(records, model)
    losses = losses_from_records(records)
    curve = risk_coverage_curve(scores, losses, points=n)
    raw = np.asarray([r["features"].get("span_prob", 0.0) for r in records])
    curve_raw = risk_coverage_curve(raw, losses, points=n)
    return {
        "coverage": curve["coverage"],
        "risk": curve["risk"],
        "reader_coverage": curve_raw["coverage"],
        "reader_risk": curve_raw["risk"],
    }


def error_taxonomy(records: Sequence[dict[str, Any]], threshold: float) -> dict[str, int]:
    """Failure buckets for committed answers, plus abstention reasons."""
    buckets: dict[str, int] = {
        "committed_correct": 0,
        "committed_wrong_retrieval_miss": 0,
        "committed_wrong_reader": 0,
        "committed_wrong_unanswerable": 0,
        "abstained_below_threshold": 0,
        "abstained_no_span": 0,
    }
    for record in records:
        committed = record["confidence"] >= threshold and bool(record["answer"])
        if not committed:
            key = "abstained_no_span" if not record["answer"] else "abstained_below_threshold"
            buckets[key] += 1
            continue
        if record["correct"]:
            buckets["committed_correct"] += 1
        elif record["is_impossible"]:
            buckets["committed_wrong_unanswerable"] += 1
        elif not record["recall"]:
            buckets["committed_wrong_retrieval_miss"] += 1
        else:
            buckets["committed_wrong_reader"] += 1
    return buckets


def controller_table(controllers: dict[float, RiskController]) -> list[dict[str, Any]]:
    return [{"alpha": a, **asdict(c)} for a, c in sorted(controllers.items())]


def confidence_ci(records: Sequence[dict[str, Any]], threshold: float) -> tuple[float, float]:
    n = sum(1 for r in records if r["confidence"] >= threshold)
    k = sum(1 for r in records if r["confidence"] >= threshold and not r["correct"])
    return clopper_pearson_ci(k, n) if n else (float("nan"), float("nan"))


__all__ = [
    "FEATURES",
    "auroc",
    "benchmark_scores",
    "calibrate",
    "controller_table",
    "error_taxonomy",
    "evaluate_controllers",
    "group_report",
    "latency_and_cost",
    "reader_summary",
    "resample_guarantee",
    "risk_at_coverage",
    "risk_coverage_points",
    "scores_from_records",
    "shift_experiment",
    "span_prob_scores",
]
