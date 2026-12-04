"""Evaluation metrics: risk-coverage statistics, calibration, latency, guarantee checks.

Every number the paper/report cites is produced here, from cached per-question
predictions, so a table can be regenerated without touching a model.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from certis.risk_control import (
    OperatingPoint,
    binomial_upper_bound,
    clopper_pearson_ci,
    operating_point,
)


def expected_calibration_error(
    confidences: np.ndarray, correct: np.ndarray, bins: int = 10
) -> float:
    """ECE over all questions, answered or not, using equal-width bins.

    Reported as a diagnostic of the confidence score, not as a guarantee: the
    guarantee statement is about the committed set, and ECE is about the score
    on the whole population.  Conflating the two is the standard error this
    project exists to avoid.
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if confidences.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in itertools.pairwise(edges):
        mask = (confidences >= lo) & (confidences < hi if hi < 1.0 else confidences <= hi)
        if not mask.any():
            continue
        gap = abs(correct[mask].mean() - confidences[mask].mean())
        total += gap * mask.sum() / confidences.size
    return float(total)


def brier_score(confidences: np.ndarray, correct: np.ndarray) -> float:
    confidences = np.asarray(confidences, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if confidences.size == 0:
        return float("nan")
    return float(np.mean((confidences - correct) ** 2))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUROC with tie handling (Mann-Whitney U)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < scores.size:
        j = i
        while j + 1 < scores.size and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    rank_sum = ranks[labels == 1].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@dataclass(frozen=True, slots=True)
class GuaranteeResult:
    """Outcome of one calibration draw, measured on a disjoint test set."""

    alpha: float
    threshold: float
    calib_bound: float
    test_risk: float
    test_coverage: float
    n_test_answered: int
    honoured: bool


def evaluate_guarantee(
    calib_scores: np.ndarray,
    calib_losses: np.ndarray,
    test_scores: np.ndarray,
    test_losses: np.ndarray,
    threshold: float,
    alpha: float,
    calib_bound: float,
) -> GuaranteeResult:
    point = operating_point(test_scores, test_losses, threshold, alpha=alpha)
    honoured = bool(np.isfinite(point.risk) and point.risk <= alpha)
    return GuaranteeResult(
        alpha=alpha,
        threshold=threshold,
        calib_bound=calib_bound,
        test_risk=point.risk,
        test_coverage=point.coverage,
        n_test_answered=point.n_answered,
        honoured=honoured,
    )


def guarantee_coverage_summary(honoured: list[bool], *, level: float = 0.95) -> dict[str, float]:
    """Fraction of independent calibration draws whose test risk met alpha."""
    n = len(honoured)
    k = int(sum(honoured))
    lo, hi = clopper_pearson_ci(k, n, level)
    per_draw = k / n if n else float("nan")
    return {
        "n_draws": float(n),
        "n_honoured": float(k),
        "guarantee_coverage": per_draw,
        "ci_low": lo,
        "ci_high": hi,
        "clopper_pearson_level": level,
    }


def latency_summary(latencies_ms: list[float]) -> dict[str, float]:
    values = np.asarray(latencies_ms, dtype=np.float64)
    if values.size == 0:
        return {}
    return {
        "p50_ms": float(np.percentile(values, 50)),
        "p90_ms": float(np.percentile(values, 90)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "mean_ms": float(values.mean()),
        "throughput_qps_single_thread": float(1000.0 / values.mean()),
        "n": float(values.size),
    }


def answered_risk_ci(k: int, n: int, *, level: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson interval on the test risk among committed answers."""
    return clopper_pearson_ci(int(k), int(n), level)


def subgroup_report(
    scores: np.ndarray,
    losses: np.ndarray,
    groups: np.ndarray,
    threshold: float,
    alpha: float,
) -> dict[str, dict[str, float]]:
    """Per-group operating point: reported, never guaranteed (see LIMITATIONS)."""
    out: dict[str, dict[str, float]] = {}
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        point: OperatingPoint = operating_point(scores[mask], losses[mask], threshold, alpha=alpha)
        out[str(group)] = {
            "n": float(point.n),
            "n_answered": float(point.n_answered),
            "coverage": point.coverage,
            "risk": point.risk,
            "selective_accuracy": point.selective_accuracy,
            "risk_upper_ci": (
                clopper_pearson_ci(point.n_wrong, point.n_answered)[1]
                if point.n_answered
                else float("nan")
            ),
        }
    return out


def risk_at_coverage(scores: ArrayLike, losses: ArrayLike, coverage: float) -> float:
    """Risk at a fixed coverage — used for a coverage-matched comparison."""
    order = np.argsort(-np.asarray(scores))
    n = max(1, round(coverage * len(order)))
    return float(np.asarray(losses)[order[:n]].mean())


def binomial_bound_for(k: int, n: int, delta: float) -> float:
    return binomial_upper_bound(k, n, delta)
