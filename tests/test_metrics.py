"""Metrics: AUROC, ECE, Brier, AURC, latency summaries, subgroup reports."""

from __future__ import annotations

import numpy as np
import pytest

from certis.eval.metrics import (
    auroc,
    brier_score,
    expected_calibration_error,
    latency_summary,
    subgroup_report,
)
from certis.risk_control import operating_point, risk_coverage_curve


class TestAuroc:
    def test_perfect_separation(self) -> None:
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        labels = np.array([0, 0, 1, 1])
        assert auroc(scores, labels) == 1.0

    def test_reversed_separation(self) -> None:
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        labels = np.array([0, 0, 1, 1])
        assert auroc(scores, labels) == 0.0

    def test_ties_are_half(self) -> None:
        scores = np.array([0.5, 0.5, 0.5, 0.5])
        labels = np.array([0, 1, 0, 1])
        assert auroc(scores, labels) == pytest.approx(0.5)

    def test_single_class_is_nan(self) -> None:
        assert np.isnan(auroc(np.array([0.1, 0.2]), np.array([1, 1])))


class TestCalibration:
    def test_perfect_calibration(self) -> None:
        confidences = np.full(100, 0.5)
        correct = np.array([0, 1] * 50)
        assert expected_calibration_error(confidences, correct, bins=5) == pytest.approx(0.0)

    def test_maximal_miscalibration(self) -> None:
        confidences = np.full(100, 0.9)
        correct = np.zeros(100)
        assert expected_calibration_error(confidences, correct) == pytest.approx(0.9)

    def test_brier(self) -> None:
        assert brier_score(np.array([0.5, 0.5]), np.array([1, 0])) == pytest.approx(0.25)

    def test_empty_inputs(self) -> None:
        empty = np.array([])
        assert np.isnan(expected_calibration_error(empty, empty))
        assert np.isnan(brier_score(empty, empty))


class TestRiskCoverage:
    def test_monotone_thresholding_covers_everything_at_minimum(self) -> None:
        scores = np.linspace(0, 1, 100)
        losses = (scores < 0.5).astype(float)
        point = operating_point(scores, losses, 0.0, alpha=0.1)
        assert point.coverage == 1.0

    def test_ordering_improves_risk(self) -> None:
        rng = np.random.default_rng(0)
        scores = rng.uniform(size=2000)
        losses = (rng.uniform(size=2000) < 0.7 * (1 - scores)).astype(float)
        curve = risk_coverage_curve(scores, losses, points=20)
        assert curve["risk"][0] < curve["risk"][-1]

    def test_empty(self) -> None:
        curve = risk_coverage_curve(np.array([]), np.array([]))
        assert curve == {"coverage": [], "risk": []}


class TestLatency:
    def test_percentiles(self) -> None:
        values = [100.0] * 99 + [1000.0]
        summary = latency_summary(values)
        assert summary["p50_ms"] == pytest.approx(100.0)
        assert summary["p99_ms"] >= 100.0
        assert summary["n"] == 100.0

    def test_empty(self) -> None:
        assert latency_summary([]) == {}


class TestSubgroups:
    def test_reports_per_group_risk(self) -> None:
        rng = np.random.default_rng(1)
        scores = rng.uniform(size=400)
        losses = (rng.uniform(size=400) < 0.3).astype(float)
        groups = np.array(["a"] * 200 + ["b"] * 200)
        report = subgroup_report(scores, losses, groups, threshold=0.2, alpha=0.1)
        assert set(report) == {"a", "b"}
        assert report["a"]["n"] == 200
        assert 0.0 <= report["a"]["risk"] <= 1.0
