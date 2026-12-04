"""Analysis helpers: capacity summaries, taxonomy, shift, cost model."""

from __future__ import annotations

import numpy as np
import pytest

from certis.eval import analysis
from certis.risk_control import select_threshold
from conftest import make_records


class TestReaderSummary:
    def test_counts_and_rates(self) -> None:
        records = make_records(400, seed=2)
        for i, record in enumerate(records[:200]):
            record["is_impossible"] = bool(i % 2)
        summary = analysis.reader_summary(records)
        assert summary["n"] == 400
        assert summary["n_impossible"] == 100
        assert 0.0 <= summary["recall_at_k"] <= 1.0
        assert 0.0 <= summary["ece"] <= 1.0
        assert 0.0 <= summary["aurc"] <= 1.0


class TestCalibrateAndEvaluate:
    def test_controllers_cover_requested_alphas(self) -> None:
        calib = make_records(900, seed=5)
        controllers = analysis.calibrate(calib, [0.1, 0.2], delta=0.1)
        assert set(controllers) == {0.1, 0.2}
        test = make_records(900, seed=6)
        rows = analysis.evaluate_controllers(controllers, test)
        assert len(rows) == 2
        assert all(row["n_answered"] >= 0 for row in rows)

    def test_honoured_flag_is_consistent_with_risk(self) -> None:
        calib = make_records(900, seed=7)
        test = make_records(900, seed=8)
        controllers = analysis.calibrate(calib, [0.1], delta=0.1)
        for row in analysis.evaluate_controllers(controllers, test):
            assert row["honoured"] == (
                np.isfinite(row["test_risk"]) and row["test_risk"] <= row["alpha"]
            )


class TestBenchmarks:
    def test_reports_every_baseline(self) -> None:
        calib = make_records(900, seed=9)
        test = make_records(900, seed=10)
        table = analysis.benchmark_scores(calib, test, alpha=0.1, delta=0.1)
        for key in ("certis_ltt", "naive_threshold", "reader_prob_ltt", "fixed_0.5"):
            assert key in table
        assert table["certis_ltt"]["coverage"] >= 0.0
        assert "aurc_certis" in table


class TestShift:
    def test_reports_before_and_after(self) -> None:
        source = make_records(800, seed=11, signal=8.0, base_wrong=0.1)
        deploy = make_records(800, seed=12, signal=8.0, base_wrong=0.6)
        result = analysis.shift_experiment(
            source, deploy, alpha=0.2, delta=0.1, adaptation_size=200
        )
        assert set(result["before"]) >= {"threshold", "coverage", "risk", "honoured"}
        assert set(result["after"]) >= {"threshold", "coverage", "risk", "honoured"}
        assert result["adaptation_size"] == 200
        assert np.isfinite(result["before"]["risk"])
        assert result["before"]["coverage"] > 0.0


class TestLatencyCost:
    def test_cost_model_is_explicit(self) -> None:
        records = [{"latency_ms": 500.0}] * 100
        summary = analysis.latency_and_cost(records, cpu_hour_usd=0.2)
        assert summary["cpu_seconds_per_query"] == pytest.approx(0.5)
        assert summary["usd_per_1k_at_assumed_rate"] == pytest.approx(0.5 * 1000 / 3600 * 0.2)
        assert summary["assumed_cpu_hour_usd"] == 0.2


class TestTaxonomy:
    def test_buckets_partition_the_pool(self) -> None:
        records = make_records(60, seed=13)
        records[0]["is_impossible"] = True
        records[1]["answer"] = None
        records[1]["correct"] = False
        buckets = analysis.error_taxonomy(records, threshold=0.4)
        assert sum(buckets.values()) == len(records)
        assert buckets["abstained_no_span"] == 1
        assert buckets["committed_wrong_unanswerable"] >= 0


class TestCurves:
    def test_curve_has_both_scores(self) -> None:
        records = make_records(200, seed=14)
        curve = analysis.risk_coverage_points(records, n=20)
        assert len(curve["coverage"]) == len(curve["risk"]) == 20
        assert len(curve["reader_coverage"]) == 20


class TestSelectionEdge:
    def test_all_abstention_is_reported(self) -> None:
        scores = np.linspace(0, 1, 100)
        losses = np.ones(100)
        controller = select_threshold(scores, losses, alpha=0.01, delta=0.1)
        assert controller.abstains_all
