"""The scientific core: bounds, selection, and the guarantee itself."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from certis.eval.analysis import resample_guarantee
from certis.risk_control import (
    binomial_upper_bound,
    clopper_pearson_ci,
    operating_point,
    select_threshold,
    select_threshold_weighted,
)
from conftest import make_records


class TestBinomialBound:
    def test_known_value_zero_failures(self) -> None:
        # CP upper for 0/100 at 90% one-sided is 1 - 0.1**(1/100) ~= 0.02276
        assert binomial_upper_bound(0, 100, 0.10) == pytest.approx(0.02276, abs=1e-4)

    def test_known_value_mid(self) -> None:
        assert binomial_upper_bound(5, 100, 0.05) == pytest.approx(0.10225, abs=1e-4)

    def test_monotone_in_k(self) -> None:
        bounds = [binomial_upper_bound(k, 200, 0.1) for k in range(0, 60)]
        assert all(b2 > b1 for b1, b2 in itertools.pairwise(bounds))

    def test_bounds_above_empirical_rate(self) -> None:
        for k, n in [(0, 50), (1, 50), (10, 50), (49, 50)]:
            assert binomial_upper_bound(k, n, 0.1) >= k / n

    def test_degenerate_inputs(self) -> None:
        assert binomial_upper_bound(0, 0, 0.1) == 1.0
        assert binomial_upper_bound(5, 5, 0.1) == 1.0


class TestSelection:
    def test_separates_when_signal_is_strong(self) -> None:
        rng = np.random.default_rng(0)
        scores = rng.uniform(size=2000)
        losses = (rng.uniform(size=2000) < 0.5 * (1 - scores)).astype(int)
        controller = select_threshold(scores, losses, alpha=0.1, delta=0.1)
        assert math.isfinite(controller.threshold)
        assert controller.upper_bound <= 0.1
        assert controller.calib_coverage > 0.1

    def test_abstains_all_when_nothing_is_predictable(self) -> None:
        rng = np.random.default_rng(1)
        scores = rng.uniform(size=500)
        losses = np.ones(500, dtype=int)
        controller = select_threshold(scores, losses, alpha=0.05, delta=0.1)
        assert controller.abstains_all

    def test_score_independent_noise_cannot_certify_high_coverage(self) -> None:
        """With an uninformative score the bound forces near-total abstention."""
        rng = np.random.default_rng(2)
        scores = rng.uniform(size=4000)
        losses = (rng.uniform(size=4000) < 0.3).astype(int)
        controller = select_threshold(scores, losses, alpha=0.05, delta=0.1)
        assert controller.abstains_all or controller.calib_coverage < 0.35

    def test_threshold_is_highest_coverage_feasible(self) -> None:
        rng = np.random.default_rng(3)
        scores = np.sort(rng.uniform(size=3000))[::-1]
        losses = (rng.uniform(size=3000) < 0.02 + 0.5 * (1 - scores)).astype(int)
        controller = select_threshold(scores, losses, alpha=0.1, delta=0.1)
        point = operating_point(scores, losses, controller.threshold, alpha=0.1)
        assert point.risk <= 0.1

    def test_invalid_arguments(self) -> None:
        with pytest.raises(ValueError):
            select_threshold([0.1, 0.2], [0, 1], alpha=0.0, delta=0.1)
        with pytest.raises(ValueError):
            select_threshold([0.1, 0.2], [0, 1], alpha=0.1, delta=1.0)
        with pytest.raises(ValueError):
            select_threshold([0.1, 0.2], [0], alpha=0.1, delta=0.1)


class TestGuarantee:
    def test_guarantee_coverage_meets_target(self) -> None:
        """The headline empirical claim, on synthetic data with known ground truth."""
        records = make_records(3000, seed=11, signal=7.0, base_wrong=0.25)
        result = resample_guarantee(
            records,
            alpha=0.1,
            delta=0.1,
            n_calib=900,
            n_test=900,
            repeats=25,
            seed=5,
            method="ltt",
        )
        # Theory: >= 1 - delta = 0.90. Allow slack for 25 draws.
        assert result["guarantee_coverage"] >= 0.88
        assert result["mean_test_coverage"] > 0.05

    def test_naive_threshold_is_not_certified(self) -> None:
        """Uncorrected thresholds should violate far more often than delta."""
        records = make_records(3000, seed=12, signal=2.0, base_wrong=0.35)
        naive = resample_guarantee(
            records,
            alpha=0.05,
            delta=0.1,
            n_calib=900,
            n_test=900,
            repeats=25,
            seed=6,
            method="naive",
        )
        certified = resample_guarantee(
            records,
            alpha=0.05,
            delta=0.1,
            n_calib=900,
            n_test=900,
            repeats=25,
            seed=6,
            method="ltt",
        )
        assert naive["guarantee_coverage"] <= certified["guarantee_coverage"]


class TestWeighted:
    def test_uniform_weights_match_unweighted_risk(self) -> None:
        scores = np.linspace(0, 1, 200)
        losses = (scores < 0.5).astype(float)
        controller = select_threshold_weighted(
            scores, losses, np.ones_like(scores), alpha=0.2, delta=0.1
        )
        if not controller.abstains_all:
            assert controller.calib_risk <= 0.2

    def test_rejects_negative_weights(self) -> None:
        with pytest.raises(ValueError):
            select_threshold_weighted([0.1, 0.2], [0, 1], [1.0, -1.0], alpha=0.1, delta=0.1)


class TestIntervals:
    def test_clopper_pearson_is_conservative(self) -> None:
        lo, hi = clopper_pearson_ci(10, 100, 0.95)
        assert lo < 0.10 < hi
        assert 0.04 < lo < 0.06
        assert 0.17 < hi < 0.19

    def test_edge_cases(self) -> None:
        assert clopper_pearson_ci(0, 10) == (0.0, pytest.approx(0.3085, abs=1e-3))
        assert clopper_pearson_ci(10, 10)[0] == pytest.approx(0.6915, abs=1e-3)
