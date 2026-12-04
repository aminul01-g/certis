"""Confidence model: feature construction, agreement, fit/predict/persistence."""

from __future__ import annotations

import numpy as np
import pytest

from certis.confidence import (
    FEATURES,
    ConfidenceModel,
    ReaderSignals,
    agreement_fraction,
    build_features,
    to_matrix,
)
from conftest import make_records


def signals(**overrides) -> ReaderSignals:
    base = {
        "span_prob": 0.8,
        "null_prob": 0.2,
        "agreement": 0.5,
        "answer_len": 6,
        "evidence_rank": 0,
        "retrieval_top1": 0.03,
        "retrieval_top2": 0.02,
        "dense_top1": 0.7,
    }
    base.update(overrides)
    return ReaderSignals(**base)


class TestFeatures:
    def test_all_features_present_and_finite(self) -> None:
        features = build_features("Who wrote it?", "Charles Dickens", signals())
        assert set(features) == set(FEATURES)
        assert all(np.isfinite(v) for v in features.values())

    def test_answer_contained_in_question_is_flagged(self) -> None:
        features = build_features("Who wrote the book?", "the book", signals())
        assert features["answer_in_question"] == 1.0

    def test_answer_longer_than_cap_is_clipped(self) -> None:
        features = build_features("q?", "x" * 400, signals(answer_len=400))
        assert features["answer_len"] == 1.0

    def test_margin_is_relative(self) -> None:
        features = build_features("q?", "a", signals(retrieval_top1=0.04, retrieval_top2=0.02))
        assert features["retrieval_margin"] == pytest.approx(0.5)

    def test_zero_top1_does_not_divide_by_zero(self) -> None:
        features = build_features("q?", "a", signals(retrieval_top1=0.0, retrieval_top2=0.0))
        assert np.isfinite(features["retrieval_margin"])

    def test_matrix_order_is_stable(self) -> None:
        rows = [build_features("q?", "a", signals()) for _ in range(3)]
        matrix = to_matrix(rows)
        assert matrix.shape == (3, len(FEATURES))


class TestAgreement:
    def test_identical_answers_agree(self) -> None:
        assert agreement_fraction("Paris", ["paris", "PARIS."]) == 1.0

    def test_no_agreement(self) -> None:
        assert agreement_fraction("Paris", ["Berlin"]) == 0.0

    def test_partial_agreement(self) -> None:
        assert agreement_fraction("Paris", ["Paris", "Berlin", "Paris"]) == pytest.approx(2 / 3)

    def test_none_never_agrees(self) -> None:
        assert agreement_fraction(None, ["Paris"]) == 0.0

    def test_empty_alternatives(self) -> None:
        assert agreement_fraction("Paris", []) == 0.0


class TestModel:
    def test_learns_separation(self) -> None:
        rng = np.random.default_rng(0)
        rows, labels = [], []
        for _ in range(600):
            correct = bool(rng.random() < 0.5)
            span = rng.normal(2.0 if correct else 0.0, 1.0)
            rows.append({"span_prob": float(span), **dict.fromkeys(FEATURES[1:], 0.0)})
            labels.append(0 if correct else 1)  # loss
        model = ConfidenceModel().fit(rows, labels)
        high = model.predict_one({"span_prob": 3.0, **dict.fromkeys(FEATURES[1:], 0.0)})
        low = model.predict_one({"span_prob": -1.0, **dict.fromkeys(FEATURES[1:], 0.0)})
        assert high > low

    def test_degenerate_labels_fall_back_to_constant(self) -> None:
        rows = [{"span_prob": 0.5, **dict.fromkeys(FEATURES[1:], 0.0)} for _ in range(10)]
        model = ConfidenceModel().fit(rows, [0] * 10)
        assert model.predict_one(rows[0]) == 0.5

    def test_empty_fit_raises(self) -> None:
        with pytest.raises(ValueError):
            ConfidenceModel().fit([], [])

    def test_roundtrip(self, tmp_path) -> None:
        records = make_records(300, seed=9)
        rows = [r["features"] for r in records]
        labels = [int(r["loss"]) for r in records]
        model = ConfidenceModel().fit(rows, labels)
        path = tmp_path / "confidence.pkl"
        model.save(path)
        loaded = ConfidenceModel.load(path)
        assert np.allclose(
            model.predict_confidence(rows[:20]), loaded.predict_confidence(rows[:20])
        )

    def test_probabilities_are_bounded(self, records) -> None:
        model = ConfidenceModel().fit(
            [r["features"] for r in records], [int(r["loss"]) for r in records]
        )
        scores = model.predict_confidence([r["features"] for r in records[:200]])
        assert np.all((scores >= 0.0) & (scores <= 1.0))
