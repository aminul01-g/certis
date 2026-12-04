"""Pipeline control flow: commit, abstain, no-span, and alpha substitution."""

from __future__ import annotations

import pytest

from certis.pipeline import CertisPipeline
from certis.reader.extractive import ReaderOutput
from certis.retrieval.hybrid import RetrievalResult
from certis.risk_control import RiskController
from certis.types import Passage, RetrievalHit


class FakeIndex:
    def __init__(self, n: int = 3) -> None:
        self._passages = {
            f"p{i}": Passage(pid=f"p{i}", title=f"t{i}", text=f"passage number {i} text")
            for i in range(n)
        }

    def search(self, query: str, k: int = 3) -> RetrievalResult:
        hits = [RetrievalHit(pid=f"p{i}", score=0.03 - 0.001 * i, rank=i) for i in range(3)]
        return RetrievalResult(
            hits=hits,
            scores={
                "fused": {h.pid: h.score for h in hits},
                "dense": {h.pid: 0.5 for h in hits},
                "bm25": {h.pid: 1.0 for h in hits},
            },
        )

    def passages_for(self, hits) -> list[Passage]:
        return [self._passages[h.pid] for h in hits]

    def passage(self, pid: str) -> Passage:
        return self._passages[pid]

    def __len__(self) -> int:
        return len(self._passages)


class FakeReader:
    def __init__(self, texts: list[str] | None = None, probs: list[float] | None = None) -> None:
        self.texts = texts or ["einstein", "einstein", "newton"]
        self.probs = probs or [0.9, 0.8, 0.3]

    def answer_pairs(self, pairs) -> list[ReaderOutput]:
        out = []
        for i, _ in enumerate(pairs):
            text = self.texts[i % len(self.texts)]
            prob = self.probs[i % len(self.probs)]
            out.append(
                ReaderOutput(text=text, span_prob=prob, null_prob=1 - prob, start=0, end=len(text))
            )
        return out


class FixedConfidence:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict_one(self, features) -> float:
        return self.value

    def predict_confidence(self, rows):
        return [self.value for _ in rows]


def controller(threshold: float) -> RiskController:
    return RiskController(
        alpha=0.05,
        delta=0.1,
        threshold=threshold,
        n_calib=900,
        n_answered=100,
        calib_risk=0.01,
        upper_bound=0.03,
        calib_coverage=0.11,
    )


def make_pipeline(
    confidence: float, threshold: float = 0.4, reader: FakeReader | None = None
) -> CertisPipeline:
    return CertisPipeline(
        FakeIndex(),
        reader or FakeReader(),
        FixedConfidence(confidence),
        {0.05: controller(threshold), 0.10: controller(threshold * 0.5)},
    )


class TestDecisions:
    def test_commits_when_confident(self) -> None:
        decision = make_pipeline(0.9).answer("who?", alpha=0.05)
        assert decision.committed
        assert decision.reason == "committed"
        assert decision.prediction.answer == "einstein"
        assert decision.prediction.evidence_pid == "p0"

    def test_abstains_below_threshold(self) -> None:
        decision = make_pipeline(0.1).answer("who?", alpha=0.05)
        assert not decision.committed
        assert decision.reason == "below_threshold"

    def test_no_span_is_not_an_answer(self) -> None:
        reader = FakeReader(texts=["", "", ""], probs=[0.0, 0.0, 0.0])
        decision = make_pipeline(0.99, reader=reader).answer("who?")
        assert not decision.committed
        assert decision.reason == "no_answer"
        assert decision.prediction.answer is None

    def test_empty_span_never_committed_even_at_high_confidence(self) -> None:
        reader = FakeReader(texts=["", "x", ""], probs=[0.0, 0.5, 0.0])
        decision = make_pipeline(0.99, threshold=0.0, reader=reader).answer("who?")
        assert decision.committed
        assert decision.prediction.answer == "x"

    def test_batch_matches_single(self) -> None:
        pipeline = make_pipeline(0.9)
        batch = pipeline.answer_batch(["a?", "b?", "c?"], alpha=0.05)
        singles = [pipeline.answer(q, alpha=0.05) for q in ("a?", "b?", "c?")]
        assert [d.committed for d in batch] == [d.committed for d in singles]
        assert [d.prediction.answer for d in batch] == [d.prediction.answer for d in singles]


class TestAlphas:
    def test_exact_alpha_uses_its_controller(self) -> None:
        pipeline = make_pipeline(0.9)
        assert pipeline.controller_for(0.05).threshold == pytest.approx(0.4)

    def test_unseen_alpha_uses_strongest_weaker_budget(self) -> None:
        pipeline = make_pipeline(0.9)
        chosen = pipeline.controller_for(0.075)
        assert chosen.alpha == pytest.approx(0.05)

    def test_alpha_below_grid_uses_tightest(self) -> None:
        pipeline = make_pipeline(0.9)
        assert pipeline.controller_for(0.001).alpha == pytest.approx(0.05)

    def test_requires_controllers(self) -> None:
        with pytest.raises(ValueError):
            CertisPipeline(FakeIndex(), FakeReader(), FixedConfidence(0.5), {})


class TestFeatures:
    def test_features_are_stored_for_offline_recalibration(self) -> None:
        decision = make_pipeline(0.9).answer("who?")
        assert "span_prob" in decision.prediction.features
        assert "answer_agreement" in decision.prediction.features
        assert "reader_ms" in decision.prediction.features
