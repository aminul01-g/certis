"""Core data structures shared by the pipeline, the evaluator and the API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Passage:
    """A retrievable unit of evidence. ``pid`` is content-addressed."""

    pid: str
    title: str
    text: str


@dataclass(frozen=True, slots=True)
class QAExample:
    """One evaluation question with its gold answers and gold passage(s)."""

    qid: str
    question: str
    answers: tuple[str, ...]
    is_impossible: bool
    gold_pids: tuple[str, ...]
    title: str

    @property
    def has_answer(self) -> bool:
        return not self.is_impossible and bool(self.answers)


@dataclass(frozen=True, slots=True)
class RetrievalHit:
    pid: str
    score: float
    rank: int
    source: str = "hybrid"


@dataclass(frozen=True, slots=True)
class SpanCandidate:
    """A reader output for one (question, passage) pair."""

    pid: str
    text: str
    score: float
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Prediction:
    """A full answer decision, including the evidence and the confidence inputs."""

    qid: str
    question: str
    answer: str | None
    confidence: float
    features: dict[str, float] = field(default_factory=dict)
    evidence_pid: str | None = None
    evidence_text: str | None = None
    evidence_title: str | None = None
    retrieved: tuple[RetrievalHit, ...] = ()
    latency_ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "qid": self.qid,
            "question": self.question,
            "answer": self.answer,
            "confidence": self.confidence,
            "features": self.features,
            "evidence_pid": self.evidence_pid,
            "evidence_text": self.evidence_text,
            "evidence_title": self.evidence_title,
            "retrieved": [
                {"pid": h.pid, "score": h.score, "rank": h.rank, "source": h.source}
                for h in self.retrieved
            ],
            "latency_ms": self.latency_ms,
        }
