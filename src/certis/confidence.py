"""Confidence model: a small, auditable stack over reader and retrieval signals.

The model maps a handful of interpretable features to a score in [0, 1].  It is
*not* required to be calibrated for the guarantee to hold — the guarantee comes
from the threshold selection — but a monotone, better-ordered score buys
coverage at a fixed risk, which is what the ablation measures.

Every feature is computed without access to gold answers.  Anything derived from
the gold answer would invalidate the exchangeability argument, so the feature
builder takes a ``Prediction`` and the corpus only.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler

from certis.logging import get_logger
from certis.text import normalize_answer, tokenize
from certis.types import Prediction

log = get_logger("certis.confidence")

FEATURES: tuple[str, ...] = (
    "span_prob",
    "null_prob",
    "retrieval_top1",
    "retrieval_margin",
    "dense_top1",
    "answer_agreement",
    "answer_len",
    "answer_in_question",
    "evidence_rank",
    "ce_top1",
    "ce_margin",
)


@dataclass(frozen=True, slots=True)
class ReaderSignals:
    """Raw reader output for the chosen and alternative passages."""

    span_prob: float
    null_prob: float
    agreement: float
    answer_len: int
    evidence_rank: int
    retrieval_top1: float
    retrieval_top2: float
    dense_top1: float
    ce_top1: float = 0.0
    ce_margin: float = 0.0


def build_features(question: str, answer: str | None, signals: ReaderSignals) -> dict[str, float]:
    """Nine features, all answer-free except the candidate span itself."""
    margin = (signals.retrieval_top1 - signals.retrieval_top2) / max(
        abs(signals.retrieval_top1), 1e-6
    )
    answer_tokens = set(tokenize(answer or "")) - {"the", "a", "an"}
    question_tokens = set(tokenize(question))
    in_question = float(bool(answer_tokens) and answer_tokens <= question_tokens)
    return {
        "span_prob": float(signals.span_prob),
        "null_prob": float(signals.null_prob),
        "retrieval_top1": float(signals.retrieval_top1),
        "retrieval_margin": float(margin),
        "dense_top1": float(signals.dense_top1),
        "answer_agreement": float(signals.agreement),
        "answer_len": min(signals.answer_len, 80) / 80.0,
        "answer_in_question": in_question,
        "evidence_rank": float(signals.evidence_rank),
        "ce_top1": float(signals.ce_top1),
        "ce_margin": float(signals.ce_margin),
    }


def agreement_fraction(answer: str | None, alternatives: Sequence[str | None]) -> float:
    """Share of retrieved passages whose best span matches the chosen answer.

    Passage agreement is the cheapest cross-passage consistency signal available
    without a second model, and it is the one that separates "the reader found
    this in one place" from "the corpus keeps saying it".
    """
    if answer is None or not normalize_answer(answer):
        return 0.0
    if not alternatives:
        return 0.0
    target = normalize_answer(answer)
    matches = sum(1 for alt in alternatives if alt and normalize_answer(alt) == target)
    return matches / len(alternatives)


def to_matrix(feature_dicts: Iterable[dict[str, float]]) -> np.ndarray:
    rows = [[fd.get(name, 0.0) for name in FEATURES] for fd in feature_dicts]
    return np.asarray(rows, dtype=np.float64)


class ConfidenceModel:
    """Standardised logistic regression over ``FEATURES``."""

    def __init__(self) -> None:
        self._pipeline: SkPipeline = SkPipeline(
            [
                ("scale", StandardScaler()),
                ("lr", LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")),
            ]
        )
        self._fitted = False

    def fit(self, features: Sequence[dict[str, float]], losses: Sequence[int]) -> ConfidenceModel:
        X = to_matrix(features)
        y = np.asarray(losses, dtype=np.int64)
        if X.shape[0] == 0:
            raise ValueError("cannot fit confidence model on zero rows")
        if len(np.unique(y)) < 2:
            # Degenerate labels: fall back to a constant score so the pipeline
            # still runs and the risk controller abstains everything.
            log.warning("confidence.degenerate_labels", n=int(y.size), unique=len(np.unique(y)))
            self._fitted = False
            return self
        self._pipeline.fit(X, y)
        self._fitted = True
        coefs = dict(
            zip(FEATURES, self._pipeline.named_steps["lr"].coef_[0].round(4), strict=False)
        )
        log.info("confidence.fitted", n=int(y.size), coefficients=coefs)
        return self

    def predict_confidence(self, features: Sequence[dict[str, float]]) -> np.ndarray:
        """P(correct) per row; constant 0.5 if the model could not be fitted."""
        X = to_matrix(features)
        if not self._fitted:
            return np.full(X.shape[0], 0.5)
        proba = self._pipeline.predict_proba(X)[:, 1]
        # predict_proba[:, 1] is P(wrong); confidence is 1 - that.
        return np.asarray(1.0 - proba, dtype=np.float64)

    def predict_one(self, features: dict[str, float]) -> float:
        return float(self.predict_confidence([features])[0])

    # -- persistence --------------------------------------------------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(
                {"pipeline": self._pipeline, "fitted": self._fitted, "features": FEATURES},
                fh,
                protocol=5,
            )

    @classmethod
    def load(cls, path: Path) -> ConfidenceModel:
        with path.open("rb") as fh:
            blob = pickle.load(fh)
        model = cls()
        model._pipeline = blob["pipeline"]
        model._fitted = bool(blob["fitted"])
        if tuple(blob.get("features", FEATURES)) != FEATURES:
            raise ValueError("confidence model feature order does not match this code version")
        return model


def features_from_prediction(pred: Prediction) -> dict[str, float]:
    """Convenience for evaluating cached predictions."""
    return {name: float(pred.features.get(name, 0.0)) for name in FEATURES}
