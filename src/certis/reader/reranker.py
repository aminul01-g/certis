"""Cross-encoder passage scorer.

A bi-encoder ranks passages independently of the question (the question vector is
computed once), which is cheap but blunt. A cross-encoder reads the pair
together, so its score measures whether *this* passage actually answers *this*
question. That is a different quantity from retrieval similarity, and the
evaluation measures it separately: as a standalone confidence signal it is
weaker than the reader's span probability, but in the top decile of its ranking
it is dramatically purer.

Scores are not probabilities; the confidence model consumes them as features.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from certis.config import settings
from certis.logging import get_logger

log = get_logger("certis.reranker")


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str | None = None,
        *,
        max_length: int = 256,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name or settings.reranker_model
        self.max_length = max_length
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self):  # type: ignore[no-untyped-def]
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, max_length=self.max_length, device="cpu")
            log.info("reranker.loaded", model=self.model_name)
        return self._model

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        return self.score_pairs([(question, p) for p in passages])

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        prepared = [(q, passage[:2000]) for q, passage in pairs]
        scores = self.model.predict(prepared, batch_size=self.batch_size, show_progress_bar=False)
        return [float(s) for s in np.asarray(scores).reshape(-1)]

    def summary(self, question: str, passages: Sequence[str]) -> tuple[float, float]:
        """Top score and the gap to the runner-up, in that order."""
        scores = self.score(question, passages)
        if not scores:
            return 0.0, 0.0
        top = max(scores)
        rest = sorted(scores)[:-1]
        margin = top - max(rest) if rest else 0.0
        return top, margin
