"""The answering pipeline: retrieve -> read -> score -> commit or abstain.

Batching is explicit.  Retrieval is per question (the query embedding is one
vector), but reader inference is batched across questions so that a 3,000
question sweep is minutes rather than hours on CPU.  The single-question API is
the same code path with a batch of one, so the measured latency is the deployed
latency, not a benchmark-only variant.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from certis.confidence import (
    ConfidenceModel,
    ReaderSignals,
    agreement_fraction,
    build_features,
)
from certis.config import settings
from certis.logging import get_logger
from certis.reader.extractive import ExtractiveReader, ReaderOutput
from certis.reader.reranker import CrossEncoderReranker
from certis.retrieval.hybrid import HybridIndex, RetrievalResult
from certis.risk_control import RiskController
from certis.types import Prediction

log = get_logger("certis.pipeline")


@dataclass(frozen=True, slots=True)
class Decision:
    prediction: Prediction
    committed: bool
    threshold: float
    alpha: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "answer": self.prediction.answer,
            "confidence": self.prediction.confidence,
            "committed": self.committed,
            "threshold": self.threshold,
            "alpha": self.alpha,
            "reason": self.reason,
            "evidence_pid": self.prediction.evidence_pid,
            "evidence_title": self.prediction.evidence_title,
            "latency_ms": self.prediction.latency_ms,
        }


@dataclass(frozen=True, slots=True)
class _Context:
    """Per-question state carried from retrieval into feature construction."""

    question: str
    result: RetrievalResult
    outputs: list[ReaderOutput]
    retrieval_ms: float
    reader_ms: float
    ce_scores: list[float] = field(default_factory=list)


class CertisPipeline:
    def __init__(
        self,
        index: HybridIndex,
        reader: ExtractiveReader,
        confidence: ConfidenceModel,
        controllers: dict[float, RiskController],
        *,
        top_k: int | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        if not controllers:
            raise ValueError("at least one calibrated alpha is required")
        self.index = index
        self.reader = reader
        self.confidence = confidence
        self.controllers = dict(sorted(controllers.items()))
        self.top_k = top_k or settings.fused_top_k
        # A cross-encoder is optional: the pipeline and every test still work
        # without one, and the ablation measures what it buys.
        self.reranker = reranker

    @classmethod
    def load(cls, artifacts_dir: Path | None = None) -> CertisPipeline:
        base = artifacts_dir or settings.artifacts_dir
        index = HybridIndex.load(base / "index")
        confidence = ConfidenceModel.load(base / "confidence.pkl")
        controllers = load_controllers(base / "risk_controllers.json")
        return cls(
            index, ExtractiveReader(), confidence, controllers, reranker=CrossEncoderReranker()
        )

    # -- public API ---------------------------------------------------------
    def warmup(self) -> float:
        """Run one throwaway question through every stage.

        The first call pays for lazy encoder loading and one-off allocations
        (measured at ~5 s here). Paying it in the readiness probe instead of on
        a user's first request is the difference between a 13 s p95 and a 1 s p95.
        """
        started = time.perf_counter()
        self.answer("warmup question about a city", alpha=self.default_alpha)
        elapsed = time.perf_counter() - started
        log.info("pipeline.warmed", seconds=round(elapsed, 2))
        return elapsed

    @property
    def default_alpha(self) -> float:
        requested = settings.default_alpha
        if requested in self.controllers:
            return requested
        return max(self.controllers)

    def answer(self, question: str, alpha: float | None = None) -> Decision:
        return self.answer_batch([question], alpha=alpha)[0]

    def answer_batch(
        self, questions: Sequence[str], alpha: float | None = None, *, batch_size: int = 32
    ) -> list[Decision]:
        alpha_value = float(alpha if alpha is not None else self.default_alpha)
        controller = self.controller_for(alpha_value)
        decisions: list[Decision] = []
        for start in range(0, len(questions), batch_size):
            chunk = list(questions[start : start + batch_size])
            decisions.extend(self._answer_chunk(chunk, controller, alpha_value))
        return decisions

    # -- internals ----------------------------------------------------------
    def controller_for(self, alpha: float) -> RiskController:
        exact = self.controllers.get(alpha)
        if exact is not None:
            return exact
        stronger = [a for a in self.controllers if a <= alpha]
        key = max(stronger) if stronger else min(self.controllers)
        log.warning("risk.alpha_substituted", requested=alpha, used=key)
        return self.controllers[key]

    def _answer_chunk(
        self, questions: list[str], controller: RiskController, alpha: float
    ) -> list[Decision]:
        contexts: list[_Context] = []
        pairs: list[tuple[str, str]] = []
        owners: list[int] = []
        for qi, question in enumerate(questions):
            retrieval_started = time.perf_counter()
            result = self.index.search(question, k=self.top_k)
            retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
            passages = self.index.passages_for(result.hits)
            for passage in passages:
                pairs.append((question, passage.text))
                owners.append(qi)
            contexts.append(
                _Context(
                    question=question,
                    result=result,
                    outputs=[],
                    retrieval_ms=retrieval_ms,
                    reader_ms=0.0,
                )
            )

        ce_scores: list[float] = []
        if self.reranker is not None and pairs:
            # Score every (question, passage) pair in one batch, mirroring the
            # reader, so the cross-encoder costs one forward pass per chunk.
            ce_pairs = [(questions[o], text) for o, (_, text) in zip(owners, pairs, strict=True)]
            ce_scores = self.reranker.score_pairs(ce_pairs)

        reader_started = time.perf_counter()
        outputs = self.reader.answer_pairs(pairs) if pairs else []
        # Amortise the batch across the questions that shared it, otherwise every
        # question is charged the whole chunk and the reported p50 is fiction.
        reader_ms = (time.perf_counter() - reader_started) * 1000 / max(len(questions), 1)

        cursor = 0
        for qi, ctx in enumerate(contexts):
            n = len(ctx.result.hits)
            contexts[qi] = replace(
                ctx,
                outputs=outputs[cursor : cursor + n],
                reader_ms=reader_ms,
                ce_scores=ce_scores[cursor : cursor + n] if ce_scores else [],
            )
            cursor += n

        decisions: list[Decision] = []
        for ctx in contexts:
            decisions.append(self._decide(ctx, controller, alpha))
        return decisions

    def _decide(self, ctx: _Context, controller: RiskController, alpha: float) -> Decision:
        started_latency = ctx.retrieval_ms + ctx.reader_ms
        passages = self.index.passages_for(ctx.result.hits)
        best_idx = self._best_output_index(ctx.outputs)
        if best_idx is None or not passages:
            prediction = Prediction(
                qid="",
                question=ctx.question,
                answer=None,
                confidence=0.0,
                features={"span_prob": 0.0, "null_prob": 1.0},
                retrieved=tuple(ctx.result.hits),
                latency_ms=started_latency,
            )
            return Decision(prediction, False, controller.threshold, alpha, "no_answer")

        best = ctx.outputs[best_idx]
        fused = ctx.result.scores["fused"]
        top1 = fused.get(ctx.result.hits[0].pid, 0.0) if ctx.result.hits else 0.0
        top2 = fused.get(ctx.result.hits[1].pid, 0.0) if len(ctx.result.hits) > 1 else 0.0
        alternatives = [o.text for i, o in enumerate(ctx.outputs) if i != best_idx and o.text]
        ce_top1, ce_margin = 0.0, 0.0
        if ctx.ce_scores:
            ce_top1 = max(ctx.ce_scores)
            if len(ctx.ce_scores) > 1:
                ordered = sorted(ctx.ce_scores)
                ce_margin = ordered[-1] - ordered[-2]
        signals = ReaderSignals(
            span_prob=best.span_prob,
            null_prob=best.null_prob,
            agreement=agreement_fraction(best.text, alternatives),
            answer_len=len(best.text),
            evidence_rank=best_idx,
            retrieval_top1=top1,
            retrieval_top2=top2,
            dense_top1=ctx.result.scores["dense"].get(passages[best_idx].pid, 0.0),
            ce_top1=ce_top1,
            ce_margin=ce_margin,
        )
        features = build_features(ctx.question, best.text, signals)
        features["retrieval_ms"] = ctx.retrieval_ms
        features["reader_ms"] = ctx.reader_ms
        confidence = self.confidence.predict_one(features)

        passage = passages[best_idx]
        prediction = Prediction(
            qid="",
            question=ctx.question,
            answer=best.text or None,
            confidence=confidence,
            features=features,
            evidence_pid=passage.pid,
            evidence_text=passage.text,
            evidence_title=passage.title,
            retrieved=tuple(ctx.result.hits),
            latency_ms=started_latency,
        )
        committed = bool(best.text) and confidence >= controller.threshold
        reason = (
            "committed" if committed else ("empty_span" if not best.text else "below_threshold")
        )
        return Decision(prediction, committed, controller.threshold, alpha, reason)

    @staticmethod
    def _best_output_index(outputs: Sequence[ReaderOutput]) -> int | None:
        best_idx: int | None = None
        best_prob = -1.0
        for i, out in enumerate(outputs):
            if out.text and out.span_prob > best_prob:
                best_idx, best_prob = i, out.span_prob
        return best_idx


def save_controllers(
    path: Path, controllers: dict[float, RiskController], metadata: dict[str, object] | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_by": "scripts.calibrate",
        "metadata": metadata or {},
        "controllers": [{"alpha": a, **c.to_dict()} for a, c in sorted(controllers.items())],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_controllers(path: Path) -> dict[float, RiskController]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[float, RiskController] = {}
    for row in payload["controllers"]:
        alpha = float(row["alpha"])
        threshold = float(row["threshold"])
        if math.isnan(threshold):
            threshold = math.inf
        out[alpha] = RiskController(
            alpha=alpha,
            delta=float(row["delta"]),
            threshold=threshold,
            n_calib=int(row["n_calib"]),
            n_answered=int(row["n_answered"]),
            calib_risk=float(row["calib_risk"]),
            upper_bound=float(row["upper_bound"]),
            calib_coverage=float(row["calib_coverage"]),
            method=str(row.get("method", "ltt-binomial")),
        )
    return out
