"""Run a pipeline over a question pool and cache per-question predictions.

The cache is the unit of reproduction: the evaluation, the calibration step and
every table in the report are computed from these JSONL files, so the expensive
model work happens exactly once and every downstream number is re-derivable
without a GPU, a network, or a model download.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from certis.config import settings
from certis.data.squad import read_jsonl, write_jsonl
from certis.logging import get_logger
from certis.pipeline import CertisPipeline
from certis.text import best_em, best_f1
from certis.types import QAExample

log = get_logger("certis.eval.runner")


def example_from_row(row: dict[str, Any]) -> QAExample:
    return QAExample(
        qid=row["qid"],
        question=row["question"],
        answers=tuple(row["answers"]),
        is_impossible=bool(row["is_impossible"]),
        gold_pids=tuple(row["gold_pids"]),
        title=row.get("title", ""),
    )


def recall_at_k(retrieved: Sequence[str], gold: Sequence[str]) -> float:
    if not gold:
        return float("nan")
    return float(any(pid in retrieved for pid in gold))


def reciprocal_rank(retrieved: Sequence[str], gold: Sequence[str]) -> float:
    if not gold:
        return float("nan")
    for rank, pid in enumerate(retrieved, start=1):
        if pid in gold:
            return 1.0 / rank
    return 0.0


def predictions_to_records(
    examples: Sequence[QAExample], decisions: Sequence[Any], *, f1_threshold: float
) -> list[dict[str, Any]]:
    if len(examples) != len(decisions):
        raise ValueError("examples and decisions must be aligned")
    records: list[dict[str, Any]] = []
    for ex, decision in zip(examples, decisions, strict=True):
        pred = decision.prediction
        f1 = best_f1(pred.answer or "", list(ex.answers)) if pred.answer else 0.0
        em = best_em(pred.answer or "", list(ex.answers)) if pred.answer else 0.0
        correct = bool(pred.answer) and f1 >= f1_threshold
        retrieved = [hit.pid for hit in pred.retrieved]
        records.append(
            {
                "qid": ex.qid,
                "question": ex.question,
                "answers": list(ex.answers),
                "is_impossible": ex.is_impossible,
                "title": ex.title,
                "answer": pred.answer,
                "confidence": pred.confidence,
                "committed": bool(decision.committed),
                "threshold": decision.threshold,
                "alpha": decision.alpha,
                "reason": decision.reason,
                "features": {k: v for k, v in pred.features.items() if not k.endswith("_ms")},
                "latency_ms": pred.latency_ms,
                "retrieval_ms": pred.features.get("retrieval_ms", 0.0),
                "reader_ms": pred.features.get("reader_ms", 0.0),
                "evidence_pid": pred.evidence_pid,
                "retrieved": retrieved,
                "gold_pids": list(ex.gold_pids),
                "f1": f1,
                "em": em,
                "correct": correct,
                "loss": 0.0 if correct else 1.0,
                "recall": recall_at_k(retrieved, list(ex.gold_pids)),
                "rr": reciprocal_rank(retrieved, list(ex.gold_pids)),
            }
        )
    return records


def run_pool(
    pipeline: CertisPipeline,
    examples: Sequence[QAExample],
    *,
    out_path: Path,
    alpha: float | None = None,
    batch_size: int | None = None,
) -> list[dict[str, Any]]:
    batch_size = batch_size or settings.reader_batch_size
    log.info("runner.start", n=len(examples), out=str(out_path))
    decisions = pipeline.answer_batch(
        [e.question for e in examples], alpha=alpha, batch_size=max(1, batch_size)
    )
    records = predictions_to_records(
        examples, decisions, f1_threshold=settings.correct_f1_threshold
    )
    write_jsonl(out_path, records)
    mean_latency = sum(r["latency_ms"] for r in records) / max(len(records), 1)
    log.info("runner.done", n=len(records), mean_latency_ms=round(mean_latency, 1))
    return records


def load_pool(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def save_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
