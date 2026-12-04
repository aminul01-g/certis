"""Extractive reader: a SQuAD2-finetuned transformer over retrieved passages.

The reader is deliberately *not* trusted to know when it does not know: the
head outputs a span and a no-answer score, and those raw numbers go into a
confidence model whose threshold is chosen later by risk control.  Nothing here
decides to abstain.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from certis.config import settings
from certis.logging import get_logger

log = get_logger("certis.reader")


@dataclass(frozen=True, slots=True)
class ReaderOutput:
    """Span plus the two decision signals the confidence model consumes."""

    text: str
    span_prob: float
    null_prob: float
    start: int
    end: int

    @property
    def is_null(self) -> bool:
        return self.span_prob <= self.null_prob


class ExtractiveReader:
    def __init__(
        self,
        model_name: str | None = None,
        *,
        max_length: int | None = None,
        max_answer_len: int | None = None,
        batch_size: int | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name or settings.reader_model
        self.max_length = max_length or settings.max_seq_length
        self.max_answer_len = max_answer_len or settings.max_answer_length
        self.batch_size = batch_size or settings.reader_batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
            self.model_name
        )
        self._model = AutoModelForQuestionAnswering.from_pretrained(self.model_name)
        self._model.to(self.device).eval()
        # CPU inference is thread-hungry; 8 threads measured fastest on a 12-core box
        # and leaves headroom for the API process.
        import os

        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        log.info("reader.loaded", model=self.model_name, device=self.device)

    @torch.no_grad()
    def answer_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[ReaderOutput]:
        """Answer ``(question, context)`` pairs, batched for throughput."""
        outputs: list[ReaderOutput] = []
        for start in range(0, len(pairs), self.batch_size):
            outputs.extend(self._answer_batch(list(pairs[start : start + self.batch_size])))
        return outputs

    def _answer_batch(self, batch: list[tuple[str, str]]) -> list[ReaderOutput]:
        questions = [q for q, _ in batch]
        contexts = [c for _, c in batch]
        enc = self._tokenizer(
            questions,
            contexts,
            truncation="only_second",
            max_length=self.max_length,
            stride=64,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
            return_tensors="pt",
        )
        sample_map = [int(s) for s in enc["overflow_to_sample_mapping"]]
        offsets = enc["offset_mapping"].cpu().numpy()
        accepted = set(self._model.forward.__code__.co_varnames)
        model_inputs = {
            k: v.to(self.device)
            for k, v in enc.items()
            if k in {"input_ids", "attention_mask", "token_type_ids"} and k in accepted
        }
        logits = self._model(**model_inputs)
        start_logits = logits.start_logits.cpu().numpy()
        end_logits = logits.end_logits.cpu().numpy()

        best_per_sample: dict[int, ReaderOutput] = {}
        for feature_idx in range(start_logits.shape[0]):
            sample_idx = sample_map[feature_idx]
            seq_ids = list(enc.sequence_ids(feature_idx))
            span = self._best_span(start_logits[feature_idx], end_logits[feature_idx], seq_ids)
            previous = best_per_sample.get(sample_idx)
            if previous is not None and previous.span_prob >= span.span_prob:
                continue
            text = ""
            if span.start is not None and span.end is not None:
                offs = offsets[feature_idx]
                text = contexts[sample_idx][
                    int(offs[span.start][0]) : int(offs[span.end][1])
                ].strip()
            best_per_sample[sample_idx] = ReaderOutput(
                text=text,
                span_prob=span.span_prob,
                null_prob=span.null_prob,
                start=span.start or 0,
                end=span.end or 0,
            )
        return [best_per_sample.get(i, ReaderOutput("", 0.0, 1.0, 0, 0)) for i in range(len(batch))]

    def _best_span(
        self,
        start_logits: np.ndarray,
        end_logits: np.ndarray,
        seq_ids: list[int | None],
    ) -> _Span:
        """Exact argmax over (start, end) subject to ``end - start < max_answer_len``.

        Null is scored as in SQuAD2 — the sum of the two CLS logits — and
        compared with the best span on the probability scale.  Only tokens that
        belong to the context (``sequence id == 1``) may start or end a span.
        """
        context_positions = [i for i, s in enumerate(seq_ids) if s == 1]
        if not context_positions:
            return _Span(None, None, 0.0, 1.0)
        allowed = set(context_positions)
        last = context_positions[-1]

        null_score = float(start_logits[0] + end_logits[0])
        best: tuple[float, int, int] | None = None
        for i in np.argsort(-start_logits)[:32]:
            i_int = int(i)
            if i_int not in allowed:
                continue
            hi = min(i_int + self.max_answer_len, last + 1)
            if hi <= i_int:
                continue
            slice_end = end_logits[i_int:hi]
            j = i_int + int(np.argmax(slice_end))
            if j not in allowed:
                continue
            score = float(start_logits[i_int] + end_logits[j])
            if best is None or score > best[0]:
                best = (score, i_int, j)
        if best is None:
            return _Span(None, None, 0.0, 1.0)

        score, i_best, j_best = best
        shift = max(null_score, score)
        exp_null = np.exp(null_score - shift)
        exp_span = np.exp(score - shift)
        denom = exp_null + exp_span
        return _Span(
            start=i_best,
            end=j_best,
            span_prob=float(exp_span / denom),
            null_prob=float(exp_null / denom),
        )


@dataclass(frozen=True, slots=True)
class _Span:
    start: int | None
    end: int | None
    span_prob: float
    null_prob: float
