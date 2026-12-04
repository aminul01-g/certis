"""Text normalisation and answer matching.

The SQuAD answer metric is reproduced faithfully (V1/V2 evaluation script
semantics) because the correctness label that the risk guarantee is defined over
is derived from it.  A silent change here would move every reported number.
"""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"[a-z0-9]+")


def normalize_answer(text: str) -> str:
    """Lowercase, drop punctuation and articles, collapse whitespace."""
    lowered = text.lower().translate(_PUNCT_TABLE)
    no_articles = _ARTICLES.sub(" ", lowered)
    return _WS.sub(" ", no_articles).strip()


def tokenize(text: str) -> list[str]:
    """Tokenise for lexical retrieval: unicode-normalised, lowercased, alnum."""
    folded = unicodedata.normalize("NFKC", text).lower()
    return _TOKEN.findall(folded)


def exact_match(prediction: str, golds: list[str]) -> float:
    if not golds:
        return 0.0
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(g) for g in golds))


def f1_score(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        # Both empty counts as agreement; exactly one empty is a total miss.
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def best_f1(prediction: str, golds: list[str]) -> float:
    """Max token-F1 over the gold answer set (SQuAD's ``max_over_annotators``)."""
    if not golds:
        return 0.0
    return max(f1_score(prediction, g) for g in golds)


def best_em(prediction: str, golds: list[str]) -> float:
    return exact_match(prediction, golds)


def is_correct(prediction: str | None, golds: list[str], threshold: float) -> bool:
    """Correctness label used by the risk guarantee.

    An abstention (``None``) is never *correct*: it is removed from the
    risk denominator upstream, but if it leaks here it must not count as a hit.
    """
    if prediction is None:
        return False
    return best_f1(prediction, golds) >= threshold


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Split a passage into sentence-aligned chunks no longer than ``max_chars``.

    Used only for displaying evidence; retrieval always indexes whole paragraphs.
    """
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks
