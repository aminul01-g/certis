"""Shared fixtures: synthetic records shaped like ``scripts/run_predictions`` output."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def make_records(
    n: int,
    *,
    seed: int = 0,
    signal: float = 6.0,
    base_wrong: float = 0.25,
    n_features: int = 9,
) -> list[dict]:
    """Records whose correctness is genuinely predictable from ``confidence``.

    ``signal`` controls how strongly confidence separates correct from wrong,
    so the same fixture can emulate a strong stack (high signal) or a useless
    one (signal = 0).
    """
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n):
        confidence = float(rng.beta(2.5, 2.0))
        logit = signal * (confidence - 0.5) + np.log((1 - base_wrong) / base_wrong)
        p_correct = 1.0 / (1.0 + np.exp(-logit))
        correct = bool(rng.random() < p_correct)
        records.append(
            {
                "qid": f"q{i}",
                "question": f"question {i}?",
                "answers": ["gold"],
                "is_impossible": False,
                "title": "t",
                "answer": "gold" if correct else "other",
                "confidence": confidence,
                "committed": True,
                "threshold": -np.inf,
                "alpha": 0.05,
                "reason": "committed",
                "features": {
                    "span_prob": confidence,
                    "null_prob": 1 - confidence,
                    **{f"f{k}": float(rng.normal()) for k in range(n_features - 2)},
                },
                "latency_ms": 400.0,
                "retrieval_ms": 20.0,
                "reader_ms": 380.0,
                "evidence_pid": "p",
                "retrieved": ["p", "q", "r"],
                "gold_pids": ["p"],
                "f1": 1.0 if correct else 0.0,
                "em": 1.0 if correct else 0.0,
                "correct": correct,
                "loss": 0.0 if correct else 1.0,
                "recall": 1.0,
                "rr": 1.0,
            }
        )
    return records


@pytest.fixture
def records() -> list[dict]:
    return make_records(1200, seed=3)


@pytest.fixture
def small_records() -> list[dict]:
    return make_records(300, seed=4)
