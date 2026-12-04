"""Ask one question from the terminal.

PYTHONPATH=src python -m scripts.ask "who developed general relativity?" --alpha 0.05
"""

from __future__ import annotations

import argparse
import json

from certis.config import settings
from certis.pipeline import CertisPipeline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="+")
    parser.add_argument("--alpha", type=float, default=settings.default_alpha)
    args = parser.parse_args()

    question = " ".join(args.question)
    pipeline = CertisPipeline.load()
    decision = pipeline.answer(question, alpha=args.alpha)
    payload = {
        "question": question,
        "committed": decision.committed,
        "reason": decision.reason,
        "answer": decision.prediction.answer,
        "confidence": round(decision.prediction.confidence, 4),
        "threshold": round(decision.threshold, 4),
        "alpha": decision.alpha,
        "evidence_title": decision.prediction.evidence_title,
        "latency_ms": round(decision.prediction.latency_ms, 1),
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
