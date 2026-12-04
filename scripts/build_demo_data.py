"""Export a self-contained replay of the held-out decisions for the static demo.

No model runs in the browser. The page shows what the deployed service produced on
900 questions it never trained on, and recomputes coverage and realised risk when
the visitor moves the risk budget — using the same certified thresholds the API
serves. The label on the page says exactly this.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from certis.confidence import ConfidenceModel
from certis.config import settings
from certis.eval import analysis
from certis.eval.runner import load_pool
from certis.pipeline import load_controllers

MAX_EVIDENCE_CHARS = 420


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("demo/data.json"))
    args = parser.parse_args()

    model = ConfidenceModel.load(settings.artifacts_dir / "confidence.pkl")
    controllers = load_controllers(settings.artifacts_dir / "risk_controllers.json")
    test = analysis.with_scores(load_pool(settings.artifacts_dir / "pools" / "test.jsonl"), model)
    corpus = {}
    with (Path("data/processed/corpus.jsonl")).open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            corpus[row["pid"]] = row

    records = []
    for r in test:
        passage = corpus.get(r["evidence_pid"] or "", {})
        records.append(
            {
                "q": r["question"],
                "a": r["answer"],
                "c": round(float(r["confidence"]), 4),
                "ok": 1 if r["correct"] else 0,
                "imp": 1 if r["is_impossible"] else 0,
                "gold": r["answers"][0] if r["answers"] else None,
                "title": passage.get("title", ""),
                "pid": r["evidence_pid"],
                "ev": (passage.get("text", "")[:MAX_EVIDENCE_CHARS] or ""),
                "recall": 1 if r.get("recall") == 1.0 else 0,
            }
        )
    records.sort(key=lambda x: x["q"].lower())

    stats = json.loads((settings.results_dir / "metrics.json").read_text(encoding="utf-8"))
    payload = {
        "meta": {
            "n": len(records),
            "reader_model": settings.reader_model,
            "corpus_size": 20233,
            "delta": settings.delta,
            "correct_f1_threshold": settings.correct_f1_threshold,
            "source": "results/metrics.json",
            "note": (
                "Static replay of 900 held-out SQuAD v2 questions. The answers, "
                "confidences and evidence were produced by the deployed pipeline; "
                "moving the risk budget applies the certified thresholds and "
                "recomputes coverage and realised error in your browser."
            ),
        },
        "budgets": [
            {
                "alpha": a,
                "threshold": (None if c.threshold == float("inf") else round(c.threshold, 6)),
                "calib_coverage": round(c.calib_coverage, 4),
                "calib_bound": round(c.upper_bound, 4),
                "n_calib": c.n_calib,
            }
            for a, c in sorted(controllers.items())
        ],
        "curve": stats.get("risk_curve", {}),
        "guarantee": stats.get("guarantee", {}),
        "reader": stats.get("test_reader", {}),
        "latency": stats.get("latency", {}),
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KiB, {len(records)} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
