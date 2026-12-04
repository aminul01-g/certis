"""Produce cached predictions for the question pools (the expensive step).

This is the only script that runs the reader.  Everything downstream reads the
JSONL it writes, so changing the confidence model or the risk-control method
never re-runs inference.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from certis.confidence import ConfidenceModel
from certis.config import settings
from certis.data.squad import read_jsonl
from certis.eval.runner import example_from_row, run_pool
from certis.logging import get_logger
from certis.pipeline import CertisPipeline
from certis.reader.extractive import ExtractiveReader
from certis.retrieval.hybrid import HybridIndex
from certis.risk_control import RiskController
from certis.types import QAExample

log = get_logger("certis.scripts.run_predictions")


def placeholder_controllers() -> dict[float, RiskController]:
    """Commit everything: records keep the raw confidence, not the decision."""
    return {
        a: RiskController(
            alpha=a,
            delta=settings.delta,
            threshold=-math.inf,
            n_calib=0,
            n_answered=0,
            calib_risk=0.0,
            upper_bound=0.0,
            calib_coverage=1.0,
            method="placeholder",
        )
        for a in settings.alpha_grid
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pools", nargs="+", default=["fit", "calib", "test"])
    parser.add_argument("--limit", type=int, default=0, help="cap questions per pool (debug)")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=settings.artifacts_dir / "pools")
    args = parser.parse_args()

    rows = read_jsonl(settings.data_dir / "processed" / "questions.jsonl")
    by_pool: dict[str, list[QAExample]] = {p: [] for p in args.pools}
    for row in rows:
        if row["split"] in by_pool:
            by_pool[row["split"]].append(example_from_row(row))

    index = HybridIndex.load()
    reader = ExtractiveReader()
    confidence_path = settings.artifacts_dir / "confidence.pkl"
    confidence = (
        ConfidenceModel.load(confidence_path) if confidence_path.exists() else ConfidenceModel()
    )
    pipeline = CertisPipeline(index, reader, confidence, placeholder_controllers())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for pool, examples in by_pool.items():
        out_path = args.out_dir / f"{pool}.jsonl"
        if out_path.exists() and not args.force:
            log.info("run_predictions.skip", pool=pool, path=str(out_path))
            continue
        if args.limit:
            examples = examples[: args.limit]
        started = time.perf_counter()
        run_pool(pipeline, examples, out_path=out_path)
        log.info(
            "run_predictions.pool_done",
            pool=pool,
            n=len(examples),
            seconds=round(time.perf_counter() - started, 1),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
