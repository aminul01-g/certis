"""Add cross-encoder features to already-cached predictions.

The reader sweep is the expensive part of this project (~11 min per 900
questions). When the confidence stack gains a feature that does not need the
reader — like the cross-encoder relevance score — there is no reason to pay for
another sweep. This script joins cached retrieved passage ids with the corpus,
scores each (question, passage) pair, and rewrites the pool files with the new
features in place.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from certis.config import settings
from certis.logging import get_logger
from certis.reader.reranker import CrossEncoderReranker

log = get_logger("certis.scripts.augment_features")


def load_corpus() -> dict[str, str]:
    texts: dict[str, str] = {}
    with (settings.data_dir / "processed" / "corpus.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            texts[row["pid"]] = row["text"]
    return texts


def augment(records: list[dict], corpus: dict[str, str], reranker: CrossEncoderReranker) -> int:
    pairs: list[tuple[str, str]] = []
    owners: list[int] = []
    for i, record in enumerate(records):
        for pid in record["retrieved"]:
            text = corpus.get(pid)
            if text is None:
                continue
            pairs.append((record["question"], text))
            owners.append(i)
    if not pairs:
        return 0

    log.info("augment.scoring", pairs=len(pairs))
    scores = reranker.score_pairs(pairs)
    grouped: dict[int, list[float]] = {}
    for owner, score in zip(owners, scores, strict=True):
        grouped.setdefault(owner, []).append(score)

    for i, record in enumerate(records):
        values = grouped.get(i, [])
        record["features"]["ce_top1"] = max(values) if values else 0.0
        record["features"]["ce_margin"] = (
            sorted(values)[-1] - sorted(values)[-2] if len(values) > 1 else 0.0
        )
    return len(pairs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pools", nargs="+", default=["fit", "calib", "test"])
    parser.add_argument("--pool-dir", type=Path, default=settings.artifacts_dir / "pools")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    corpus = load_corpus()
    reranker = CrossEncoderReranker()
    for pool in args.pools:
        path = args.pool_dir / f"{pool}.jsonl"
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if records and "ce_top1" in records[0]["features"] and not args.force:
            log.info("augment.skip", pool=pool)
            continue
        n = augment(records, corpus, reranker)
        with path.open("w", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record) + "\n")
        log.info("augment.done", pool=pool, records=len(records), pairs=n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
