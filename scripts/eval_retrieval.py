"""Retrieval ablation: Recall@k and MRR for BM25, dense, and hybrid RRF.

No reader is involved, so this is cheap and isolates the retriever from the
answerer — the standard way to attribute an end-to-end failure to retrieval.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from certis.config import settings
from certis.data.squad import read_jsonl
from certis.logging import get_logger
from certis.retrieval.hybrid import HybridIndex

log = get_logger("certis.scripts.eval_retrieval")

KS = (1, 3, 5, 20)


def evaluate(index: HybridIndex, rows: list[dict], *, limit: int) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    answerable = [r for r in rows if not r["is_impossible"]][:limit]
    for mode in ("bm25", "dense", "hybrid"):
        recalls = {k: [] for k in KS}
        rrs: list[float] = []
        for row in answerable:
            gold = set(row["gold_pids"])
            k = max(KS)
            if mode == "hybrid":
                result = index.search(row["question"], k=k)
                ranked = [h.pid for h in result.hits]
            else:
                result = index.search_only(row["question"], mode, k=k)
                ranked = [h.pid for h in result.hits]
            for kk in KS:
                recalls[kk].append(float(any(pid in gold for pid in ranked[:kk])))
            rr = 0.0
            for rank, pid in enumerate(ranked, start=1):
                if pid in gold:
                    rr = 1.0 / rank
                    break
            rrs.append(rr)
        out[mode] = {
            "n": float(len(answerable)),
            **{f"recall@{k}": float(np.mean(v)) for k, v in recalls.items()},
            "mrr": float(np.mean(rrs)),
        }
        log.info("eval_retrieval.mode", mode=mode, **out[mode])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    rows = [
        r
        for r in read_jsonl(settings.data_dir / "processed" / "questions.jsonl")
        if r["split"] == args.split
    ]
    index = HybridIndex.load()
    table = evaluate(index, rows, limit=args.limit)
    out_path = settings.results_dir / "retrieval_ablation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"split": args.split, "results": table}, indent=2), encoding="utf-8"
    )
    for mode, row in table.items():
        print(
            f"{mode:8s} R@1={row['recall@1']:.3f} R@3={row['recall@3']:.3f} "
            f"R@5={row['recall@5']:.3f} R@20={row['recall@20']:.3f} MRR={row['mrr']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
