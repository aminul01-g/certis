"""Hybrid lexical + dense retrieval with reciprocal-rank fusion.

Two independently strong retrievers, fused by rank (RRF) rather than by score,
because BM25 and cosine scores live on incomparable scales and any score-level
normalisation would need a tuning set we do not want to spend.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from certis.config import settings
from certis.logging import get_logger
from certis.text import tokenize
from certis.types import Passage, RetrievalHit

log = get_logger("certis.retrieval")


@dataclass
class RetrievalResult:
    hits: list[RetrievalHit]
    scores: dict[str, dict[str, float]]


class HybridIndex:
    """A persisted combination of a BM25 index and a dense embedding table."""

    def __init__(
        self,
        passages: list[Passage],
        bm25: object,
        dense: np.ndarray,
        embedding_model: str,
    ) -> None:
        if len(passages) != len(dense):
            raise ValueError(
                f"passages ({len(passages)}) and dense vectors ({len(dense)}) disagree"
            )
        self.passages = passages
        self._by_pid = {p.pid: p for p in passages}
        self._bm25 = bm25
        self._dense = dense.astype(np.float32, copy=False)
        self.embedding_model = embedding_model
        self._encoder = None
        self._tokens = [tokenize(p.text) for p in passages]

    # -- persistence --------------------------------------------------------
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "passages.jsonl").open("w", encoding="utf-8") as fh:
            for p in self.passages:
                fh.write(
                    json.dumps({"pid": p.pid, "title": p.title, "text": p.text}, ensure_ascii=False)
                    + "\n"
                )
        np.save(directory / "dense.npy", self._dense.astype(np.float16))
        with (directory / "bm25.pkl").open("wb") as fh:
            pickle.dump({"bm25": self._bm25, "tokens": self._tokens}, fh, protocol=5)
        (directory / "meta.json").write_text(
            json.dumps(
                {
                    "n_passages": len(self.passages),
                    "embedding_model": self.embedding_model,
                    "dim": int(self._dense.shape[1]),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        log.info("index.saved", path=str(directory), n=len(self.passages))

    @classmethod
    def load(cls, directory: Path | None = None) -> HybridIndex:
        directory = directory or settings.index_dir
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        passages = [
            Passage(pid=row["pid"], title=row["title"], text=row["text"])
            for row in (
                json.loads(line)
                for line in (directory / "passages.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        ]
        dense = np.load(directory / "dense.npy").astype(np.float32)
        with (directory / "bm25.pkl").open("rb") as fh:
            blob = pickle.load(fh)
        index = cls(passages, blob["bm25"], dense, meta["embedding_model"])
        index._tokens = blob["tokens"]
        log.info("index.loaded", path=str(directory), n=len(passages))
        return index

    # -- encoding -----------------------------------------------------------
    def _get_encoder(self) -> Any:
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.embedding_model)
        return self._encoder

    def encode(self, texts: Sequence[str], *, batch_size: int = 64) -> np.ndarray:
        vectors = self._get_encoder().encode(
            list(texts),
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    # -- search -------------------------------------------------------------
    def _lexical(self, query: str, k: int) -> list[tuple[int, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)  # type: ignore[attr-defined]
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def _dense_hits(self, query: str, k: int) -> list[tuple[int, float]]:
        qvec = self.encode([query])[0]
        cosine = self._dense @ qvec
        order = np.argsort(-cosine)[:k]
        return [(int(i), float(cosine[i])) for i in order]

    def search(
        self,
        query: str,
        *,
        k: int | None = None,
        bm25_top_k: int | None = None,
        dense_top_k: int | None = None,
        rrf_k: int | None = None,
    ) -> RetrievalResult:
        k = k or settings.fused_top_k
        lexical = self._lexical(query, bm25_top_k or settings.bm25_top_k)
        dense_hits = self._dense_hits(query, dense_top_k or settings.dense_top_k)
        rrf_k = rrf_k or settings.rrf_k

        fused: dict[int, float] = {}
        for rank, (i, _) in enumerate(lexical):
            fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, (i, _) in enumerate(dense_hits):
            fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)

        top = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        hits = [
            RetrievalHit(pid=self.passages[i].pid, score=score, rank=rank)
            for rank, (i, score) in enumerate(top)
        ]
        score_map = {
            "bm25": {self.passages[i].pid: sc for i, sc in lexical},
            "dense": {self.passages[i].pid: sc for i, sc in dense_hits},
            "fused": {self.passages[i].pid: sc for i, sc in top},
        }
        return RetrievalResult(hits=hits, scores=score_map)

    def search_only(self, query: str, mode: str, k: int = 20) -> RetrievalResult:
        """Single-retriever search, for the retrieval ablation."""
        if mode == "bm25":
            ranked = self._lexical(query, k)
            source = "bm25"
        elif mode == "dense":
            ranked = self._dense_hits(query, k)
            source = "dense"
        else:
            raise ValueError(f"unknown mode {mode!r}; expected 'bm25' or 'dense'")
        hits = [
            RetrievalHit(pid=self.passages[i].pid, score=score, rank=rank, source=source)
            for rank, (i, score) in enumerate(ranked[:k])
        ]
        return RetrievalResult(hits=hits, scores={mode: {h.pid: h.score for h in hits}})

    def passage(self, pid: str) -> Passage:
        return self._by_pid[pid]

    def passages_for(self, hits: Sequence[RetrievalHit]) -> list[Passage]:
        return [self._by_pid[h.pid] for h in hits]

    def __len__(self) -> int:
        return len(self.passages)


def build_bm25(passages: Sequence[Passage]) -> object:
    from rank_bm25 import BM25Okapi

    return BM25Okapi([tokenize(p.text) for p in passages])


def build_index(passages: Sequence[Passage], *, embedding_model: str | None = None) -> HybridIndex:
    """Embed the corpus and build BM25. CPU-only; ~1 min for 19k paragraphs."""
    from sentence_transformers import SentenceTransformer

    model_name = embedding_model or settings.embedding_model
    model = SentenceTransformer(model_name)
    vectors = model.encode(
        [p.text for p in passages],
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    index = HybridIndex(
        list(passages), build_bm25(passages), np.asarray(vectors, dtype=np.float32), model_name
    )
    index._encoder = model
    return index
