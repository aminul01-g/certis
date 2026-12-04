"""Retrieval: BM25 behaviour, fusion, persistence, and the single-retriever ablation path."""

from __future__ import annotations

import numpy as np
import pytest

from certis.retrieval.hybrid import HybridIndex, build_bm25
from certis.types import Passage


class StubEncoder:
    """Deterministic encoder: maps 'cat*' texts to one direction, others to another."""

    def encode(self, texts, **kwargs):  # type: ignore[no-untyped-def]
        out = []
        for text in texts:
            if "cat" in text.lower():
                out.append([1.0, 0.0, 0.0])
            elif "dog" in text.lower():
                out.append([0.0, 1.0, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return np.asarray(out, dtype=np.float32)


def make_index() -> HybridIndex:
    passages = [
        Passage(pid="p_cat", title="Cats", text="the cat sat on the mat"),
        Passage(pid="p_dog", title="Dogs", text="the dog barked at the moon"),
        Passage(pid="p_car", title="Cars", text="the car engine hummed quietly"),
    ]
    dense = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    index = HybridIndex(passages, build_bm25(passages), dense, "stub")
    index._encoder = StubEncoder()
    return index


class TestLexical:
    def test_exact_keyword_wins(self) -> None:
        index = make_index()
        result = index.search_only("cat", "bm25", k=3)
        assert result.hits[0].pid == "p_cat"

    def test_no_lexical_overlap_returns_nothing(self) -> None:
        index = make_index()
        result = index.search_only("helicopter", "bm25", k=3)
        assert result.hits == []

    def test_unknown_mode_raises(self) -> None:
        with pytest.raises(ValueError):
            make_index().search_only("cat", "telepathy")


class TestDense:
    def test_semantic_direction_is_respected(self) -> None:
        index = make_index()
        result = index.search_only("dog", "dense", k=3)
        assert result.hits[0].pid == "p_dog"


class TestHybrid:
    def test_fuses_both(self) -> None:
        index = make_index()
        result = index.search("cat", k=3)
        assert result.hits[0].pid == "p_cat"
        assert set(result.scores) == {"bm25", "dense", "fused"}

    def test_ranks_are_sequential(self) -> None:
        result = make_index().search("cat", k=3)
        assert [h.rank for h in result.hits] == [0, 1, 2]

    def test_k_is_respected(self) -> None:
        assert len(make_index().search("cat", k=1).hits) == 1

    def test_passage_lookup(self) -> None:
        index = make_index()
        assert index.passage("p_dog").title == "Dogs"
        assert len(index) == 3


class TestPersistence:
    def test_roundtrip(self, tmp_path) -> None:
        index = make_index()
        index.save(tmp_path)
        loaded = HybridIndex.load(tmp_path)
        assert len(loaded) == len(index)
        assert loaded.passages[0].pid == index.passages[0].pid
        assert loaded.embedding_model == "stub"

    def test_mismatched_lengths_raise(self) -> None:
        passages = [Passage(pid="p", title="t", text="x")]
        with pytest.raises(ValueError):
            HybridIndex(passages, build_bm25(passages), np.zeros((2, 3), dtype=np.float32), "s")
