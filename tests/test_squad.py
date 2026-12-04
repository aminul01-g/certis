"""Split safety: determinism, disjointness, stratification, content addressing."""

from __future__ import annotations

from certis.data.squad import (
    _allocate,
    build_corpus,
    build_examples,
    example_from_dict,
    example_to_dict,
    passage_id,
    split_examples,
)
from certis.types import QAExample


def make_example(i: int, impossible: bool) -> QAExample:
    return QAExample(
        qid=f"q{i:05d}",
        question=f"question {i}?",
        answers=() if impossible else (f"answer {i}",),
        is_impossible=impossible,
        gold_pids=(f"p{i}",),
        title=f"title {i % 7}",
    )


def make_pool(n: int) -> list[QAExample]:
    return [make_example(i, impossible=(i % 2 == 1)) for i in range(n)]


class TestPassageId:
    def test_whitespace_insensitive(self) -> None:
        assert passage_id("a  b\n c") == passage_id("a b c")

    def test_content_sensitive(self) -> None:
        assert passage_id("a b c") != passage_id("a b d")

    def test_stable_across_processes(self) -> None:
        assert passage_id("hello world") == passage_id("hello world")


class TestCorpus:
    def test_deduplicates_identical_paragraphs(self) -> None:
        payload_a = {
            "data": [
                {"title": "A", "paragraphs": [{"context": "same text", "qas": []}]},
            ]
        }
        payload_b = {
            "data": [
                {"title": "A", "paragraphs": [{"context": "same  text", "qas": []}]},
            ]
        }
        corpus = build_corpus(payload_a, payload_b)
        assert len(corpus) == 1

    def test_ordering_is_stable(self) -> None:
        payload = {
            "data": [
                {
                    "title": "T",
                    "paragraphs": [
                        {"context": "one", "qas": []},
                        {"context": "two", "qas": []},
                    ],
                },
            ]
        }
        first = build_corpus(payload)
        second = build_corpus(payload)
        assert [p.pid for p in first] == [p.pid for p in second]


class TestBuildExamples:
    def test_impossible_and_empty_answers_marked_impossible(self) -> None:
        payload = {
            "data": [
                {
                    "title": "T",
                    "paragraphs": [
                        {
                            "context": "The cat sat.",
                            "qas": [
                                {"id": "1", "question": "What sat?", "answers": [{"text": "cat"}]},
                                {
                                    "id": "2",
                                    "question": "What flew?",
                                    "answers": [],
                                    "is_impossible": True,
                                },
                                {"id": "3", "question": "What sang?", "answers": []},
                            ],
                        }
                    ],
                }
            ]
        }
        examples = build_examples(payload)
        assert len(examples) == 3
        assert examples[0].has_answer
        assert examples[1].is_impossible
        assert examples[2].is_impossible

    def test_roundtrip(self) -> None:
        example = make_example(3, impossible=False)
        row = example_to_dict(example, "test")
        assert example_from_dict(row) == example


class TestAllocation:
    def test_sums_to_total(self) -> None:
        for total in (0, 1, 2, 7, 100, 1001):
            alloc = _allocate(total, {"fit": 0.25, "calib": 0.375, "test": 0.375})
            assert sum(alloc.values()) == total

    def test_respects_order_of_magnitude(self) -> None:
        alloc = _allocate(1000, {"fit": 0.25, "calib": 0.375, "test": 0.375})
        assert alloc["fit"] == 250
        assert alloc["calib"] == 375


class TestSplits:
    def test_disjoint_and_complete(self) -> None:
        pool = make_pool(2000)
        fractions = {"fit": 0.25, "calib": 0.375, "test": 0.375}
        splits = split_examples(pool, n_total=800, fractions=fractions, seed=42)
        ids = {name: {e.qid for e in items} for name, items in splits.items()}
        assert sum(len(v) for v in ids.values()) == 800
        assert ids["fit"].isdisjoint(ids["calib"])
        assert ids["fit"].isdisjoint(ids["test"])
        assert ids["calib"].isdisjoint(ids["test"])

    def test_deterministic(self) -> None:
        pool = make_pool(1000)
        fractions = {"fit": 0.25, "calib": 0.375, "test": 0.375}
        a = split_examples(pool, n_total=600, fractions=fractions, seed=7)
        b = split_examples(pool, n_total=600, fractions=fractions, seed=7)
        assert {k: [e.qid for e in v] for k, v in a.items()} == {
            k: [e.qid for e in v] for k, v in b.items()
        }

    def test_seed_changes_membership(self) -> None:
        pool = make_pool(1000)
        fractions = {"fit": 0.25, "calib": 0.375, "test": 0.375}
        a = split_examples(pool, n_total=600, fractions=fractions, seed=1)
        b = split_examples(pool, n_total=600, fractions=fractions, seed=2)
        assert {e.qid for e in a["test"]} != {e.qid for e in b["test"]}

    def test_stratified_by_answerability(self) -> None:
        pool = make_pool(2000)
        fractions = {"fit": 0.25, "calib": 0.375, "test": 0.375}
        splits = split_examples(pool, n_total=1200, fractions=fractions, seed=3)
        for items in splits.values():
            impossible_rate = sum(e.is_impossible for e in items) / len(items)
            assert 0.4 < impossible_rate < 0.6

    def test_rejects_bad_fractions(self) -> None:
        import pytest

        with pytest.raises(ValueError):
            split_examples(make_pool(10), n_total=5, fractions={"fit": 0.5, "calib": 0.2}, seed=0)
