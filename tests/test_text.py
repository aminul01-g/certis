"""Text normalisation and the SQuAD answer metric the risk label depends on."""

from __future__ import annotations

import pytest

from certis.text import (
    best_em,
    best_f1,
    chunk_text,
    exact_match,
    f1_score,
    is_correct,
    normalize_answer,
    tokenize,
)


class TestNormalisation:
    def test_articles_punctuation_case(self) -> None:
        assert normalize_answer("The Quick, Brown Fox!") == "quick brown fox"

    def test_whitespace_collapse(self) -> None:
        assert normalize_answer("  a\tb\n c ") == "b c"

    def test_unicode_is_preserved(self) -> None:
        assert normalize_answer("Café") == "café"

    def test_tokenize_drops_punctuation(self) -> None:
        assert tokenize("Don't stop—believing, 1999!") == ["don", "t", "stop", "believing", "1999"]


class TestF1:
    def test_identical(self) -> None:
        assert f1_score("Albert Einstein", "Albert Einstein") == 1.0

    def test_partial(self) -> None:
        assert f1_score("Albert", "Albert Einstein") == pytest.approx(2 / 3)

    def test_disjoint(self) -> None:
        assert f1_score("France", "Germany") == 0.0

    def test_both_empty_counts_as_match(self) -> None:
        assert f1_score("", "") == 1.0

    def test_one_empty_is_a_miss(self) -> None:
        assert f1_score("", "Paris") == 0.0
        assert f1_score("Paris", "") == 0.0

    def test_repeated_tokens_use_multiset_overlap(self) -> None:
        # Articles are stripped by SQuAD normalisation, so use a content token.
        assert f1_score("cat cat", "cat") == pytest.approx(2 / 3)

    def test_multiple_golds_take_max(self) -> None:
        assert best_f1("USA", ["United States", "USA"]) == 1.0
        assert best_em("USA", ["United States", "USA"]) == 1.0
        assert best_em("Usa", ["USA"]) == 1.0


class TestCorrectness:
    def test_threshold_boundary(self) -> None:
        # "Albert" vs "Albert Einstein" has F1 2/3, above a 0.5 threshold
        assert is_correct("Albert", ["Albert Einstein"], 0.5)
        assert not is_correct("Albert", ["Albert Einstein"], 0.9)

    def test_abstention_is_never_correct(self) -> None:
        assert not is_correct(None, ["Albert Einstein"], 0.0)

    def test_empty_gold(self) -> None:
        assert not is_correct("anything", [], 0.5)


class TestExactMatch:
    def test_normalised_equality(self) -> None:
        assert exact_match("The Paris", ["paris"]) == 1.0
        assert exact_match("Paris, France", ["Paris"]) == 0.0

    def test_no_gold(self) -> None:
        assert exact_match("x", []) == 0.0


class TestChunking:
    def test_short_text_is_not_split(self) -> None:
        assert chunk_text("One sentence.", 100) == ["One sentence."]

    def test_long_text_is_split_on_sentences(self) -> None:
        text = "First sentence here. Second sentence here. Third sentence here."
        chunks = chunk_text(text, 30)
        assert len(chunks) >= 2
        assert all(len(c) <= 32 for c in chunks)
        assert " ".join(chunks).replace("  ", " ") == text
