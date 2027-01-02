"""Keyword evidence for query terms with hyphens, underscores or non-ASCII letters."""

import pytest

from automem.utils.scoring import _compute_metadata_score
from automem.utils.text import _extract_keywords


def _keyword(query: str, content: str) -> float:
    result = {"match_type": "vector", "match_score": 0.0, "memory": {"content": content}}
    _, components = _compute_metadata_score(result, query, _extract_keywords(query))
    return components["keyword"]


@pytest.mark.parametrize(
    ("query", "content"),
    [
        ("rate-limit", "We raised the rate-limit for paid plans."),
        ("user_id", "The user_id column is indexed."),
        ("gpt-4o-mini", "Summaries run on gpt-4o-mini."),
        ("limit", "We raised the rate-limit for paid plans."),
        ("plans", "We raised the rate-limit for paid plans."),
    ],
)
def test_query_term_in_content_counts(query, content):
    assert _keyword(query, content) == pytest.approx(1.0)


def test_term_that_is_not_in_content_does_not_count():
    assert _keyword("rate-limit", "The rate went up. There is no limit.") == 0.0


def test_accented_words_match_in_content_and_metadata():
    memory = {"content": "Lunch at the café", "metadata": {"place": "Le Café Noir"}}
    result = {"match_type": "vector", "match_score": 0.0, "memory": memory}

    _, components = _compute_metadata_score(result, "café", ["café"])

    assert components["keyword"] == pytest.approx(1.0)
    assert components["tag"] > 0
