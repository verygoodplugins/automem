"""First-sentence summaries for text with and without spaces."""

import pytest

from automem.utils.entity_extraction import generate_summary
from automem.utils.graph import _summarize_relation_node


def test_long_text_without_spaces_is_cut_at_the_limit():
    content = "AutoMem " + "项目部署计划" * 60

    assert generate_summary(content) == content[:240]


def test_long_english_sentence_is_cut_at_a_word():
    content = "word " * 100

    summary = generate_summary(content, max_length=22)

    assert summary == "word word word word"


@pytest.mark.parametrize(
    ("content", "summary"),
    [
        ("First one. Second one.", "First one."),
        ("用户喜欢深色模式。他住在东京。", "用户喜欢深色模式。"),
        ("他说「行。」然后离开了。", "他说「行。」然后离开了。"),
        ("Uses v1.2.3 now", "Uses v1.2.3 now"),
    ],
)
def test_first_sentence(content, summary):
    assert generate_summary(content) == summary


@pytest.mark.parametrize(
    ("content", "snippet"),
    [
        ("AutoMem " + "项目部署计划" * 60, ("AutoMem " + "项目部署计划" * 60)[:157] + "…"),
        ("word " * 100, "word " * 30 + "word…"),
    ],
)
def test_related_memory_snippet(content, snippet):
    assert _summarize_relation_node({"content": content})["content"] == snippet
