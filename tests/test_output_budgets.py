"""Exercise the actual request arguments without calling a provider."""

import logging
from unittest.mock import Mock

import pytest

from automem.classification.memory_classifier import MemoryClassifier
from automem.utils.text import summarize_content


def classifier(client, model):
    return MemoryClassifier(
        normalize_memory_type=lambda raw: (raw, False),
        ensure_openai_client=lambda: None,
        get_openai_client=lambda: client,
        classification_model=model,
        logger=logging.getLogger(__name__),
    )


def reply(content, finish_reason="stop"):
    choice = Mock(finish_reason=finish_reason)
    choice.message.content = content
    return Mock(choices=[choice])


@pytest.mark.parametrize(
    "model, key",
    [
        ("gpt-5-mini", "max_completion_tokens"),
        ("gpt-6.2-sol", "max_completion_tokens"),
        ("o3-mini", "max_completion_tokens"),
        ("openrouter/free", "max_tokens"),
        ("local-model", "max_tokens"),
    ],
)
def test_independent_output_budgets(monkeypatch, model, key):
    monkeypatch.setenv("CLASSIFICATION_MAX_TOKENS", "512")
    monkeypatch.setenv("MEMORY_SUMMARY_MAX_TOKENS", "256")
    client = Mock()
    create = client.chat.completions.create
    create.side_effect = [reply('{"type":"Insight","confidence":0.9}'), reply("Short summary")]

    assert classifier(client, model).classify("xyz") == ("Insight", 0.9)
    assert summarize_content("x" * 800, client, model) == "Short summary"
    for call, limit in zip(create.call_args_list, [512, 256], strict=True):
        assert call.kwargs[key] == limit
        assert set(call.kwargs) & {"max_tokens", "max_completion_tokens"} == {key}
        assert ("temperature" in call.kwargs) == (key == "max_tokens")


@pytest.mark.parametrize("value", [None, "0", "-5", "bad"])
def test_default_budgets(monkeypatch, value):
    for name in ("CLASSIFICATION_MAX_TOKENS", "MEMORY_SUMMARY_MAX_TOKENS"):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    client = Mock()
    create = client.chat.completions.create
    create.side_effect = [reply("bad json"), reply("Short summary")]
    assert classifier(client, "gpt-4o-mini").classify("xyz") == ("Memory", 0.3)
    assert summarize_content("x" * 800, client, "gpt-4o-mini") == "Short summary"
    assert create.call_args_list[0].kwargs["max_completion_tokens"] == 50
    assert create.call_args_list[1].kwargs["max_tokens"] == 100


def test_gpt_6_luna_uses_output_budgets_with_reasoning_effort_none(monkeypatch):
    monkeypatch.setenv("CLASSIFICATION_MAX_TOKENS", "512")
    monkeypatch.setenv("MEMORY_SUMMARY_MAX_TOKENS", "256")
    client = Mock()
    create = client.chat.completions.create
    create.side_effect = [reply('{"type":"Insight","confidence":0.9}'), reply("Short summary")]

    assert classifier(client, "gpt-6-luna").classify("xyz") == ("Insight", 0.9)
    assert summarize_content("x" * 800, client, "gpt-6-luna") == "Short summary"

    classify_kwargs = create.call_args_list[0].kwargs
    summary_kwargs = create.call_args_list[1].kwargs
    assert classify_kwargs["max_completion_tokens"] == 512
    assert classify_kwargs["extra_body"] == {"reasoning_effort": "none"}
    assert "max_tokens" not in classify_kwargs
    assert "temperature" not in classify_kwargs
    assert summary_kwargs["max_completion_tokens"] == 256
    assert summary_kwargs["extra_body"] == {"reasoning_effort": "none"}
    assert summary_kwargs["temperature"] == 0.3
    assert "max_tokens" not in summary_kwargs


def test_length_limit_is_observable_without_using_partial_output(caplog):
    client = Mock()
    client.chat.completions.create.side_effect = [
        reply('{"type":"Insight"', "length"),
        reply("Incomplete summary", "length"),
    ]
    assert classifier(client, "o3-mini").classify("xyz") == ("Memory", 0.3)
    assert summarize_content("x" * 800, client, "o3-mini") is None
    assert "CLASSIFICATION_MAX_TOKENS" in caplog.text
    assert "MEMORY_SUMMARY_MAX_TOKENS" in caplog.text
