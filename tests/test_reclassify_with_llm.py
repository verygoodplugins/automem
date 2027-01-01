"""Request parameters sent by scripts/reclassify_with_llm.py."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import dotenv
import pytest

from automem.classification.memory_classifier import MemoryClassifier

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "reclassify_with_llm.py"


@pytest.fixture
def script(monkeypatch):
    # The script loads .env files on import. Keep a developer's settings out of the tests.
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delenv("CLASSIFICATION_MODEL", raising=False)
    spec = importlib.util.spec_from_file_location("reclassify_with_llm", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def classify(script):
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content='{"type": "Decision", "confidence": 0.9}')
            )
        ]
    )
    assert script.classify_with_llm(client, "Chose Redis.") == ("Decision", 0.9)
    return client.chat.completions.create.call_args.kwargs


def test_default_model_disables_reasoning(script):
    kwargs = classify(script)
    assert kwargs["model"] == "gpt-6-luna"
    assert kwargs["max_completion_tokens"] == 50
    assert kwargs["extra_body"] == {"reasoning_effort": "none"}
    assert "max_tokens" not in kwargs


def test_other_newer_openai_models_use_max_completion_tokens(script, monkeypatch):
    monkeypatch.setattr(script, "CLASSIFICATION_MODEL", "gpt-5.4-mini")
    kwargs = classify(script)
    assert kwargs["max_completion_tokens"] == 50
    assert not {"max_tokens", "temperature", "extra_body"} & set(kwargs)


def test_other_providers_keep_max_tokens(script, monkeypatch):
    monkeypatch.setattr(script, "CLASSIFICATION_MODEL", "google/gemini-3.1-flash-lite-preview")
    kwargs = classify(script)
    assert kwargs["max_tokens"] == 50
    assert kwargs["temperature"] == 0.3
    assert not {"max_completion_tokens", "extra_body"} & set(kwargs)


def test_prefixes_match_the_service_classifier(script):
    assert script.MAX_COMPLETION_PREFIXES == MemoryClassifier.MAX_COMPLETION_PREFIXES


@pytest.mark.parametrize("dry_run", [False, True])
def test_failed_classification_leaves_the_memory_unchanged(script, monkeypatch, capsys, dry_run):
    def reply(**kwargs):
        content = kwargs["messages"][1]["content"]
        if content == "call fails":
            raise RuntimeError("model not found")
        text = "not json" if content == "unusable reply" else '{"type": "Habit", "confidence": 0.9}'
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    client = MagicMock()
    client.chat.completions.create.side_effect = reply
    updates = []
    memories = [
        {"id": content, "content": content, "old_confidence": 0.3}
        for content in ("call fails", "unusable reply", "runs daily")
    ]
    monkeypatch.setattr(script, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(script, "CLASSIFICATION_BASE_URL", None)
    monkeypatch.setattr(script, "FalkorDB", MagicMock())
    monkeypatch.setattr(script, "QdrantClient", MagicMock())
    monkeypatch.setattr(script, "OpenAI", lambda **kwargs: client)
    monkeypatch.setattr(script, "get_fallback_memories", lambda *args, **kwargs: memories)
    monkeypatch.setattr(
        script, "update_memory_type", lambda *args: updates.append(args[2:]) or True
    )
    monkeypatch.setattr("sys.argv", ["reclassify_with_llm.py", "--yes"] + ["--dry-run"] * dry_run)

    script.main()

    assert updates == ([] if dry_run else [("runs daily", "Habit", 0.9)])
    output = capsys.readouterr().out
    assert "Success: 1\n" in output
    assert "Failed: 2\n" in output
    assert "Context:" not in output
