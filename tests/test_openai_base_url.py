"""A blank OPENAI_BASE_URL must not become the address of any OpenAI client.

These tests build the real SDK client, not the stub from conftest.py. A stub cannot
show the bug: the SDK reads OPENAI_BASE_URL itself whenever ``base_url`` is left out.
No request is sent.
"""

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import dotenv
import pytest

from automem.embedding.openai import OpenAIEmbeddingProvider
from automem.service_runtime import init_openai
from consolidation import MemoryConsolidator

DEFAULT = "https://api.openai.com/v1/"
CUSTOM = "https://llm.example.test/v1"
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "reclassify_with_llm.py"


def _openai_modules():
    return {k: m for k, m in sys.modules.items() if k == "openai" or k.startswith("openai.")}


@pytest.fixture(scope="module")
def real_sdk():
    """Import the installed SDK, then put the suite's stub back."""
    before = _openai_modules()
    for name in before:
        del sys.modules[name]
    try:
        yield importlib.import_module("openai")
    finally:
        for name in _openai_modules():
            del sys.modules[name]
        sys.modules.update(before)


@pytest.fixture(autouse=True)
def use_real_sdk(monkeypatch, real_sdk):
    monkeypatch.setattr("automem.embedding.openai.OpenAI", real_sdk.OpenAI)


def _classification_client(monkeypatch, sdk):
    state = SimpleNamespace(openai_client=None)
    init_openai(state=state, logger=Mock(), openai_cls=sdk.OpenAI, get_env_fn=os.environ.get)
    return state.openai_client


def _identity_client(monkeypatch, sdk):
    return MemoryConsolidator(Mock())._get_openai_client()


def _embedding_client(monkeypatch, sdk):
    return OpenAIEmbeddingProvider(api_key="test-key").client


def _reclassify_client(monkeypatch, sdk):
    created = []

    class StopAfterClient(Exception):
        pass

    def build(**kwargs):
        created.append(sdk.OpenAI(**kwargs))
        raise StopAfterClient

    # The script loads .env files on import. Keep a developer's settings out of the tests.
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delenv("CLASSIFICATION_BASE_URL", raising=False)
    spec = importlib.util.spec_from_file_location("reclassify_with_llm", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "OpenAI", build)
    monkeypatch.setattr(script, "FalkorDB", Mock())
    monkeypatch.setattr(script, "QdrantClient", Mock())
    monkeypatch.setattr(sys, "argv", ["reclassify_with_llm.py", "--dry-run"])
    with pytest.raises(StopAfterClient):
        script.main()
    return created[0]


@pytest.mark.parametrize(
    "build_client",
    [_classification_client, _identity_client, _embedding_client, _reclassify_client],
)
@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, DEFAULT), ("", DEFAULT), ("   ", DEFAULT), (f" {CUSTOM} ", f"{CUSTOM}/")],
    ids=["unset", "empty", "spaces", "custom"],
)
def test_client_address(monkeypatch, real_sdk, build_client, value, expected):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    if value is None:
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("OPENAI_BASE_URL", value)

    assert str(build_client(monkeypatch, real_sdk).base_url) == expected


def test_blank_address_still_sends_dimensions_to_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "")

    provider = OpenAIEmbeddingProvider(api_key="test-key", dimension=1024)

    assert provider._create_kwargs("text", provider.model)["dimensions"] == 1024
    assert provider.provider_name() == "openai:text-embedding-3-small"
