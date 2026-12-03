"""Tests for surfacing embedding provider and placeholder fallback in /health."""

from __future__ import annotations

import logging
import sys
import types
from typing import Any

from flask import Flask

from automem.api.health import create_health_blueprint
from automem.embedding.provider_init import init_embedding_provider
from automem.service_state import ServiceState


class _DummyProvider:
    def __init__(self, name: str) -> None:
        self._name = name

    def provider_name(self) -> str:
        return self._name


class _DummyGraph:
    def query(self, _cypher: str, _params: Any = None) -> Any:
        return types.SimpleNamespace(result_set=[[0]])


class _DummyQdrant:
    def get_collection(self, _name: str) -> Any:
        return types.SimpleNamespace(
            config=types.SimpleNamespace(
                params=types.SimpleNamespace(vectors=types.SimpleNamespace(size=768))
            )
        )

    def count(self, **_kwargs: Any) -> Any:
        return types.SimpleNamespace(count=0)


def _make_client(state: ServiceState):
    app = Flask(__name__)
    bp = create_health_blueprint(
        get_memory_graph=lambda: _DummyGraph(),
        get_qdrant_client=lambda: _DummyQdrant(),
        state=state,
        graph_name="memories",
        collection_name="memories",
        utc_now=lambda: "2026-12-04T00:00:00Z",
    )
    app.register_blueprint(bp)
    return app.test_client()


def test_health_reports_degraded_on_auto_placeholder_fallback(monkeypatch):
    for key in ("VOYAGE_API_KEY", "OPENAI_API_KEY", "OLLAMA_BASE_URL", "OLLAMA_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "auto")

    def _failing_fastembed(*_args, **_kwargs):
        raise RuntimeError("Simulated fastembed model download failure")

    fake_mod = types.ModuleType("automem.embedding.fastembed")
    fake_mod.FastEmbedProvider = _failing_fastembed
    monkeypatch.setitem(sys.modules, "automem.embedding.fastembed", fake_mod)

    state = ServiceState()
    state.effective_vector_size = 768
    init_embedding_provider(
        state=state,
        logger=logging.getLogger("test"),
        vector_size_config=768,
        embedding_model="text-embedding-3-small",
    )

    resp = _make_client(state).get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "degraded"
    assert body["embedding"]["provider"] == "placeholder"
    assert body["embedding"]["placeholder_fallback"] is True


def test_health_stays_healthy_on_explicit_placeholder_provider(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "placeholder")
    state = ServiceState()
    state.effective_vector_size = 768
    init_embedding_provider(
        state=state,
        logger=logging.getLogger("test"),
        vector_size_config=768,
        embedding_model="text-embedding-3-small",
    )

    resp = _make_client(state).get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "healthy"
    assert body["embedding"]["provider"] == "placeholder"
    assert body["embedding"]["placeholder_fallback"] is False


def test_health_reports_real_provider_and_no_placeholder_fallback():
    state = ServiceState()
    state.effective_vector_size = 768
    state.embedding_provider = _DummyProvider("fastembed:BAAI/bge-base-en-v1.5")
    state.embedding_placeholder_fallback = False

    resp = _make_client(state).get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "healthy"
    assert body["embedding"]["provider"] == "fastembed:BAAI/bge-base-en-v1.5"
    assert body["embedding"]["placeholder_fallback"] is False
