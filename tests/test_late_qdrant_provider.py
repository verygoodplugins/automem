"""Qdrant answering after startup has already picked an embedding provider."""

import sys
import time
from queue import Queue
from threading import Event, Timer
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
from flask import Flask, g

import app as automem_app
from automem import config, service_runtime_bindings
from automem.api.health import create_health_blueprint
from automem.embedding.runtime_helpers import (
    generate_placeholder_embedding,
    generate_real_embedding,
    generate_real_embeddings_batch,
)
from automem.embedding.runtime_pipeline import process_embedding_batch
from automem.service_runtime_bindings import create_service_runtime
from automem.service_state import ServiceState
from automem.sync.runtime_worker import run_sync_check
from automem.utils.validation import VectorDimensionMismatchError, get_effective_vector_size
from tests.test_api_endpoints import auth_headers, client, mock_state  # noqa: F401

COLLECTION = "memories"
APP_STATE = automem_app.state  # the object that the routes were created with


class FakeQdrant:
    """An existing collection on a server that can be unreachable."""

    def __init__(self, size):
        self.size = size
        self.reachable = False

    def _require_connection(self):
        if not self.reachable:
            raise ConnectionError("Connection refused")

    def get_collection(self, _name):
        self._require_connection()
        vectors = SimpleNamespace(size=self.size)
        return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=vectors)))

    def get_collections(self):
        self._require_connection()
        return SimpleNamespace(collections=[SimpleNamespace(name=COLLECTION)])


class FakeLocalModel:
    """FastEmbedProvider stand-in: like the real one, unknown sizes get the 768d model."""

    loaded = []
    download_fails = False
    on_load = None

    def __init__(self, dimension):
        if FakeLocalModel.on_load is not None:
            FakeLocalModel.on_load(dimension)
        if FakeLocalModel.download_fails:
            raise OSError("model download failed")
        self._dimension = dimension if dimension in (384, 768, 1024) else 768
        FakeLocalModel.loaded.append(dimension)

    def generate_embedding(self, _text):
        return [1.0] * self._dimension

    def generate_embeddings_batch(self, texts):
        return [self.generate_embedding(text) for text in texts]

    def dimension(self):
        return self._dimension

    def provider_name(self):
        return f"fake-local:{self._dimension}"


class InlineThread:
    """Run the target where it is started, so a test sees its result at once."""

    started = []

    def __init__(self, target, daemon=None, name=None):
        self._target = target

    def start(self):
        InlineThread.started.append(self._target)
        self._target()


@pytest.fixture
def server(monkeypatch):
    """A server configured for 768d over a 1024d collection, before any startup step."""
    monkeypatch.setattr(config, "QDRANT_URL", "http://qdrant.test:6333")
    monkeypatch.setattr(config, "QDRANT_API_KEY", None)
    monkeypatch.setattr(config, "VECTOR_SIZE", 768)
    monkeypatch.setattr(config, "COLLECTION_NAME", COLLECTION)
    monkeypatch.setenv("QDRANT_ENSURE_PAYLOAD_INDEXES", "false")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    for name in (
        "VECTOR_SIZE_AUTODETECT",
        "VOYAGE_API_KEY",
        "OPENAI_API_KEY",
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)

    fastembed = ModuleType("automem.embedding.fastembed")
    fastembed.FastEmbedProvider = FakeLocalModel
    monkeypatch.setitem(sys.modules, "automem.embedding.fastembed", fastembed)
    monkeypatch.setattr(FakeLocalModel, "loaded", [])
    monkeypatch.setattr(FakeLocalModel, "download_fails", False)
    monkeypatch.setattr(FakeLocalModel, "on_load", None)
    monkeypatch.setattr(InlineThread, "started", [])

    state = ServiceState(effective_vector_size=768)
    qdrant = FakeQdrant(size=1024)
    logger = MagicMock()

    def build(**extra):
        runtime = create_service_runtime(
            get_state_fn=lambda: state,
            logger=logger,
            openai_cls=None,
            get_env_fn=lambda _name: None,
            vector_size_config_fn=lambda: 768,
            embedding_model_fn=lambda: "text-embedding-3-small",
            falkordb_cls=None,
            graph_name="memories",
            falkordb_port=6379,
            qdrant_client_cls=lambda **_kwargs: qdrant,
            collection_name=COLLECTION,
            get_effective_vector_size_fn=get_effective_vector_size,
            vector_params_cls=MagicMock(),
            hnsw_config_diff_cls=MagicMock(),
            distance_enum=SimpleNamespace(COSINE="Cosine"),
            payload_schema_type_enum=None,
            get_init_falkordb_fn=lambda: lambda: None,
            get_init_qdrant_fn=lambda: runtime.init_qdrant,
            **extra,
        )
        return runtime

    def embedding_kwargs(runtime):
        return {
            "init_embedding_provider": runtime.init_embedding_provider,
            "state": state,
            "logger": logger,
            "placeholder_embedding": lambda text: generate_placeholder_embedding(
                text, state.effective_vector_size
            ),
        }

    def start(runtime):
        """The two steps of run_default_server that matter here, in its order."""
        runtime.init_qdrant()
        runtime.init_embedding_provider()

    def health(runtime):
        app = Flask(__name__)
        app.register_blueprint(
            create_health_blueprint(
                lambda: object(), runtime.get_qdrant_client, state, "g", COLLECTION, lambda: "now"
            )
        )
        return app.test_client().get("/health").get_json()

    monkeypatch.setattr("automem.api.health.count_falkor_memories", lambda *_args: 3)
    monkeypatch.setattr("automem.api.health.count_qdrant_points", lambda *_args: 3)

    return SimpleNamespace(
        state=state,
        qdrant=qdrant,
        logger=logger,
        build=build,
        start=start,
        health=health,
        embed_query=lambda runtime, text: generate_real_embedding(
            text, query=True, **embedding_kwargs(runtime)
        ),
        embed_batch=lambda runtime, texts: generate_real_embeddings_batch(
            texts, allow_placeholder_fallback=False, **embedding_kwargs(runtime)
        ),
    )


def test_late_connection_embeds_with_a_provider_for_the_collection_size(server):
    runtime = server.build()
    server.start(runtime)
    assert server.state.embedding_provider.dimension() == 768

    server.qdrant.reachable = True
    assert runtime.get_qdrant_client() is server.qdrant
    assert server.state.effective_vector_size == 1024

    assert server.embed_query(runtime, "what did we decide?") == [1.0] * 1024
    assert server.embed_batch(runtime, ["a new memory"]) == [[1.0] * 1024]
    assert server.state.embedding_provider.dimension() == 1024


def test_late_connection_recovers_without_any_embedding_request(server):
    """A server that is only asked for /health must not stay on the wrong model."""
    runtime = server.build(thread_cls=InlineThread)
    server.start(runtime)
    server.qdrant.reachable = True

    health = server.health(runtime)

    assert server.state.embedding_provider.dimension() == 1024
    assert health["status"] == "healthy"


def test_late_connection_repairs_missing_vectors_with_the_new_provider(server):
    """Memories stored while Qdrant was away were never queued for a vector."""
    provider_sizes = []
    runtime = server.build(
        thread_cls=InlineThread,
        run_sync_check_fn=lambda: provider_sizes.append(
            server.state.embedding_provider.dimension()
        ),
    )
    server.start(runtime)
    server.state.sync_thread = object()
    server.qdrant.reachable = True

    runtime.get_qdrant_client()
    runtime.get_qdrant_client()

    assert provider_sizes == [1024]


def test_every_late_connection_repairs_missing_vectors(server):
    """A parallel attempt that fails can drop a fresh connection; memories miss out again."""
    run_sync_check = MagicMock()
    runtime = server.build(thread_cls=InlineThread, run_sync_check_fn=run_sync_check)
    server.start(runtime)
    server.state.sync_thread = object()
    server.qdrant.reachable = True

    runtime.get_qdrant_client()
    server.state.qdrant = None
    runtime.get_qdrant_client()

    assert run_sync_check.call_count == 2


def test_late_connection_leaves_missing_vectors_when_auto_repair_is_off(server):
    run_sync_check = MagicMock()
    runtime = server.build(thread_cls=InlineThread, run_sync_check_fn=run_sync_check)
    server.start(runtime)
    assert server.state.sync_thread is None  # SYNC_AUTO_REPAIR=false starts no sync worker
    server.qdrant.reachable = True

    runtime.get_qdrant_client()

    assert server.state.embedding_provider.dimension() == 1024
    run_sync_check.assert_not_called()


def test_late_connection_with_the_same_size_keeps_the_provider(server):
    server.qdrant.size = 768
    runtime = server.build(thread_cls=InlineThread)
    server.start(runtime)
    provider = server.state.embedding_provider
    server.qdrant.reachable = True

    runtime.get_qdrant_client()
    server.embed_query(runtime, "q")

    assert server.state.embedding_provider is provider
    assert FakeLocalModel.loaded == [768]


@pytest.mark.parametrize("collection_size", [768, 1024, 3072])
def test_normal_startup_loads_one_provider_and_starts_no_recovery(server, collection_size):
    """3072 has no local model: the 768d one is used, and must not be reloaded per call."""
    server.qdrant.size = collection_size
    server.qdrant.reachable = True
    runtime = server.build(thread_cls=InlineThread)
    server.start(runtime)

    for _ in range(3):
        runtime.get_qdrant_client()
        server.embed_query(runtime, "q")

    assert FakeLocalModel.loaded == [collection_size]
    assert InlineThread.started == []


def test_injected_provider_is_never_replaced(server):
    provider = FakeLocalModel(dimension=768)
    server.state.embedding_provider = provider
    server.state.qdrant = server.qdrant
    server.state.effective_vector_size = 1024

    server.build().init_embedding_provider()

    assert server.state.embedding_provider is provider


def test_failed_choice_is_repeated_in_the_background(server, monkeypatch):
    """Meanwhile the server answers, says it is degraded and stores no made-up vector."""
    repaired_with = []
    runtime = server.build(
        thread_cls=InlineThread,
        run_sync_check_fn=lambda: repaired_with.append(
            server.state.embedding_provider.provider_name()
        ),
    )
    server.start(runtime)
    server.state.sync_thread = object()
    provider = server.state.embedding_provider
    FakeLocalModel.download_fails = True
    pauses = []

    def during_pause(seconds):
        pauses.append(seconds)
        health = server.health(runtime)
        assert health["status"] == "degraded"
        assert health["vector_dimensions"]["provider"] == 768
        assert server.state.embedding_provider is provider
        started = time.monotonic()
        assert len(server.embed_query(runtime, "q")) == 1024
        assert time.monotonic() - started < service_runtime_bindings.PROVIDER_WAIT_SECONDS / 2
        with pytest.raises(RuntimeError):
            server.embed_batch(runtime, ["a new memory"])
        assert repaired_with == []
        FakeLocalModel.download_fails = len(pauses) < 2

    monkeypatch.setattr(service_runtime_bindings, "sleep", during_pause)
    server.qdrant.reachable = True

    runtime.get_qdrant_client()

    assert pauses == [service_runtime_bindings.RESELECT_RETRY_SECONDS] * 2
    assert server.embed_query(runtime, "q") == [1.0] * 1024
    assert server.health(runtime)["status"] == "healthy"
    assert repaired_with == ["fake-local:1024"]


def test_requests_wait_while_the_other_model_loads(server):
    """Loading from the cache takes about a second; answering without it would be wrong."""
    runtime = server.build()
    server.start(runtime)
    loading = Event()
    FakeLocalModel.on_load = lambda _dimension: loading.wait(timeout=10)
    server.qdrant.reachable = True
    runtime.get_qdrant_client()
    Timer(0.2, loading.set).start()

    assert server.embed_query(runtime, "q") == [1.0] * 1024


def test_requests_do_not_wait_for_a_long_download(server, monkeypatch):
    runtime = server.build()
    server.start(runtime)
    downloads, downloaded = [], Event()

    def download(dimension):
        downloads.append(dimension)
        downloaded.wait(timeout=30)

    FakeLocalModel.on_load = download
    server.qdrant.reachable = True
    runtime.get_qdrant_client()
    try:
        monkeypatch.setattr(service_runtime_bindings, "PROVIDER_WAIT_SECONDS", 0.05)
        started = time.monotonic()
        assert len(server.embed_query(runtime, "q")) == 1024
        assert time.monotonic() - started < 10
        assert server.state.embedding_provider.dimension() == 768  # answered without it

        # One request found out that it takes long. The next ones do not wait at all.
        monkeypatch.setattr(service_runtime_bindings, "PROVIDER_WAIT_SECONDS", 20)
        started = time.monotonic()
        server.embed_query(runtime, "q")
        assert time.monotonic() - started < 10
        assert downloads == [1024]
    finally:
        downloaded.set()

    deadline = time.monotonic() + 10
    while server.state.embedding_provider.dimension() != 1024 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.embed_query(runtime, "q") == [1.0] * 1024


def test_connection_while_the_first_provider_loads(server):
    """WSGI servers do both on first use, so one request can connect during another's load."""
    runtime = server.build(thread_cls=InlineThread)
    runtime.init_qdrant()

    def connect(_dimension):
        FakeLocalModel.on_load = None
        server.qdrant.reachable = True
        runtime.get_qdrant_client()

    FakeLocalModel.on_load = connect

    assert server.embed_query(runtime, "q") == [1.0] * 1024
    assert FakeLocalModel.loaded == [768, 1024]


def test_late_collection_that_no_model_fits_ends_like_a_restart(server):
    """The local 768d model stands in for every unknown size. Retrying cannot help."""
    server.qdrant.size = 3072
    runtime = server.build(thread_cls=InlineThread)
    server.start(runtime)
    server.qdrant.reachable = True

    for _ in range(3):
        health = server.health(runtime)
        server.embed_query(runtime, "q")

    assert FakeLocalModel.loaded == [768, 3072]
    assert health["status"] == "degraded"


def test_vector_from_before_the_size_was_adopted_is_generated_again(server):
    """The worker keeps vectors between storage retries; these could never be stored."""
    runtime = server.build(thread_cls=InlineThread)
    server.start(runtime)
    server.state.embedding_queue = Queue()
    server.state.embedding_queue.put(("a", "alpha"))
    stored = []

    def store(_memory_id, _content, vector):
        server.qdrant.reachable = True
        runtime.get_qdrant_client()
        if len(vector) != server.qdrant.size:
            raise ValueError(f"expected dim: {server.qdrant.size}, got {len(vector)}")
        stored.append(vector)

    process_embedding_batch(
        state=server.state,
        batch=[server.state.embedding_queue.get()],
        logger=server.logger,
        generate_real_embeddings_batch_fn=lambda texts: server.embed_batch(runtime, texts),
        store_embedding_in_qdrant_fn=store,
        sleep_fn=lambda _seconds: None,
    )

    assert stored == [[1.0] * 1024]
    assert server.state.embedding_stats["exhausted"] == 0


@pytest.mark.parametrize("at_startup", ["fake-local:768", "placeholder"])
def test_auto_does_not_recover_with_placeholders(server, monkeypatch, at_startup):
    """The repair would store them, and a stored vector is not missing, so it would stay."""
    monkeypatch.setenv("EMBEDDING_PROVIDER", "auto")
    runtime = server.build(thread_cls=InlineThread)
    FakeLocalModel.download_fails = at_startup == "placeholder"
    server.start(runtime)
    FakeLocalModel.download_fails = True
    server.qdrant.reachable = True
    seen = []

    def during_pause(_seconds):
        seen.append(
            (server.state.embedding_provider.provider_name(), server.health(runtime)["status"])
        )
        FakeLocalModel.download_fails = False

    monkeypatch.setattr(service_runtime_bindings, "sleep", during_pause)

    runtime.get_qdrant_client()

    assert seen == [(at_startup, "degraded")]
    assert server.state.embedding_provider.provider_name() == "fake-local:1024"


def test_configured_placeholders_are_chosen_again(server, monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "placeholder")
    runtime = server.build(thread_cls=InlineThread)
    server.start(runtime)
    server.qdrant.reachable = True

    assert server.health(runtime)["vector_dimensions"]["provider"] == 1024


def test_strict_size_still_rejects_a_late_collection(server, monkeypatch):
    monkeypatch.setenv("VECTOR_SIZE_AUTODETECT", "false")
    runtime = server.build(thread_cls=InlineThread)
    server.start(runtime)
    provider = server.state.embedding_provider
    server.qdrant.reachable = True

    for _ in range(2):
        with pytest.raises(VectorDimensionMismatchError):
            runtime.get_qdrant_client()

    assert server.state.embedding_provider is provider
    assert server.state.effective_vector_size == 768
    assert InlineThread.started == []


def test_health_is_degraded_while_provider_and_collection_disagree(server):
    server.state.qdrant = server.qdrant
    server.qdrant.reachable = True
    server.state.effective_vector_size = 1024
    server.state.embedding_provider = FakeLocalModel(dimension=768)

    health = server.health(server.build())

    assert health["sync_status"] == "synced"
    assert health["status"] == "degraded"
    assert health["vector_dimensions"]["provider"] == 768
    assert health["vector_dimensions"]["collection"] == 1024


def test_health_stays_degraded_when_the_collection_size_cannot_be_read(server):
    server.state.qdrant = server.qdrant
    server.state.effective_vector_size = 1024
    server.state.embedding_provider = FakeLocalModel(dimension=768)

    health = server.health(server.build())

    assert health["vector_dimensions"]["collection"] is None
    assert health["status"] == "degraded"


def test_health_accepts_an_adopted_collection_size(server):
    """VECTOR_SIZE may differ from the collection; only the provider has to match it."""
    server.qdrant.reachable = True
    runtime = server.build()
    server.start(runtime)

    health = server.health(runtime)

    assert health["vector_dimensions"] == {
        "configured": 768,
        "effective": 1024,
        "collection": 1024,
        "provider": 1024,
        "mismatch": True,
    }
    assert health["status"] == "healthy"


def test_health_before_any_provider_is_chosen(server):
    """WSGI servers pick a provider on first use; /health must not load a model."""
    server.qdrant.reachable = True

    health = server.health(server.build())

    assert health["vector_dimensions"]["provider"] is None
    assert health["status"] == "healthy"
    assert FakeLocalModel.loaded == []


def test_app_runs_its_sync_check_after_a_late_connection(monkeypatch):
    """Covers the wiring in app.py, with a real background thread."""
    app = automem_app
    qdrant = FakeQdrant(size=1024)
    qdrant.reachable = True
    for name in ("get_collection", "get_collections"):
        monkeypatch.setattr(
            app.QdrantClient,
            name,
            lambda _self, *args, _call=getattr(qdrant, name): _call(*args),
            raising=False,
        )
    monkeypatch.setattr(config, "QDRANT_URL", "http://qdrant.test:6333")
    monkeypatch.setenv("QDRANT_ENSURE_PAYLOAD_INDEXES", "false")
    state = app.ServiceState(
        embedding_provider=FakeLocalModel(dimension=1024), sync_thread=object()
    )
    monkeypatch.setattr(app, "state", state)
    checked = Event()
    monkeypatch.setattr(app, "_run_sync_check", checked.set)

    assert app.get_qdrant_client() is not None

    assert checked.wait(timeout=5)


@pytest.fixture
def route_state(mock_state, monkeypatch):
    """``mock_state`` replaces only ``app.state``, but some routes read the state that they
    were created with. In a server the two are one object, so put them back together."""
    monkeypatch.setattr(automem_app, "state", APP_STATE)
    monkeypatch.setattr(APP_STATE, "memory_graph", mock_state.memory_graph)
    monkeypatch.setattr(APP_STATE, "qdrant", mock_state.qdrant)
    return APP_STATE


@pytest.fixture
def store_batch(client, route_state, auth_headers, monkeypatch):
    """Store two memories and return the response, the stored points and the queued ids."""

    def run(provider, chosen_for, effective):
        recovery = Event()  # one is running, and requests no longer wait for it
        recovery.set()
        for name, value in {
            "embedding_provider": provider,
            "embedding_provider_vector_size": chosen_for,
            "embedding_provider_recovery": recovery,
            "effective_vector_size": effective,
            "embedding_queue": Queue(),
            "embedding_pending": set(),
            "embedding_inflight": set(),
        }.items():
            monkeypatch.setattr(APP_STATE, name, value)
        response = client.post(
            "/memory/batch",
            headers=auth_headers,
            json={
                "memories": [
                    {"content": "alpha", "type": "Insight"},
                    {"content": "beta", "type": "Insight"},
                ],
                "sync_embeddings": True,
            },
        )
        assert response.status_code == 201, response.json
        return response.json, APP_STATE.qdrant.points, APP_STATE.embedding_pending

    return run


def test_batch_store_leaves_vectors_to_the_worker_while_no_provider_fits(store_batch):
    """It embeds by itself, and a stored placeholder is not missing, so nothing replaces it."""
    body, points, pending = store_batch(
        FakeLocalModel(dimension=768), chosen_for=768, effective=1024
    )

    assert points == {}
    assert pending == set(body["memory_ids"])
    assert body["qdrant"] == "queued"


def test_batch_store_drops_vectors_when_the_size_is_adopted_meanwhile(store_batch):
    class AdoptsWhileEmbedding(FakeLocalModel):
        def provider_name(self):
            APP_STATE.effective_vector_size = 1024
            return super().provider_name()

    body, points, pending = store_batch(
        AdoptsWhileEmbedding(dimension=768), chosen_for=768, effective=768
    )

    assert points == {}
    assert pending == set(body["memory_ids"])


def test_batch_store_keeps_its_vectors_when_the_provider_fits(store_batch):
    body, points, pending = store_batch(
        FakeLocalModel(dimension=1024), chosen_for=1024, effective=1024
    )

    assert {id_: point["vector"] for id_, point in points.items()} == {
        id_: [1.0] * 1024 for id_ in body["memory_ids"]
    }
    assert pending == set()


OWN_VECTOR = {"content": "text", "type": "Insight", "embedding": [0.5] * 768}


@pytest.fixture
def store_own_vector(client, route_state, auth_headers, monkeypatch):
    """Store a memory with a vector from its caller, and run something while it is written."""
    monkeypatch.setattr(route_state, "effective_vector_size", 768)
    write = route_state.qdrant.upsert

    def run(during_write, error=None):
        def upsert(**kwargs):
            during_write(lambda: write(**kwargs))
            if error is not None:
                raise error
            return write(**kwargs)

        monkeypatch.setattr(route_state.qdrant, "upsert", upsert)
        response = client.post("/memory", headers=auth_headers, json=OWN_VECTOR)
        assert response.status_code == 201

    return run


@pytest.fixture
def sync_check(route_state):
    """Run the real sync check and return how many memories it takes for ones without a vector."""

    def run():
        run_sync_check(
            state=route_state,
            logger=MagicMock(),
            get_memory_graph_fn=lambda: route_state.memory_graph,
            get_qdrant_client_fn=lambda: route_state.qdrant,
            collection_name=COLLECTION,
            utc_now_fn=lambda: "now",
            enqueue_embedding_fn=MagicMock(),
        )
        assert route_state.sync_last_result["falkordb_count"] == 1
        return route_state.sync_last_result["missing_count"]

    return run


def test_repair_skips_a_memory_whose_own_vector_is_being_stored(
    store_own_vector, sync_check, route_state
):
    """The worker would replace the caller's vector, and the request reports it as stored."""
    missing = []

    store_own_vector(lambda _write: missing.append(sync_check()))

    assert missing == [0]
    assert route_state.vector_writes == []


def test_repair_skips_a_memory_that_another_request_stored_too(
    store_own_vector, sync_check, route_state
):
    """Requests with one idempotency key share the id, and the other one can end first."""
    missing = []

    def during_write(_write):
        other = automem_app.app
        with other.app_context(), other.test_request_context("/memory", method="POST"):
            (g.vector_write,) = route_state.vector_writes
            route_state.vector_writes += [g.vector_write]
        missing.append(sync_check())

    store_own_vector(during_write)

    assert missing == [0]
    assert route_state.vector_writes == []


def test_repair_skips_a_vector_that_arrives_during_its_scan(
    store_own_vector, sync_check, route_state, monkeypatch
):
    missing = []
    scan = route_state.qdrant.scroll

    def during_write(write):
        notes = list(route_state.vector_writes)

        def scroll(**kwargs):
            found = scan(**kwargs)
            write()
            route_state.vector_writes.clear()  # the request ends
            return found

        monkeypatch.setattr(route_state.qdrant, "scroll", scroll)
        missing.append(sync_check())
        route_state.vector_writes += notes  # for the real end of this request

    store_own_vector(during_write)

    assert missing == [0]


def test_repair_covers_an_own_vector_that_was_not_stored(store_own_vector, sync_check):
    store_own_vector(lambda _write: None, error=ConnectionError("gone"))

    assert sync_check() == 1


def test_failed_store_leaves_no_write_behind(client, route_state, auth_headers, monkeypatch):
    monkeypatch.setattr(route_state, "effective_vector_size", 768)
    monkeypatch.setattr(route_state.memory_graph, "query", MagicMock(side_effect=OSError("down")))

    assert client.post("/memory", headers=auth_headers, json=OWN_VECTOR).status_code == 500

    assert route_state.vector_writes == []
