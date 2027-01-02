"""A vector that could not be generated ends up right or missing, never present but wrong.

The sync check finds a memory without a point, and a point that was written for another text
(see `test_outdated_vectors.py`). It cannot see a placeholder that stands in for a failed
provider, because that point names the present text.
"""

import hashlib
import math
from contextvars import Context
from queue import Empty, Queue
from types import SimpleNamespace

import pytest
from qdrant_client import models

import app as automem_app
from automem.embedding import runtime_bindings
from automem.embedding.runtime_helpers import generate_placeholder_embedding
from automem.stores.runtime_clients import QDRANT_FILTERED_PAYLOAD_FIELDS
from automem.stores.vector_payload import build_qdrant_payload, content_fingerprint
from tests.test_api_endpoints import (  # noqa: F401
    MockQdrantClient,
    auth_headers,
    client,
    mock_state,
)

APP_STATE = automem_app.state  # the object that the routes were created with
COLLECTION = automem_app.COLLECTION_NAME
MEMORY_ID = "00000000-0000-0000-0000-0000000002a7"
OLD_TEXT = "The launch is on Monday"
NEW_TEXT = "The launch moved to Friday"
SIZE = 8


def vector_for(text):
    digest = hashlib.sha256(f"model:{text}".encode()).digest()
    return [byte / 255 - 0.5 for byte in digest[:SIZE]]


def cosine(left, right):
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    return dot / (math.hypot(*left) * math.hypot(*right))


class FilteringQdrant(MockQdrantClient):
    """Mock Qdrant that checks vector sizes and applies the filters of the routes.

    Like a Qdrant in strict mode, it refuses to filter on a field that has no index.
    """

    before_delete = None

    def upsert(self, collection_name, points, wait=False):
        if any(len(point.vector) != SIZE for point in points):
            raise ValueError("Wrong input: Vector dimension error")
        super().upsert(collection_name, points)

    def retrieve(self, collection_name, ids, with_payload=True, with_vectors=False):
        return [
            SimpleNamespace(
                id=id_,
                payload=dict(self.points[id_]["payload"]),
                vector=self.points[id_]["vector"] if with_vectors else None,
            )
            for id_ in ids
            if id_ in self.points
        ]

    def _matching(self, selector):
        def meets(payload, condition):
            if hasattr(condition, "is_empty"):
                key, wanted = condition.is_empty.key, None
            else:
                key, wanted = condition.key, condition.match.value
            if key not in QDRANT_FILTERED_PAYLOAD_FIELDS:
                raise ValueError(f"Index required but not found for {key}")
            return payload.get(key) == wanted

        assert not getattr(selector, "must_not", None) and not getattr(selector, "should", None)
        ids, *conditions = selector.must
        return [
            id_
            for id_ in ids.has_id
            if id_ in self.points
            and all(meets(self.points[id_]["payload"], condition) for condition in conditions)
        ]

    def delete(self, collection_name, points_selector, wait=False):
        if not isinstance(points_selector, models.Filter):
            return super().delete(collection_name, points_selector)
        if self.before_delete is not None:
            self.before_delete()
        for id_ in self._matching(points_selector):
            del self.points[id_]

    def set_payload(self, collection_name, payload, points, wait=True):
        for id_ in self._matching(points):
            self.points[id_]["payload"].update(payload)

    def get_collection(self, _name):
        vectors = SimpleNamespace(size=SIZE)
        return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=vectors)))


class SwitchableProvider:
    """A provider that can fail or return another size than the collection has."""

    def __init__(self, name="switchable"):
        self.name = name
        self.mode = "ok"
        self.rejected_text = None
        self.during = None
        self.single_calls = []

    def generate_embedding(self, text):
        self.single_calls.append(text)
        return self._embed(text)

    def _embed(self, text):
        during, self.during = self.during, None
        mode = self.mode
        if during is not None:
            during()
        if mode == "error" or text == self.rejected_text:
            raise ConnectionError("provider unavailable")
        return [1.0] * (SIZE + 1) if mode == "wrong-size" else vector_for(text)

    def generate_embeddings_batch(self, texts):
        return [self._embed(text) for text in texts]

    def dimension(self):
        return SIZE

    def provider_name(self):
        return self.name


@pytest.fixture
def stack(client, mock_state, auth_headers, monkeypatch):  # noqa: F811
    """The API with one embedded memory. The worker and the sync check run on demand."""
    qdrant = FilteringQdrant()
    provider = SwitchableProvider()
    graph = mock_state.memory_graph
    # `mock_state` replaces only `app.state`. Some routes also read the state they were
    # created with, and in a server the two are one object, so put them back together.
    monkeypatch.setattr(automem_app, "state", APP_STATE)
    for name, value in {
        "memory_graph": graph,
        "qdrant": qdrant,
        "embedding_provider": provider,
        "embedding_provider_vector_size": SIZE,
        "effective_vector_size": SIZE,
        "embedding_queue": Queue(),
        "embedding_pending": set(),
        "embedding_inflight": set(),
        "vector_writes": [],
        "outdated_vectors": [],
        "sync_last_run": None,
        "sync_last_result": None,
        "original_text_index_status": "unknown",
        "enrichment_queue": None,
    }.items():
        monkeypatch.setattr(APP_STATE, name, value)
    monkeypatch.setattr(
        automem_app,
        "_generate_placeholder_embedding",
        lambda text: generate_placeholder_embedding(text, SIZE),
    )
    monkeypatch.setattr(runtime_bindings, "EMBEDDING_RETRY_BACKOFF_SECONDS", 0)
    api = automem_app.app.test_client()  # unlike `client`, usable while it serves a request

    def request(method, path, body=None, headers=auth_headers):
        """Each request has a context of its own, as in the threads of a server."""
        return Context().run(api.open, path, method=method, headers=headers, json=body)

    def patch(**body):
        response = request("PATCH", f"/memory/{MEMORY_ID}", body)
        assert response.status_code == 200, response.json

    def run_worker():
        jobs = []
        while True:
            try:
                jobs.append(APP_STATE.embedding_queue.get_nowait())
            except Empty:
                break
        automem_app._process_embedding_batch(jobs)
        return [memory_id for memory_id, _ in jobs]

    def point(memory_id=MEMORY_ID):
        found = qdrant.retrieve(COLLECTION, [memory_id], with_payload=True, with_vectors=True)
        return found[0] if found else None

    def assert_right(memory_id=MEMORY_ID):
        text = graph.memories[memory_id]["content"]
        stored = point(memory_id)
        assert stored is not None
        assert cosine(stored.vector, vector_for(text)) == pytest.approx(1.0)
        assert stored.payload["content"] == text
        assert stored.payload["content_hash"] == content_fingerprint(text)

    def store_point(text):
        qdrant.upsert(
            COLLECTION,
            [
                automem_app.PointStruct(
                    id=MEMORY_ID,
                    vector=vector_for(text),
                    payload=build_qdrant_payload({"content": text, "tags": ["work"]}),
                )
            ],
        )

    graph.memories[MEMORY_ID] = {
        "id": MEMORY_ID,
        "content": OLD_TEXT,
        "tags": ["work"],
        "tag_prefixes": ["work"],
        "metadata": "{}",
        "importance": 0.5,
        "type": "Memory",
        "timestamp": "2026-11-01T00:00:00+00:00",
    }
    store_point(OLD_TEXT)
    yield SimpleNamespace(
        provider=provider,
        qdrant=qdrant,
        graph=graph,
        patch=patch,
        run_worker=run_worker,
        point=point,
        assert_right=assert_right,
        store_point=store_point,
        request=request,
        post=lambda path, body: request("POST", path, body),
        health=lambda: request("GET", "/health").json,
    )
    assert APP_STATE.vector_writes == [], "a request left its note behind"


@pytest.mark.parametrize("failure", ["error", "wrong-size"])
def test_edit_during_a_provider_failure_gets_its_vector_later(stack, failure):
    stack.provider.mode = failure

    stack.patch(content=NEW_TEXT)

    assert stack.point() is None
    health = stack.health()
    assert (health["status"], health["sync_status"]) == ("degraded", "drift_detected")
    assert health["embedding"]["pending"] == 1

    stack.provider.mode = "ok"
    assert stack.run_worker() == [MEMORY_ID]

    stack.assert_right()
    assert stack.health()["sync_status"] == "synced"


def test_edit_succeeds_when_no_provider_can_be_created(stack, monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "voyage")
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    monkeypatch.setattr(APP_STATE, "embedding_provider", None)

    stack.patch(content=NEW_TEXT)

    assert stack.point() is None
    APP_STATE.embedding_provider = stack.provider
    stack.run_worker()
    stack.assert_right()


def test_sync_check_repairs_an_edit_after_the_worker_gave_up(stack):
    stack.provider.mode = "error"
    stack.patch(content=NEW_TEXT)
    stack.run_worker()
    assert stack.point() is None
    assert APP_STATE.embedding_pending == set()

    stack.provider.mode = "ok"
    automem_app._run_sync_check()

    assert stack.run_worker() == [MEMORY_ID]
    stack.assert_right()


def test_other_edit_after_a_failed_one_keeps_the_memory_repairable(stack):
    stack.provider.mode = "error"
    stack.patch(content=NEW_TEXT)
    stack.patch(tags=["work", "urgent"])
    assert stack.point() is None

    stack.provider.mode = "ok"
    stack.run_worker()

    stack.assert_right()
    assert stack.point().payload["tags"] == ["work", "urgent"]


def test_other_edit_during_the_failing_call_does_not_keep_the_old_vector(stack):
    stack.provider.mode = "error"
    stack.provider.during = lambda: stack.patch(tags=["work", "urgent"])

    stack.patch(content=NEW_TEXT)
    assert stack.point() is None

    stack.provider.mode = "ok"
    stack.run_worker()
    stack.assert_right()
    assert stack.point().payload["tags"] == ["work", "urgent"]


def test_failed_edit_does_not_remove_the_vector_of_a_later_one(stack):
    def later_edit():
        stack.provider.mode = "ok"
        stack.patch(content="The launch is cancelled")

    stack.provider.mode = "error"
    stack.provider.during = later_edit

    stack.patch(content=NEW_TEXT)

    stack.assert_right()
    stack.run_worker()
    stack.assert_right()


def test_removal_spares_a_point_written_after_its_check(stack):
    def later_edit():
        stack.qdrant.before_delete = None
        stack.provider.mode = "ok"
        stack.patch(content="The launch is cancelled")

    stack.provider.mode = "error"
    stack.qdrant.before_delete = later_edit

    stack.patch(content=NEW_TEXT)

    stack.assert_right()


@pytest.mark.parametrize("has_hash", [True, False])
def test_failed_edit_removes_the_old_point(stack, has_hash):
    if not has_hash:  # written before `content_hash` existed
        del stack.qdrant.points[MEMORY_ID]["payload"]["content_hash"]
    stack.provider.mode = "error"

    stack.patch(content=NEW_TEXT)

    assert stack.point() is None


def test_running_job_does_not_absorb_the_edit(stack):
    """The worker may have read the old text already, so the edit needs a job of its own."""
    APP_STATE.embedding_inflight.add(MEMORY_ID)
    stack.provider.mode = "error"

    stack.patch(content=NEW_TEXT)

    assert APP_STATE.embedding_pending == {MEMORY_ID}
    assert APP_STATE.embedding_queue.qsize() == 1


def test_waiting_job_uses_the_text_of_the_latest_edit(stack):
    """Otherwise the attempts can be used up on a text that nobody needs any more."""
    stack.provider.mode = "error"
    stack.patch(content=NEW_TEXT)
    stack.patch(content="The launch is cancelled")

    stack.provider.mode = "ok"
    stack.provider.rejected_text = NEW_TEXT
    assert stack.run_worker() == [MEMORY_ID]

    stack.assert_right()


def test_failed_removal_is_repeated_when_the_worker_gives_up(stack, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise ConnectionError("Qdrant unavailable")

    stack.provider.mode = "error"
    with monkeypatch.context() as broken:
        broken.setattr(stack.qdrant, "delete", refuse)
        stack.patch(content=NEW_TEXT)
    assert stack.point().payload["content"] == OLD_TEXT

    stack.run_worker()

    assert stack.point() is None
    stack.provider.mode = "ok"
    automem_app._run_sync_check()
    stack.run_worker()
    stack.assert_right()


@pytest.mark.parametrize("has_hash", [True, False])
def test_worker_that_gives_up_keeps_a_vector_of_the_present_text(stack, has_hash):
    if not has_hash:  # written before `content_hash` existed
        del stack.qdrant.points[MEMORY_ID]["payload"]["content_hash"]
    stack.provider.mode = "error"
    automem_app.enqueue_embedding(MEMORY_ID, OLD_TEXT)

    stack.run_worker()

    assert cosine(stack.point().vector, vector_for(OLD_TEXT)) == pytest.approx(1.0)


def test_old_vector_is_not_saved_again_under_a_new_text(stack, monkeypatch):
    """An edit that Qdrant did not take leaves the old point, which the next edit reads."""

    def refuse(*_args, **_kwargs):
        raise ConnectionError("Qdrant unavailable")

    with monkeypatch.context() as broken:
        broken.setattr(stack.qdrant, "upsert", refuse)
        stack.patch(content=NEW_TEXT)
    assert stack.point().payload["content"] == OLD_TEXT

    stack.patch(importance=0.9)
    stack.run_worker()

    stack.assert_right()
    assert stack.point().payload["importance"] == 0.9


@pytest.mark.parametrize("failure", ["error", "wrong-size"])
def test_unreadable_vector_is_not_replaced_by_a_placeholder(stack, monkeypatch, failure):
    def refuse(*_args, **_kwargs):
        raise ConnectionError("Qdrant unavailable")

    stack.provider.mode = failure
    with monkeypatch.context() as broken:
        broken.setattr(stack.qdrant, "retrieve", refuse)
        stack.patch(importance=0.9)
    stack.assert_right()  # the vector still belongs to the text, so it stays
    assert stack.point().payload["importance"] == 0.9

    stack.provider.mode = "ok"
    assert stack.run_worker() == [MEMORY_ID]
    stack.assert_right()
    assert stack.point().payload["importance"] == 0.9


def test_unreadable_point_of_an_older_text_does_not_get_the_present_payload(stack, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise ConnectionError("Qdrant unavailable")

    with monkeypatch.context() as broken:
        broken.setattr(stack.qdrant, "upsert", refuse)
        stack.patch(content=NEW_TEXT)
    stack.provider.mode = "error"
    with monkeypatch.context() as broken:
        broken.setattr(stack.qdrant, "retrieve", refuse)
        stack.patch(importance=0.9)
    assert stack.point().payload["content"] == OLD_TEXT

    stack.provider.mode = "ok"
    stack.run_worker()
    stack.assert_right()


@pytest.mark.parametrize("sync", [True, False])
@pytest.mark.parametrize("failure", ["error", "wrong-size"])
def test_batch_during_a_provider_failure_gets_its_vectors_later(stack, failure, sync):
    stack.provider.mode = failure

    response = stack.post(
        "/memory/batch",
        {"memories": [{"content": "alpha"}, {"content": "beta"}], "sync_embeddings": sync},
    )

    assert response.status_code == 201, response.json
    ids = response.json["memory_ids"]
    assert [stack.point(id_) for id_ in ids] == [None, None]
    assert response.json["qdrant"] == "queued"

    stack.provider.mode = "ok"
    assert sorted(stack.run_worker()) == sorted(ids)
    for id_ in ids:
        stack.assert_right(id_)


def test_batch_stores_what_it_could_embed_and_queues_the_rest(stack):
    stack.provider.rejected_text = "beta"

    response = stack.post(
        "/memory/batch",
        {"memories": [{"content": "alpha"}, {"content": "beta"}], "sync_embeddings": True},
    )

    stored, queued = response.json["memory_ids"]
    stack.assert_right(stored)
    assert stack.point(queued) is None
    assert response.json["qdrant"] == "stored (1), queued (1)"
    assert APP_STATE.embedding_pending == {queued}
    assert stack.provider.single_calls == ["alpha", "beta"]  # once each, calls cost money


def test_batch_embeds_by_itself_when_no_worker_runs(stack, monkeypatch):
    """A WSGI server that imports `app:app` starts no worker, so a queued job would be lost."""
    monkeypatch.setattr(APP_STATE, "embedding_queue", None)

    response = stack.post("/memory/batch", {"memories": [{"content": "alpha"}]})

    assert response.json["qdrant"] == "stored (1)"
    stack.assert_right(response.json["memory_ids"][0])


def test_configured_placeholder_provider_still_stores_its_vectors(stack, monkeypatch):
    monkeypatch.setattr(APP_STATE, "embedding_provider", SwitchableProvider("placeholder"))

    stack.patch(content=NEW_TEXT)
    response = stack.post(
        "/memory/batch", {"memories": [{"content": "alpha"}], "sync_embeddings": True}
    )

    stack.assert_right()
    stack.assert_right(response.json["memory_ids"][0])
    assert APP_STATE.embedding_pending == set()


def test_recall_query_still_falls_back_to_a_placeholder(stack):
    stack.provider.mode = "error"

    assert len(automem_app._app_helpers.generate_real_embedding("When is the launch?")) == SIZE
