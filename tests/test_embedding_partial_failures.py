"""One text that the provider refuses must not keep the rest of its batch without vectors."""

import logging
from collections import Counter
from queue import Queue
from unittest.mock import Mock

import pytest

import app as automem_app
from automem.embedding.placeholder import PlaceholderEmbeddingProvider
from automem.embedding.runtime_pipeline import process_embedding_batch
from automem.service_state import ServiceState
from tests.test_api_endpoints import auth_headers, client, mock_state  # noqa: F401
from tests.test_failed_embedding_writes import (  # noqa: F401
    APP_STATE,
    MEMORY_ID,
    NEW_TEXT,
    SIZE,
    SwitchableProvider,
    stack,
)


class RecordingProvider(SwitchableProvider):
    """Refuses the texts in `refused`, and keeps the texts of each call.

    With `works_for`, it fails on everything after that number of calls.
    """

    def __init__(self):
        super().__init__()
        self.refused = set()
        self.calls = []
        self.works_for = None

    def generate_embedding(self, text):
        self.calls.append([text])
        return self._embed(text)

    def generate_embeddings_batch(self, texts):
        self.calls.append(list(texts))
        return [self._embed(text) for text in texts]

    def _embed(self, text):
        if text in self.refused:
            raise ValueError("input is too long")
        if self.works_for is not None and len(self.calls) > self.works_for:
            raise ConnectionError("provider unavailable")
        return super()._embed(text)


@pytest.fixture
def worker(stack, monkeypatch):  # noqa: F811
    """`stack` with a recording provider, fresh counters and a way to queue new memories."""
    provider = stack.provider = RecordingProvider()
    monkeypatch.setattr(APP_STATE, "embedding_provider", provider)
    monkeypatch.setattr(APP_STATE, "embedding_stats", ServiceState().embedding_stats)

    def queue(*texts):
        ids = {}
        for text in texts:
            number = len(stack.graph.memories) + 1
            ids[text] = f"00000000-0000-0000-0000-{number:012d}"
            stack.graph.memories[ids[text]] = {"id": ids[text], "content": text}
            automem_app.enqueue_embedding(ids[text], text)
        return ids

    stack.queue = queue
    return stack


@pytest.mark.parametrize("position", [0, 1, 2])
def test_refused_text_is_retried_alone(worker, position):
    texts = ["alpha", "beta"]
    texts.insert(position, "refused")
    worker.provider.refused = {"refused"}
    ids = worker.queue(*texts)

    worker.run_worker()

    worker.assert_right(ids["alpha"])
    worker.assert_right(ids["beta"])
    assert worker.point(ids["refused"]) is None
    assert [call for call in worker.provider.calls if len(call) > 1] == [texts]
    single_calls = Counter(call[0] for call in worker.provider.calls if len(call) == 1)
    assert (single_calls["alpha"], single_calls["beta"]) == (1, 1)  # calls cost money
    stats = APP_STATE.embedding_stats
    assert (stats["successes"], stats["failures"]) == (2, 3)
    assert (stats["retries"], stats["exhausted"]) == (2, 1)
    assert stats["last_error"]


def test_many_refused_texts_do_not_hold_back_the_one_behind_them(worker):
    """The sync check queues all refused texts together, so they meet in one batch."""
    refused = [f"refused {number}" for number in range(8)]
    worker.provider.refused = set(refused)
    ids = worker.queue(*refused, "alpha")

    worker.run_worker()

    worker.assert_right(ids["alpha"])
    assert [worker.point(ids[text]) for text in refused] == [None] * 8


@pytest.mark.parametrize("failure", ["error", "wrong-size"])
def test_outage_costs_the_same_number_of_calls_for_any_batch_size(worker, failure):
    worker.provider.mode = failure

    def calls_for(*texts):
        worker.provider.calls.clear()
        ids = worker.queue(*texts)
        worker.run_worker()
        assert [worker.point(id_) for id_ in ids.values()] == [None] * len(texts)
        return len(worker.provider.calls)

    assert calls_for(*(f"big {n}" for n in range(20))) == calls_for("small 1", "small 2")


def test_outage_in_the_middle_of_a_batch_ends_the_attempt(worker):
    """Each call to a provider that hangs takes its full timeout, and other jobs wait."""
    texts = [f"text {number}" for number in range(20)]
    worker.provider.refused = {texts[-1]}  # makes the call for the whole batch fail
    worker.provider.works_for = 2  # that call, and the one for the first text
    ids = worker.queue(*texts)

    worker.run_worker()

    worker.assert_right(ids[texts[0]])
    assert [worker.point(ids[text]) for text in texts[1:]] == [None] * 19
    # Each attempt: the batch, one text and the check. The first one also has the text that works.
    assert len(worker.provider.calls) == 4 + 3 + 3


@pytest.mark.parametrize("failure", ["error", "wrong-size"])
def test_batch_request_during_an_outage_does_not_try_every_text(worker, failure):
    worker.provider.mode = failure

    response = worker.post(
        "/memory/batch",
        {"memories": [{"content": f"text {n}"} for n in range(20)], "sync_embeddings": True},
    )

    assert response.json["qdrant"] == "queued"
    assert APP_STATE.embedding_pending == set(response.json["memory_ids"])
    assert len(worker.provider.calls) < 5


def test_refused_edit_loses_its_old_vector_and_the_rest_of_the_batch_is_stored(worker):
    worker.provider.refused = {NEW_TEXT}
    with pytest.MonkeyPatch.context() as broken:
        broken.setattr(worker.qdrant, "delete", Mock(side_effect=ConnectionError("no Qdrant")))
        worker.patch(content=NEW_TEXT)
    assert worker.point() is not None  # still the point of the old text
    ids = worker.queue("alpha")

    assert worker.run_worker() == [MEMORY_ID, ids["alpha"]]

    worker.assert_right(ids["alpha"])
    assert worker.point() is None


def test_vector_that_waits_for_storage_is_stored_although_the_provider_now_fails():
    state = ServiceState()
    state.embedding_queue = Queue()
    batch = [("a", "alpha"), ("b", "beta")]
    for job in batch:
        state.embedding_queue.put(job)
        state.embedding_queue.get()
    store = Mock(side_effect=[ConnectionError("Qdrant unavailable"), True])

    process_embedding_batch(
        state=state,
        batch=batch,
        logger=logging.getLogger(__name__),
        generate_real_embeddings_batch_fn=Mock(
            side_effect=[[[1.0], None], RuntimeError("No embedding provider available")]
        ),
        store_embedding_in_qdrant_fn=store,
        max_attempts=2,
        sleep_fn=lambda _seconds: None,
    )

    assert [call.args for call in store.call_args_list] == [("a", "alpha", [1.0])] * 2
    assert (state.embedding_stats["successes"], state.embedding_stats["exhausted"]) == (1, 1)
    assert state.embedding_queue.unfinished_tasks == 0


def test_placeholder_provider_still_works_in_the_worker(worker, monkeypatch):
    monkeypatch.setattr(APP_STATE, "embedding_provider", PlaceholderEmbeddingProvider(SIZE))
    ids = worker.queue("alpha", "beta")

    worker.run_worker()

    assert all(worker.point(id_) is not None for id_ in ids.values())
    assert APP_STATE.embedding_stats["failures"] == 0
