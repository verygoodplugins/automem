"""A point that was written for an older text of its memory is found and written again.

Its id is not missing, so only the text tells. Recall would answer with the old vector.
"""

from functools import partial

import pytest

import app as automem_app
from tests.test_api_endpoints import admin_headers, auth_headers, client, mock_state  # noqa: F401
from tests.test_failed_embedding_writes import (  # noqa: F401
    APP_STATE,
    MEMORY_ID,
    NEW_TEXT,
    OLD_TEXT,
    stack,
)

LATEST_TEXT = "The launch is cancelled"


def refuse(*_args, **_kwargs):
    raise ConnectionError("Qdrant unavailable")


def sync_check():
    automem_app._run_sync_check()
    assert APP_STATE.sync_last_result is not None, "the sync check failed"
    return APP_STATE.sync_last_result


def delete(stack):  # noqa: F811
    response = stack.request("DELETE", f"/memory/{MEMORY_ID}")
    assert response.status_code == 200, response.json


def run_before(monkeypatch, target, name, action, after=False):
    """Run `action` once, right before or after the next call of a method."""
    call = getattr(target, name)

    def wrapped(*args, **kwargs):
        monkeypatch.setattr(target, name, call)
        if not after:
            action()
        result = call(*args, **kwargs)
        if after:
            action()
        return result

    monkeypatch.setattr(target, name, wrapped)


run_after = partial(run_before, after=True)


# ---- The sync check ----


def test_sync_check_replaces_the_vector_of_an_older_text(stack):  # noqa: F811
    stack.graph.memories[MEMORY_ID]["content"] = NEW_TEXT

    found = sync_check()

    assert stack.run_worker() == [MEMORY_ID]
    stack.assert_right()
    assert (found["missing_count"], found["outdated_count"]) == (0, 1)
    assert sync_check()["outdated_count"] == 0
    assert APP_STATE.embedding_pending == set()


def test_point_from_before_the_hash_is_compared_by_its_text(stack):  # noqa: F811
    del stack.qdrant.points[MEMORY_ID]["payload"]["content_hash"]
    assert sync_check()["outdated_count"] == 0

    stack.graph.memories[MEMORY_ID]["content"] = NEW_TEXT
    assert sync_check()["outdated_count"] == 1
    stack.run_worker()
    stack.assert_right()


def test_point_that_does_not_tell_its_text_is_left_alone(stack):  # noqa: F811
    """An upgrade must not embed a whole collection again because of a missing field."""
    payload = stack.qdrant.points[MEMORY_ID]["payload"]
    del payload["content_hash"], payload["content"]

    assert sync_check()["outdated_count"] == 0
    assert APP_STATE.embedding_pending == set()


@pytest.mark.parametrize("text", [None, ""])
def test_memory_without_a_text_is_not_outdated(stack, text):  # noqa: F811
    """There is nothing to embed, so it would be reported at every check."""
    stack.graph.memories[MEMORY_ID]["content"] = text

    assert sync_check()["outdated_count"] == 0


def test_sync_check_covers_memories_beyond_the_result_limit(stack):  # noqa: F811
    """FalkorDB cuts a longer result off without an error, also when memories are read again."""
    stack.graph.resultset_cap = 2
    memory = stack.graph.memories.pop(MEMORY_ID)
    for number in range(8):
        id_ = f"00000000-0000-0000-0000-00000000000{number}"
        stack.graph.memories[id_] = {**memory, "id": id_, "content": f"Text {number}"}
        if number < 3:
            stack.qdrant.points[id_] = stack.qdrant.points[MEMORY_ID]
    del stack.qdrant.points[MEMORY_ID]

    found = sync_check()

    assert found == {
        "falkordb_count": 8,
        "qdrant_count": 3,
        "missing_count": 5,
        "outdated_count": 3,
    }
    assert set(stack.run_worker()) == set(stack.graph.memories)
    for id_ in stack.graph.memories:
        stack.assert_right(id_)


def test_sync_check_waits_for_an_edit_that_is_still_embedding(stack):  # noqa: F811
    found = []
    stack.provider.during = lambda: found.append(sync_check())

    stack.patch(content=NEW_TEXT)

    assert [result["outdated_count"] for result in found] == [0]
    assert APP_STATE.embedding_pending == set()
    stack.assert_right()


def test_edit_that_ends_during_the_scan_is_not_drift(stack, monkeypatch):  # noqa: F811
    run_before(monkeypatch, stack.qdrant, "scroll", lambda: stack.patch(content=NEW_TEXT))

    assert sync_check()["outdated_count"] == 0
    assert APP_STATE.embedding_pending == set()


def test_edit_that_starts_after_the_scan_is_not_drift(stack, monkeypatch):  # noqa: F811
    """A suspect is read again, and by then another edit can be embedding its text."""
    stack.graph.memories[MEMORY_ID]["content"] = NEW_TEXT

    def start_edit():
        stack.graph.memories[MEMORY_ID]["content"] = LATEST_TEXT
        APP_STATE.vector_writes.append(MEMORY_ID)

    run_after(monkeypatch, stack.qdrant, "scroll", start_edit)

    assert sync_check()["outdated_count"] == 0
    APP_STATE.vector_writes.clear()


def test_edit_during_a_long_outage_is_repaired_afterwards(stack, monkeypatch):  # noqa: F811
    with monkeypatch.context() as down:
        for name in ("upsert", "delete"):
            down.setattr(stack.qdrant, name, refuse)
        stack.patch(content=NEW_TEXT)
        stack.run_worker()  # uses up its attempts, and cannot remove the point either
    assert stack.point().payload["content"] == OLD_TEXT
    assert APP_STATE.embedding_pending == set()

    sync_check()
    assert stack.run_worker() == [MEMORY_ID]
    stack.assert_right()


def test_outdated_vector_that_cannot_be_replaced_is_removed(stack):  # noqa: F811
    """It counts as missing from then on, and no longer as outdated."""
    stack.graph.memories[MEMORY_ID]["content"] = NEW_TEXT
    sync_check()

    stack.provider.mode = "error"
    stack.run_worker()

    assert stack.point() is None
    health = stack.health()
    assert (health["sync_status"], health["outdated_vector_count"]) == ("drift_detected", 0)
    found = sync_check()
    assert (found["missing_count"], found["outdated_count"]) == (1, 0)


def test_point_that_vanishes_during_the_check_is_not_outdated(stack, monkeypatch):  # noqa: F811
    stack.graph.memories[MEMORY_ID]["content"] = NEW_TEXT
    run_after(monkeypatch, stack.qdrant, "scroll", stack.qdrant.points.clear)

    assert sync_check()["outdated_count"] == 0


# ---- PATCH ----


def test_edit_that_qdrant_refuses_is_queued(stack, monkeypatch):  # noqa: F811
    with monkeypatch.context() as down:
        down.setattr(stack.qdrant, "upsert", refuse)
        stack.patch(content=NEW_TEXT)

    assert stack.run_worker() == [MEMORY_ID]
    stack.assert_right()


def test_slow_edit_does_not_replace_the_vector_of_a_later_one(stack):  # noqa: F811
    stack.provider.during = lambda: stack.patch(content=LATEST_TEXT, tags=["final"])

    stack.patch(content=NEW_TEXT)

    assert stack.graph.memories[MEMORY_ID]["content"] == LATEST_TEXT
    stack.assert_right()
    assert stack.point().payload["tags"] == ["final"]


def test_later_edit_in_the_last_moment_is_repaired(stack, monkeypatch):  # noqa: F811
    """It ends between the last look at the graph and the write of the slow edit."""
    run_before(monkeypatch, stack.qdrant, "upsert", lambda: stack.patch(content=LATEST_TEXT))

    stack.patch(content=NEW_TEXT)

    assert stack.graph.memories[MEMORY_ID]["content"] == LATEST_TEXT
    assert stack.run_worker() == [MEMORY_ID]
    stack.assert_right()


@pytest.mark.parametrize("moment", [("retrieve", run_after), ("upsert", run_before)])
def test_edit_of_other_fields_does_not_bring_an_older_text_back(
    stack, monkeypatch, moment  # noqa: F811
):
    """It writes the vector that it has read, and a new text can arrive in between."""
    method, run_at = moment
    run_at(monkeypatch, stack.qdrant, method, lambda: stack.patch(content=NEW_TEXT))

    stack.patch(importance=0.9)
    stack.run_worker()

    assert stack.graph.memories[MEMORY_ID]["content"] == NEW_TEXT
    stack.assert_right()


@pytest.mark.parametrize("moment", ["_embed", "upsert"])
@pytest.mark.parametrize("edit", [{"content": NEW_TEXT}, None])
def test_memory_deleted_meanwhile_stays_deleted(stack, monkeypatch, moment, edit):  # noqa: F811
    """Deleting it has removed the point before the write of an edit or a repair arrives."""
    APP_STATE.embedding_queue.put((MEMORY_ID, OLD_TEXT))
    target = stack.qdrant if moment == "upsert" else stack.provider
    run_before(monkeypatch, target, moment, lambda: delete(stack))

    stack.patch(**edit) if edit else stack.run_worker()

    assert MEMORY_ID not in stack.graph.memories
    assert stack.point() is None


@pytest.mark.parametrize("edit", [{"content": NEW_TEXT}, {"importance": 0.9}, None])
def test_memory_created_again_meanwhile_keeps_its_vector(stack, monkeypatch, edit):  # noqa: F811
    """An idempotency key gives it the same id, after the other write has missed it."""
    memory = stack.graph.memories[MEMORY_ID]

    def create_again():
        stack.graph.memories[MEMORY_ID] = {**memory, "content": LATEST_TEXT}
        stack.store_point(LATEST_TEXT)

    def delete_first():
        delete(stack)
        run_before(monkeypatch, stack.qdrant, "delete", create_again)

    run_before(monkeypatch, stack.qdrant, "upsert", delete_first)

    APP_STATE.embedding_queue.put((MEMORY_ID, OLD_TEXT))

    stack.patch(**edit) if edit else stack.run_worker()

    stack.assert_right()


# ---- Reports ----


def test_health_reports_an_outdated_vector_until_it_is_replaced(stack, monkeypatch):  # noqa: F811
    stack.graph.memories[MEMORY_ID]["content"] = NEW_TEXT
    sync_check()

    health = stack.health()
    assert (health["status"], health["sync_status"]) == ("degraded", "drift_detected")
    assert health["outdated_vector_count"] == 1
    APP_STATE.vector_writes.append(MEMORY_ID)  # an edit that can still fail
    stack.health()
    APP_STATE.vector_writes.clear()
    assert stack.health()["outdated_vector_count"] == 1

    stack.run_worker()

    health = stack.health()
    assert (health["status"], health["sync_status"]) == ("healthy", "synced")
    assert health["outdated_vector_count"] == 0
    # Probes are frequent, so it does not look at that memory again
    monkeypatch.setattr(stack.qdrant, "retrieve", refuse)
    assert stack.health()["outdated_vector_count"] == 0


def test_health_keeps_what_a_sync_check_finds_meanwhile(stack, monkeypatch):  # noqa: F811
    APP_STATE.outdated_vectors = [MEMORY_ID]  # and its vector has been replaced since

    def find_it_again():
        stack.graph.memories[MEMORY_ID]["content"] = NEW_TEXT
        sync_check()

    run_after(monkeypatch, stack.qdrant, "retrieve", find_it_again)
    stack.health()

    assert stack.health()["outdated_vector_count"] == 1


def test_admin_dry_run_reports_outdated_vectors(stack, admin_headers):  # noqa: F811
    stack.graph.memories[MEMORY_ID]["content"] = NEW_TEXT

    report = stack.request("POST", "/admin/sync", {"dry_run": True}, admin_headers).json

    assert (report["status"], report["missing_count"]) == ("dry_run", 0)
    assert report["outdated_count"] == 1
    assert report["outdated_sample"] == [MEMORY_ID]
    assert APP_STATE.embedding_pending == set()


def test_admin_sync_queues_outdated_vectors(stack, admin_headers):  # noqa: F811
    """It embeds from an early snapshot, which must not replace a point of a newer edit."""
    missing = "00000000-0000-0000-0000-0000000002a8"
    memory = stack.graph.memories[MEMORY_ID]
    stack.graph.memories[missing] = {**memory, "id": missing, "content": "No vector yet"}
    memory["content"] = NEW_TEXT

    report = stack.request("POST", "/admin/sync", {}, admin_headers).json

    assert (report["status"], report["synced"], report["failed"]) == ("complete", 1, 0)
    assert report["outdated_count"] == 1
    assert report["qdrant_count"] == 2
    stack.assert_right(missing)
    assert stack.point().payload["content"] == OLD_TEXT
    assert stack.run_worker() == [MEMORY_ID]
    stack.assert_right()
    report = stack.request("POST", "/admin/sync", {}, admin_headers).json
    assert report["status"] == "already_synced"
