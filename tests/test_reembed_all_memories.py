"""Embedding memories again reaches all of them.

FalkorDB cuts a result at RESULTSET_SIZE without an error. The route left out the oldest
memories that way, and the script the newest, and both reported success.
"""

import importlib.util
from pathlib import Path

import pytest

from tests.test_api_endpoints import admin_headers, client, mock_state  # noqa: F401

RESULT_LIMIT = 2


def memory_id(day):
    return f"00000000-0000-0000-0000-{day:012d}"


class TextProvider:
    """Embeds any text, and can run an action while it does so for the first time."""

    def __init__(self, size):
        self.size = size
        self.batches = []
        self.during = None

    def generate_embeddings_batch(self, texts):
        self.batches.append(list(texts))
        during, self.during = self.during, None
        if during is not None:
            during()
        return [[float(len(text))] * self.size for text in texts]

    def provider_name(self):
        return "text"


@pytest.fixture
def graph(mock_state):  # noqa: F811
    """Five memories, stored in another order than their age, and a limit of two rows."""
    for day in (3, 1, 5, 2, 4):
        mock_state.memory_graph.memories[memory_id(day)] = {
            "id": memory_id(day),
            "content": f"day {day}",
            "timestamp": f"2026-01-0{day}T00:00:00+00:00",
        }
    mock_state.memory_graph.resultset_cap = RESULT_LIMIT
    mock_state.embedding_provider = TextProvider(mock_state.effective_vector_size)
    return mock_state.memory_graph


@pytest.fixture
def texts(graph, mock_state):  # noqa: F811
    """The texts that the points in Qdrant were written for."""
    return lambda: sorted(
        point["payload"]["content"] for point in mock_state.qdrant.points.values()
    )


@pytest.fixture
def post(graph, client, admin_headers):  # noqa: F811
    def send(path="/admin/reembed", **body):
        response = client.post(path, json=body, headers=admin_headers)
        assert response.status_code == 200, response.get_json()
        return response.get_json()

    return send


@pytest.fixture
def run_script(graph, mock_state, monkeypatch):  # noqa: F811
    path = Path(__file__).resolve().parents[1] / "scripts/reembed_embeddings.py"
    spec = importlib.util.spec_from_file_location("reembed_script", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "load_environment", lambda: None)
    monkeypatch.setattr(script, "get_graph", lambda: graph)
    monkeypatch.setattr(script, "get_qdrant_client", lambda: mock_state.qdrant)
    monkeypatch.setattr(script, "_init_provider", lambda: mock_state.embedding_provider)

    def run(*args):
        monkeypatch.setattr("sys.argv", ["reembed_embeddings.py", *args])
        script.main()

    return run


ALL_TEXTS = ["day 1", "day 2", "day 3", "day 4", "day 5"]


# ---- All memories ----


@pytest.mark.parametrize("force", [True, False])
def test_route_reaches_every_memory(post, texts, force):
    result = post(force=force)

    assert texts() == ALL_TEXTS
    assert (result["processed"], result["failed"], result["total"]) == (5, 0, 5)


def test_script_reaches_every_memory(run_script, texts):
    run_script()

    assert texts() == ALL_TEXTS


def test_sync_reads_every_missing_memory(post, texts):
    assert post("/admin/sync")["synced"] == 5
    assert texts() == ALL_TEXTS


# ---- Some of them ----


def test_route_limit_means_the_newest(post, mock_state):  # noqa: F811
    result = post(force=True, limit=4, batch_size=3)

    batches = mock_state.embedding_provider.batches
    assert batches == [["day 5", "day 4", "day 3"], ["day 2"]]
    assert result["total"] == 4


def test_script_limit_means_the_oldest(run_script, mock_state):  # noqa: F811
    run_script("--limit", "4", "--batch-size", "3")

    assert mock_state.embedding_provider.batches == [["day 1", "day 2", "day 3"], ["day 4"]]


def test_order_matches_the_database_for_unusual_timestamps(post, graph, mock_state):  # noqa: F811
    """PATCH stores empty values as they are. FalkorDB sorts by type first, a missing value last."""
    for day, timestamp in enumerate([[], "2026-01-01T00:00:00+00:00", False, 0, None], start=1):
        graph.memories[memory_id(day)]["timestamp"] = timestamp

    post(force=True)

    assert mock_state.embedding_provider.batches == [["day 5", "day 4", "day 3", "day 2", "day 1"]]


@pytest.mark.parametrize("force, expected", [(True, ["day 4"]), (False, ["day 3", "day 4"])])
def test_memory_without_text(post, graph, texts, force, expected):
    """It gets no vector. Only with force does it count towards the limit, as before."""
    graph.memories[memory_id(5)]["content"] = None

    result = post(force=force, limit=2)

    assert texts() == expected
    assert (result["processed"], result["failed"]) == (len(expected), 0)
    assert result["total"] == len(expected)


def test_negative_limit_is_refused(client, graph, admin_headers, mock_state):  # noqa: F811
    response = client.post("/admin/reembed", json={"limit": -1}, headers=admin_headers)

    assert response.status_code == 400
    assert mock_state.embedding_provider.batches == []


# ---- Memories that change meanwhile ----


def test_edit_during_the_run_is_kept(post, graph, mock_state, texts):  # noqa: F811
    mock_state.embedding_provider.during = lambda: graph.memories[memory_id(1)].update(
        content="day 1, edited"
    )
    post(force=True, batch_size=2)

    assert texts() == ["day 1, edited", "day 2", "day 3", "day 4", "day 5"]


def test_memory_deleted_during_the_run_stays_deleted(post, graph, mock_state, texts):  # noqa: F811
    mock_state.embedding_provider.during = lambda: graph.memories.pop(memory_id(1))

    result = post(force=True, batch_size=2)

    assert texts() == ["day 2", "day 3", "day 4", "day 5"]
    assert (result["processed"], result["failed"], result["total"]) == (4, 0, 4)


def test_batch_that_cannot_be_read_counts_as_failed(post, graph, texts, monkeypatch):
    query = graph.query

    def fail_for_one_batch(text, params=None, **kwargs):
        if memory_id(5) in (params or {}).get("ids", []):
            raise ConnectionError("graph unavailable")
        return query(text, params, **kwargs)

    monkeypatch.setattr(graph, "query", fail_for_one_batch)
    result = post(force=True, batch_size=2)

    assert texts() == ["day 1", "day 2", "day 3"]
    assert (result["processed"], result["failed"], result["total"]) == (3, 2, 5)
    assert sorted(result["failed_ids"]) == [memory_id(4), memory_id(5)]
