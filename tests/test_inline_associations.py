"""Contract tests on the registered Flask routes, with no external services."""

import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.test_api_endpoints import auth_headers, client, mock_state  # noqa: F401

TARGET = str(uuid.uuid4())
LINK = {"target_id": TARGET, "type": "PART_OF"}
BODY = {"type": "Decision", "content": "Choose a parser", "associations": [LINK]}


@pytest.mark.parametrize(
    "fields",
    [
        {"associations": value}
        for value in [
            None,
            [],
            {},
            [None],
            [LINK] * 11,
            [LINK, LINK],
            [LINK, dict(LINK, target_id="bad")],
            [dict(LINK, direction="reverse")],
            [dict(LINK, source="other")],
            *[[dict(LINK, strength=s)] for s in (-1, 1.1, True, "0.5", float("nan"))],
            *[
                [dict(LINK, type=t)]
                for t in (None, "SIMILAR_TO", "INVALIDATED_BY", "EVOLVED_INTO", "FOO]->(n)")
            ],
        ]
    ]
    + [{"idempotency_key": "bad"}, {"supersedes_memory_id": TARGET}, {"memories": []}],
)
def test_bad_input_never_reaches_graph(client, auth_headers, mock_state, fields):
    mock_state.memory_graph.query = Mock(side_effect=AssertionError)
    response = client.post("/memory", headers=auth_headers, json={**BODY, **fields})
    assert response.status_code == 400
    mock_state.memory_graph.query.assert_not_called()


def test_single_only(client, auth_headers, mock_state):
    for payload in ({"memories": [BODY]}, {"memories": [{"content": "x"}], "associations": [LINK]}):
        assert client.post("/memory/batch", headers=auth_headers, json=payload).status_code == 400
    assert not mock_state.memory_graph.memories


def test_atomic_query_and_outcomes(client, auth_headers, mock_state):
    def write(query, params):
        assert query.index("MATCH (t1:Memory") < query.index("MERGE (m:Memory")
        assert "CREATE (m)-[r0:PART_OF]->(t0)" in query
        assert "CREATE (t1)-[r1:LEADS_TO]->(m)" in query
        assert "r0.updated_at = $edge_time" in query
        assert params["edge_time"] != params["updated_at"]
        assert TARGET not in query
        assert params["strength0"] == 0.5 and params["strength1"] == 0
        return SimpleNamespace(result_set=[[params["id"]]])

    mock_state.memory_graph.query = Mock(side_effect=write)
    links = [LINK, dict(LINK, type="LEADS_TO", direction="in", strength=0)]
    result = client.post(
        "/memory",
        headers=auth_headers,
        json=dict(BODY, associations=links, timestamp="2020-01-01T00:00:00Z"),
    )
    assert result.status_code == 201
    mock_state.memory_graph.query.assert_called_once()
    mid = result.json["memory_id"]
    assert result.json["associations"] == [
        dict(index=0, memory1_id=mid, memory2_id=TARGET, relation_type="PART_OF", strength=0.5),
        dict(index=1, memory1_id=TARGET, memory2_id=mid, relation_type="LEADS_TO", strength=0),
    ]


@pytest.mark.parametrize(
    "rows,code",
    [
        ([], 404),
        ([[False, False]], 409),
        ([[True, False]], 409),
        ([[True, True, False]], 200),
        ([[True, True, True]], 409),
    ],
)
def test_retry_no_secondary_writes(client, auth_headers, mock_state, rows, code):
    mock_state.memory_graph.query = Mock(
        side_effect=[
            SimpleNamespace(result_set=[]),
            SimpleNamespace(result_set=[]),
            SimpleNamespace(result_set=rows),
        ]
    )
    payload = dict(BODY, idempotency_key=str(uuid.uuid4()), embedding=[0.1] * 768)
    mock_state.effective_vector_size = 768
    result = client.post("/memory", headers=auth_headers, json=payload)
    assert result.status_code == code
    assert not mock_state.qdrant.points
    if code == 200:
        assert result.json["replayed"]
        assert result.json["memory_id"] == result.json["associations"][0]["memory1_id"]


def test_replay_precedes_dimension_checks_and_reports_missing_vector(
    client, auth_headers, mock_state
):
    mock_state.effective_vector_size = 1024
    mock_state.memory_graph.query = Mock(
        return_value=SimpleNamespace(result_set=[[True, True, False]])
    )
    payload = dict(BODY, idempotency_key=str(uuid.uuid4()), embedding=[0.1] * 768)
    result = client.post("/memory", headers=auth_headers, json=payload)
    assert result.status_code == 200 and result.json["qdrant"] == "missing"
    mock_state.memory_graph.query.assert_called_once()
    assert not mock_state.qdrant.points
