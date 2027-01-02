"""PATCH /memory applies the same importance and confidence rules as POST."""

import pytest

from tests.test_patch_reenrichment import (  # noqa: F401
    MEMORY_ID,
    _seed,
    auth_headers,
    client,
    mock_state,
)


@pytest.mark.parametrize("field", ["importance", "confidence"])
def test_patch_converts_numeric_score_strings(client, mock_state, auth_headers, field):
    qdrant = _seed(mock_state, enriched=False)

    response = client.patch(f"/memory/{MEMORY_ID}", json={field: "0.9"}, headers=auth_headers)

    assert response.status_code == 200, response.json
    stored = mock_state.memory_graph.memories[MEMORY_ID][field]
    assert isinstance(stored, float)
    assert stored == 0.9
    assert qdrant.points[MEMORY_ID]["payload"][field] == 0.9


@pytest.mark.parametrize("field", ["importance", "confidence"])
@pytest.mark.parametrize("value", [5, -0.1, "high", "NaN", "inf"])
def test_patch_rejects_invalid_scores(client, mock_state, auth_headers, field, value):
    qdrant = _seed(mock_state, enriched=False)
    before_graph = dict(mock_state.memory_graph.memories[MEMORY_ID])
    before_vector = dict(qdrant.points[MEMORY_ID]["payload"])

    response = client.patch(f"/memory/{MEMORY_ID}", json={field: value}, headers=auth_headers)

    assert response.status_code == 400
    assert mock_state.memory_graph.memories[MEMORY_ID] == before_graph
    assert qdrant.points[MEMORY_ID]["payload"] == before_vector


def test_patch_without_scores_preserves_existing_values(client, mock_state, auth_headers):
    _seed(mock_state, enriched=False)
    mock_state.memory_graph.memories[MEMORY_ID]["confidence"] = 0.8

    response = client.patch(
        f"/memory/{MEMORY_ID}", json={"tags": ["updated"]}, headers=auth_headers
    )

    assert response.status_code == 200, response.json
    memory = mock_state.memory_graph.memories[MEMORY_ID]
    assert memory["importance"] == 0.5
    assert memory["confidence"] == 0.8
