"""PATCH /memory enforces the same content requirements as POST /memory."""

import pytest

from automem.config import MEMORY_CONTENT_HARD_LIMIT
from tests.test_patch_reenrichment import (  # noqa: F401
    MEMORY_ID,
    OLD_CONTENT,
    _queued_ids,
    _seed,
    auth_headers,
    client,
    mock_state,
)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "   ",
        None,
        123,
        ["first", "second"],
        "x" * (MEMORY_CONTENT_HARD_LIMIT + 1),
    ],
    ids=["empty", "whitespace", "null", "number", "list", "too-long"],
)
def test_patch_rejects_invalid_content_without_changing_memory(
    client, mock_state, auth_headers, content
):
    qdrant = _seed(mock_state, enriched=False)

    response = client.patch(f"/memory/{MEMORY_ID}", json={"content": content}, headers=auth_headers)

    assert response.status_code == 400
    assert mock_state.memory_graph.memories[MEMORY_ID]["content"] == OLD_CONTENT
    assert qdrant.points[MEMORY_ID]["payload"]["content"] == OLD_CONTENT
    assert _queued_ids(mock_state) == []


def test_patch_accepts_content_at_hard_limit(client, mock_state, auth_headers):
    _seed(mock_state, enriched=False)
    content = "x" * MEMORY_CONTENT_HARD_LIMIT

    response = client.patch(f"/memory/{MEMORY_ID}", json={"content": content}, headers=auth_headers)

    assert response.status_code == 200
    assert mock_state.memory_graph.memories[MEMORY_ID]["content"] == content


def test_patch_stores_trimmed_content(client, mock_state, auth_headers):
    qdrant = _seed(mock_state, enriched=False)
    content = "x" * MEMORY_CONTENT_HARD_LIMIT

    response = client.patch(
        f"/memory/{MEMORY_ID}", json={"content": f"  {content} \n"}, headers=auth_headers
    )

    assert response.status_code == 200
    assert mock_state.memory_graph.memories[MEMORY_ID]["content"] == content
    assert qdrant.points[MEMORY_ID]["payload"]["content"] == content
