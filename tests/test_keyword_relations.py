"""Compare the ordered per-source read and the batched read on FalkorDB."""

import logging
import os
import sys
import uuid
from unittest.mock import Mock

import pytest
from flask import Flask

from automem.search import runtime_recall_helpers as helpers
from automem.search.runtime_relations import fetch_relations, fetch_relations_batch


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("AUTOMEM_TEST_FALKORDB_PORT")
    and os.getenv("AUTOMEM_RUN_INTEGRATION_TESTS") != "1",
    reason="set AUTOMEM_TEST_FALKORDB_PORT to a local test instance",
)
def test_graph_search_matches_individual_relations_on_falkordb(monkeypatch):
    if not hasattr(sys.modules.get("falkordb"), "__path__"):
        monkeypatch.delitem(sys.modules, "falkordb", raising=False)
    from falkordb import FalkorDB

    graph = FalkorDB(
        host="127.0.0.1",
        port=int(
            os.getenv("AUTOMEM_TEST_FALKORDB_PORT") or os.getenv("FALKORDB_HOST_PORT", "6379")
        ),
        password=os.getenv("FALKORDB_PASSWORD") or None,
    ).select_graph("keyword_relations_" + uuid.uuid4().hex)

    def serialize(node):
        return node.properties

    def single(g, key):
        return fetch_relations(
            graph=g,
            memory_id=key,
            relation_limit=5,
            serialize_node_fn=serialize,
            summarize_relation_node_fn=dict,
            logger=Mock(),
        )

    def batch(g, ids):
        return fetch_relations_batch(g, ids, 5, serialize, dict)

    monkeypatch.setattr(helpers, "_serialize_node", serialize)
    individual = Mock(side_effect=single)
    monkeypatch.setattr(helpers, "_fetch_relations", individual)
    monkeypatch.setattr(helpers, "_prepare_tag_filters", lambda tags: tags)
    monkeypatch.setattr(
        helpers, "_build_graph_tag_predicate", lambda *_: "any(t IN m.tags WHERE t IN $tag_filters)"
    )
    monkeypatch.setattr(helpers, "_extract_keywords", lambda text: text.split())
    monkeypatch.setattr(helpers, "_logger", logging.getLogger(__name__))
    try:
        for n in (0, 2, 5, 12):
            graph.query(
                "CREATE (:Memory {id:$id,content:'falcon',tags:['scoped'],importance:$n})",
                {"id": str(n), "n": n},
            )
            for i in range(n):
                graph.query(
                    """MATCH (m:Memory {id:$id})
                    CREATE (m)-[:RELATES_TO {updated_at:$time,strength:$i}]->
                      (:Memory {id:$other,content:'falcon',tags:['outside'],archived:$archived})""",
                    {
                        "id": str(n),
                        "time": i // 2,
                        "i": i,
                        "other": f"{n}-{i}",
                        "archived": i % 2 == 0,
                    },
                )
        # Legacy imports can leave two physical nodes with the same memory ID.
        # The newest edge must displace an older one in the shared five slots.
        graph.query("""CREATE (:Memory {id:'12',content:'falcon',tags:['scoped'],importance:12})
            -[:RELATES_TO {updated_at:99,strength:1}]->(:Memory {id:'newest'})""")
        with Flask(__name__).test_request_context("/recall"):
            for query in ("falcon", "*"):

                def search(reader):
                    return helpers._graph_keyword_search(
                        graph,
                        query,
                        30,
                        set(),
                        tag_filters=["scoped"],
                        tag_match="exact",
                        batch_relations=reader,
                    )

                expected = search(None)
                assert [len(row["relations"]) for row in expected] == [5, 5, 2, 0]
                assert expected[0]["relations"][0]["memory"]["id"] == "newest"
                assert individual.call_count == len(expected)
                individual.reset_mock()
                reader = Mock(side_effect=batch)
                assert search(reader) == expected
                individual.assert_not_called()
                reader.assert_called_once_with(graph, ["12", "5", "2", "0"])
    finally:
        graph.delete()
