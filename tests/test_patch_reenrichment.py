"""A content PATCH clears enrichment-derived fields and re-queues enrichment once."""

import copy
import json
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import app
from automem.api.memory import _resync_payload_enriched_during_patch
from automem.enrichment.runtime_orchestration import (
    EnrichmentConflictError,
    enrich_memory,
    jit_enrich_lightweight,
)
from automem.stores.vector_payload import build_qdrant_payload, content_fingerprint
from automem.utils.entity_extraction import _slugify
from automem.utils.tags import _compute_tag_prefixes, _normalize_tag_list
from tests.test_api_endpoints import (  # noqa: F401
    FakeEmbeddingProvider,
    MockQdrantClient,
    auth_headers,
    client,
    mock_state,
)

MEMORY_ID = "00000000-0000-0000-0000-0000000002a7"
OLD_CONTENT = "Notes from Project Launchpad"
NEW_CONTENT = "Notes from Project Orbit"
ENRICHED_METADATA = {
    "source": "user",
    "entities": {"projects": ["Launchpad"]},
    "enrichment": {"last_run": "2026-11-01T00:00:00Z", "content_hash": "sha256:old"},
}
ENRICHED_TAGS = ["work", "entity:projects:launchpad"]


class GuardedQdrant(MockQdrantClient):
    """Mock Qdrant that applies the HasId / content_hash / IsEmpty / tag filters."""

    def __init__(self):
        super().__init__()
        self.before_set_payload = None
        self.before_upsert = None

    def upsert(self, collection_name, points):
        if self.before_upsert is not None:
            callback, self.before_upsert = self.before_upsert, None
            callback()
        super().upsert(collection_name, points)

    def _matches(self, payload, flt):
        for condition in flt.must or []:
            if getattr(condition, "has_id", None) is not None:
                continue
            if getattr(condition, "is_empty", None) is not None:
                if payload.get(condition.is_empty.key):
                    return False
            elif getattr(condition, "values_count", None) is not None:
                if len(payload.get(condition.key) or []) != condition.values_count.gte:
                    return False
            else:
                value = payload.get(condition.key)
                if isinstance(value, list):
                    if condition.match.value not in value:
                        return False
                elif value != condition.match.value:
                    return False
        for condition in flt.must_not or []:
            if any(tag not in condition.match.except_values for tag in payload.get("tags", [])):
                return False
        return True

    def set_payload(self, collection_name, payload, points, key=None, wait=False, **kwargs):
        if self.before_set_payload is not None:
            callback, self.before_set_payload = self.before_set_payload, None
            callback()
        for point_id, point in self.points.items():
            has_id = next(
                (c.has_id for c in points.must if getattr(c, "has_id", None) is not None), []
            )
            if point_id not in has_id or not self._matches(point["payload"], points):
                continue
            target = point["payload"]
            for part in key.split(".") if key else []:
                target = target.setdefault(part, {})
            target.update(copy.deepcopy(payload))

    def retrieve(self, collection_name, ids, with_payload=True, with_vectors=False):
        return [
            SimpleNamespace(
                id=point_id,
                payload=copy.deepcopy(self.points[point_id]["payload"]),
                vector=self.points[point_id]["vector"],
            )
            for point_id in ids
            if point_id in self.points
        ]


class InterruptedEmbeddingProvider(FakeEmbeddingProvider):
    """Runs `during` once, part-way through the first embedding call."""

    def __init__(self, vectors, *, during):
        super().__init__(vectors)
        self.during = during

    def generate_embedding(self, text):
        during, self.during = self.during, None
        if during is not None:
            during()
        return super().generate_embedding(text)


def _seed(mock_state, *, enriched=True):
    metadata = ENRICHED_METADATA if enriched else {"source": "user"}
    tags = ENRICHED_TAGS if enriched else ["work"]
    mock_state.memory_graph.memories[MEMORY_ID] = {
        "id": MEMORY_ID,
        "content": OLD_CONTENT,
        "tags": list(tags),
        "tag_prefixes": _compute_tag_prefixes(list(tags)),
        "metadata": json.dumps(metadata),
        "importance": 0.5,
        "type": "Memory",
        "timestamp": "2026-11-01T00:00:00+00:00",
        "summary": "Notes from Project Launchpad" if enriched else None,
        "enriched": enriched,
        "enriched_at": "2026-11-01T00:00:00Z" if enriched else None,
        "processed": enriched,
    }
    qdrant = GuardedQdrant()
    qdrant.points[MEMORY_ID] = {
        "vector": [0.1] * 768,
        "payload": build_qdrant_payload(
            {"content": OLD_CONTENT, "tags": list(tags), "metadata": copy.deepcopy(metadata)}
        ),
    }
    mock_state.qdrant = qdrant
    # Without a provider here, the route would choose one from the environment.
    mock_state.embedding_provider = FakeEmbeddingProvider([[0.2] * 768] * 5)
    mock_state.effective_vector_size = 768
    mock_state.enrichment_queue = Queue()
    return qdrant


def _queued_ids(state):
    return [job.memory_id for job in list(state.enrichment_queue.queue)]


def _run_enrichment(state, *, during_extraction=lambda: None, inline=False):
    """Run the queued job, or with `inline` the lightweight pass recall runs."""

    def extract(content):
        during_extraction()
        return {"projects": ["Launchpad"]} if "Launchpad" in content else {"projects": ["Orbit"]}

    shared = dict(
        memory_id=MEMORY_ID,
        get_memory_graph_fn=lambda: state.memory_graph,
        get_qdrant_client_fn=lambda: state.qdrant,
        parse_metadata_field_fn=lambda raw: json.loads(raw) if isinstance(raw, str) else raw,
        normalize_tag_list_fn=_normalize_tag_list,
        extract_entities_fn=extract,
        slugify_fn=_slugify,
        compute_tag_prefixes_fn=_compute_tag_prefixes,
        enrichment_enable_summaries=True,
        generate_summary_fn=lambda content, previous: content,
        utc_now_fn=lambda: "2026-11-19T00:00:00Z",
        collection_name="memories",
        logger=MagicMock(),
    )
    if inline:
        return jit_enrich_lightweight(
            properties=copy.deepcopy(state.memory_graph.memories[MEMORY_ID]), **shared
        )
    return enrich_memory(
        forced=False,
        find_temporal_relationships_fn=lambda *args: 0,
        detect_patterns_fn=lambda *args: [],
        link_semantic_neighbors_fn=lambda *args: [],
        unexpected_response_exc=RuntimeError,
        **shared,
    )


def test_content_patch_clears_derived_fields_and_requeues(client, mock_state, auth_headers):
    qdrant = _seed(mock_state)

    response = client.patch(
        f"/memory/{MEMORY_ID}", headers=auth_headers, json={"content": NEW_CONTENT}
    )

    assert response.status_code == 200, response.json
    memory = mock_state.memory_graph.memories[MEMORY_ID]
    assert memory["content"] == NEW_CONTENT
    assert json.loads(memory["metadata"]) == {"source": "user"}
    assert memory["tags"] == ["work"]
    assert memory["tag_prefixes"] == ["work"]
    assert memory["summary"] is None
    assert memory["enriched"] is False
    assert memory["enriched_at"] is None
    assert memory["processed"] is False

    payload = qdrant.points[MEMORY_ID]["payload"]
    assert payload["content_hash"] == content_fingerprint(NEW_CONTENT)
    assert payload["metadata"] == {"source": "user"}
    assert payload["tags"] == ["work"]

    assert _queued_ids(mock_state) == [MEMORY_ID]
    assert mock_state.enrichment_pending == {MEMORY_ID}


def test_content_patch_keeps_explicit_caller_tags(client, mock_state, auth_headers):
    _seed(mock_state)

    response = client.patch(
        f"/memory/{MEMORY_ID}",
        headers=auth_headers,
        json={"content": NEW_CONTENT, "tags": ["work", "entity:projects:launchpad"]},
    )

    assert response.status_code == 200, response.json
    memory = mock_state.memory_graph.memories[MEMORY_ID]
    assert memory["tags"] == ["work", "entity:projects:launchpad"]
    assert "entities" not in json.loads(memory["metadata"])
    assert _queued_ids(mock_state) == [MEMORY_ID]


@pytest.mark.parametrize(
    "body",
    [
        {"metadata": {**ENRICHED_METADATA, "status": "reviewed"}},
        {"tags": ENRICHED_TAGS + ["reviewed"]},
        {"importance": 0.9},
        {"content": OLD_CONTENT, "importance": 0.9},
    ],
    ids=["metadata", "tags", "importance", "same-content"],
)
def test_non_content_patch_leaves_enrichment_untouched(client, mock_state, auth_headers, body):
    qdrant = _seed(mock_state)
    before = copy.deepcopy(mock_state.memory_graph.memories[MEMORY_ID])

    response = client.patch(f"/memory/{MEMORY_ID}", headers=auth_headers, json=body)

    assert response.status_code == 200, response.json
    memory = mock_state.memory_graph.memories[MEMORY_ID]
    for field in ("summary", "enriched", "enriched_at", "processed"):
        assert memory[field] == before[field]
    metadata = json.loads(memory["metadata"])
    assert metadata["entities"] == ENRICHED_METADATA["entities"]
    assert metadata["enrichment"] == ENRICHED_METADATA["enrichment"]
    assert "entity:projects:launchpad" in memory["tags"]
    payload = qdrant.points[MEMORY_ID]["payload"]
    assert payload["metadata"]["entities"] == ENRICHED_METADATA["entities"]
    assert payload["content_hash"] == content_fingerprint(OLD_CONTENT)
    assert _queued_ids(mock_state) == []
    assert mock_state.enrichment_pending == set()


@pytest.mark.parametrize("phase", ["extraction", "vector_sync"])
def test_inflight_enrichment_finishing_after_patch_writes_no_stale_entities(
    client, mock_state, auth_headers, phase
):
    # The worker picked up the job for the old text before the PATCH arrived.
    qdrant = _seed(mock_state, enriched=False)
    mock_state.enrichment_inflight.add(MEMORY_ID)

    def patch():
        response = client.patch(
            f"/memory/{MEMORY_ID}", headers=auth_headers, json={"content": NEW_CONTENT}
        )
        assert response.status_code == 200, response.json

    if phase == "extraction":
        # PATCH lands before the graph commit: the content compare-and-set rejects it.
        with pytest.raises(EnrichmentConflictError):
            _run_enrichment(mock_state, during_extraction=patch)
    else:
        # PATCH lands after the graph commit, before the Qdrant sync (#270 window).
        qdrant.before_set_payload = patch
        _run_enrichment(mock_state)

    memory = mock_state.memory_graph.memories[MEMORY_ID]
    assert memory["content"] == NEW_CONTENT
    assert "entities" not in json.loads(memory["metadata"])
    assert "entity:projects:launchpad" not in memory["tags"]
    assert memory["processed"] is False

    payload = qdrant.points[MEMORY_ID]["payload"]
    assert payload["content_hash"] == content_fingerprint(NEW_CONTENT)
    assert "entities" not in payload["metadata"]
    assert "enrichment" not in payload["metadata"]
    assert "entity:projects:launchpad" not in payload["tags"]

    # The in-flight job did not absorb the re-queue: one fresh job waits behind it.
    assert _queued_ids(mock_state) == [MEMORY_ID]

    # That job enriches the new text and its writes land on the new point.
    mock_state.enrichment_inflight.discard(MEMORY_ID)
    assert _run_enrichment(mock_state)
    memory = mock_state.memory_graph.memories[MEMORY_ID]
    assert json.loads(memory["metadata"])["entities"] == {"projects": ["Orbit"]}
    assert qdrant.points[MEMORY_ID]["payload"]["metadata"]["entities"] == {"projects": ["Orbit"]}


def test_job_finishing_before_patch_upsert_keeps_derived_fields_in_qdrant(
    client, mock_state, auth_headers
):
    # An earlier queued job starts after the PATCH reset the graph but before the new
    # Qdrant point exists (while the PATCH is embedding the new text).
    qdrant = _seed(mock_state)

    def early_job():
        mock_state.enrichment_inflight.add(MEMORY_ID)
        assert _run_enrichment(mock_state)
        mock_state.enrichment_inflight.discard(MEMORY_ID)
        # Its guarded sync found only the old point and skipped.
        assert qdrant.points[MEMORY_ID]["payload"]["content"] == OLD_CONTENT

    qdrant.before_upsert = early_job
    response = client.patch(
        f"/memory/{MEMORY_ID}", headers=auth_headers, json={"content": NEW_CONTENT}
    )
    assert response.status_code == 200, response.json

    memory = mock_state.memory_graph.memories[MEMORY_ID]
    assert memory["processed"] is True
    assert json.loads(memory["metadata"])["entities"] == {"projects": ["Orbit"]}

    # The new point carries what the graph derived, not the cleared PATCH snapshot.
    payload = qdrant.points[MEMORY_ID]["payload"]
    assert payload["content_hash"] == content_fingerprint(NEW_CONTENT)
    assert payload["metadata"]["entities"] == {"projects": ["Orbit"]}
    assert payload["metadata"]["enrichment"]["content_hash"] == content_fingerprint(NEW_CONTENT)
    assert payload["tags"] == memory["tags"]
    assert "entity:projects:orbit" in payload["tags"]
    assert "entity:projects:launchpad" not in payload["tags"]

    # The follow-up job then finds the memory done and leaves both stores as they are.
    assert _queued_ids(mock_state) == [MEMORY_ID]
    assert _run_enrichment(mock_state) is False
    assert qdrant.points[MEMORY_ID]["payload"] == payload


@pytest.mark.parametrize(
    "during_body",
    [
        {"metadata": {"source": "user", "status": "reviewed"}},
        {"tags": ["work", "reviewed"]},
        {"importance": 0.9},
    ],
    ids=["metadata", "tags", "importance"],
)
def test_patch_finishing_while_the_new_text_is_embedded_reaches_qdrant(
    client, mock_state, auth_headers, during_body
):
    # Embedding the new text is the slow step of a content PATCH. Another PATCH that
    # completes meanwhile is in the graph, so the upsert that follows must carry it.
    qdrant = _seed(mock_state)

    def other_patch():
        response = app.app.test_client().patch(
            f"/memory/{MEMORY_ID}", headers=auth_headers, json=during_body
        )
        assert response.status_code == 200, response.json

    provider = InterruptedEmbeddingProvider([[0.2] * 768], during=other_patch)
    mock_state.embedding_provider = provider
    response = client.patch(
        f"/memory/{MEMORY_ID}", headers=auth_headers, json={"content": NEW_CONTENT}
    )
    assert response.status_code == 200, response.json
    assert provider.batch_calls == [[NEW_CONTENT]]

    memory = mock_state.memory_graph.memories[MEMORY_ID]
    graph_metadata = json.loads(memory["metadata"])
    for key, value in during_body.items():
        assert (graph_metadata if key == "metadata" else memory[key]) == value

    payload = qdrant.points[MEMORY_ID]["payload"]
    assert payload["content_hash"] == content_fingerprint(NEW_CONTENT)
    assert payload["tags"] == memory["tags"]
    assert payload["tag_prefixes"] == memory["tag_prefixes"]
    assert payload["metadata"] == graph_metadata
    assert payload["importance"] == memory["importance"]


@pytest.mark.parametrize("inline", [False, True], ids=["queued-job", "inline"])
def test_enrichment_finishing_while_the_new_text_is_embedded_reaches_qdrant(
    client, mock_state, auth_headers, inline
):
    # Enrichment runs on the new text while the content PATCH is still embedding it.
    # Its own Qdrant sync finds only the old point and skips (#319 for the inline pass).
    qdrant = _seed(mock_state)

    def enrich():
        assert _run_enrichment(mock_state, inline=inline)
        assert qdrant.points[MEMORY_ID]["payload"]["content"] == OLD_CONTENT

    later_writes = []
    mock_state.embedding_provider = InterruptedEmbeddingProvider([[0.2] * 768], during=enrich)
    qdrant.before_upsert = lambda: setattr(
        qdrant, "before_set_payload", lambda: later_writes.append("set_payload")
    )
    response = client.patch(
        f"/memory/{MEMORY_ID}", headers=auth_headers, json={"content": NEW_CONTENT}
    )
    assert response.status_code == 200, response.json
    # The upsert itself carried the derived fields, so nothing was written after it.
    assert later_writes == []
    qdrant.before_set_payload = None

    memory = mock_state.memory_graph.memories[MEMORY_ID]
    assert memory["enriched"] is True
    assert memory["processed"] is not inline
    payload = qdrant.points[MEMORY_ID]["payload"]
    assert payload["content_hash"] == content_fingerprint(NEW_CONTENT)
    assert "entity:projects:orbit" in payload["tags"]
    assert payload["tags"] == memory["tags"]
    assert payload["tag_prefixes"] == memory["tag_prefixes"]
    assert payload["metadata"] == json.loads(memory["metadata"])


@pytest.mark.parametrize(
    "later_body",
    [{"tags": ["work", "reviewed"]}, {"metadata": {"source": "user", "status": "reviewed"}}],
    ids=["tags", "metadata"],
)
def test_patch_landing_during_the_resync_keeps_its_tags_and_metadata(
    client, mock_state, auth_headers, later_body
):
    # A queued job enriches the new text before the content PATCH upserts its point, so
    # the PATCH copies the graph's derived fields onto that point. A second PATCH lands
    # after the copy read the graph and before it writes to Qdrant (#319).
    qdrant = _seed(mock_state)

    def later_patch():
        # A second caller: the shared client is still inside the content PATCH.
        response = app.app.test_client().patch(
            f"/memory/{MEMORY_ID}", headers=auth_headers, json=later_body
        )
        assert response.status_code == 200, response.json

    def early_job():
        mock_state.enrichment_inflight.add(MEMORY_ID)
        assert _run_enrichment(mock_state)
        mock_state.enrichment_inflight.discard(MEMORY_ID)
        # The next payload write is the content PATCH copying the derived fields.
        qdrant.before_set_payload = later_patch

    qdrant.before_upsert = early_job
    response = client.patch(
        f"/memory/{MEMORY_ID}", headers=auth_headers, json={"content": NEW_CONTENT}
    )
    assert response.status_code == 200, response.json
    assert qdrant.before_set_payload is None, "the later PATCH never ran"

    memory = mock_state.memory_graph.memories[MEMORY_ID]
    graph_metadata = json.loads(memory["metadata"])
    payload = qdrant.points[MEMORY_ID]["payload"]
    assert payload["content_hash"] == content_fingerprint(NEW_CONTENT)

    # The tags in Qdrant are the graph's, whichever PATCH wrote them last.
    assert payload["tags"] == memory["tags"]
    assert payload["tag_prefixes"] == memory["tag_prefixes"]
    if "tags" in later_body:
        assert memory["tags"] == later_body["tags"]
        assert payload["metadata"] == graph_metadata
    else:
        # The later PATCH's own keys survive. The derived blocks it dropped from the
        # graph are merged back under their own keys, as the enrichment sync does.
        assert graph_metadata == later_body["metadata"]
        caller_keys = {
            key: value
            for key, value in payload["metadata"].items()
            if key not in ("entities", "enrichment")
        }
        assert caller_keys == later_body["metadata"]


def test_content_patch_landing_during_the_resync_keeps_its_point(client, mock_state, auth_headers):
    # As above, but the PATCH that lands mid-copy replaces the content: its point has a
    # different content_hash, and none of the older text's derived fields reach it.
    qdrant = _seed(mock_state)
    newest = NEW_CONTENT + ", second draft"

    def later_patch():
        response = app.app.test_client().patch(
            f"/memory/{MEMORY_ID}", headers=auth_headers, json={"content": newest}
        )
        assert response.status_code == 200, response.json

    def early_job():
        mock_state.enrichment_inflight.add(MEMORY_ID)
        assert _run_enrichment(mock_state)
        mock_state.enrichment_inflight.discard(MEMORY_ID)
        qdrant.before_set_payload = later_patch

    qdrant.before_upsert = early_job
    response = client.patch(
        f"/memory/{MEMORY_ID}", headers=auth_headers, json={"content": NEW_CONTENT}
    )
    assert response.status_code == 200, response.json
    assert qdrant.before_set_payload is None, "the later PATCH never ran"

    memory = mock_state.memory_graph.memories[MEMORY_ID]
    assert memory["content"] == newest
    assert memory["processed"] is False
    payload = qdrant.points[MEMORY_ID]["payload"]
    assert payload["content_hash"] == content_fingerprint(newest)
    assert payload["tags"] == memory["tags"] == ["work"]
    assert payload["metadata"] == json.loads(memory["metadata"]) == {"source": "user"}


def test_text_restored_during_the_resync_keeps_the_newer_tags(client, mock_state, auth_headers):
    # Two content PATCHes land mid-resync: one changes the text, the next restores it
    # with new tags. The restored point has the content_hash the resync was started for.
    qdrant = _seed(mock_state)

    def later_patches():
        for body in (
            {"content": NEW_CONTENT + ", second draft"},
            {"content": NEW_CONTENT, "tags": ["work", "restored"]},
        ):
            response = app.app.test_client().patch(
                f"/memory/{MEMORY_ID}", headers=auth_headers, json=body
            )
            assert response.status_code == 200, response.json

    def early_job():
        mock_state.enrichment_inflight.add(MEMORY_ID)
        assert _run_enrichment(mock_state)
        mock_state.enrichment_inflight.discard(MEMORY_ID)
        qdrant.before_set_payload = later_patches

    qdrant.before_upsert = early_job
    response = client.patch(
        f"/memory/{MEMORY_ID}", headers=auth_headers, json={"content": NEW_CONTENT}
    )
    assert response.status_code == 200, response.json
    assert qdrant.before_set_payload is None, "the later PATCHes never ran"

    memory = mock_state.memory_graph.memories[MEMORY_ID]
    assert memory["content"] == NEW_CONTENT
    assert memory["tags"] == ["work", "restored"]
    assert memory["processed"] is False
    payload = qdrant.points[MEMORY_ID]["payload"]
    assert payload["content_hash"] == content_fingerprint(NEW_CONTENT)
    assert payload["tags"] == ["work", "restored"]
    assert payload["metadata"]["source"] == "user"

    # The job the last PATCH queued enriches the restored text, and the stores agree.
    assert _run_enrichment(mock_state)
    memory = mock_state.memory_graph.memories[MEMORY_ID]
    payload = qdrant.points[MEMORY_ID]["payload"]
    assert payload["tags"] == memory["tags"]
    assert "entity:projects:orbit" in payload["tags"]
    assert payload["metadata"] == json.loads(memory["metadata"])


def test_resync_restores_entity_tags_when_the_graph_has_no_derived_metadata(mock_state):
    # A metadata PATCH replaced the derived blocks in the graph after enrichment ran.
    # The entity tags are still there, and the point holds the cleared PATCH snapshot.
    qdrant = _seed(mock_state)
    tags = ["work", "entity:projects:orbit"]
    mock_state.memory_graph.memories[MEMORY_ID].update(
        content=NEW_CONTENT,
        tags=list(tags),
        tag_prefixes=_compute_tag_prefixes(list(tags)),
        metadata=json.dumps({"source": "user"}),
        processed=True,
    )
    qdrant.points[MEMORY_ID]["payload"] = build_qdrant_payload(
        {"content": NEW_CONTENT, "tags": ["work"], "metadata": {"source": "user"}}
    )
    logger = MagicMock()

    _resync_payload_enriched_during_patch(
        graph=mock_state.memory_graph,
        qdrant_client=qdrant,
        collection_name="memories",
        memory_id=MEMORY_ID,
        content=NEW_CONTENT,
        upserted=copy.deepcopy(qdrant.points[MEMORY_ID]["payload"]),
        logger=logger,
    )

    payload = qdrant.points[MEMORY_ID]["payload"]
    assert payload["tags"] == tags
    assert payload["tag_prefixes"] == _compute_tag_prefixes(list(tags))
    assert payload["metadata"] == {"source": "user"}
    logger.exception.assert_not_called()


def test_inline_enrichment_before_patch_upsert_reaches_qdrant(client, mock_state, auth_headers):
    # Recall enriches the new text inline after the PATCH reset the graph but before the
    # new Qdrant point exists. That pass sets `enriched` and leaves `processed` false (#319).
    qdrant = _seed(mock_state)

    def inline_enrichment():
        assert _run_enrichment(mock_state, inline=True) is not None
        # Its guarded sync found only the old point and skipped.
        assert qdrant.points[MEMORY_ID]["payload"]["content"] == OLD_CONTENT

    qdrant.before_upsert = inline_enrichment
    response = client.patch(
        f"/memory/{MEMORY_ID}", headers=auth_headers, json={"content": NEW_CONTENT}
    )
    assert response.status_code == 200, response.json

    memory = mock_state.memory_graph.memories[MEMORY_ID]
    assert memory["enriched"] is True
    assert memory["processed"] is False
    assert "entity:projects:orbit" in memory["tags"]

    # The new point carries the entity tags the graph holds, not the cleared snapshot.
    payload = qdrant.points[MEMORY_ID]["payload"]
    assert payload["content_hash"] == content_fingerprint(NEW_CONTENT)
    assert payload["tags"] == memory["tags"]
    assert payload["tag_prefixes"] == memory["tag_prefixes"]
    assert payload["metadata"]["entities"] == {"projects": ["Orbit"]}

    # The queued job then completes enrichment, and the two stores still agree.
    assert _queued_ids(mock_state) == [MEMORY_ID]
    assert _run_enrichment(mock_state)
    memory = mock_state.memory_graph.memories[MEMORY_ID]
    payload = qdrant.points[MEMORY_ID]["payload"]
    assert memory["processed"] is True
    assert payload["tags"] == memory["tags"]
    assert payload["metadata"] == json.loads(memory["metadata"])


def test_requeue_happens_once_per_patch(client, mock_state, auth_headers, monkeypatch):
    from automem.enrichment import runtime_queue_bindings

    _seed(mock_state)
    real_runtime = runtime_queue_bindings._enqueue_enrichment_runtime
    calls = []

    def counting_runtime(**kwargs):
        calls.append((kwargs["memory_id"], kwargs["attempt"], kwargs["supersede_inflight"]))
        real_runtime(**kwargs)

    monkeypatch.setattr(runtime_queue_bindings, "_enqueue_enrichment_runtime", counting_runtime)

    response = client.patch(
        f"/memory/{MEMORY_ID}", headers=auth_headers, json={"content": NEW_CONTENT}
    )
    assert response.status_code == 200, response.json
    assert calls == [(MEMORY_ID, 0, True)]
    assert _queued_ids(mock_state) == [MEMORY_ID]

    # A metadata-only PATCH while the job waits adds no call and no job.
    response = client.patch(
        f"/memory/{MEMORY_ID}", headers=auth_headers, json={"metadata": {"source": "x"}}
    )
    assert response.status_code == 200, response.json
    assert len(calls) == 1

    # A second content PATCH asks once more, and the waiting job absorbs it.
    response = client.patch(
        f"/memory/{MEMORY_ID}", headers=auth_headers, json={"content": NEW_CONTENT + " v3"}
    )
    assert response.status_code == 200, response.json
    assert calls[1:] == [(MEMORY_ID, 0, True)]

    # The retry of a stale in-flight run goes through the same queue and is absorbed too.
    app.enqueue_enrichment(MEMORY_ID, attempt=1)
    assert _queued_ids(mock_state) == [MEMORY_ID]
