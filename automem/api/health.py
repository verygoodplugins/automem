from __future__ import annotations

import ipaddress
import os
import re
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

from flask import Blueprint, jsonify

from automem.sync.accounting import (
    count_falkor_memories,
    count_qdrant_points,
    find_outdated_vectors,
)

_MCP_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_MCP_HOST = re.compile(rf"{_MCP_LABEL}(?:\.{_MCP_LABEL})*")
_MCP_NUMERIC_LABEL = re.compile(r"[0-9]+|0x[0-9a-f]*")
_MCP_PATH = re.compile(r"(?:/[A-Za-z0-9._~-]+)*/mcp")


def configured_mcp_url() -> Optional[str]:
    """Return the MCP bridge address from `AUTOMEM_MCP_URL`, or None if unusable.

    `/health` is public, so only a plain `https` address ending in `/mcp` is
    returned. Anything that could carry a credential is dropped, not echoed.
    """
    value = (os.environ.get("AUTOMEM_MCP_URL") or "").strip()
    # urlsplit drops tabs and newlines, and hides an empty query or fragment.
    if any(char in "?#\\" or char.isspace() or not char.isprintable() for char in value):
        return None
    try:
        parts = urlsplit(value)
        parts.port  # Raises ValueError when the port is not a valid number.
    except ValueError:
        return None

    path = parts.path.removesuffix("/")
    if parts.scheme != "https" or not parts.hostname or "@" in parts.netloc:
        return None
    # A plain host name and plain path segments only, so an unfilled placeholder
    # such as `<your-mcp-domain>` or an encoded credential is never published.
    host = parts.hostname
    if "[" in parts.netloc or not _MCP_HOST.fullmatch(host) or not _MCP_PATH.fullmatch(path):
        return None
    # A URL parser reads a host whose last label is a number, decimal or
    # hexadecimal, as an IPv4 address.
    if _MCP_NUMERIC_LABEL.fullmatch(host.rsplit(".", 1)[-1]):
        try:
            ipaddress.IPv4Address(host)
        except ValueError:
            return None
    if parts.netloc.endswith(":") or parts.port == 0:  # An empty port parses as None.
        return None
    if not path.endswith("/mcp"):
        return None
    port = f":{parts.port}" if parts.port is not None else ""
    return f"https://{host}{port}{path}"


def create_health_blueprint(
    get_memory_graph: Callable[[], Any],
    get_qdrant_client: Callable[[], Any],
    state: Any,
    graph_name: str,
    collection_name: str,
    utc_now: Callable[[], str],
) -> Blueprint:
    bp = Blueprint("health", __name__)

    @bp.route("/health", methods=["GET"])
    def health() -> Any:
        from automem.config import RECALL_EXCLUDED_TYPES, VECTOR_SIZE

        graph_available = get_memory_graph() is not None
        qdrant_available = get_qdrant_client() is not None

        enrichment_thread_alive = bool(
            state.enrichment_thread and state.enrichment_thread.is_alive()
        )
        with state.enrichment_lock:
            enrichment_pending = len(state.enrichment_pending)
            enrichment_inflight = len(state.enrichment_inflight)

        # Get memory count from FalkorDB (gracefully fail if unavailable)
        memory_count: Optional[int] = None
        if graph_available:
            try:
                graph = get_memory_graph()
                if graph:
                    memory_count = count_falkor_memories(graph, RECALL_EXCLUDED_TYPES)
            except Exception:
                pass

        # Get vector count and dimension from Qdrant (gracefully fail if unavailable)
        vector_count: Optional[int] = None
        collection_vector_size: Optional[int] = None
        if qdrant_available:
            try:
                qdrant = get_qdrant_client()
                if qdrant:
                    info = qdrant.get_collection(collection_name)
                    vector_count = count_qdrant_points(
                        qdrant, collection_name, RECALL_EXCLUDED_TYPES
                    )
                    collection_vector_size = info.config.params.vectors.size
            except Exception:
                pass

        # The counts do not show a vector of an older text. Only the sync check looks for
        # them, so see which ones of its last run are still there, and forget the others.
        outdated_vectors = state.outdated_vectors
        outdated_count = len(outdated_vectors)
        if outdated_vectors and graph_available and qdrant_available:
            try:
                # Changed in place: a sync check that ends meanwhile sets a new list
                outdated_vectors[:] = find_outdated_vectors(
                    get_memory_graph(), get_qdrant_client(), collection_name, outdated_vectors
                )
                outdated_count = len(outdated_vectors)
            except Exception:
                pass

        # Index creation may be asynchronous or fail after connection. Query its
        # live state so the diagnostic cannot remain stuck at startup status.
        original_text_index = getattr(state, "original_text_index_status", "unknown")
        if graph_available and original_text_index != "unknown":
            try:
                from automem.stores.original_text_index import original_text_index_status

                original_text_index = original_text_index_status(get_memory_graph())
                state.original_text_index_status = original_text_index
            except Exception:
                original_text_index = "unavailable"
                state.original_text_index_status = original_text_index

        # Determine sync status
        sync_status = "unknown"
        if memory_count is not None and vector_count is not None:
            if vector_count < memory_count or outdated_count:
                sync_status = "drift_detected"
            elif memory_count == vector_count:
                sync_status = "synced"
            else:
                # More vectors than memories (orphaned vectors)
                sync_status = "orphaned_vectors"

        effective_dim = getattr(state, "effective_vector_size", None)
        # A provider of another size than the collection cannot search or store vectors.
        # None until a provider is chosen; /health never chooses one.
        provider = getattr(state, "embedding_provider", None)
        provider_dim = provider.dimension() if provider is not None else None
        required_dim = (
            collection_vector_size if collection_vector_size is not None else effective_dim
        )
        provider_mismatch = provider_dim is not None and provider_dim != required_dim

        # Overall status considers sync
        if not graph_available or not qdrant_available or provider_mismatch:
            status = "degraded"
        elif sync_status == "drift_detected" or original_text_index in {"unavailable", "failed"}:
            status = "degraded"
        else:
            status = "healthy"

        # Only report mismatch when the embedding provider has initialized
        # (effective_dim is set); suppresses false positives during startup.
        dim_mismatch = (
            collection_vector_size is not None
            and effective_dim is not None
            and collection_vector_size != VECTOR_SIZE
        )

        health_data = {
            "status": status,
            "falkordb": "connected" if graph_available else "disconnected",
            "qdrant": "connected" if qdrant_available else "disconnected",
            "memory_count": memory_count,
            "vector_count": vector_count,
            "outdated_vector_count": outdated_count,
            "sync_status": sync_status,
            "original_text_index": original_text_index,
            "vector_dimensions": {
                "configured": VECTOR_SIZE,
                "effective": effective_dim,
                "collection": collection_vector_size,
                "provider": provider_dim,
                "mismatch": dim_mismatch,
            },
            "enrichment": {
                "status": "running" if enrichment_thread_alive else "stopped",
                "queue_depth": (state.enrichment_queue.qsize() if state.enrichment_queue else 0),
                "pending": enrichment_pending,
                "inflight": enrichment_inflight,
                "processed": state.enrichment_stats.successes,
                "failed": state.enrichment_stats.failures,
            },
            "embedding": {
                **state.embedding_stats,
                "queue_depth": state.embedding_queue.qsize() if state.embedding_queue else 0,
                "pending": len(state.embedding_pending),
                "inflight": len(state.embedding_inflight),
            },
            "timestamp": utc_now(),
            "graph": graph_name,
        }
        mcp_url = configured_mcp_url()
        if mcp_url:
            health_data["mcp_url"] = mcp_url
        return jsonify(health_data)

    return bp
