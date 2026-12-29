from __future__ import annotations

import os
from typing import Any, Callable

# Qdrant rejects an entire search with 400 when a filter references an unindexed payload
# field, so every field recall filters on must be indexed. `type` backs RECALL_EXCLUDED_TYPES,
# which applies to all vector searches since that setting defaults to a non-empty value.
# `content_hash` backs the enrichment write guard, which must hold in strict deployments.
QDRANT_FILTERED_PAYLOAD_FIELDS = ("tags", "tag_prefixes", "type", "content_hash")


def init_falkordb(
    *,
    state: Any,
    logger: Any,
    falkordb_cls: Any,
    graph_name: str,
    falkordb_port: int,
) -> None:
    """Initialize FalkorDB connection if not already connected."""
    if state.memory_graph is not None:
        return

    host = (
        os.getenv("FALKORDB_HOST")
        or os.getenv("RAILWAY_PRIVATE_DOMAIN")
        or os.getenv("RAILWAY_PUBLIC_DOMAIN")
        or "localhost"
    )
    password = os.getenv("FALKORDB_PASSWORD")

    try:
        logger.info("Connecting to FalkorDB at %s:%s", host, falkordb_port)
        connection_params = {
            "host": host,
            "port": falkordb_port,
        }
        if password:
            connection_params["password"] = password
            connection_params["username"] = "default"

        state.falkordb = falkordb_cls(**connection_params)
        state.memory_graph = state.falkordb.select_graph(graph_name)
        logger.info(
            "FalkorDB connection established (auth: %s)",
            "enabled" if password else "disabled",
        )
        # Index setup is fail-soft: preserve the ordinary recall service if the
        # backend is temporarily unavailable or does not support full-text.
        from automem.stores.original_text_index import ensure_original_text_index

        try:
            state.original_text_index_status = ensure_original_text_index(state.memory_graph)
            logger.info("Original-text index status: %s", state.original_text_index_status)
        except Exception:
            state.original_text_index_status = "unavailable"
            logger.exception("Original-text full-text index unavailable")
        from automem.stores import metadata_index

        try:
            metadata_index.start(state.memory_graph)
        except Exception as exc:
            logger.warning("metadata_index startup_error=%s", type(exc).__name__)
    except Exception:  # pragma: no cover
        logger.exception("Failed to initialize FalkorDB connection")
        state.falkordb = None
        state.memory_graph = None


def init_qdrant(
    *,
    state: Any,
    logger: Any,
    qdrant_client_cls: Any,
    ensure_collection_fn: Callable[[], None],
) -> None:
    """Initialize Qdrant connection and ensure the collection exists.

    Raises VectorDimensionMismatchError (via ensure_collection_fn) if the
    existing collection dimension conflicts with VECTOR_SIZE and autodetect
    is disabled.  This is intentionally fatal — callers should NOT catch it.
    """
    from automem.utils.validation import VectorDimensionMismatchError

    if state.qdrant is not None:
        return

    from urllib.parse import urlparse

    from automem.config import QDRANT_API_KEY, QDRANT_URL

    if not QDRANT_URL:
        logger.info("Qdrant URL not provided; skipping client initialization")
        return

    try:
        parsed = urlparse(QDRANT_URL)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("QDRANT_URL must include scheme and host, e.g. http://host:6333")
        logger.info(
            "Connecting to Qdrant (host=%s, port=%s, https=%s)",
            parsed.hostname,
            parsed.port or "default",
            parsed.scheme == "https",
        )
        qdrant_kwargs: dict[str, Any] = {
            "url": QDRANT_URL,
            "api_key": QDRANT_API_KEY,
        }
        timeout_seconds = os.getenv("QDRANT_TIMEOUT_SECONDS")
        if timeout_seconds:
            qdrant_kwargs["timeout"] = float(timeout_seconds)
        state.qdrant = qdrant_client_cls(**qdrant_kwargs)
        ensure_collection_fn()
        if state.qdrant is not None:
            logger.info("Qdrant connection established")
    except VectorDimensionMismatchError as e:
        logger.error("%s", e)
        state.qdrant = None
        raise
    except ValueError:
        logger.exception("Invalid Qdrant configuration; running without vector store")
        state.qdrant = None
        return
    except Exception:  # pragma: no cover
        logger.exception("Failed to initialize Qdrant client")
        state.qdrant = None


def ensure_qdrant_collection(
    *,
    state: Any,
    logger: Any,
    collection_name: str,
    vector_size_config: int,
    get_effective_vector_size_fn: Callable[[Any], tuple[int, str]],
    vector_params_cls: Any,
    hnsw_config_diff_cls: Any,
    distance_enum: Any,
    payload_schema_type_enum: Any,
) -> None:
    """Create the Qdrant collection if it does not already exist."""
    from automem.utils.validation import VectorDimensionMismatchError

    if state.qdrant is None:
        return

    try:
        effective_dim, source = get_effective_vector_size_fn(state.qdrant)
        state.effective_vector_size = effective_dim

        if source == "collection":
            logger.info(
                "Using existing collection dimension: %dd (config default: %dd)",
                effective_dim,
                vector_size_config,
            )
        else:
            logger.info("Using configured vector dimension: %dd", effective_dim)

        collections = state.qdrant.get_collections()
        existing = {collection.name for collection in collections.collections}
        if collection_name not in existing:
            logger.info(
                "Creating Qdrant collection '%s' with %dd vectors",
                collection_name,
                effective_dim,
            )
            state.qdrant.create_collection(
                collection_name=collection_name,
                vectors_config=vector_params_cls(
                    size=effective_dim,
                    distance=distance_enum.COSINE,
                    on_disk=True,
                ),
                hnsw_config=hnsw_config_diff_cls(on_disk=True),
                on_disk_payload=True,
            )

        ensure_payload_indexes = os.getenv("QDRANT_ENSURE_PAYLOAD_INDEXES", "true").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if not ensure_payload_indexes:
            logger.info("Skipping Qdrant payload indexes for collection '%s'", collection_name)
            return

        logger.info("Ensuring Qdrant payload indexes for collection '%s'", collection_name)
        keyword_schema = payload_schema_type_enum.KEYWORD if payload_schema_type_enum else "keyword"
        for field_name in QDRANT_FILTERED_PAYLOAD_FIELDS:
            state.qdrant.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=keyword_schema,
            )
    except (VectorDimensionMismatchError, ValueError):
        raise
    except Exception:  # pragma: no cover
        logger.exception("Failed to ensure Qdrant collection; disabling client")
        state.qdrant = None
