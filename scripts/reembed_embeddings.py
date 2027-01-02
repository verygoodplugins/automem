#!/usr/bin/env python3
"""Re-embed existing memories and upsert vectors into Qdrant.

Uses the same embedding provider abstraction as the server (Voyage, OpenAI,
Ollama, FastEmbed, etc.), so whatever provider you have configured will be
used automatically.

Usage:
    python scripts/reembed_embeddings.py [--batch-size 32] [--limit 0]

Environment:
    EMBEDDING_PROVIDER: Provider selection (default: auto)
    VOYAGE_API_KEY:     Required for Voyage provider
    OPENAI_API_KEY:     Required for OpenAI provider
    EMBEDDING_MODEL:    OpenAI model (default: text-embedding-3-small)
    VECTOR_SIZE:        Embedding dimension (default: 1024)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from dotenv import load_dotenv
from falkordb import FalkorDB
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from automem.config import EMBEDDING_MODEL, VECTOR_SIZE
from automem.stores.memory_reader import fetch_memory_rows, find_memory_ids
from automem.stores.vector_payload import build_qdrant_payload

logger = logging.getLogger("reembed")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    stream=sys.stdout,
)


def load_environment() -> None:
    load_dotenv()
    load_dotenv(Path.home() / ".config" / "automem" / ".env")


def _init_provider() -> Any:
    """Initialize an embedding provider using the same abstraction as the server."""
    from types import SimpleNamespace

    from automem.embedding.provider_init import init_embedding_provider

    state = SimpleNamespace(
        embedding_provider=None,
        qdrant=None,
        effective_vector_size=VECTOR_SIZE,
    )
    init_embedding_provider(
        state=state,
        logger=logger,
        vector_size_config=VECTOR_SIZE,
        embedding_model=EMBEDDING_MODEL,
    )
    if state.embedding_provider is None:
        logger.error(
            "No embedding provider could be initialized. "
            "Set VOYAGE_API_KEY, OPENAI_API_KEY, or EMBEDDING_PROVIDER=local."
        )
        sys.exit(1)
    logger.info("Embedding provider: %s", state.embedding_provider.provider_name())
    return state.embedding_provider


def get_graph() -> Any:
    host = (
        os.getenv("FALKORDB_HOST")
        or os.getenv("RAILWAY_PRIVATE_DOMAIN")
        or os.getenv("RAILWAY_PUBLIC_DOMAIN")
        or "localhost"
    )
    port = int(os.getenv("FALKORDB_PORT", "6379"))
    password = os.getenv("FALKORDB_PASSWORD")

    logger.info(
        "Connecting to FalkorDB at %s:%s (auth: %s)",
        host,
        port,
        "yes" if password else "no",
    )

    if password:
        db = FalkorDB(host=host, port=port, password=password, username="default")
    else:
        db = FalkorDB(host=host, port=port)

    graph_name = os.getenv("FALKORDB_GRAPH", "memories")
    logger.info("Using graph '%s'", graph_name)
    return db.select_graph(graph_name)


def get_qdrant_client() -> Optional[QdrantClient]:
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if not url:
        logger.error("QDRANT_URL is not configured; aborting re-embedding")
        return None
    logger.info("Connecting to Qdrant at %s", url)
    return QdrantClient(url=url, api_key=api_key)


def fetch_memories(graph: Any, memory_ids: List[Any]) -> List[Dict[str, Any]]:
    memories: List[Dict[str, Any]] = []
    for row in fetch_memory_rows(graph, memory_ids):
        memories.append(
            {
                "id": row[0],
                "content": row[1],
                "tags": row[2] or [],
                "importance": row[3] if row[3] is not None else 0.5,
                "timestamp": row[4],
                "type": row[5] or "Memory",
                "confidence": row[6] if row[6] is not None else 0.3,
                "metadata": row[7],
                "updated_at": row[8],
                "last_accessed": row[9],
                "t_valid": row[10] if len(row) > 10 else row[4],
                "t_invalid": row[11] if len(row) > 11 else None,
                "archived": row[12] if len(row) > 12 else False,
                "relevance_score": row[13] if len(row) > 13 else None,
            }
        )
    return memories


def parse_metadata(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw:
        try:
            decoded = json.loads(raw)
            if isinstance(decoded, dict):
                return decoded
        except json.JSONDecodeError:
            logger.debug("Failed to parse metadata JSON for value: %s", raw)
    return {}


def chunked(iterable: List[Any], size: int) -> Iterable[List[Any]]:
    for idx in range(0, len(iterable), size):
        yield iterable[idx : idx + size]


def reembed_memories(graph: Any, memory_ids: List[Any], batch_size: int, provider: Any) -> None:
    qdrant = get_qdrant_client()
    if qdrant is None:
        raise SystemExit(1)

    collection = os.getenv("QDRANT_COLLECTION", "memories")
    vector_size = VECTOR_SIZE

    logger.info(
        "Re-embedding %d memories (dimension: %d, batch_size: %d)",
        len(memory_ids),
        vector_size,
        batch_size,
    )

    total = len(memory_ids)
    processed = 0

    for batch_ids in chunked(memory_ids, batch_size):
        # Not earlier, because the whole run can take long and memories can change meanwhile
        batch = fetch_memories(graph, batch_ids)
        if not batch:
            continue
        texts = [m["content"] or "" for m in batch]
        logger.info("Embedding batch %d-%d of %d", processed + 1, processed + len(batch), total)

        if hasattr(provider, "generate_embeddings_batch"):
            vectors = provider.generate_embeddings_batch(texts)
        else:
            vectors = [provider.generate_embedding(t) for t in texts]

        points: List[PointStruct] = []
        for mem, vector in zip(batch, vectors, strict=True):
            payload = build_qdrant_payload(mem)
            points.append(PointStruct(id=mem["id"], vector=vector, payload=payload))
        qdrant.upsert(collection_name=collection, points=points)
        processed += len(batch)
    logger.info("Re-embedded %d memories", processed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-embed memories into Qdrant")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size")
    parser.add_argument(
        "--limit", type=int, default=0, help="Only this many of the oldest memories (0: all)"
    )
    args = parser.parse_args()

    load_environment()

    provider = _init_provider()

    graph = get_graph()
    limit = args.limit if args.limit > 0 else None
    memory_ids = find_memory_ids(graph, newest_first=False, limit=limit)
    if not memory_ids:
        logger.info("No memories found")
        return
    reembed_memories(graph, memory_ids, batch_size=max(1, args.batch_size), provider=provider)


if __name__ == "__main__":
    main()
