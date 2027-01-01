"""Voyage AI embedding provider using Voyage API."""

import logging
import os
import time
from typing import List, Optional

import httpx

from automem.embedding.provider import EmbeddingProvider

logger = logging.getLogger(__name__)

VOYAGE_API_URL = "https://api.voyageai.com/v1/embeddings"


class VoyageEmbeddingProvider(EmbeddingProvider):
    """Generates embeddings using Voyage AI's embedding API.

    Requires a Voyage API key and makes network requests to Voyage AI.
    Provides high-quality semantic embeddings with generous free tier.

    Supports the Voyage 4 family with shared embedding spaces:
    - voyage-4-large: Best quality, MoE architecture
    - voyage-4: Approaches voyage-3-large quality, mid-sized
    - voyage-4-lite: Optimized for latency/cost
    """

    SUPPORTED_DIMENSIONS = {256, 512, 1024, 2048}

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "voyage-4",
        dimension: int = 1024,
        timeout: float = 30.0,
        max_retries: int = 2,
        input_type: Optional[str] = None,
        query_input_type: Optional[str] = None,
    ) -> None:
        """Initialize Voyage embedding provider.

        Args:
            api_key: Voyage API key (falls back to VOYAGE_API_KEY env var)
            model: Voyage embedding model to use (voyage-4, voyage-4-large, voyage-4-lite)
            dimension: Number of dimensions for embeddings (256, 512, 1024, 2048)
            timeout: Request timeout in seconds (default 30)
            max_retries: Maximum number of retries (default 2)
            input_type: Optional input type hint ("query" or "document")
            query_input_type: Optional input type for search queries; when set,
                generate_query_embedding sends it instead of input_type

        Raises:
            ValueError: If API key is not provided or dimension is invalid
        """
        api_key_value = api_key or os.getenv("VOYAGE_API_KEY")
        if not api_key_value:
            raise ValueError("Voyage API key required (pass api_key or set VOYAGE_API_KEY)")

        if dimension not in self.SUPPORTED_DIMENSIONS:
            raise ValueError(
                f"Invalid dimension {dimension}. Must be one of: {self.SUPPORTED_DIMENSIONS}"
            )

        self.model = model
        self._dimension = dimension
        self.timeout = timeout
        self.max_retries = max_retries
        self.input_type = input_type
        self.query_input_type = query_input_type

        self._nano = None
        if os.getenv("VOYAGE_NANO_QUERIES") == "1":
            if (model, dimension, query_input_type) != ("voyage-4", 1024, "query"):
                logger.warning(
                    "Voyage Nano requires voyage-4, 1024 dimensions and query input type"
                )
            else:
                try:
                    from automem.embedding.voyage_nano import NanoQueries

                    self._nano = NanoQueries()
                    logger.info("Voyage Nano query model loaded")
                except Exception as exc:
                    logger.warning(
                        "Voyage Nano unavailable (%s), using hosted queries", type(exc).__name__
                    )

        self.client = httpx.Client(
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {api_key_value}",
                "Content-Type": "application/json",
            },
        )

        logger.info(
            "Voyage embedding provider initialized (model=%s, dimensions=%d, timeout=%.1fs, retries=%d)",
            model,
            dimension,
            timeout,
            max_retries,
        )

    def _make_request(
        self, texts: List[str], input_type: Optional[str] = None
    ) -> List[List[float]]:
        """Make embedding request to Voyage API.

        Args:
            texts: List of texts to embed
            input_type: Optional input type ("query" or "document")

        Returns:
            List of embedding vectors

        Raises:
            Exception: If API call fails after retries
        """
        payload = {
            "input": texts,
            "model": self.model,
            "output_dimension": self._dimension,
        }

        # Use instance input_type if not overridden
        effective_input_type = input_type or self.input_type
        if effective_input_type:
            payload["input_type"] = effective_input_type

        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.post(VOYAGE_API_URL, json=payload)
                response.raise_for_status()
                data = response.json()

                # Defensive validation of API response structure
                if not isinstance(data, dict):
                    raise ValueError(f"Voyage API response is not an object (model={self.model})")
                if "error" in data:
                    raise ValueError(
                        f"Voyage API returned error payload (model={self.model}, status={response.status_code}): "
                        f"{data['error']}"
                    )
                if "data" not in data:
                    raise ValueError("Voyage API response missing 'data' field")
                if not isinstance(data["data"], list):
                    raise ValueError("Voyage API response 'data' field is not a list")

                embeddings = []
                for i, item in enumerate(data["data"]):
                    if not isinstance(item, dict):
                        raise ValueError(f"Voyage API response item {i} is not an object")
                    if "embedding" not in item:
                        raise ValueError(
                            f"Voyage API response item {i} " f"missing 'embedding' field"
                        )

                    embedding = item["embedding"]
                    if not isinstance(embedding, list):
                        raise ValueError(
                            f"Voyage API response item {i} 'embedding' field is not a list"
                        )
                    if any(not isinstance(v, (int, float)) for v in embedding):
                        raise ValueError(
                            f"Voyage API response item {i} 'embedding' contains non-numeric values"
                        )
                    embeddings.append(embedding)

                # Validate dimensions
                for i, emb in enumerate(embeddings):
                    if len(emb) != self._dimension:
                        raise ValueError(
                            f"Voyage embedding length {len(emb)} "
                            f"!= configured dimension "
                            f"{self._dimension} "
                            f"at index {i} (model={self.model})"
                        )

                # Validate count matches input
                if len(embeddings) != len(texts):
                    raise ValueError(
                        f"Voyage returned {len(embeddings)} "
                        f"embeddings for {len(texts)} input texts"
                    )

                return embeddings

            except httpx.HTTPStatusError as e:
                last_error = e
                status = e.response.status_code
                if status == 429 or 500 <= status < 600:
                    error_type = "rate limited" if status == 429 else "server error"
                    logger.warning(
                        "Voyage %s (status %d), attempt %d/%d",
                        error_type,
                        status,
                        attempt + 1,
                        self.max_retries + 1,
                    )
                    if attempt < self.max_retries:
                        time.sleep(2**attempt)  # Exponential backoff
                        continue
                raise
            except ValueError:
                raise
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    logger.warning(
                        "Voyage request failed, attempt %d/%d: %s",
                        attempt + 1,
                        self.max_retries + 1,
                        e,
                    )
                    continue
                raise

        raise last_error or RuntimeError("Voyage request failed after retries")

    def generate_embedding(self, text: str) -> List[float]:
        """Generate an embedding using Voyage API.

        Args:
            text: The text to embed

        Returns:
            Embedding vector from Voyage

        Raises:
            Exception: If API call fails
        """
        embeddings = self._make_request([text])
        logger.debug("Generated Voyage embedding for text (length: %d)", len(text))
        return embeddings[0]

    def generate_query_embedding(self, text: str) -> List[float]:
        """Generate a search-query embedding, using query_input_type when configured."""
        if self._nano is not None:
            start = time.perf_counter()
            try:
                vector = self._nano.embed(text)
            except Exception as exc:
                logger.warning("Voyage Nano inference failed (%s)", type(exc).__name__)
            else:
                if vector is not None:
                    logger.info(
                        "Voyage Nano query embedded in %.1f ms",
                        (time.perf_counter() - start) * 1000,
                    )
                    return vector
            logger.info("Voyage Nano using hosted query fallback")
        if not self.query_input_type:
            return self.generate_embedding(text)
        return self._make_request([text], input_type=self.query_input_type)[0]

    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts in one API call.

        Args:
            texts: List of texts to embed (max 128 per batch for Voyage)

        Returns:
            List of embedding vectors from Voyage

        Raises:
            Exception: If API call fails
        """
        if not texts:
            return []

        # Voyage supports up to 128 texts per batch
        batch_size = 128
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            embeddings = self._make_request(batch)
            all_embeddings.extend(embeddings)

        logger.info(
            "Generated %d Voyage embeddings in batch (avg length: %d)",
            len(all_embeddings),
            sum(len(t) for t in texts) // len(texts) if texts else 0,
        )
        return all_embeddings

    def dimension(self) -> int:
        """Return embedding dimensionality.

        Returns:
            The number of dimensions in the embedding vectors
        """
        return self._dimension

    def provider_name(self) -> str:
        """Return provider name.

        Returns:
            Provider identifier
        """
        return f"voyage:{self.model}"

    def close(self) -> None:
        """Close the HTTP client."""
        if hasattr(self, "client"):
            self.client.close()

    def __enter__(self) -> "VoyageEmbeddingProvider":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        """Clean up HTTP client."""
        self.close()
