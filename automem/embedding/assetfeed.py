"""AssetFeed embedding provider using the AssetFeed models API."""

import logging
import os
import time
from typing import List, Optional

import httpx

from automem.embedding.provider import EmbeddingProvider

logger = logging.getLogger(__name__)

ASSETFEED_API_URL = "https://api.assetfeed.com/api/v1/models/embeddings"
ASSETFEED_MAX_BATCH = 64


class AssetFeedEmbeddingProvider(EmbeddingProvider):
    """Generates embeddings with AssetFeed's ``assetfeed/assetfeed-embed-v1`` model.

    Requires an AssetFeed API key. Supports 1024, 512 and 256 dimensions and
    up to 64 inputs per request. Stored memories are sent as ``document`` and
    recall queries as ``query``.
    """

    SUPPORTED_DIMENSIONS = {256, 512, 1024}

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "assetfeed/assetfeed-embed-v1",
        dimension: int = 1024,
        timeout: float = 30.0,
        max_retries: int = 2,
        api_url: str = ASSETFEED_API_URL,
    ) -> None:
        api_key_value = api_key or os.getenv("ASSETFEED_API_KEY")
        if not api_key_value:
            raise ValueError("AssetFeed API key required (pass api_key or set ASSETFEED_API_KEY)")
        if dimension not in self.SUPPORTED_DIMENSIONS:
            raise ValueError(
                f"Invalid dimension {dimension}. Must be one of: {self.SUPPORTED_DIMENSIONS}"
            )

        self.model = model
        self._dimension = dimension
        self.max_retries = max_retries
        self.api_url = api_url
        self.client = httpx.Client(
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {api_key_value}",
                "Content-Type": "application/json",
            },
        )
        logger.info(
            "AssetFeed embedding provider initialized (model=%s, dimensions=%d)", model, dimension
        )

    def _make_request(self, texts: List[str], input_type: str) -> List[List[float]]:
        payload = {
            "model": self.model,
            "input": texts,
            "dimensions": self._dimension,
            "input_type": input_type,
        }
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.post(self.api_url, json=payload)
                response.raise_for_status()
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                if (status == 429 or 500 <= status < 600) and attempt < self.max_retries:
                    time.sleep(2**attempt)
                    continue
                raise
            except httpx.TransportError:
                if attempt < self.max_retries:
                    time.sleep(2**attempt)
                    continue
                raise

            data = response.json()
            items = data.get("data") if isinstance(data, dict) else None
            if not isinstance(items, list) or len(items) != len(texts):
                raise ValueError(f"AssetFeed returned an unexpected response (model={self.model})")
            # Order by index so the result lines up with the inputs.
            items = sorted(items, key=lambda item: item.get("index", 0))
            embeddings = [item.get("embedding") for item in items]
            for i, emb in enumerate(embeddings):
                if not isinstance(emb, list) or len(emb) != self._dimension:
                    raise ValueError(
                        f"AssetFeed embedding at index {i} does not have "
                        f"{self._dimension} dimensions (model={self.model})"
                    )
            return embeddings
        raise RuntimeError("AssetFeed request failed after retries")

    def generate_embedding(self, text: str) -> List[float]:
        return self._make_request([text], "document")[0]

    def generate_query_embedding(self, text: str) -> List[float]:
        return self._make_request([text], "query")[0]

    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        results: List[List[float]] = []
        for i in range(0, len(texts), ASSETFEED_MAX_BATCH):
            results.extend(self._make_request(texts[i : i + ASSETFEED_MAX_BATCH], "document"))
        return results

    def dimension(self) -> int:
        return self._dimension

    def provider_name(self) -> str:
        return f"assetfeed:{self.model}"

    def close(self) -> None:
        if hasattr(self, "client"):
            self.client.close()

    def __del__(self) -> None:
        self.close()
