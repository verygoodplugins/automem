"""Choose the address for OpenAI-compatible API clients."""

from __future__ import annotations

OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"


def resolve_openai_base_url(value: str | None) -> str:
    """Return *value* without surrounding spaces, or OpenAI's own address when it is blank.

    Always pass the result to the client. When ``base_url`` is left out, the SDK reads
    ``OPENAI_BASE_URL`` itself and uses a set-but-empty value as the address, so every
    request fails with "Connection error".
    """
    return (value or "").strip() or OPENAI_DEFAULT_BASE_URL
