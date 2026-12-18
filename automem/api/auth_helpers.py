from __future__ import annotations

import hmac
import os
from typing import Any, Callable, Optional


def _tokens_equal(provided: Optional[str], expected: Optional[str]) -> bool:
    if not isinstance(provided, str) or not isinstance(expected, str):
        return False
    # compare_digest rejects non-ASCII str and would turn a bad token into a 500.
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _allow_unconfigured_api_token() -> bool:
    # pytest sets this for the running test, including subprocesses it starts.
    # Any other process fails closed so a missing token cannot leave the API open.
    return bool(os.getenv("PYTEST_CURRENT_TEST"))


def extract_api_token(request_obj: Any, configured_api_token: Optional[str]) -> Optional[str]:
    if not configured_api_token:
        return None

    auth_header = request_obj.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()

    api_key_header = request_obj.headers.get("X-API-Key")
    if api_key_header:
        return api_key_header.strip()

    # Kept for the documented AutoMem HTTP API (`?api_key=`). No unit test sends
    # it. Removing it would break INSTALLATION.md and the Railway analyze example,
    # so the MCP bridge drops query tokens and this API path stays.
    api_key_param = request_obj.args.get("api_key")
    if api_key_param:
        return api_key_param.strip()

    return None


def require_admin_token(
    *,
    request_obj: Any,
    admin_token: Optional[str],
    abort_fn: Callable[..., Any],
) -> None:
    if not admin_token:
        abort_fn(403, description="Admin token not configured")
        return

    provided = (
        request_obj.headers.get("X-Admin-Token")
        or request_obj.headers.get("X-Admin-Api-Key")
        or request_obj.args.get("admin_token")
    )

    if not _tokens_equal(provided if isinstance(provided, str) else None, admin_token):
        abort_fn(401, description="Admin authorization required")


def require_api_token(
    *,
    request_obj: Any,
    api_token: Optional[str],
    extract_api_token_fn: Callable[[], Optional[str]],
    abort_fn: Callable[..., Any],
) -> None:
    if not api_token:
        if _allow_unconfigured_api_token():
            return
        abort_fn(503, description="API token not configured")
        return

    endpoint = request_obj.endpoint or ""
    if endpoint.endswith("health") or request_obj.path == "/health":
        return

    token = extract_api_token_fn()
    if not _tokens_equal(token, api_token):
        abort_fn(401, description="Unauthorized")
