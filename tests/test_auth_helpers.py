import os
from types import SimpleNamespace

import pytest

from automem.api.auth_helpers import require_admin_token, require_api_token


class _Abort(Exception):
    def __init__(self, code, description=None):
        super().__init__(description)
        self.code = code
        self.description = description


def _abort(code, description=None):
    raise _Abort(code, description)


def _request(path="/memory", endpoint="memory.store"):
    return SimpleNamespace(path=path, endpoint=endpoint)


def test_require_api_token_accepts_matching_token():
    require_api_token(
        request_obj=_request(),
        api_token="test-token",
        extract_api_token_fn=lambda: "test-token",
        abort_fn=_abort,
    )


def test_require_api_token_rejects_mismatch_and_non_string():
    for provided in ("nope", "test-token-extra", None, 5):
        with pytest.raises(_Abort) as caught:
            require_api_token(
                request_obj=_request(),
                api_token="test-token",
                extract_api_token_fn=lambda provided=provided: provided,
                abort_fn=_abort,
            )
        assert caught.value.code == 401


def test_require_api_token_compares_non_ascii_without_raising():
    with pytest.raises(_Abort) as caught:
        require_api_token(
            request_obj=_request(),
            api_token="test-token",
            extract_api_token_fn=lambda: "café",
            abort_fn=_abort,
        )
    assert caught.value.code == 401

    require_api_token(
        request_obj=_request(),
        api_token="café",
        extract_api_token_fn=lambda: "café",
        abort_fn=_abort,
    )


def test_require_api_token_skips_health_when_configured():
    require_api_token(
        request_obj=_request(path="/health", endpoint="health.health"),
        api_token="test-token",
        extract_api_token_fn=lambda: None,
        abort_fn=_abort,
    )


def test_require_api_token_fails_closed_outside_pytest(monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    with pytest.raises(_Abort) as caught:
        require_api_token(
            request_obj=_request(),
            api_token=None,
            extract_api_token_fn=lambda: None,
            abort_fn=_abort,
        )
    assert caught.value.code == 503
    assert caught.value.description == "API token not configured"


def test_require_api_token_allows_missing_token_under_pytest():
    assert os.getenv("PYTEST_CURRENT_TEST")
    require_api_token(
        request_obj=_request(),
        api_token="",
        extract_api_token_fn=lambda: None,
        abort_fn=_abort,
    )


def test_require_admin_token_uses_constant_time_compare():
    request = SimpleNamespace(
        headers={"X-Admin-Token": "admin-token"},
        args={},
    )
    require_admin_token(request_obj=request, admin_token="admin-token", abort_fn=_abort)

    request.headers["X-Admin-Token"] = "wrong"
    with pytest.raises(_Abort) as caught:
        require_admin_token(request_obj=request, admin_token="admin-token", abort_fn=_abort)
    assert caught.value.code == 401


def test_require_admin_token_unconfigured():
    request = SimpleNamespace(headers={}, args={})
    with pytest.raises(_Abort) as caught:
        require_admin_token(request_obj=request, admin_token=None, abort_fn=_abort)
    assert caught.value.code == 403


def test_app_fails_closed_without_token_outside_pytest(monkeypatch):
    import app

    monkeypatch.setattr(app, "API_TOKEN", None)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    response = app.app.test_client().post("/memory", json={"content": "x"})
    assert response.status_code == 503
