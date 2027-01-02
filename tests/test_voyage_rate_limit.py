"""Voyage rate-limit handling: Retry-After, shared cooldown, and wait budgets.

All timing goes through a fake clock and sleep; no real network or sleeping.
"""

from __future__ import annotations

import logging
from queue import Queue
from typing import List, Optional
from unittest.mock import patch

import httpx
import pytest

from automem.embedding.runtime_pipeline import process_embedding_batch
from automem.embedding.voyage import (
    VoyageEmbeddingProvider,
    VoyageRateLimiter,
    VoyageRateLimitError,
    parse_retry_after,
)
from automem.service_state import ServiceState

DIM = 1024
# 2026-01-01T00:00:00Z
WALL_NOW = 1767225600.0


class FakeClock:
    """Monotonic clock whose sleep advances time and records each call."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: List[float] = []

    def monotonic(self) -> float:
        return self.now

    def wall(self) -> float:
        return WALL_NOW + (self.now - 1000.0)

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_limiter(clock: FakeClock, rpm: float = 0.0, jitter: float = 0.0) -> VoyageRateLimiter:
    return VoyageRateLimiter(
        rpm,
        clock=clock.monotonic,
        wall_clock=clock.wall,
        sleep=clock.sleep,
        rng=lambda: jitter,
    )


def reply(status: int = 200, retry_after: Optional[str] = None) -> httpx.Response:
    return httpx.Response(
        status,
        headers={} if retry_after is None else {"Retry-After": retry_after},
        json={"data": [{"embedding": [0.1] * DIM}]},
        request=httpx.Request("POST", "https://api.voyageai.com/v1/embeddings"),
    )


def make_provider(limiter: VoyageRateLimiter, responses: List[httpx.Response], **kwargs):
    with patch("automem.embedding.voyage.httpx.Client") as client_cls:
        client = client_cls.return_value
        client.post.side_effect = responses
        provider = VoyageEmbeddingProvider(
            api_key="voyage-test-key", dimension=DIM, rate_limiter=limiter, **kwargs
        )
    return provider, client


# ---------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("7", 7.0),
        (" 2.5 ", 2.5),
        ("0", 0.0),
        ("Thu, 01 Jan 2026 00:00:30 GMT", 30.0),
        ("Wed, 31 Dec 2025 23:59:00 GMT", 0.0),  # past date clamps to 0
        (None, None),
        ("", None),
        ("soon", None),
        ("-3", None),
        ("nan", None),
        ("inf", None),
    ],
)
def test_parse_retry_after(header, expected):
    assert parse_retry_after(header, now=WALL_NOW) == expected


# ---------------------------------------------------------------- provider


@pytest.mark.parametrize(
    ("header", "wait"),
    [("4", 4.0), ("Thu, 01 Jan 2026 00:00:06 GMT", 6.0)],
    ids=["seconds", "http_date"],
)
def test_429_honors_retry_after(header, wait):
    clock = FakeClock()
    provider, client = make_provider(make_limiter(clock), [reply(429, header), reply()])

    assert len(provider.generate_embeddings_batch(["hello"])[0]) == DIM
    assert client.post.call_count == 2
    assert clock.sleeps == [wait]


@pytest.mark.parametrize(
    ("status", "retry_after"), [(429, None), (503, None), (503, "garbage"), (503, "0")]
)
def test_missing_or_invalid_retry_after_uses_exponential_backoff(status, retry_after):
    clock = FakeClock()
    failure = reply(status, retry_after)
    provider, client = make_provider(make_limiter(clock), [failure, failure, reply()])

    assert len(provider.generate_embedding("hello")) == DIM
    # No jitter gives the lower bound: half of 1s, then half of 2s.
    assert clock.sleeps == [0.5, 1.0]
    assert client.post.call_count == 3


def test_backoff_jitter_stays_within_step():
    clock = FakeClock()
    provider, _ = make_provider(make_limiter(clock, jitter=0.999), [reply(500), reply()])

    provider.generate_embedding("hello")
    assert 0.5 < clock.sleeps[0] < 1.0


def test_slow_request_time_does_not_use_up_wait_budget():
    clock = FakeClock()
    replies = iter([httpx.ReadTimeout("slow"), reply(503), reply()])
    provider, client = make_provider(make_limiter(clock), [])

    def slow_post(*_args, **_kwargs):
        clock.now += 25.0  # every request takes longer than the 3s single-text budget
        result = next(replies)
        if isinstance(result, Exception):
            raise result
        return result

    client.post.side_effect = slow_post

    assert len(provider.generate_embedding("hello")) == DIM
    assert client.post.call_count == 3
    # The network error has no backoff; the 503 is the second attempt, so it backs off once.
    assert clock.sleeps == [1.0]


def test_total_wait_budget_bounds_repeated_backoff():
    clock = FakeClock()
    provider, client = make_provider(
        make_limiter(clock),
        [reply(503, "2")] * 5 + [reply()],
        max_retries=5,
        max_retry_wait=5.0,
    )

    with pytest.raises(VoyageRateLimitError):
        provider.generate_embeddings_batch(["hello"])

    assert sum(clock.sleeps) <= 5.0
    assert client.post.call_count == 3
    # The background worker asks for the backoff that this call gave up on.
    assert provider.retry_after() == pytest.approx(2.0)


def test_non_retryable_status_is_raised_immediately():
    clock = FakeClock()
    provider, client = make_provider(make_limiter(clock), [reply(400), reply()])

    with pytest.raises(httpx.HTTPStatusError):
        provider.generate_embedding("hello")
    assert client.post.call_count == 1
    assert clock.sleeps == []


def test_retries_exhausted_raises_last_status_error():
    clock = FakeClock()
    provider, client = make_provider(
        make_limiter(clock),
        [reply(429, "1")] * 2,
        max_retries=1,
    )

    with pytest.raises(httpx.HTTPStatusError):
        provider.generate_embedding("hello")
    assert client.post.call_count == 2
    # The final 429 still holds other callers back.
    assert provider.retry_after() == pytest.approx(1.0)


# ---------------------------------------------------------------- sharing


def test_cooldown_from_one_provider_delays_another():
    clock = FakeClock()
    limiter = make_limiter(clock)
    # The first caller's 429 records the cooldown; its budget stops it before it retries.
    first, _ = make_provider(limiter, [reply(429, "8"), reply()], max_retry_wait=0.0)
    second, second_client = make_provider(limiter, [reply()])

    with pytest.raises(VoyageRateLimitError):
        first.generate_embeddings_batch(["a"])
    second.generate_embeddings_batch(["b"])
    assert clock.sleeps == [8.0]
    assert second_client.post.call_count == 1


def test_default_budgets_let_batch_wait_out_capped_cooldown():
    clock = FakeClock()
    limiter = make_limiter(clock)
    provider, client = make_provider(limiter, [reply(429, "120"), reply()])

    # Retry-After is capped at 30s, which fits the default batch budget.
    assert len(provider.generate_embeddings_batch(["hello"])[0]) == DIM
    assert clock.sleeps == [30.0]

    # A 30s cooldown outlasts the single-text budget, so single-text calls fail without a request.
    limiter.note_rate_limited(30.0)
    with pytest.raises(VoyageRateLimitError):
        provider.generate_embedding("a")
    with pytest.raises(VoyageRateLimitError):
        provider.generate_query_embedding("q")
    assert clock.sleeps == [30.0]
    assert client.post.call_count == 2


def test_requests_per_minute_paces_calls():
    clock = FakeClock()
    limiter = make_limiter(clock, rpm=30)  # one request every 2 seconds

    for _ in range(3):
        limiter.acquire(deadline=clock.monotonic() + 100.0)

    assert clock.sleeps == [2.0, 2.0]
    with pytest.raises(VoyageRateLimitError):
        limiter.acquire(deadline=clock.monotonic() + 1.0)


def test_cooldown_wait_adds_bounded_jitter():
    clock = FakeClock()
    limiter = make_limiter(clock, jitter=0.5)
    limiter.note_rate_limited(2.0)

    limiter.acquire(deadline=clock.monotonic() + 10.0)
    # The 2s cooldown plus some jitter, never more than a second.
    assert len(clock.sleeps) == 1
    assert 2.0 < clock.sleeps[0] <= 3.0


# ---------------------------------------------------------------- background worker


def test_background_worker_waits_out_provider_cooldown():
    clock = FakeClock()
    limiter = make_limiter(clock)
    limiter.note_rate_limited(30.0)
    state = ServiceState()
    state.embedding_provider, _ = make_provider(limiter, [])
    state.embedding_queue = Queue()
    state.embedding_queue.put(("a", "alpha"))
    vectors = iter([[None], [[0.1]]])  # the batch helper reports a failed text as None
    stored: List[str] = []

    process_embedding_batch(
        state=state,
        batch=[state.embedding_queue.get()],
        logger=logging.getLogger(__name__),
        generate_real_embeddings_batch_fn=lambda _: next(vectors),
        store_embedding_in_qdrant_fn=lambda memory_id, *_: stored.append(memory_id),
        retry_backoff_seconds=1.0,
        sleep_fn=clock.sleep,
    )

    assert clock.sleeps == [30.0]
    assert stored == ["a"]
