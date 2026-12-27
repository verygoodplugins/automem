import pytest

from scripts.bench.recall_summary import summarize

CLEAN = dict(
    current=100, history=100, stale=0, foreign=0, duplicates=0, bytes=123, p95_ms=1, requests=70
)


@pytest.mark.parametrize("key", ["current", "history", "stale", "foreign", "duplicates"])
def test_correctness_is_required_even_on_an_already_broken_base(key):
    broken = dict(CLEAN, **{key: 1})
    assert not summarize(broken, broken, True)[1]
    assert summarize(broken, CLEAN, True)[1]


def test_latency_and_bytes_are_advisory():
    report, passed = summarize(CLEAN, dict(CLEAN, bytes=523, p95_ms=20), True)
    assert passed and "+400.00 B" in report and "+19.00 ms" in report


def test_incomplete_or_invalid_observations_fail_closed():
    with pytest.raises(ValueError):
        summarize(CLEAN, dict(CLEAN, requests=30), True)
    with pytest.raises(ValueError):
        summarize(CLEAN, dict(CLEAN, p95_ms=float("nan")), True)


def test_unavailable_base_preserves_absolute_gate():
    report, passed = summarize(None, CLEAN, True)
    assert passed and "unavailable" in report
    assert not summarize(None, dict(CLEAN, stale=1), True)[1]
