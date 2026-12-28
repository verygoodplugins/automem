import json
from unittest.mock import Mock, call

import pytest

from scripts.bench import recall_report as report
from scripts.bench import recall_summary

CLEAN = dict(
    current=100, history=100, stale=0, foreign=0, duplicates=0, bytes=124.5, p95_ms=1.2, requests=70
)
BASE = "a" * 40
HEAD = "b" * 40


def receipt(**changes):
    return json.dumps(
        dict(
            number=282,
            base=BASE,
            head=HEAD,
            metrics=dict(base=CLEAN, candidate=dict(CLEAN, **changes)),
        )
    )


def install(monkeypatch, head=HEAD, base=BASE):
    api = Mock(
        side_effect=[
            dict(
                state="open",
                head=dict(sha=head, repo=dict(full_name=report.REPO)),
                base=dict(ref="develop"),
            ),
            dict(object=dict(sha=base)),
            {},
        ]
    )
    monkeypatch.setattr(report, "api", api)
    return api


def test_operator_binds_clean_merge(monkeypatch):
    monkeypatch.setenv("BASE_SHA", BASE)
    monkeypatch.setenv("RECALL_PR", "282")
    monkeypatch.setattr(
        recall_summary.subprocess,
        "check_output",
        Mock(side_effect=["", BASE + " " + HEAD, "dirty", "", HEAD + " " + BASE]),
    )
    metrics = dict(base=CLEAN, candidate=CLEAN)
    assert recall_summary.receipt(metrics) == json.loads(receipt())
    for _ in range(2):
        with pytest.raises(ValueError):
            recall_summary.receipt(metrics)


def test_paired_results(monkeypatch):
    api = install(monkeypatch)
    report.publish(report.operator(receipt()), "45")
    url, payload = api.call_args.args
    assert url == "issues/282/comments"
    assert "PASS" in payload["body"] and "70 synthetic" in payload["body"]
    api = install(monkeypatch)
    with pytest.raises(SystemExit):
        report.publish(report.operator(receipt(stale=1)), "46")
    assert "FAIL" in api.call_args.args[1]["body"]


@pytest.mark.parametrize(
    "changes",
    [
        {"current": "@someone"},
        {"history": 101},
        {"p95_ms": float("inf")},
        {"foreign": True},
        {"extra": "spoof"},
        {"requests": 30},
    ],
)
def test_bad_input_never_posts(monkeypatch, changes):
    api = install(monkeypatch)
    with pytest.raises(ValueError):
        report.publish(report.operator(receipt(**changes)), "12")
    api.assert_not_called()


@pytest.mark.parametrize("head,base", [(HEAD, HEAD), (BASE, BASE)])
def test_stale_pair_never_posts(monkeypatch, head, base):
    api = install(monkeypatch, head, base)
    report.publish(report.operator(receipt()), "12")
    assert all(len(c.args) == 1 for c in api.call_args_list)


def test_hosted_run_reads_exact_attempt(monkeypatch):
    event = dict(
        id=45,
        run_attempt=2,
        event="pull_request",
        conclusion="success",
        head_repository=dict(full_name=report.REPO),
        head_sha=HEAD,
        path=".github/workflows/synthetic-recall.yml",
        pull_requests=[dict(number=282, base=dict(sha=BASE), head=dict(sha=HEAD))],
    )
    note = dict(title="synthetic-recall-v1", message=json.dumps(dict(base=CLEAN, candidate=CLEAN)))
    job = dict(jobs=[dict(name="compare", id=33, conclusion="success")])
    api = Mock(side_effect=[job, [note], job, [note, note]])
    monkeypatch.setattr(report, "api", api)
    assert report.hosted(event)[3]["candidate"] == CLEAN
    assert api.call_args_list == [
        call("actions/runs/45/attempts/2/jobs"),
        call("check-runs/33/annotations?per_page=100"),
    ]
    ambiguous = report.hosted(event)
    assert report.hosted(dict(event, pull_requests=[])) is None
    assert report.hosted(dict(event, conclusion="cancelled")) is None
    api = install(monkeypatch)
    with pytest.raises(SystemExit):
        report.publish(ambiguous, "34")
    assert "INCOMPLETE" in api.call_args.args[1]["body"]
