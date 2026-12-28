from types import SimpleNamespace
from unittest.mock import Mock

from automem.consolidation.runtime_scheduler import run_consolidation_tick


def collect_events(results, clock=lambda: 0.0):
    scheduler = SimpleNamespace(
        run_scheduled_tasks=lambda **kwargs: results,
        get_next_runs=lambda: {"decay": "tomorrow"},
    )
    events = []
    persisted = []
    run_consolidation_tick(
        get_memory_graph_fn=lambda: object(),
        build_scheduler_from_graph_fn=lambda graph: scheduler,
        persist_consolidation_run_fn=lambda graph, result: persisted.append(result),
        decay_importance_threshold=None,
        emit_event_fn=lambda event, data, now: events.append((event, data)),
        utc_now_fn=lambda: "now",
        perf_counter_fn=clock,
        logger=Mock(),
    )
    assert persisted == results
    return events


def test_scheduled_events_report_each_runs_duration():
    results = [
        {
            "mode": "decay",
            "started_at": "2026-01-01T00:00:00.000000+00:00",
            "completed_at": "2026-01-01T00:00:01.234999+00:00",
            "steps": {"decay": {"processed": 2}},
            "success": True,
        },
        {
            "mode": "creative",
            "started_at": "2026-01-01T01:00:00+01:00",
            "completed_at": "2026-01-01T00:00:03.500000Z",
            "steps": {"creative": {"created": 1}},
            "success": True,
        },
    ]

    events = collect_events(results)

    assert [event for event, _ in events] == ["consolidation.run"] * 2
    assert [data["elapsed_ms"] for _, data in events] == [1234, 3500]
    assert [data["affected_count"] for _, data in events] == [2, 1]
    assert events[0][1]["next_scheduled"] == "tomorrow"


def test_missing_or_invalid_timestamps_do_not_invent_per_task_durations():
    events = collect_events(
        [
            {"mode": "decay", "started_at": "bad", "completed_at": "bad"},
            {"mode": "creative", "started_at": "2026-01-01T00:00:00"},
            {
                "mode": "cluster",
                "started_at": "2026-01-01T00:00:01",
                "completed_at": "2026-01-01T00:00:00",
            },
        ]
    )

    assert [data["elapsed_ms"] for _, data in events] == [None, None, None]


def test_single_run_without_timestamps_uses_elapsed_scheduler_time():
    clock = iter([10.0, 12.5]).__next__

    events = collect_events([{"mode": "decay", "success": False}], clock)

    assert events[0][1]["elapsed_ms"] == 2500
