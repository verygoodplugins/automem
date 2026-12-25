from __future__ import annotations

from datetime import timedelta
from typing import Any, Callable, Dict, Optional

from automem.utils.time import _parse_iso_datetime


def _run_elapsed_ms(result: Dict[str, Any]) -> Optional[int]:
    """Return the run's duration when both timestamps describe a valid interval."""
    # The shared parser accepts a trailing "Z" on every supported Python;
    # datetime.fromisoformat only does from 3.11.
    started = _parse_iso_datetime(result.get("started_at"))
    completed = _parse_iso_datetime(result.get("completed_at"))
    if started is None or completed is None:
        return None
    duration = completed - started
    return duration // timedelta(milliseconds=1) if duration >= timedelta(0) else None


def run_consolidation_tick(
    *,
    get_memory_graph_fn: Callable[[], Any],
    build_scheduler_from_graph_fn: Callable[[Any], Any],
    persist_consolidation_run_fn: Callable[[Any, Dict[str, Any]], None],
    decay_importance_threshold: Optional[float],
    emit_event_fn: Callable[[str, Dict[str, Any], Callable[[], str]], None],
    utc_now_fn: Callable[[], str],
    perf_counter_fn: Callable[[], float],
    logger: Any,
) -> None:
    graph = get_memory_graph_fn()
    if graph is None:
        return

    scheduler = build_scheduler_from_graph_fn(graph)
    if scheduler is None:
        return

    try:
        batch_start = perf_counter_fn()
        results = scheduler.run_scheduled_tasks(decay_threshold=decay_importance_threshold)
        batch_seconds = perf_counter_fn() - batch_start
        for result in results:
            persist_consolidation_run_fn(graph, result)

            task_type = result.get("mode", "unknown")
            steps = result.get("steps", {})
            affected_count = 0

            if "decay" in steps:
                affected_count += steps["decay"].get("processed", 0)
            if "creative" in steps:
                affected_count += steps["creative"].get("created", 0)
            if "cluster" in steps:
                affected_count += steps["cluster"].get("meta_memories_created", 0)
            if "forget" in steps:
                # Forgetting reports the affected memories as lists, not counts.
                affected_count += len(steps["forget"].get("archived", []))
                affected_count += len(steps["forget"].get("deleted", []))
            if "identity" in steps:
                affected_count += steps["identity"].get("identities_synthesized", 0)
                affected_count += len(steps["identity"].get("merges_performed", []))

            elapsed_ms = _run_elapsed_ms(result)
            # A batch clock can identify one missing duration only when there was one task.
            if elapsed_ms is None and len(results) == 1 and batch_seconds >= 0:
                elapsed_ms = int(batch_seconds * 1000)
            next_runs = scheduler.get_next_runs()

            emit_event_fn(
                "consolidation.run",
                {
                    "task_type": task_type,
                    "affected_count": affected_count,
                    "elapsed_ms": elapsed_ms,
                    "success": result.get("success", False),
                    "next_scheduled": next_runs.get(task_type, "unknown"),
                    "steps": list(steps.keys()),
                },
                utc_now_fn,
            )
    except Exception:
        logger.exception("Consolidation scheduler tick failed")


def consolidation_worker(
    *,
    state: Any,
    logger: Any,
    consolidation_tick_seconds: int,
    run_consolidation_tick_fn: Callable[[], None],
) -> None:
    """Background loop that triggers consolidation tasks."""
    logger.info("Consolidation scheduler thread started")
    while state.consolidation_stop_event and not state.consolidation_stop_event.wait(
        consolidation_tick_seconds
    ):
        run_consolidation_tick_fn()


def init_consolidation_scheduler(
    *,
    state: Any,
    logger: Any,
    stop_event_cls: Any,
    thread_cls: Any,
    worker_target: Callable[[], None],
    run_consolidation_tick_fn: Callable[[], None],
) -> None:
    """Ensure the background consolidation scheduler is running."""
    if state.consolidation_thread and state.consolidation_thread.is_alive():
        return

    stop_event = stop_event_cls()
    state.consolidation_stop_event = stop_event
    state.consolidation_thread = thread_cls(
        target=worker_target,
        daemon=True,
        name="consolidation-scheduler",
    )
    state.consolidation_thread.start()
    # Skip eager first tick: FalkorDB may still be loading its RDB snapshot at
    # startup and the "Redis is loading the dataset in memory" error poisons
    # the day's decay/creative run. The worker loop will fire its first tick
    # after consolidation_tick_seconds, which is plenty of warm-up time.
    logger.info("Consolidation scheduler initialized")
