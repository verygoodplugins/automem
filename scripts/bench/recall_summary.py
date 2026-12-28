"""Report only aggregate numbers and fail on deterministic recall contract violations."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

METRICS = {
    "current": ("Complete current evidence", "%", "pp"),
    "history": ("Complete historical evidence", "%", "pp"),
    "stale": ("Current responses with stale or future evidence", "", ""),
    "foreign": ("Wrong-scope responses", "", ""),
    "duplicates": ("Responses with duplicate IDs", "", ""),
    "bytes": ("Mean HTTP response", " B", " B"),
    "p95_ms": ("In-process p95", " ms", " ms"),
}


def summarize(base: dict | None, candidate: dict, deep: bool) -> tuple[str, bool]:
    count = 70 if deep else 30
    for metrics in (candidate,) if base is None else (base, candidate):
        if metrics["requests"] != count or not all(
            type(metrics[key]) in (int, float) and math.isfinite(metrics[key]) for key in METRICS
        ):
            raise ValueError("Invalid probe result or incomplete fixture coverage")
    passed = (
        candidate["current"] == candidate["history"] == 100
        and candidate["stale"] == candidate["foreign"] == candidate["duplicates"] == 0
    )
    tier = "Lifecycle and graph" if deep else "Lifecycle"
    lines = [
        f"### {tier} · {count} synthetic requests per revision",
        "",
        "| Metric | Base | Proposed merge | Change |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, (title, unit, delta_unit) in METRICS.items():
        if base is None:
            lines.append(f"| {title} | unavailable | {candidate[key]:.2f}{unit} | — |")
            continue
        before, after = base[key], candidate[key]
        lines.append(
            f"| {title} | {before:.2f}{unit} | {after:.2f}{unit} | "
            f"{after - before:+.2f}{delta_unit} |"
        )
    lines += [
        "",
        "**Passed**" if passed else "**Failed** — see the evidence and leakage rows above.",
        "Flask test client with in-memory stores. Size and latency are informational.",
    ]
    return "\n".join(lines) + "\n", passed


def receipt(metrics):
    """Bind the lab submission to an actual clean two-parent merge."""

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    if git("status", "--porcelain"):
        raise ValueError("Use a clean lab checkout")
    base, head = git("show", "-s", "--format=%P", "HEAD").split()
    if base != os.environ["BASE_SHA"]:
        raise ValueError("The benchmark base must be the first parent")
    if metrics["base"] is None or metrics["candidate"]["requests"] != 70:
        raise ValueError("A lab receipt requires paired deep measurements")
    return dict(number=int(os.environ["RECALL_PR"]), base=base, head=head, metrics=metrics)


if __name__ == "__main__":
    baseline = None if sys.argv[1] == "-" else json.loads(Path(sys.argv[1]).read_text())
    proposed = json.loads(Path(sys.argv[2]).read_text())
    report, success = summarize(baseline, proposed, sys.argv[3] == "1")
    print(report)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write(report)
    metrics = {"base": baseline, "candidate": proposed}
    if os.getenv("GITHUB_ACTIONS") == "true":
        print("::notice title=synthetic-recall-v1::" + json.dumps(metrics, allow_nan=False))
    if os.getenv("RECALL_RECEIPT"):
        payload = json.dumps(receipt(metrics), allow_nan=False)
        with open(os.environ["RECALL_RECEIPT"], "x", encoding="utf-8") as output:
            output.write(payload + "\n")
    sys.exit(0 if success else 1)
