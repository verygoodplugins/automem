"""Publish only aggregate synthetic evidence from CI or a reviewed operator receipt."""

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

if __package__:
    from .recall_summary import METRICS, summarize
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from recall_summary import METRICS, summarize

REPO = "verygoodplugins/automem"


def require(condition):
    if not condition:
        raise ValueError("Invalid or incomplete synthetic report")


def api(path, body=None):
    cmd = ["gh", "api", f"repos/{REPO}/{path}"]
    if body is not None:
        cmd.extend(["--method", "POST", "--input", "-"])
    return json.loads(
        subprocess.check_output(
            cmd, text=True, input=json.dumps(body) if body is not None else None, timeout=30
        )
    )


def table(metrics):
    require(set(metrics) == {"base", "candidate"})
    proposed = metrics["candidate"]
    count = proposed["requests"]
    require(type(count) is int and count in (30, 70))
    for row in (proposed, metrics["base"]):
        if row is None:
            continue
        require(set(row) == set(METRICS) | {"requests"})
        require(
            all(
                type(v) in (float, int) and 0 <= v <= 1e9 and math.isfinite(v) for v in row.values()
            )
        )
        require(row["current"] <= 100 and row["history"] <= 100)
        require(
            all(
                type(row[k]) is int and row[k] <= count
                for k in ("stale", "foreign", "duplicates", "requests")
            )
        )
    report, passed = summarize(metrics["base"], proposed, count == 70)
    # The check can enforce absolute thresholds even if the baseline was unavailable.
    return report.split("\n**")[0], passed and metrics["base"] is not None


def hosted(run):
    require(
        run["event"] == "pull_request" and run["path"] == ".github/workflows/synthetic-recall.yml"
    )
    require(run["head_repository"]["full_name"] == REPO)
    if len(run["pull_requests"]) != 1 or run["conclusion"] == "cancelled":
        return None
    pr = run["pull_requests"][0]
    require(run["head_sha"] == pr["head"]["sha"])
    attempt = f'{run["id"]}/attempts/{run["run_attempt"]}'
    info = api(f"actions/runs/{attempt}/jobs")
    jobs = [job for job in info["jobs"] if job["name"] == "compare"]
    require(len(jobs) == 1)
    job = jobs[0]
    notes = api(f'check-runs/{job["id"]}/annotations?per_page=100')
    payloads = [n["message"] for n in notes if n.get("title") == "synthetic-recall-v1"]
    metrics = json.loads(payloads[0]) if len(payloads) == 1 else None
    ok = job["conclusion"] == run["conclusion"] == "success"
    return pr["number"], pr["base"]["sha"], pr["head"]["sha"], metrics, ok, attempt


def operator(raw):
    obj = json.loads(raw)
    require(set(obj) == {"number", "base", "head", "metrics"})
    require(obj["metrics"]["base"] is not None and obj["metrics"]["candidate"]["requests"] == 70)
    return obj["number"], obj["base"], obj["head"], obj["metrics"], True, None


def publish(record, reporter_id):
    if record is None:
        return
    number, base, head, metrics, ok, attempt = record
    require(type(number) is int and number > 0)
    require(all(re.fullmatch("[0-9a-f]{40}", sha) for sha in (base, head)))
    source = "Hosted CI" if attempt else "Operator-submitted lab result"
    details, passed = table(metrics) if metrics is not None else ("Metrics unavailable.", False)
    if not ok:
        verdict = "FAIL"
    elif metrics is None or metrics["base"] is None:
        verdict = "INCOMPLETE"
    else:
        verdict = "PASS" if passed else "FAIL"
    run = attempt or reporter_id
    body = (
        f"### Synthetic recall · {verdict}\n\n"
        f"[{source} run](https://github.com/{REPO}/actions/runs/{run}) · "
        f"base `{base[:12]}` · PR `{head[:12]}`\n\n{details}\n"
        "This checks synthetic retrieval only. Judged LoCoMo and merge approval remain separate."
    )
    pr = api(f"pulls/{number}")
    if (
        pr["state"] != "open"
        or pr["head"]["sha"] != head
        or pr["head"]["repo"]["full_name"] != REPO
        or pr["base"]["ref"] != "develop"
        or api("git/ref/heads/develop")["object"]["sha"] != base
    ):
        print("Skipping a closed, foreign or outdated comparison.")
        return
    api(f"issues/{number}/comments", {"body": body})
    if verdict != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    if os.environ["GITHUB_EVENT_NAME"] == "workflow_run":
        record = hosted(event["workflow_run"])
    else:
        require(os.environ["GITHUB_EVENT_NAME"] == "workflow_dispatch")
        record = operator(event["inputs"]["receipt"])
    publish(record, os.environ["GITHUB_RUN_ID"])
