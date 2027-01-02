# Health Monitoring Guide

AutoMem includes a built-in health monitoring system that watches for data inconsistencies and optionally triggers automatic recovery.

For the current command catalog and safety notes for `health_monitor.py` and
`recover_from_qdrant.py`, see [scripts/README.md](../scripts/README.md).

## Quick Start

### Alert-Only Mode (Recommended)

```bash
# Run health checks every 5 minutes (alert only, no auto-recovery)
python scripts/health_monitor.py --interval 300
```

This will:
- ✅ Monitor FalkorDB, Qdrant, and API health
- ✅ Check memory count consistency
- ✅ Log warnings if drift detected
- ✅ Send alerts via webhook (if configured)
- ❌ **NOT** automatically trigger recovery (safe!)

### With Webhook Alerts

```bash
# Send alerts to Slack/Discord/etc
python scripts/health_monitor.py \
  --interval 300 \
  --webhook https://hooks.slack.com/services/YOUR/WEBHOOK/URL
```

---

## Safety Features

### Default: Alert Only

**By design, auto-recovery is DISABLED by default.** This prevents unexpected system changes without human oversight.

When drift is detected, the monitor will:
1. Log a warning with drift percentage
2. Send webhook alert (if configured)
3. Provide recovery command to run manually
4. **NOT** automatically trigger recovery

### Opt-In Auto-Recovery

To enable auto-recovery (use with caution):

```bash
python scripts/health_monitor.py \
  --auto-recover \
  --interval 300 \
  --webhook https://your-webhook-url
```

**10-second safety delay**: When starting with `--auto-recover`, you have 10 seconds to cancel (Ctrl+C) before it activates.

---

## Thresholds

### Warning Threshold (5% default)

Minor drift - sends warning alert but **does not trigger recovery**.

**Example**: FalkorDB has 610 memories, Qdrant has 636 (4.1% drift)
- Status: Warning
- Action: Alert sent
- Recovery: No

### Critical Threshold (50% default)

Major data loss - triggers recovery process (if enabled).

**Example**: FalkorDB has 200 memories, Qdrant has 636 (68.6% drift)
- Status: Critical
- Action: Alert sent; with `--auto-recover`, missing graph memories are salvaged only if FalkorDB has fewer memories than Qdrant. A Qdrant deficit requires manual vector repair.
- Recovery: Yes (if enabled)

### Customize Thresholds

```bash
python scripts/health_monitor.py \
  --drift-threshold 10 \
  --critical-threshold 30 \
  --interval 300
```

Or via environment:

```bash
export HEALTH_MONITOR_DRIFT_THRESHOLD=10
export HEALTH_MONITOR_CRITICAL_THRESHOLD=30
python scripts/health_monitor.py --interval 300
```

---

## Alert Channels

### Webhook (Slack, Discord, etc.)

```bash
# Slack
python scripts/health_monitor.py \
  --webhook https://hooks.slack.com/services/T00/B00/XXXX

# Discord
python scripts/health_monitor.py \
  --webhook https://discord.com/api/webhooks/XXXX/YYYY
```

**Webhook Payload**:
```json
{
  "level": "critical",
  "title": "Data Loss Detected - Manual Recovery Required",
  "message": "Major data loss detected. Drift: 68.6%",
  "details": {
    "drift_percent": 68.6,
    "auto_recover_enabled": false,
    "recovery_command": "python scripts/recover_from_qdrant.py"
  },
  "timestamp": "2025-10-05T12:00:00Z",
  "system": "AutoMem Health Monitor"
}
```

### Email (Coming Soon)

Email alerts are planned but not yet implemented. Use webhooks for now.

---

## Usage Examples

### One-Time Health Check

```bash
# Quick check without continuous monitoring
python scripts/health_monitor.py --once
```

**Output**:
```json
{
  "timestamp": "2025-10-05T12:00:00Z",
  "falkordb": {
    "status": "healthy",
    "memory_count": 636
  },
  "qdrant": {
    "status": "healthy",
    "points_count": 636
  },
  "api": {
    "status": "healthy"
  },
  "consistency": {
    "status": "consistent",
    "drift_percent": 0.0
  }
}
```

### Continuous Monitoring (Production)

```bash
# Run as background service with systemd
sudo tee /etc/systemd/system/automem-health.service << EOF
[Unit]
Description=AutoMem Health Monitor
After=network.target

[Service]
Type=simple
User=automem
WorkingDirectory=/opt/automem
Environment="PATH=/opt/automem/venv/bin:/usr/bin"
ExecStart=/opt/automem/venv/bin/python scripts/health_monitor.py --interval 300 --webhook https://your-webhook
Restart=always
RestartSec=60

[Install]
WantedBy=multi-tier.target
EOF

sudo systemctl enable automem-health
sudo systemctl start automem-health
```

### Docker Compose

Add to `docker-compose.yml`:

```yaml
services:
  health-monitor:
    build: .
    command: python scripts/health_monitor.py --interval 300
    environment:
      - FALKORDB_HOST=falkordb
      - QDRANT_URL=http://qdrant:6333
      - AUTOMEM_API_URL=http://flask-api:8001
      - HEALTH_MONITOR_WEBHOOK=${WEBHOOK_URL}
    depends_on:
      - falkordb
      - qdrant
      - flask-api
    restart: unless-stopped
```

### Railway Deployment

Deploy as separate service:

1. Create new service: "Health Monitor"
2. Use same repo, different start command
3. Set environment variables:
   ```bash
   FALKORDB_HOST=${{FalkorDB.RAILWAY_PRIVATE_DOMAIN}}
   QDRANT_URL=${{Qdrant.QDRANT_URL}}
   AUTOMEM_API_URL=${{AutoMemAPI.RAILWAY_PUBLIC_DOMAIN}}
   HEALTH_MONITOR_WEBHOOK=https://your-webhook
   ```
4. Start command: `python scripts/health_monitor.py --interval 300`

---

## What Gets Monitored

### FalkorDB Health

- ✅ Connection status
- ✅ Memory count (via `MATCH (m:Memory) RETURN count(m)`)
- ✅ Response time
- ❌ Graph integrity (coming soon)

### Qdrant Health

- ✅ Connection status
- ✅ Points count
- ✅ Collection status
- ❌ Vector quality (coming soon)

### API Health

- ✅ HTTP status (via `/health` endpoint)
- ✅ Response time
- ✅ FalkorDB/Qdrant connection status from API

Threshold precedence is **explicit CLI flag > environment variable > default**.
`--drift-threshold 0` and `--critical-threshold 0` are accepted.

### Consistency Check

- ✅ Memory count drift between FalkorDB and Qdrant
- ✅ Drift percentage calculation
- ✅ Severity classification (ok/warning/critical)
- ❌ Content checksum validation (coming soon)

---

## Recovery Behavior

### Alert-Only Mode (Default)

When critical drift detected:

1. **Log warning**:
   ```
   ⚠️  CRITICAL: FalkorDB has 68.6% drift from Qdrant
   🚨 AUTO-RECOVERY DISABLED - Please run recovery manually:
      python scripts/recover_from_qdrant.py
   ```

2. **Send webhook alert**:
   - Level: `critical`
   - Title: "Data Loss Detected - Manual Recovery Required"
   - Includes recovery command

3. **No automatic action** - human decides when to recover

### Auto-Recovery Mode (Opt-In)

When critical drift is detected and FalkorDB has fewer memories than Qdrant:

1. **Send "recovery starting" alert**
2. **Execute** the adjacent `recover_from_qdrant.py` script to insert missing Memory nodes without deleting or overwriting existing graph data.
3. **Monitor recovery progress**
4. **Send completion/failure alert**

Qdrant payloads contain no graph edges or Entity nodes. Salvage preserves surviving
relationships but cannot restore lost ones. Re-enrichment can recreate some derived
relationships; a FalkorDB backup is needed for the original graph. Prefer
`python scripts/restore_from_backup.py --dry-run --falkordb-only` when a graph
backup is available. Auto-recovery does not select or apply backups automatically.

The source is fully fetched and validated before graph writes. An empty/invalid
source or any failed write returns a nonzero exit code, reported as recovery
failure. If Qdrant has fewer memories, the monitor alerts for manual vector repair
and does not run graph recovery. Memory counts alone do not prove data integrity.

**Example Alert Flow**:
```
1. 🚨 CRITICAL: Data Loss Detected
   → Webhook: "Data Loss Detected"

2. 🔧 AUTO-RECOVERY ENABLED: Starting recovery
   → Webhook: "Auto-Recovery Triggered"

3. ✅ Recovery completed successfully
   → Webhook: "Auto-Recovery Completed - 636 memories restored"
```

---

## Troubleshooting

### Monitor Won't Start

**Error**: `Cannot connect to FalkorDB`

**Fix**: Check environment variables:
```bash
echo $FALKORDB_HOST
echo $FALKORDB_PORT
echo $FALKORDB_PASSWORD
```

### No Alerts Received

**Check webhook URL**:
```bash
curl -X POST https://your-webhook-url \
  -H "Content-Type: application/json" \
  -d '{"text":"Test alert from AutoMem"}'
```

### False Positive Alerts

Drift can occur normally due to:
- In-flight writes (memory being stored)
- Consolidation in progress
- Network delays

**Solution**: Increase drift threshold:
```bash
python scripts/health_monitor.py --drift-threshold 10  # More lenient
```

### Recovery Not Triggering

Auto-recovery only triggers when:
1. `--auto-recover` flag is set
2. Drift exceeds critical threshold (default: 50%)
3. Both stores are healthy and FalkorDB has fewer memories than Qdrant

**Check**: Run one-time check to see current drift:
```bash
python scripts/health_monitor.py --once | grep drift_percent
```

---

## Best Practices

### Production Recommendations

1. **Start with alert-only mode** - monitor for a week before enabling auto-recovery
2. **Set up webhook alerts** - know immediately when issues occur
3. **Run as systemd service** - restart automatically if it crashes
4. **Monitor the monitor** - use systemd status checks
5. **Test recovery manually** - verify it works before enabling auto-recovery

### When to Enable Auto-Recovery

✅ **Good use cases**:
- Stable production environment
- Tested recovery process multiple times
- 24/7 webhook monitoring
- Clear runbooks for failures

❌ **Bad use cases**:
- Development/staging environments
- Untested recovery process
- No alerting configured
- Unclear root cause of drift

### Alert Fatigue Prevention

- Set appropriate thresholds (too sensitive = noise)
- Use different channels for warnings vs critical
- Implement rate limiting (built-in: won't spam)
- Review and adjust thresholds based on experience

---

## See Also

- [Recovery Script Documentation](../scripts/recover_from_qdrant.py)
- [Environment Variables](./ENVIRONMENT_VARIABLES.md)
- [Railway Deployment](./RAILWAY_DEPLOYMENT.md)
- [Post-Deploy Checklist](./RAILWAY_DEPLOYMENT.md#post-deploy-checklist)

## Diagnosing slow recall

The API adds numeric timings to the structured `recall_complete` log record.
The new fields contain no query text, memory IDs or exception details.
Start with `phase_ms`. Its values partition the reported server latency
(up to rounding), ending before event delivery, access tracking, JSON encoding
and network transfer.

| Phase | Work included |
| --- | --- |
| setup | Request parsing, stores and query preparation |
| load | Waiting for candidate retrieval across all batches |
| rank | Ordered per-query work including original text, filtering, scoring and local ranking |
| merge | Deduplication, sorting and priority selection across queries |
| expand, select | Graph and entity expansion, then state, score and scope filters |
| relations, summaries | Loading and filtering final relationships, then filling summaries |
| enrich, identity, response | Inline enrichment, entity lookup and response assembly |

Use `work` to investigate an expensive phase. Each measured operation reports
its call count, cumulative milliseconds and longest call as `_count`, `_ms`
and `_max_ms`. Missing operations have no samples. These measurements can
overlap or nest, so adding them double-counts elapsed time.

- `worker_wait` runs from submission to worker start. `busy_batches` counts
  batches run serially because another request held the pool.
  `candidate` covers an entire candidate load. `prefetch_wait` measures
  dispatch of a speculative metadata scan for one query.
- `query_embedding` times the query embedding helper, including provider setup,
  network calls, retries and any fallback. Supplied vectors bypass this timer.
  `qdrant_search` times the vector search client call, including transfer and
  payload decoding. Failed calls count toward the time and increment
  `qdrant_search_errors`. Tag-only scrolling is separate.
  Compare each `_max_ms` with `max_vector_ms`, which also covers filter
  preparation and result conversion. These measurements include any extra
  search for scope fallback, timed separately as `fallback_vector`. The two
  maxima can come from different calls. Do not add them to estimate latency.
- `keyword`, `metadata_scan`, `metadata_refresh`, `original_text` and
  `original_scan` distinguish graph work. Original scans are a subset of
  original-text search. Check `metadata_errors` and its subset
  `metadata_timeouts` even on HTTP 200. Timeout classification uses the
  exception type or a timeout message from the driver.
- `score` measures each pass over the candidate set. `state`, `dedupe` and
  `priority` include their work across calls.
- `keyword_relations`, `metadata_relations` and `final_relations` show where
  relationship reads occur. The top-level `jit_count` counts results updated
  during inline enrichment.

### Interpreting batched reads

- `state_count` counts filtering passes. `state_read_count` counts actual
  graph requests, including follow-up hops for replacement chains. A batched
  check inspects successor edges in the same read and skips empty hops.
- `final_relations_count` counts reads after selection. A successful batch
  can return edges for several results. On a batch failure,
  `final_relations_errors` increases and individual reads are retried.
- The summaries phase also reads enrichment flags. `enrichment_skipped`
  counts memories already processed in the graph. Missing or unavailable
  flags leave the usual per-memory check in place before writing.
