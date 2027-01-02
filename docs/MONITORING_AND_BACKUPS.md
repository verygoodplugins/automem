# AutoMem Monitoring & Backups

Complete guide to setting up automated health monitoring and backups for AutoMem on Railway.

For the current script inventory, safety classification, and exact CLI usage,
see the [scripts catalog](../scripts/README.md).

## Overview

AutoMem includes three layers of data protection:

1. **Persistent Volumes** - Railway volumes for FalkorDB data
2. **Dual Storage** - Data stored in both FalkorDB (graph) and Qdrant (vectors)
3. **Automated Backups** - Scheduled exports to compressed JSON + optional S3 upload

```mermaid
flowchart TB
    subgraph layer1 [Layer 1: Persistent Volumes]
        RailwayVol[Railway Volume Snapshots<br/>Automatic every 24h<br/>One-click restore]
    end

    subgraph layer2 [Layer 2: Dual Storage]
        FalkorDB[(FalkorDB<br/>Graph Database<br/>Canonical record)]
        Qdrant[(Qdrant<br/>Vector Database<br/>Semantic search)]

        FalkorDB <-->|Redundancy| Qdrant
    end

    subgraph layer3 [Layer 3: Automated Backups]
        Script[Backup Scripts<br/>Compressed JSON]
        Local[Local Backups<br/>./backups/]
        S3[S3 Cloud Storage<br/>Cross-region]
        GitHub[GitHub Actions<br/>Free tier]

        Script --> Local
        Script --> S3
        GitHub --> Script
    end

    layer1 --> layer2
    layer2 --> layer3

    Recovery[Recovery Options]

    RailwayVol -.->|Quick restore| Recovery
    Qdrant -.->|Rebuild FalkorDB| Recovery
    Local -.->|Full restore| Recovery
    S3 -.->|Disaster recovery| Recovery
```

---

## Health Monitoring

The `health_monitor.py` script continuously monitors system health and can automatically trigger recovery.

### Quick Start

**Option 1: Deploy as Railway Service (Recommended)**

Create a new Railway service for continuous monitoring:

```bash
# In Railway dashboard
1. Create new service from GitHub repo
2. Set Dockerfile path: `scripts/Dockerfile.health-monitor` (included in this repository)
3. Configure environment variables (same as main service)
4. Deploy
```

**Option 2: Run as Cron Job**

```bash
# One-time health check (safe)
railway run --service automem python scripts/health_monitor.py --once

# Alert-only monitoring (no auto-recovery)
railway run --service automem python scripts/health_monitor.py --interval 300

# With Slack webhook alerts
railway run --service automem python scripts/health_monitor.py \
  --interval 300 \
  --webhook https://hooks.slack.com/services/YOUR/WEBHOOK/URL
```

### Configuration

Set these environment variables on your monitoring service:

```bash
# Required (same as main service)
FALKORDB_HOST=falkordb.railway.internal
FALKORDB_PORT=6379
FALKORDB_PASSWORD=<your-password>
QDRANT_URL=<your-qdrant-url>
QDRANT_API_KEY=<your-qdrant-key>
AUTOMEM_API_URL=https://your-automem-deployment.up.railway.app

# Optional monitoring settings
HEALTH_MONITOR_DRIFT_THRESHOLD=5          # Warning at 5% drift
HEALTH_MONITOR_CRITICAL_THRESHOLD=50      # Critical at 50% drift
HEALTH_MONITOR_WEBHOOK=<slack-webhook>    # Alert webhook
```

### Auto-Recovery (Use with Caution!)

Enable automatic recovery when data loss is detected:

```bash
python scripts/health_monitor.py \
  --auto-recover \
  --interval 300 \
  --critical-threshold 50
```

**⚠️ Warning**: Auto-recovery will automatically run the recovery script when critical drift is detected. Only enable this if you trust the system to self-heal.

---

## Automated Backups

### Railway Volume Backups (Built-in) ✅

**Already configured!** If you're using Railway, your FalkorDB service has automatic volume backups enabled.

**Features:**

- ✅ Automatic snapshots (default: every 24 hours)
- ✅ One-click restore from Railway dashboard
- ✅ Included with Railway Pro (no extra cost)
- ✅ Instant volume snapshots

**Access backups:**

1. Railway Dashboard → `falkordb` service
2. Click "Backups" tab
3. View backup history and schedule
4. Click "Restore" to recover from any snapshot

**Limitations:**

- Only backs up FalkorDB (not Qdrant)
- Platform-locked (can't export/download)
- Use for quick recovery; combine with script backups for full protection

---

### Script-Based Backups

For portable backups that cover both databases, use the `backup_automem.py` script:

#### API Backup Export

When AutoMem itself has internal-network access to FalkorDB and Qdrant, operators can pull a full portable backup through the API without opening database proxies:

```bash
curl -H "X-Admin-Token: $ADMIN_API_TOKEN" \
  "$AUTOMEM_API_URL/backup" \
  -o snapshot.tar.gz

python scripts/restore_from_backup.py --backup-dir snapshot.tar.gz --force
```

`GET /backup` requires the admin token because it exports the full corpus. Add `?include=falkordb` or `?include=qdrant` to export only one store.

#### Migrate an Existing Qdrant Collection to On-Disk Storage

New AutoMem collections store vectors, the HNSW index, and payloads on disk by default. Existing collections retain their configuration, so migrate them deliberately during a maintenance window.

> **Warning:** This operation deletes and recreates the configured Qdrant collection. Take and test a portable backup first; that backup is the rollback path.

1. Quiesce writes before taking the backup. Put API clients, workers, and scheduled writers into maintenance/read-only mode, then keep writes stopped through the restore and validation. The API may remain available only to serve the backup export; point counts alone cannot detect concurrent updates or same-count changes.

2. Record the current point count and create a recoverable Railway volume snapshot before touching the collection:

   ```bash
   curl -sS -H "api-key: $QDRANT_API_KEY" \
     "$QDRANT_URL/collections/$QDRANT_COLLECTION" | jq '.result.points_count'
   ```

   This runbook is for collections using Qdrant's default topology. Capture and review the existing collection configuration before continuing:

   ```bash
   curl -sS -H "api-key: $QDRANT_API_KEY" \
     "$QDRANT_URL/collections/$QDRANT_COLLECTION" \
     -o qdrant-before-on-disk-migration-config.json
   ```

   The restore preserves points and vector size, then applies the documented on-disk tuning; it does not preserve custom sharding, replication, write-consistency, quantization, or strict-mode settings. If this configuration has non-default settings, stop before the export and use an operator-specific migration that reapplies them during collection creation.

3. Export a Qdrant-only portable backup from AutoMem:

   ```bash
   curl -H "X-Admin-Token: $ADMIN_API_TOKEN" \
     "$AUTOMEM_API_URL/backup?include=qdrant" \
     -o qdrant-before-on-disk-migration.tar.gz
   ```

4. Dry-run the portable artifact and confirm its reported point count matches the value from step 2 **before** deleting the collection:

   ```bash
   python scripts/restore_from_backup.py \
     --backup-dir qdrant-before-on-disk-migration.tar.gz \
     --qdrant-only --dry-run --force
   ```

   If the counts differ, do not run the destructive restore. The portable export is incomplete; recover from the Railway volume snapshot instead of restoring the same artifact.

5. Restore that verified backup to the intended Qdrant service with all on-disk settings enabled:

   ```bash
   QDRANT_RESTORE_VECTOR_ON_DISK=true \
   QDRANT_RESTORE_HNSW_ON_DISK=true \
   QDRANT_RESTORE_ON_DISK_PAYLOAD=true \
   python scripts/restore_from_backup.py \
     --backup-dir qdrant-before-on-disk-migration.tar.gz \
     --qdrant-only --force
   ```

   Ensure `QDRANT_URL`, `QDRANT_API_KEY`, and `QDRANT_COLLECTION` identify the production collection before running the command.

6. Restart the AutoMem API while writes are still quiesced. With `QDRANT_ENSURE_PAYLOAD_INDEXES=true` (the default), startup recreates the `tags`, `tag_prefixes`, and `type` payload indexes that the collection restore does not preserve.

7. Compare the restored point count with the value recorded in step 2 and run representative recall requests before declaring the migration complete. If validation fails, stop and restore the tested backup. Resume writers only after this validation succeeds.

8. Leave the existing Railway volume size unchanged through a stable observation period. Resize it manually only after the restored collection is healthy and its disk usage is understood; AutoMem does not automate that infrastructure change.

#### Local Backups (Development)

The `backup_automem.py` script exports both FalkorDB and Qdrant to compressed JSON files:

```bash
# Basic backup to ./backups/
python scripts/backup_automem.py

# Backup with cleanup (keep last 7)
python scripts/backup_automem.py --cleanup --keep 7

# Custom backup directory
python scripts/backup_automem.py --backup-dir /mnt/backups
```

### Cloud Backups (Production)

Upload backups to S3 for disaster recovery:

```bash
# Install AWS SDK
pip install boto3

# Configure AWS credentials (Railway secrets)
export AWS_ACCESS_KEY_ID=<your-key>
export AWS_SECRET_ACCESS_KEY=<your-secret>
export AWS_DEFAULT_REGION=us-east-1

# Backup with S3 upload
python scripts/backup_automem.py \
  --s3-bucket my-automem-backups \
  --cleanup --keep 7
```

### Automated Script Backups

**Recommended: GitHub Actions (Free)**

GitHub Actions is the simplest way to automate backups - free and doesn't consume Railway resources.

**Setup (5 minutes):**

1. **Workflow file already exists:** `.github/workflows/backup.yml`

2. **Enable TCP Proxy on FalkorDB** (required for external access):

   ⚠️ **Critical**: GitHub Actions runners are external to Railway's network. They cannot use internal hostnames like `falkordb.railway.internal`. You must enable TCP Proxy for external connectivity.

   - Railway Dashboard → `falkordb` service
   - Settings → Networking → **Enable TCP Proxy**
   - Note the public endpoint: `monorail.proxy.rlwy.net:12345` (example)

   ```mermaid
   flowchart LR
       subgraph railway [Railway Network]
           FalkorDB[(FalkorDB<br/>:6379)]
           TCPProxy[TCP Proxy<br/>monorail.proxy.rlwy.net:12345]
       end

       subgraph external [External]
           GHA[GitHub Actions]
           Local[Local Dev]
       end

       GHA -->|Public Internet| TCPProxy
       Local -->|Public Internet| TCPProxy
       TCPProxy -->|Internal| FalkorDB
   ```

3. **Add GitHub secrets:**

   - Go to: GitHub repo → Settings → Secrets and variables → Actions
   - Add these secrets:

     ```bash
     FALKORDB_HOST         = monorail.proxy.rlwy.net   # TCP Proxy domain (NOT .railway.internal!)
     FALKORDB_PORT         = 12345                      # TCP Proxy port (NOT 6379!)
     FALKORDB_PASSWORD     = (from Railway FalkorDB service variables)
     QDRANT_URL            = (your Qdrant Cloud URL)
     QDRANT_API_KEY        = (your Qdrant Cloud API key)
     ```

   - Optional for S3: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`

   **Where to find TCP Proxy details:**

   - Railway Dashboard → `falkordb` service → Settings → Networking
   - Look for "TCP Proxy" section → shows `RAILWAY_TCP_PROXY_DOMAIN` and `RAILWAY_TCP_PROXY_PORT`

4. **Push and test:**

   ```bash
   git push origin main
   ```

   - Go to Actions tab → "AutoMem Backup" → Run workflow

**Runs every 6 hours automatically.** Free tier: 2000 minutes/month.

### Troubleshooting GitHub Actions Backup

#### Error: "Connection reset by peer" (error 104)

This means GitHub Actions can't connect to FalkorDB. Common causes:

1. **TCP Proxy not enabled**: Enable it in Railway Dashboard → `falkordb` → Settings → Networking
2. **Wrong host/port in secrets**: Must use TCP proxy endpoint, not internal hostname
3. **Firewall**: Railway TCP Proxy should be accessible from anywhere, but check if your Railway plan has restrictions

**Verify your setup:**

```bash
# Test from your local machine (should work if TCP proxy is enabled)
redis-cli -h monorail.proxy.rlwy.net -p 12345 -a YOUR_PASSWORD ping
# Should return: PONG

# If redis-cli is not installed:
# macOS:   brew install redis
# Ubuntu:  sudo apt-get install redis-tools
# Windows: choco install redis
```

**Debug checklist:**

- [ ] TCP Proxy is enabled on FalkorDB service
- [ ] `FALKORDB_HOST` secret uses TCP proxy domain (e.g., `monorail.proxy.rlwy.net`)
- [ ] `FALKORDB_PORT` secret uses TCP proxy port (e.g., `12345`), NOT `6379`
- [ ] `FALKORDB_PASSWORD` matches the password in FalkorDB service variables

---

**Railway-hosted backup schedules**

AutoMem does not ship a standalone backup container recipe; the old
documentation reference was stale. Use the included [GitHub Actions backup
workflow](../.github/workflows/backup.yml), or configure your platform's
scheduler to run the documented `backup_automem.py` command with the required
database credentials and off-site destination. The GitHub Actions workflow is
the supported repository example.

---

## Backup Restoration

```mermaid
flowchart TD
    Start{What data<br/>is lost?}

    Start -->|Only FalkorDB| QdrantCheck{Is Qdrant<br/>intact?}
    Start -->|Only Qdrant| BackupCheck1{Have recent<br/>backups?}
    Start -->|Both databases| BackupCheck2{Have recent<br/>backups?}
    Start -->|None just testing| NoAction[No action needed]

    QdrantCheck -->|Yes| RecoverQdrant[Salvage missing Memory nodes<br/>Prefer graph backup for lost edges]
    QdrantCheck -->|No| BackupCheck3{Have backups?}

    BackupCheck1 -->|Yes| RestoreQdrant[Restore Qdrant from backup<br/>Then rebuild FalkorDB<br/>⏱️ 15-30 min]
    BackupCheck1 -->|No| DataLoss1[⚠️ Partial data loss<br/>Rebuild from remaining data]

    BackupCheck2 -->|Yes Railway| RailwayRestore[Railway volume restore<br/>FalkorDB only<br/>⏱️ 5 min]
    BackupCheck2 -->|Yes S3/Local| FullRestore[Full restore from backups<br/>1. Restore Qdrant<br/>2. Rebuild FalkorDB<br/>⏱️ 20-40 min]
    BackupCheck2 -->|No| DataLoss2[⚠️ Complete data loss<br/>Start fresh]

    BackupCheck3 -->|Yes| FullRestore
    BackupCheck3 -->|No| DataLoss3[⚠️ Complete data loss<br/>Start fresh]

    RecoverQdrant --> Verify[Verify data integrity<br/>Check memory count]
    RestoreQdrant --> Verify
    RailwayRestore --> Verify
    FullRestore --> Verify
```

### Salvage Missing Memories from Qdrant

If FalkorDB data is lost but Qdrant is intact:

```bash
railway run --service automem python scripts/recover_from_qdrant.py
```

This fetches and validates Qdrant payloads before inserting missing Memory nodes
with their original IDs, JSON metadata, tag prefixes and temporal fields. It never
clears the graph or overwrites existing nodes, so surviving entities and edges
remain intact. Empty/invalid source data and partial write failures exit nonzero.

Qdrant does not contain graph relationships or Entity nodes. This is memory salvage,
not a full graph restore. Re-enrichment can recreate some derived relationships;
only a FalkorDB backup can restore original edges. When a graph backup exists,
preview `python scripts/restore_from_backup.py --dry-run --falkordb-only` first,
then follow that tool's restore instructions. The health monitor's opt-in
`--auto-recover` uses salvage only for a graph memory deficit, and alerts without
running it for a Qdrant deficit.

### Restore from Backup Files

If both FalkorDB and Qdrant are lost, restore from backup:

```bash
# Preview the complete downloaded backup, including FalkorDB relationships
python scripts/restore_from_backup.py --backup-dir ./restore --dry-run

# Restore the selected backup after checking the preview and target stores
python scripts/restore_from_backup.py --backup-dir ./restore
```

If only a Qdrant backup is available, restore it with `--qdrant-only`, then use
missing-memory salvage above. Original graph relationships cannot be recovered
from that backup.

---

## Monitoring Dashboards

### Built-in Health Endpoint

Check system health via API:

```bash
curl https://your-automem-deployment.up.railway.app/health | jq
```

Response:

```json
{
  "status": "healthy",
  "falkordb": "connected",
  "qdrant": "connected",
  "graph": "memories",
  "timestamp": "2025-10-05T14:45:00Z"
}
```

The full response also has `vector_dimensions`. `status` is `degraded` while
`vector_dimensions.provider` (the embedding provider's size) differs from
`vector_dimensions.collection`: semantic recall does not work then, and new memories
get no vector. `vector_dimensions.mismatch` only says that `VECTOR_SIZE` differs from
the collection, which is fine when the collection's size was adopted.

`status` is also `degraded` with `sync_status: drift_detected` while memories have no
vector, for example after they were stored or edited during an embedding provider
failure. The sync check queues them again every `SYNC_CHECK_INTERVAL_SECONDS`, and
`POST /admin/sync` repairs them at once.

The same status appears while `outdated_vector_count` is not zero. Those memories have the
vector of an older text, for example after an edit while Qdrant was down. `/health` does not
search for them: it knows the ones that the last sync check found and looks whether they are
still outdated. So the number is 0 after a restart until the next check, and always with
`SYNC_AUTO_REPAIR=false`. `POST /admin/sync` searches at once, reports `outdated_count` and
queues them for the embedding worker. With `{"dry_run": true}` it only reports them.

### Railway Dashboard

Monitor your services:

- **Metrics**: CPU, memory, network usage
- **Logs**: Real-time log streaming
- **Deployments**: Build history and status
- **Health Checks**: Automated uptime monitoring

### External Monitoring (Optional)

Set up external monitoring with:

1. **UptimeRobot** - Free HTTP monitoring

   - Monitor: `https://your-automem-deployment.up.railway.app/health`
   - Alert when status != "healthy"

2. **Better Uptime** - Advanced monitoring

   - HTTP checks + keyword monitoring
   - SMS/Slack/Email alerts

3. **Grafana Cloud** - Full observability
   - Custom dashboards
   - Metrics aggregation
   - Log correlation

---

## Backup Schedule Recommendations

### For Personal Use

- **Health checks**: Every 5 minutes (alert-only)
- **Backups**: Every 24 hours, keep 7 days
- **Recovery**: Manual trigger

### For Team Use

- **Health checks**: Every 2 minutes (with auto-recovery)
- **Backups**: Every 6 hours, keep 14 days + S3
- **Recovery**: Automatic on critical drift

### For Production Use

- **Health checks**: Every 30 seconds (with auto-recovery)
- **Backups**: Every 1 hour, keep 30 days + S3 + cross-region replication
- **Recovery**: Automatic with alerts

---

## Alerting Integrations

### Slack Webhook

```bash
# Get webhook URL from Slack App settings
# https://api.slack.com/messaging/webhooks

python scripts/health_monitor.py \
  --webhook https://hooks.slack.com/services/T00000000/B00000000/XXXXXXXXXXXX
```

### Discord Webhook

```bash
# Discord webhooks work the same as Slack
python scripts/health_monitor.py \
  --webhook https://discord.com/api/webhooks/123456789/abcdefg
```

### Custom Webhook

The health monitor sends JSON payloads:

```json
{
  "level": "critical",
  "title": "Data Loss Detected",
  "message": "FalkorDB has 52.3% drift from Qdrant",
  "details": {
    "drift_percent": 52.3,
    "falkordb_count": 420,
    "qdrant_count": 884
  },
  "timestamp": "2025-10-05T14:45:00Z",
  "system": "AutoMem Health Monitor"
}
```

---

## Cost Estimates

### Railway (Hobby Plan - $5/month)

- ✅ Main API service
- ✅ FalkorDB service with 1GB volume
- ❌ Not enough resources for monitoring service

### Railway (Pro Plan - $20/month)

- ✅ Main API service (~$5)
- ✅ FalkorDB service (~$10)
- ✅ Health monitoring service (~$2)
- ✅ Backup service (~$1)
- **Total**: ~$18/month

### Railway + External Services (Hybrid)

- Railway Pro for main services (~$15)
- GitHub Actions for backups (free)
- UptimeRobot for monitoring (free)
- **Total**: ~$15/month

### AWS S3 Backup Costs

- **Storage**: ~$0.023/GB/month (Standard)
- **Requests**: ~$0.005/1000 PUTs
- **Example**: 100MB backup every 6 hours = ~$0.30/month

---

## Troubleshooting

### Health Monitor Shows Drift

**Problem**: FalkorDB and Qdrant counts don't match

**Causes**:

- In-flight writes during check (normal, <1% drift)
- Failed writes to one store (>5% drift - warning)
- Data loss event (>50% drift - critical)

**Solution**:

```bash
# Check health details
python scripts/health_monitor.py --once

# If FalkorDB has missing memories and Qdrant is known-good, salvage them
# Prefer a FalkorDB backup when relationships also need restoration
python scripts/recover_from_qdrant.py
```

### Backup Failed

**Problem**: Backup script fails with connection error

**Solution**:

```bash
# Test connections
curl https://your-automem-deployment.up.railway.app/health

# Check credentials
echo $FALKORDB_PASSWORD
echo $QDRANT_API_KEY

# Try manual backup
python scripts/backup_automem.py
```

### S3 Upload Failed

**Problem**: Backup created but S3 upload failed

**Solution**:

```bash
# Check AWS credentials
aws s3 ls s3://my-automem-backups/

# Test upload manually
aws s3 cp backups/falkordb/latest.json.gz s3://my-automem-backups/test/

# Check boto3 installation
python -c "import boto3; print(boto3.__version__)"
```

---

## Next Steps

- [ ] Set up health monitoring service on Railway
- [ ] Configure Slack/Discord webhook alerts
- [ ] Schedule automated backups (every 6 hours)
- [ ] Test recovery process in staging environment
- [ ] Set up S3 bucket with versioning enabled
- [ ] Configure cross-region replication (optional)

**Questions?** Check the main Railway deployment guide: [RAILWAY_DEPLOYMENT.md](RAILWAY_DEPLOYMENT.md)
