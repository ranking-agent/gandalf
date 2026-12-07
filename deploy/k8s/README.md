# Kubernetes deployment, queue mode

Reference manifests for running Gandalf as an autoscaled pool of workers
behind a small API tier.  Adapt them into your Helm chart; the values that
matter are called out inline.

```
                    ┌──────────────┐   XADD    ┌─────────┐  XREADGROUP  ┌────────────────┐
  clients ───────▶  │ gandalf-api  │ ────────▶ │  Redis  │ ◀──────────  │ gandalf-worker │ ×N (KEDA)
  /query            │ (Deployment) │ ◀──────── │ Streams │ ──────────▶  │  (Deployment)  │
  /asyncquery       └──────────────┘  BLPOP    └─────────┘  result/ack  └────────────────┘
                                                                              │ POST callback
                                                                              ▼
                                                                         async clients
```

| File | What it is |
|---|---|
| `api.yaml` | The HTTP tier: validates requests, enqueues jobs, waits for `/query` results, serves the light endpoints. Two replicas; scale on CPU or request rate if ever needed. |
| `worker.yaml` | The query executors: one job at a time each, graph mounted read-only, Prometheus on port 9100. No Service; nothing calls a worker. |
| `graph.yaml` | The graph on every node: a DaemonSet that downloads it from S3 to the node's disk and reads it into memory, the ConfigMap naming the version, and the ServiceAccount that reads the bucket. |
| `redis.yaml` | The Redis the queue lives in: append-only file on a volume, `noeviction`, `maxmemory` under the container limit. Use it, or a managed Redis set up the same way; Gandalf alerts (`redis_unsafe`) if it is not. |
| `keda.yaml` | The `ScaledObject` that adds workers when the stream's lag (jobs not yet taken by any worker) grows. |

The Helm chart in `deploy/helm/gandalf` deploys the same pieces.  It keeps
the graph on a shared volume by default; `app.gandalf.nodeLocal.enabled`
switches it to the per-node layout described here, downloading the chart's
`loader.sources` on each node instead of syncing from S3.

Both tiers run the same image; the worker overrides the command with
`python -m gandalf.worker`.

## The graph on each node

A built graph is small enough to hold in memory (about 6.5 GB for the
Translator graph), so nothing reads it over the network at query time:

1. Upload the directory `gandalf-build` wrote to
   `s3://<bucket>/<prefix>/<version>/` and name the bucket, prefix and
   version in the `gandalf-graph` ConfigMap (`graph.yaml`).
2. The DaemonSet's pod on each node downloads that version to
   `/var/lib/gandalf/graphs/<version>` on the node's own disk, reads every
   file once so it is all in the node's page cache, and writes
   `<version>.ready` beside it.  A node that already has the version skips
   the download.
3. The API and worker pods mount `/var/lib/gandalf/graphs` read-only, wait
   in an init container for `<version>.ready`, and memory-map the files.
   Pods on a node map the same files, so there is one copy of the graph in
   that node's memory however many workers it runs.

The DaemonSet's memory request is what keeps that memory free: the
scheduler subtracts it from what the node offers other pods.  Set the
request a little above the graph's size on disk and the limit above that.

The pod needs read access to the bucket (`s3:GetObject`, `s3:ListBucket`):
bind an IAM role to the `gandalf-graph` ServiceAccount.  The node's disk
needs about 7 GB per version kept.

**A new graph.**  Upload it under a new version, change `GRAPH_VERSION`,
apply, wait for the DaemonSet to be ready everywhere
(`kubectl rollout status daemonset/gandalf-graph`), then
`kubectl rollout restart deployment/gandalf-api deployment/gandalf-worker`.
The old version stays on each node, so pods still running it are
unaffected; a new node only ever downloads the current one.  On long-lived
nodes remove old versions once nothing runs them (delete the directory and
its `.ready` file under `/var/lib/gandalf/graphs`).

## What to size

- **A node.**  Gandalf's pods on one node are the graph (once), and then
  workers until the CPUs run out.  For a 16-CPU, 64 GB node:

  | | CPU | memory |
  |---|---|---|
  | system and kubelet reserve | ~1 | ~4 GB |
  | graph (DaemonSet request) | 0.05 | 7 GB |
  | 14 workers at 1 CPU, 3 GB requested | 14 | 42 GB |
  | left for the API pods, Redis or bursts | ~1 | ~11 GB |

  CPUs run out first, so the spare memory is best given to the workers'
  limit: 14 workers at the 4 GB limit is 56 GB, which with the graph still
  fits only because they do not all peak together.  If yours do, lower the
  limit or run fewer workers.
- **Worker memory.** A worker runs one query at a time, so its limit is one
  query's peak private memory plus about 100 MB at rest.  The graph costs
  it nothing: the files are memory-mapped and their pages belong to the
  node's page cache, reserved by the DaemonSet.  The manifests assume a
  query stays under 3 GB (`GANDALF_QUERY_MEMORY_LIMIT_MB`, with a 4 GB
  container limit); a query that would pass it is answered `QueryTooLarge`
  and the worker lives on.  Check the assumption against
  `gandalf_process_rss_anon_bytes` on your own traffic and raise both
  figures together if large queries are being refused.  What a worker keeps
  between queries is retained heap, which it returns to the OS after each
  job (`GANDALF_HEAP_TRIM_THRESHOLD_MB`).
- **CPU.** One per worker.  A query is single-threaded Python, so a second
  core goes unused; more throughput is more workers, not bigger ones.
- **`terminationGracePeriodSeconds`** on the worker must cover one query:
  SIGTERM makes the worker finish its current job before exiting, and a
  KEDA scale-down or a rollout sends SIGTERM.
- **`queue_claim_idle_seconds` vs. `queue_keepalive_seconds`.** A running
  worker refreshes its job every `keepalive` seconds (15); a job idle for
  longer than `claim_idle` (45) is taken over by another worker as
  abandoned, so a killed worker's job restarts elsewhere within a minute.
  Idle counts from the last keepalive, not from delivery, so a long query is
  safe.  Keep `claim_idle` at least three keepalives long.
- **Result sizes in Redis.** `/query` results are stored zstd-compressed
  until the API collects them (seconds, normally; `result_ttl_seconds` at
  most).  Size Redis for a few in-flight results, compressed.  Async
  results never enter Redis.
- **A new worker** on a node that already has the graph is ready in
  seconds: it maps files that are already in memory.  On a new node it
  waits for the download first, a minute or two from S3 in the same
  region.

## Watching it

`GET /status` on the `gandalf` Service is the live view: waiting and running
jobs, every worker and what it is doing, recent jobs with latencies, dead
letters, and this pod's request counts.  It is built from Redis and the API
itself, so it needs no access to the cluster, Prometheus or Jaeger.  Port-
forward or expose the Service and open it in a browser; `/status.json` is
the same data for scripts.

## Alerts

With a Slack incoming webhook in the `gandalf-slack` Secret (key
`webhook-url`), both tiers post events to its channel: workers joining and
leaving (scaling, rollouts), a worker lost without a clean exit (an OOM
kill, with what it was running), jobs retried or dead-lettered, failed
queries, the backlog crossing a threshold and clearing, and a job stuck
too long.  Without the Secret the same events still appear in the
"Alerts" section of `/status`.  The kinds and thresholds are settings;
see "Alerts and Slack" in the README.

## Scaling signal

KEDA's `redis-streams` scaler reads the consumer group's lag
(`XINFO GROUPS`, Redis 7.0+): entries not yet delivered to any worker.
With one job per worker, a lag of 1 means a query is waiting for a worker
that does not exist, so the threshold (`lagCount`) is 1 and KEDA adds a
worker per waiting job up to `maxReplicaCount`.  `cooldownPeriod` keeps
workers around after a burst; a new worker on a node that has
the graph costs a graph open, not a download, so it can be short.

The same numbers are on the API's `/metrics` as `gandalf_queue_lag` and
`gandalf_queue_pending`, with the worker's `gandalf_jobs_total`,
`gandalf_job_duration_seconds`, `gandalf_job_queue_wait_seconds`,
`gandalf_job_result_bytes` and `gandalf_process_rss_anon_bytes` on port
9100, for dashboards and alerts.
