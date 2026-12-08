# GANDALF Helm chart

Runs Gandalf as a pool of queue workers behind a small API tier.

```
                    ┌──────────────┐   XADD    ┌─────────┐  XREADGROUP  ┌────────────────┐
  clients ───────▶  │     API      │ ────────▶ │  Redis  │ ◀──────────  │    workers     │ ×N
  /query            │ (Deployment) │ ◀──────── │ Streams │ ──────────▶  │  (Deployment)  │
  /asyncquery       └──────────────┘  BLPOP    └─────────┘  result/ack  └────────────────┘
                                                                              │ POST callback
                                                                              ▼
                                                                         async clients
```

| Template | What it is |
|---|---|
| `gandalf-deployment.yaml` | The HTTP tier: validates requests, enqueues jobs, waits for `/query` results, serves the light endpoints. |
| `gandalf-worker.yaml` | The query executors: one job at a time each, graph mounted read-only, Prometheus on port 9100. |
| `gandalf-queue.yaml` | The Redis the queue lives in: append-only file on a volume, `noeviction`, `maxmemory` under the container limit. |
| `keda.yaml` | With `app.gandalf_worker.autoscaling.enabled`, a KEDA `ScaledObject` that adds workers when jobs are waiting. |
| `gandalf-loader.yaml`, `gandalf-pvc.yaml` | The shared volume for the graph and the Job that downloads it (the default). |
| `gandalf-graph.yaml` | With `app.gandalf.nodeLocal.enabled`, a DaemonSet that keeps the graph on each node instead. |

Both tiers run the same image; the worker runs `python -m gandalf.worker`.

## The graph

Archive the directory `gandalf-build` wrote (`tar czf`), put it on a server
the cluster can reach, and name it in the values:

```yaml
app:
  gandalf:
    sharedData:
      mountPath: /data
      graphDir: <the directory the archive unpacks to>
    loader:
      sources:
        - https://example.org/<archive>.tar.gz
```

The image and the graph must match: a Gandalf release refuses a graph built
in another format and asks for a rebuild.

Changing `loader.sources` downloads the new graph and restarts the API and
workers once it is in place.  A pod waits in an init container for the
download's `.data-ready` file and the hash of the sources it expects.

**On a shared volume (the default).**  The loader Job downloads the graph
to a `ReadWriteMany` claim that every pod mounts read-only.  Pods read the
memory-mapped files over that volume, so the first queries after a start
wait on it, and on a slow network volume so does any query that touches a
part of the graph not yet read.

**On each node (`app.gandalf.nodeLocal.enabled: true`).**  A built graph is
small enough to hold in memory (about 6.5 GB for the Translator graph).
The chart then creates no claim and no loader Job.  A DaemonSet's pod on
each node downloads the graph to `<nodeLocal.hostPath>/<release>` on the
node's own disk, reads every file once so it is all in the node's page
cache, and idles; the API and worker pods mount that directory.  Pods on a
node map the same files, so there is one copy of the graph in the node's
memory however many workers it runs, and no query reads over the network.

- `nodeLocal.resources.requests.memory` is what keeps that memory free:
  the scheduler subtracts it from what the node offers other pods.  Set it
  a little above the graph's size on disk, and the limit above that.
- The node's disk needs room for the graph plus its archive while it
  unpacks.  The files stay on the node after `helm uninstall`.
- On a new graph each node replaces its copy; pods still running keep the
  old files they have mapped until the chart restarts them.
- `app.nodeSelector` and `app.tolerations` apply to the DaemonSet as they
  do to the pods, so the graph is wherever they can run.

## What to size

- **Worker memory** (`app.gandalf_worker.resources`).  A worker runs one
  query at a time, so its limit is one query's peak private memory plus
  about 100 MB at rest.  The memory-mapped graph is shared by the pods on a
  node and is not part of it.  The defaults assume a query stays under
  3 GB: `query_memory_limit_mb: 3072` with a 4Gi limit.  A query that would
  pass the first is answered `QueryTooLarge` and the worker lives on.
  Check the assumption against `gandalf_process_rss_anon_bytes` on your own
  traffic, and raise both figures together if large queries are refused.
- **CPU.**  One per worker.  A query is single-threaded Python, so a
  second core goes unused; more throughput is more workers, not bigger
  ones.
- **A node, with the graph on it.**  The graph once, then workers until
  the CPUs run out.  For a 16-CPU, 64 GB node:

  | | CPU | memory |
  |---|---|---|
  | system and kubelet reserve | ~1 | ~4 GB |
  | graph (DaemonSet request) | 0.05 | 7 GB |
  | 14 workers at 1 CPU, 3 GB requested | 14 | 42 GB |
  | left for the API pods, Redis or bursts | ~1 | ~11 GB |

- **The shared volume** (`app.gandalf.persistentVolume.size`).  Room for
  the graph plus its archive while it unpacks.  A claim cannot be made
  smaller once it exists, so lower this only for a new install.
- **`terminationGracePeriodSeconds`** on the worker (1800) must cover one
  query: SIGTERM makes the worker finish its current job before exiting,
  and a scale-down or a rollout sends SIGTERM.
- **Redis** (`gandalf_queue`).  `/query` results are stored
  zstd-compressed until the API collects them (seconds, normally).  Size it
  for a few in-flight results; async results never enter Redis.  Keep
  `maxmemory` at about 75% of the container's memory limit.

## Autoscaling

With `app.gandalf_worker.autoscaling.enabled`, KEDA's `redis-streams`
scaler (the KEDA operator and Redis 7.0+ are needed) reads the consumer
group's lag: jobs not yet taken by any worker.  With one job per worker, a
lag of 1 is a query waiting for a worker that does not exist, so KEDA adds
a worker per waiting job up to `maxReplicaCount`.  `minReplicaCount` should
not be zero: the first query after an idle spell would wait for a pod to
schedule and open the graph.

## Watching it

`GET /status` on the service is the live view: waiting and running jobs,
every worker and what it is doing, recent jobs with latencies, dead
letters, and request counts.  `/status.json` is the same data for scripts.

Metrics are on `/metrics` of the API (port 6429) and of each worker (port
9100): `gandalf_queue_lag`, `gandalf_queue_pending`, `gandalf_jobs_total`,
`gandalf_job_duration_seconds`, `gandalf_job_queue_wait_seconds`,
`gandalf_job_result_bytes` and `gandalf_process_rss_anon_bytes`.

With `app.gandalf.slack_webhook_url` set, both tiers post events to that
Slack channel: workers joining and leaving, a worker lost without a clean
exit, jobs retried or dead-lettered, failed queries, and the backlog
crossing a threshold.  Without it the same events appear under "Alerts" on
`/status`.  See "Alerts and Slack" in the repository README.
