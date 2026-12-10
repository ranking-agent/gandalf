from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # ---------------------------------------------------------------------------
    # Configuration via environment variables
    # ---------------------------------------------------------------------------

    graph_path: str = "/data/graph"
    graph_format: str = "auto"  # "auto" or "mmap"
    load_mmaps_into_memory: bool = False
    log_level: str = "INFO"
    log_format: str = "text"  # "text" or "json"
    cors_origins: str = "*"
    max_request_size_mb: int = 10
    rate_limit: int = 0

    # HTTP body compression (responses) + decompression (requests), zstandard.
    # The decompressed request size is capped at max_request_size_mb.
    compression_enabled: bool = True
    compress_response_enabled: bool = True
    decompress_request_enabled: bool = True
    compress_minimum_size: int = 500  # bytes; responses smaller than this are sent raw
    compress_zstd_level: int = 4
    server_url: str = "http://localhost:6429"
    server_maturity: str = "development"
    server_location: str = "RENCI"
    # Infores identifiers
    # infores: str = "infores:gandalf"
    infores: str = "infores:dogpark-tier0"

    # Infores credited as the primary knowledge source for edges that Gandalf
    # infers through subclass (ontology-based) reasoning -- the composite
    # edges emitted with knowledge_level=logical_entailment and a support
    # graph. These entailments come from the ontology-based inference engine
    # (OBIE), not from Gandalf's own graph, so they are attributed to
    # infores:obie with Gandalf recorded as the aggregator that returned them.
    subclass_inference_infores: str = "infores:obie"

    # Tiers above Gandalf that it records on every knowledge-graph edge of
    # their response as one more aggregator_knowledge_source, upstream of
    # Gandalf's own, so a tier that passes the edges on need not rewrite each
    # one's sources itself.  Comma-separated ``prefix=infores`` pairs: a query
    # whose top-level TRAPI ``submitter`` starts with the prefix (Retriever
    # sends ``retriever_for_<its own submitter>``) is credited to the infores.
    # Empty disables it.
    submitter_aggregators: str = "retriever_for_=infores:retriever"

    # Biolink Model version to pin the BMT Toolkit to. Must match the version
    # used by the tier 1 driver (BioPack/retriever) so qualifier/predicate
    # classification is identical across tiers. Empty uses BMT's built-in
    # default schema.
    biolink_version: str = "4.4.2"

    # Heartbeat (Automat cluster registration)
    automat_host: str = ""  # e.g. "http://automat:8080"; empty = disabled
    heart_rate: int = 30  # seconds between heartbeats
    service_address: str = ""  # reachable address of this Gandalf instance
    web_port: int = 8080  # port Gandalf is serving on
    plater_title: str = ""

    otel_enabled: bool = True
    otel_service_name: str = "dogpark-tier0"
    otel_use_console_exporter: bool = False
    jaeger_host: str = "http://jaeger"
    jaeger_port: int = 4317

    # Module-level graph preloading (server.py)
    skip_preload: bool = False

    # When True, enable Pydantic response_model validation on TRAPI routes
    validate_responses: bool = False

    # Gunicorn worker count
    workers: int = 2
    # Seconds an idle keep-alive connection stays open (gunicorn's
    # keepalive).  It must outlast the idle timeout of every client's
    # connection pool (and any proxy in front): when the server closes an
    # idle connection, a client sending its next request on it at the same
    # moment gets a connection error, and a POST is not retried.  gunicorn's
    # own default of 2s loses that race under load.
    keepalive_seconds: int = 75

    # TRAPI query-time budget (parameters.timeout, gandalf/trapi.py).
    # query_timeout is the server's own default in seconds; 0 disables it, and
    # a client can disable it explicitly with a negative parameters.timeout.
    # A client asking for less than min_query_timeout gets an HTTP 409, since
    # the server knows up front it cannot answer that fast.
    query_timeout: float = 0.0
    min_query_timeout: float = 1.0

    # Path reconstruction tunables (search/reconstruct.py)
    debug_paths_tsv: str = ""
    large_result_threshold: int = 1_000_000
    max_path_limit: int = 200_000
    # A query is refused (QueryTooLarge, no results) once the process's
    # anonymous RSS passes this many MB while it runs: the backstop for a
    # query that grows before, or without, a join for max_path_limit to
    # count.  Checked wherever the timeout is, so it is prompt but not
    # exact; keep it well under the container's memory limit.  0 disables.
    query_memory_limit_mb: int = 0

    # Default service URL for the literature_cooccurrence annotator plugin.
    # Empty disables the plugin unless a request supplies its own service_url.
    cooccurrence_service_url: str = ""

    # Queue mode (gandalf/jobs.py, gandalf/worker.py).  With queue_url set,
    # the API enqueues each /query and /asyncquery as a job on a Redis Stream
    # and separate worker processes execute them; empty runs queries in the
    # API process as before.
    queue_url: str = ""  # e.g. "redis://redis:6379/0"
    # Redis socket timeouts.  A query parameter on queue_url
    # (?socket_timeout=5) overrides these.  Blocking reads (a worker waiting
    # for a job, /query waiting for a result) are sliced to stay under the
    # socket timeout whatever it is, so a short one is safe, if chatty.
    queue_socket_timeout_seconds: float = 30.0
    queue_connect_timeout_seconds: float = 5.0
    queue_stream: str = "gandalf:jobs"
    queue_group: str = "gandalf-workers"
    queue_dead_stream: str = "gandalf:jobs:dead"
    # A job delivered more than this many times (a worker died running it)
    # is dead-lettered instead of run again.
    queue_max_deliveries: int = 2
    # A dead-lettered job's query is refused for this long if sent again:
    # by the API (422, before it is enqueued) and by a worker taking a copy
    # that was already queued.  0 disables it.
    queue_quarantine_seconds: float = 3600.0
    # A running job idle in the consumer group for longer than this is taken
    # over by another worker.  Idle time counts from the worker's last
    # keepalive, not from delivery: a worker refreshes its job every
    # queue_keepalive_seconds while it runs, however long the query takes,
    # so only a dead worker's job goes idle.  Keep the claim threshold
    # several keepalives long (three, by default) or a stalled Redis round
    # trip hands a live worker's job to a second worker.
    queue_claim_idle_seconds: float = 45.0
    queue_keepalive_seconds: float = 15.0
    # Delivering an /asyncquery result: a connection failure, timeout or 5xx
    # from the callback is retried this many times in all, waiting
    # callback_backoff_seconds then double that between tries.
    callback_attempts: int = 3
    callback_backoff_seconds: float = 2.0
    # How long a worker blocks waiting for a job before checking for
    # shutdown and refreshing its liveness heartbeat.
    queue_block_seconds: float = 5.0
    # How long /query waits for a worker's answer: the client's
    # parameters.timeout plus queue_sync_grace_seconds (for the worker's
    # own Timeout response to arrive), or queue_sync_max_wait_seconds when
    # the query has no timeout.
    queue_sync_max_wait_seconds: float = 1800.0
    queue_sync_grace_seconds: float = 30.0
    # Most /query results one API process waits on at once.  A waiting
    # query holds no thread but does hold a Redis connection (its BLPOP),
    # from a pool of this size kept apart from the connections that enqueue
    # and answer /ready.  A /query over it is answered 503 without being
    # enqueued.  Each API process may open this many connections, so keep
    # processes x this under Redis's maxclients (10000 by default).
    queue_max_waiting: int = 1000
    # Results of /query jobs are stored zstd-compressed in Redis, in chunks
    # (Redis caps a value at 512 MB), until the API collects them.
    result_ttl_seconds: int = 900
    result_chunk_bytes: int = 64 * 1024 * 1024

    # How many finished jobs the status page's history keeps (a capped
    # Redis Stream, gandalf:jobs:history), for its recent-jobs table: the
    # most that /status.json?recent= can ask for.  The page's counts and
    # latencies come from per-minute and per-hour counters of every job.
    history_maxlen: int = 500

    # Alerts (gandalf/notify.py).  Every event goes to the alert log shown
    # on /status; with a Slack incoming-webhook URL the enabled kinds are
    # posted to its channel too.
    slack_webhook_url: str = ""
    # Comma-separated kinds, or "all".  worker_recycled (a routine exit
    # after worker_max_jobs) is off by default.
    slack_events: str = (
        "worker_started,worker_stopped,worker_restarted,worker_lost,job_retried,"
        "job_dead_lettered,job_failed,queue_backlog,queue_backlog_cleared,"
        "queue_stuck,queue_lost,redis_restarted,redis_evicting,redis_unsafe"
    )
    slack_environment: str = ""  # label in front of every title, e.g. "prod"
    slack_status_url: str = ""  # linked from messages; default <server_url>/status
    # Minimum gap between Slack messages of one noisy kind (job_failed,
    # job_retried); the next message counts what was suppressed.
    slack_throttle_seconds: float = 300.0
    # Monitor (runs in the API; one active instance across all pods).
    monitor_interval_seconds: float = 15.0
    # queue_backlog fires when the jobs waiting for a worker have stayed at
    # or over alert_queue_lag_per_worker x the live workers (at least one)
    # for alert_queue_backlog_seconds, on every look the monitor took.
    alert_queue_lag_per_worker: int = 50
    alert_queue_backlog_seconds: float = 60.0
    alert_stuck_seconds: float = 1800.0
    alert_log_maxlen: int = 500

    # Return freed heap to the OS (gandalf.metrics.trim_heap) after a job,
    # and before a query in the API, whenever the process's anonymous RSS
    # is above this many MB.  0 disables.
    heap_trim_threshold_mb: int = 512

    # Worker process (python -m gandalf.worker)
    worker_name: str = ""  # consumer name; default "<hostname>-<pid>"
    # Start a fresh process after this many jobs, returning the memory glibc
    # holds after large queries (0 = never).
    worker_max_jobs: int = 2000
    # Each process adds a random 0..jitter to worker_max_jobs, so workers
    # that started together and share the load evenly do not all recycle at
    # once and leave the queue with nobody to run it.
    worker_max_jobs_jitter: int = 200
    # Recycle by replacing the process in place (exec) rather than exiting.
    # The container keeps running, so Kubernetes never counts a restart and
    # never applies its crash-loop backoff (10s doubling to 5 minutes, reset
    # only after 10 minutes up), which a worker recycling every few minutes
    # otherwise climbs into.  False exits and leaves the restart to the
    # orchestrator.
    worker_recycle_in_place: bool = True
    # Prometheus /metrics port for the worker (0 = disabled).
    worker_metrics_port: int = 9100
    # Touched on every loop iteration; a liveness probe checks its age.
    worker_heartbeat_file: str = "/tmp/gandalf-worker-heartbeat"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="gandalf_",
        extra="allow",
    )


settings = Settings()
