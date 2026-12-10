"""Jobs: the Redis Streams queue, result store, worker registry and job history.

With ``GANDALF_QUEUE_URL`` set, the API process turns each ``/query`` and
``/asyncquery`` into a :class:`Job` on a Redis Stream and worker processes
(:mod:`gandalf.worker`) execute them.  The stream is read through a consumer
group, which gives the properties the design needs:

* **Ack on completion.**  A worker acknowledges a job only after its result
  has been delivered, so a job whose worker died stays *pending* and is
  taken over by another worker once it has been idle for
  ``queue_claim_idle_seconds`` (``XAUTOCLAIM``).  A running worker refreshes
  its job's idle time every ``queue_keepalive_seconds`` (:meth:`JobQueue.touch`),
  so only a dead worker's job goes idle.
* **Poison protection.**  Redis counts deliveries per pending entry.  A job
  delivered more than ``queue_max_deliveries`` times has killed a worker
  before (an OOM kill, typically), so it is moved to the dead-letter stream
  and answered with an error instead of being run a third time and killing
  every worker in turn.
* **Quarantine.**  A dead-lettered job's query is remembered by its
  :func:`query_fingerprint` for ``queue_quarantine_seconds``.  The API
  refuses a resubmission of it (422) before it reaches the stream, and a
  worker refuses a copy that was already queued, so one query sent again and
  again kills two workers, not two for every time it is sent.
* **One scaling signal.**  The group's *lag* -- entries not yet delivered to
  any consumer -- is exactly "jobs nobody has started", which is what KEDA's
  ``redis-streams`` scaler reads (``lagCount``).

Results of ``/query`` jobs go through the :class:`ResultStore` rather than
the stream: zstd-compressed, split into chunks below Redis's 512 MB value
cap, with a TTL, and a per-job list the waiting API process blocks on.

The API's ``/query`` path is asyncio end to end (:class:`AsyncJobQueue`,
:class:`ResultReader`), so a query waiting for a worker holds no thread:
the number of queries an API process can have waiting is not bounded by
its thread pool, and the pool stays free for the probes.
``/asyncquery`` results never touch Redis: the worker POSTs them to the
client's callback itself.

Two more pieces of shared state feed the status page (``/status``): each
worker reports what it is doing to the :class:`WorkerRegistry`, and every
finished job is recorded in the :class:`JobHistory`.  Both live in Redis so
any API pod can show the whole deployment.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import math
import os
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import (
    Any,
    Callable,
    Iterator,
    Mapping,
    Optional,
    TypedDict,
    TypeVar,
    cast,
)

import orjson
import redis
import redis.asyncio
import zstandard
from redis.typing import EncodableT, FieldT
from translator_tom.model_dicts import QueryDict

from gandalf.config import settings
from gandalf.trapi import Deadline

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


# ---------------------------------------------------------------------------
# Job envelope
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Job:
    """One queued query, everything a worker needs to run and answer it.

    Attributes:
        job_id: Unique id, also the key the result is stored under.
        query: The request body, already validated and normalized by the
            API (``server._prepare_query``), so the worker runs it as is.
        profile: Emit per-stage timings into ``message.logs``.
        budget: The query's ``parameters.timeout`` in seconds, or None.
        accepted_at: Wall-clock time (epoch seconds) the API accepted the
            request; the budget runs from here, queue wait included.
        callback: For ``/asyncquery``, where the worker POSTs the result.
            None means a ``/query`` is waiting on the result store.
        trace_headers: W3C trace context captured at the API, forwarded on
            the callback so the trace stays linked.
        request_id: The API's request id, for log correlation.

    Examples:
        >>> job = Job.new({"message": {}}, budget=30.0)
        >>> Job.from_bytes(job.to_bytes()) == job
        True
        >>> job.mode, Job.new({"message": {}}, callback="http://x/cb").mode
        ('sync', 'callback')
    """

    job_id: str
    query: QueryDict
    profile: bool = False
    budget: Optional[float] = None
    accepted_at: float = field(default_factory=time.time)
    callback: Optional[str] = None
    trace_headers: dict[str, str] = field(default_factory=dict)
    request_id: str = ""

    @classmethod
    def new(
        cls,
        query: QueryDict,
        *,
        profile: bool = False,
        budget: Optional[float] = None,
        callback: Optional[str] = None,
        trace_headers: Optional[dict[str, str]] = None,
        request_id: str = "",
    ) -> "Job":
        """A job with a fresh id, accepted now."""
        return cls(
            job_id=uuid.uuid4().hex,
            query=query,
            profile=profile,
            budget=budget,
            callback=callback,
            trace_headers=dict(trace_headers or {}),
            request_id=request_id,
        )

    @property
    def mode(self) -> str:
        """``"callback"`` for an async job, ``"sync"`` for a waiting ``/query``."""
        return "callback" if self.callback else "sync"

    def to_bytes(self) -> bytes:
        """Serialize for the stream entry."""
        data: bytes = orjson.dumps(asdict(self))
        return data

    @classmethod
    def from_bytes(cls, data: bytes) -> "Job":
        """The inverse of :meth:`to_bytes`."""
        return cls(**orjson.loads(data))

    def elapsed(self) -> float:
        """Seconds since the API accepted the request."""
        return time.time() - self.accepted_at

    def deadline(self) -> Deadline:
        """The query's deadline, with the time already spent in the queue."""
        return Deadline.started_ago(self.budget, self.elapsed())

    def wait_seconds(self) -> float:
        """How long the API should wait for this job's result.

        The budget plus a grace period for the worker's own Timeout response
        to arrive, or the configured maximum for a query with no budget.
        """
        if self.budget is None:
            return settings.queue_sync_max_wait_seconds
        return self.budget + settings.queue_sync_grace_seconds


@dataclass(frozen=True)
class Delivery:
    """A job handed to a worker, with what the queue knows about it.

    Attributes:
        entry_id: The stream entry id to acknowledge when done.
        job: The job.
        deliveries: How many times the entry has been delivered, this one
            included.  More than one means a previous worker never finished.
        poisoned: The entry exceeded the delivery limit and has already been
            dead-lettered and acknowledged; the worker must answer it with
            an error, not run it.
    """

    entry_id: bytes
    job: Job
    deliveries: int
    poisoned: bool = False


@dataclass(frozen=True)
class QueueStats:
    """What the consumer group reports about the stream."""

    lag: int  # entries not yet delivered to any consumer
    pending: int  # delivered, not yet acknowledged


def default_consumer_name() -> str:
    """``<hostname>-<pid>``: the pod name under Kubernetes, plus the process."""
    return f"{socket.gethostname()}-{os.getpid()}"


def _client_options() -> dict:
    """Timeouts for a queue client, so nothing hangs forever."""
    return {
        "socket_timeout": settings.queue_socket_timeout_seconds,
        "socket_connect_timeout": settings.queue_connect_timeout_seconds,
        "health_check_interval": 30,
    }


def redis_client(url: Optional[str] = None) -> redis.Redis:
    """A Redis client for the queue, with timeouts so nothing hangs forever.

    Query parameters on the URL (``?socket_timeout=5``) take precedence over
    the configured defaults, as redis-py has it.
    """
    return redis.Redis.from_url(
        url if url is not None else settings.queue_url, **_client_options()
    )


def async_redis_client(
    url: Optional[str] = None, *, max_connections: int = 100
) -> redis.asyncio.Redis:
    """The asyncio twin of :func:`redis_client`, for the API's event loop.

    Its connections belong to the event loop that first uses them, so it is
    made per process (after gunicorn's fork) and used on one loop only.

    The pool *blocks*: a command finding all *max_connections* busy waits
    for one to come free (for up to the socket timeout) rather than failing.
    redis-py's own pool raises ``Too many connections`` instead, which a
    burst of concurrent requests on one event loop reaches at once.

    Args:
        url: The Redis URL; the configured queue URL by default.
        max_connections: Most connections the client opens.
    """
    pool = redis.asyncio.BlockingConnectionPool.from_url(
        url if url is not None else settings.queue_url,
        max_connections=max_connections,
        timeout=settings.queue_socket_timeout_seconds,
        **_client_options(),
    )
    return redis.asyncio.Redis.from_pool(pool)


def blocking_slice(client: redis.Redis | redis.asyncio.Redis, wanted: float) -> float:
    """How long one blocking read may last on *client*.

    redis-py applies the socket timeout to blocking commands too, so a
    ``BLPOP`` or ``XREADGROUP BLOCK`` longer than it raises
    ``TimeoutError`` instead of waiting.  Blocking waits here are done in
    slices of at most half the socket timeout and looped.

    Examples:
        >>> blocking_slice(redis.Redis(socket_timeout=None), 5.0)
        5.0
        >>> blocking_slice(redis.Redis(socket_timeout=4), 5.0)
        2.0
    """
    socket_timeout = _socket_timeout(client)
    if socket_timeout is None:
        return wanted
    return min(wanted, max(float(socket_timeout) / 2, 0.05))


def _socket_timeout(client: redis.Redis | redis.asyncio.Redis) -> Optional[float]:
    """The read timeout *client*'s connections get.

    A client made without one (``Redis.from_url(url)``) gets its connection
    class's default, which is 5s since redis-py 8 and none before it.
    """
    pool = client.connection_pool
    timeout: Optional[float]
    if "socket_timeout" in pool.connection_kwargs:
        timeout = pool.connection_kwargs["socket_timeout"]
        return timeout
    for cls in pool.connection_class.__mro__:
        init = vars(cls).get("__init__")
        param = (
            inspect.signature(init).parameters.get("socket_timeout") if init else None
        )
        if param is not None:
            timeout = param.default
            return timeout
    return None


#: The most of a query's free-text ``submitter`` kept with each job.
_SUBMITTER_MAX = 120


def summarize_query(query: QueryDict) -> dict:
    """A few words about a query, for the status page and the job history.

    Node and edge counts, the first pinned CURIEs, categories and predicates
    (and how many of each there are in all), the requested timeout, and the
    TRAPI ``submitter`` the client named itself with (cut to
    :data:`_SUBMITTER_MAX` characters), so the status page can show where
    queries come from: enough to recognise a query in a list, small enough to store with every
    job.  The whole query of a job still on a stream is
    :meth:`JobQueue.find_job`'s to give.

    Examples:
        >>> summarize_query({"message": {"query_graph": {
        ...     "nodes": {"n0": {"ids": ["CHEBI:6801"]}, "n1": {"categories": ["biolink:Gene"]}},
        ...     "edges": {"e0": {"subject": "n0", "object": "n1", "predicates": ["biolink:affects"]}}}},
        ...     "parameters": {"timeout": 30}, "submitter": "infores:ars"}) == {
        ...     'nodes': 2, 'edges': 1, 'ids': ['CHEBI:6801'], 'id_count': 1,
        ...     'categories': ['biolink:Gene'], 'category_count': 1,
        ...     'predicates': ['biolink:affects'], 'predicate_count': 1,
        ...     'timeout': 30, 'submitter': 'infores:ars'}
        True
        >>> summarize_query({"message": {}})
        {'nodes': 0, 'edges': 0, 'ids': [], 'id_count': 0, 'categories': [], 'category_count': 0, 'predicates': [], 'predicate_count': 0}
    """
    message = query.get("message") or {}
    query_graph: Mapping[str, Any] = message.get("query_graph") or {}
    nodes = query_graph.get("nodes") or {}
    edges = query_graph.get("edges") or {}
    ids = [i for node in nodes.values() for i in (node.get("ids") or [])]
    categories = [c for node in nodes.values() for c in (node.get("categories") or [])]
    predicates = [p for edge in edges.values() for p in (edge.get("predicates") or [])]
    summary: dict = {
        "nodes": len(nodes),
        "edges": len(edges),
        "ids": ids[:3],
        "id_count": len(ids),
        "categories": categories[:3],
        "category_count": len(categories),
        "predicates": predicates[:3],
        "predicate_count": len(predicates),
    }
    parameters = query.get("parameters") or {}
    if "timeout" in parameters:
        summary["timeout"] = parameters["timeout"]
    submitter = query.get("submitter")
    if isinstance(submitter, str) and submitter.strip():
        summary["submitter"] = submitter.strip()[:_SUBMITTER_MAX]
    return summary


#: Request parameters that do not change what a query does, left out of its
#: fingerprint so a resubmission with a new timeout is still recognised.
_UNFINGERPRINTED_PARAMETERS = frozenset({"timeout", "log_level", "bypass_cache"})


def query_fingerprint(query: QueryDict) -> str:
    """A hash of what a query asks the graph to do, to recognise it when resent.

    The message, workflow and parameters, keys sorted, without the
    parameters that leave the work unchanged (``timeout``, ``log_level``,
    ``bypass_cache``) or any other top-level key (``callback``,
    ``submitter``).  Computed on the query as the API normalized it, which
    is the query the job carries, so the API and the workers agree.

    Examples:
        >>> q = {"message": {"query_graph": {"nodes": {"n0": {"ids": ["A:1"]}}}}}
        >>> resent = dict(q, parameters={"timeout": 30}, submitter="ars")
        >>> query_fingerprint(q) == query_fingerprint(resent)
        True
        >>> other = {"message": {"query_graph": {"nodes": {"n0": {"ids": ["A:2"]}}}}}
        >>> query_fingerprint(q) == query_fingerprint(other)
        False
    """
    parameters = {
        k: v
        for k, v in (query.get("parameters") or {}).items()
        if k not in _UNFINGERPRINTED_PARAMETERS
    }
    canonical = orjson.dumps(
        {
            "message": query.get("message") or {},
            "workflow": query.get("workflow"),
            "parameters": parameters,
        },
        option=orjson.OPT_SORT_KEYS,
    )
    return hashlib.sha256(canonical).hexdigest()[:32]


def _quarantine_key(stream: str, fingerprint: str) -> str:
    return f"{stream}:quarantine:{fingerprint}"


@dataclass(frozen=True)
class Quarantined:
    """A query refused because the same query was dead-lettered recently.

    Attributes:
        job_id: The dead-lettered job it matches.
        remaining_s: How much longer the quarantine lasts.
    """

    job_id: str
    remaining_s: float

    def reason(self) -> str:
        """Why the query is refused, for the client."""
        return (
            f"This query matches job {self.job_id}, which crashed the workers "
            "that ran it and was dead-lettered. It is refused for another "
            f"{self.remaining_s:.0f}s rather than run again."
        )


def _quarantined(reply: list) -> Optional[Quarantined]:
    """A ``GET`` and ``PTTL`` of a quarantine key, as a :class:`Quarantined`."""
    job_id = _optional_bytes(reply[0])
    if job_id is None:
        return None
    return Quarantined(job_id.decode(), max(int(reply[1]), 0) / 1000.0)


def _decode(fields: Fields) -> dict[str, str]:
    """A Redis hash or stream entry as ``str`` keys and values."""
    return {k.decode(): v.decode() for k, v in fields.items()}


# ---------------------------------------------------------------------------
# Redis replies
# ---------------------------------------------------------------------------
#
# redis-py types each reply for both ``decode_responses`` settings at once
# (``bytes | str``), and older releases for the sync and async clients at
# once (``Awaitable | Any``).  Every client here has ``decode_responses``
# off, so each helper below gives one reply shape the types it really has.
# They tell the type checker only: nothing is checked at runtime.

Fields = dict[bytes, bytes]
"""A Redis hash, or a stream entry's fields."""

StreamEntry = tuple[bytes, Fields]
"""A stream entry as ``(entry_id, fields)``."""


class PendingEntry(TypedDict):
    """One entry of an ``XPENDING key group start end count`` reply."""

    message_id: bytes
    consumer: bytes
    time_since_delivered: int
    times_delivered: int


def _bytes(reply: object) -> bytes:
    """A bulk string reply: ``XADD``'s entry id."""
    return cast(bytes, reply)


def _optional_bytes(reply: object) -> Optional[bytes]:
    """A bulk string reply, nil for a missing key: ``GET``, ``GETDEL``."""
    return cast(Optional[bytes], reply)


def _bytes_list(reply: object) -> list[bytes]:
    """An array of bulk strings: ``ZRANGE`` and ``ZREVRANGE`` members."""
    return cast(list[bytes], reply)


def _optional_bytes_list(reply: object) -> list[Optional[bytes]]:
    """An array of bulk strings, nil for a missing key: ``MGET``."""
    return cast(list[Optional[bytes]], reply)


def _hash(reply: object) -> Fields:
    """An ``HGETALL`` reply, empty for a missing key."""
    return cast(Fields, reply)


def _entries(reply: object) -> list[StreamEntry]:
    """An ``XRANGE`` or ``XREVRANGE`` reply."""
    return cast(list[StreamEntry], reply)


def _read_entries(reply: object) -> list[tuple[bytes, list[StreamEntry]]]:
    """An ``XREADGROUP`` reply: ``(stream, entries)`` per stream read."""
    return cast(list[tuple[bytes, list[StreamEntry]]], reply)


def _claimed_entries(reply: object) -> list[tuple[bytes, Optional[Fields]]]:
    """The entries an ``XAUTOCLAIM`` reply claimed.

    Redis 6.2 reports an entry deleted from the stream with nil fields.
    """
    return cast(list[tuple[bytes, Optional[Fields]]], cast(list, reply)[1])


def _pending(reply: object) -> list[PendingEntry]:
    """An ``XPENDING key group start end count`` reply, as redis-py parses it."""
    return cast(list[PendingEntry], reply)


# ---------------------------------------------------------------------------
# Redis health: is the queue safe in this Redis, and what took it if not
# ---------------------------------------------------------------------------

#: Commands that remove a stream or its group wholesale.  Gandalf itself never
#: sends them (it deletes only its own result and bookkeeping keys), so a
#: non-zero count since Redis started points at a person or another client.
_DESTRUCTIVE_COMMANDS = ("flushall", "flushdb", "xgroup|destroy")

#: A Redis that started less than this long before the queue was found
#: missing is taken to have lost it by restarting.
RECENT_RESTART_SECONDS = 600.0


@dataclass(frozen=True)
class RedisHealth:
    """What Redis says about itself that decides whether the queue survives.

    Attributes:
        run_id: Changes every time the server process starts.
        uptime_s: Seconds since it started.
        evicted_keys: Keys removed under ``maxmemory`` since it started.
        maxmemory: The memory limit in bytes, 0 for none.
        maxmemory_policy: What Redis does at that limit.
        aof_enabled: Whether every write goes to the append-only file.
        save: The RDB snapshot schedule (``""`` for none), or None when
            ``CONFIG GET`` is not allowed (some managed Redis services).
        used_memory: Bytes in use.
        destructive_calls: Calls since start of each of
            ``FLUSHALL``, ``FLUSHDB`` and ``XGROUP DESTROY`` that were made.
    """

    run_id: str
    uptime_s: float
    evicted_keys: int
    maxmemory: int
    maxmemory_policy: str
    aof_enabled: bool
    save: Optional[str]
    used_memory: int = 0
    destructive_calls: dict[str, int] = field(default_factory=dict)

    @classmethod
    def read(cls, client: redis.Redis) -> "RedisHealth":
        """Ask *client*'s server (``INFO``, and ``CONFIG GET save`` if allowed)."""
        info = client.info("everything")
        try:
            save: Optional[str] = _decode_str(client.config_get("save").get("save"))
        except redis.ResponseError:
            save = None
        calls = {}
        for command in _DESTRUCTIVE_COMMANDS:
            stat = info.get(f"cmdstat_{command}")
            if stat and int(stat.get("calls", 0)):
                calls[command.replace("|", " ").upper()] = int(stat["calls"])
        return cls(
            run_id=str(info.get("run_id", "")),
            uptime_s=float(info.get("uptime_in_seconds", 0)),
            evicted_keys=int(info.get("evicted_keys", 0)),
            maxmemory=int(info.get("maxmemory", 0)),
            maxmemory_policy=str(info.get("maxmemory_policy", "")),
            aof_enabled=bool(int(info.get("aof_enabled", 0))),
            save=save,
            used_memory=int(info.get("used_memory", 0)),
            destructive_calls=calls,
        )

    @property
    def persistent(self) -> Optional[bool]:
        """Whether the data survives a restart: None when it cannot be told.

        Examples:
            >>> RedisHealth("r", 1, 0, 0, "noeviction", True, "").persistent
            True
            >>> RedisHealth("r", 1, 0, 0, "noeviction", False, "").persistent
            False
            >>> RedisHealth("r", 1, 0, 0, "noeviction", False, None).persistent is None
            True
        """
        if self.aof_enabled:
            return True
        if self.save is None:
            return None
        return bool(self.save.strip())

    def problems(self) -> list[str]:
        """What, in this configuration, can make Redis lose the queue.

        The queue's stream has no TTL, so a ``volatile-*`` policy never
        evicts it; ``allkeys-*`` can, and does under memory pressure.

        Examples:
            >>> RedisHealth("r", 1, 0, 0, "noeviction", True, "").problems()
            []
            >>> for p in RedisHealth("r", 1, 0, 2**30, "allkeys-lru", False, "").problems():
            ...     print(p)
            maxmemory-policy is allkeys-lru: Redis evicts any key, the job stream and its consumer group included, when it reaches maxmemory; set it to noeviction
            persistence is off (appendonly no, no RDB snapshots): a Redis restart empties the queue; set appendonly yes
        """
        problems = []
        if self.maxmemory_policy.startswith("allkeys-"):
            problems.append(
                f"maxmemory-policy is {self.maxmemory_policy}: Redis evicts any "
                "key, the job stream and its consumer group included, when it "
                "reaches maxmemory; set it to noeviction"
            )
        if not self.aof_enabled:
            if self.save is None:
                problems.append(
                    "appendonly is off and the RDB schedule cannot be read "
                    "(CONFIG GET refused): a Redis restart may lose the queue; "
                    "set appendonly yes"
                )
            elif not self.save.strip():
                problems.append(
                    "persistence is off (appendonly no, no RDB snapshots): a "
                    "Redis restart empties the queue; set appendonly yes"
                )
            else:
                problems.append(
                    f"appendonly is off (RDB snapshots only, save {self.save!r}): "
                    "a Redis restart loses every job added since the last "
                    "snapshot; set appendonly yes"
                )
        return problems

    def explain_loss(self) -> str:
        """The likeliest reason the queue's keys are gone, given this state.

        Examples:
            >>> RedisHealth("r", 30, 0, 0, "noeviction", False, "").explain_loss()
            'Redis restarted 30s ago and keeps no data across restarts (persistence is off)'
            >>> RedisHealth("r", 9e5, 4, 1, "allkeys-lru", True, "").explain_loss()
            'Redis has evicted 4 keys since it started (maxmemory-policy allkeys-lru)'
            >>> RedisHealth("r", 9e5, 0, 0, "noeviction", True, "",
            ...     destructive_calls={"FLUSHALL": 1}).explain_loss()
            'a client deleted it: FLUSHALL was called 1 time since Redis started'
        """
        reasons = []
        if self.uptime_s < RECENT_RESTART_SECONDS:
            kept = {
                True: "with persistence on, so it was gone before the restart "
                "or the data files were not kept",
                False: "and keeps no data across restarts (persistence is off)",
                None: "(persistence could not be read)",
            }[self.persistent]
            reasons.append(f"Redis restarted {self.uptime_s:.0f}s ago {kept}")
        if self.evicted_keys:
            reasons.append(
                f"Redis has evicted {self.evicted_keys} keys since it started "
                f"(maxmemory-policy {self.maxmemory_policy})"
            )
        if self.destructive_calls:
            reasons.append(
                "a client deleted it: "
                + ", ".join(
                    f"{command} was called {n} time{'s' if n != 1 else ''}"
                    for command, n in self.destructive_calls.items()
                )
                + " since Redis started"
            )
        if not reasons:
            return (
                "no restart, eviction or flush seen: a client deleted the key "
                "(DEL/UNLINK/RENAME, or EXPIRE on it)"
            )
        return "; ".join(reasons)

    def as_dict(self) -> dict:
        """JSON-able, with :meth:`problems`, for the status page."""
        data = asdict(self)
        data["persistent"] = self.persistent
        data["problems"] = self.problems()
        return data


def _decode_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode()
    return "" if value is None else str(value)


def _describe_redis(client: redis.Redis) -> str:
    """host:port/db of *client*, without credentials, for log lines."""
    kw = client.connection_pool.connection_kwargs
    if "path" in kw:
        return f"unix:{kw['path']}"
    return f"{kw.get('host', '?')}:{kw.get('port', '?')}/{kw.get('db', 0)}"


def wait_for_redis(
    client: redis.Redis,
    stop: Optional[threading.Event] = None,
    *,
    max_delay: float = 5.0,
    report_every: float = 30.0,
) -> bool:
    """Block until Redis answers PING; at startup, before anything else.

    Redis that is not up yet, or still loading its append-only file
    (``LOADING``), is waited out quietly: one warning when the wait starts,
    one line every *report_every* seconds while it lasts, and one when Redis
    answers, rather than a line or a crash per attempt.

    Args:
        client: The Redis to wait for.
        stop: Ends the wait early when set (a stop signal).
        max_delay: Longest pause between attempts.
        report_every: Seconds between "still waiting" lines.

    Returns:
        True once Redis answered; False if *stop* was set first.
    """
    stop = stop if stop is not None else threading.Event()
    started = time.monotonic()
    last_report = None
    delay = 0.25
    while True:
        try:
            client.ping()
        except redis.RedisError as exc:
            now = time.monotonic()
            reason = f"{type(exc).__name__}: {exc}"
            if last_report is None:
                logger.warning(
                    "Waiting for Redis at %s (%s)", _describe_redis(client), reason
                )
                last_report = now
            elif now - last_report >= report_every:
                logger.warning(
                    "Still waiting for Redis at %s after %.0fs (%s)",
                    _describe_redis(client),
                    now - started,
                    reason,
                )
                last_report = now
            if stop.wait(delay):
                return False
            delay = min(delay * 2, max_delay)
            continue
        if last_report is not None:
            logger.info(
                "Redis at %s is up after %.0fs",
                _describe_redis(client),
                time.monotonic() - started,
            )
        return True


def log_redis_problems(client: redis.Redis) -> Optional[RedisHealth]:
    """Log, as errors, every way this Redis can lose the queue; at startup.

    Returns the health read, or None if Redis could not be asked (that is
    the caller's Redis-unavailable path, not this check's).
    """
    try:
        health = RedisHealth.read(client)
    except redis.RedisError as exc:
        logger.warning(
            "Redis not reachable yet, its configuration is not checked at "
            "startup: %s",
            exc,
        )
        return None
    for problem in health.problems():
        logger.error("Redis can lose the job queue: %s", problem)
    return health


# ---------------------------------------------------------------------------
# Queue
# ---------------------------------------------------------------------------


class JobQueue:
    """The Redis Stream of jobs and its consumer group.

    Args:
        client: A ``redis.Redis`` returning bytes (``decode_responses`` off).
        stream: Stream key the jobs go on.
        group: Consumer group the workers read through.
        dead_stream: Where jobs over the delivery limit are moved.
        max_deliveries: Deliveries a job may have before it is dead-lettered.
        claim_idle_seconds: Idle time after which a pending job is taken over.
        quarantine_seconds: How long a dead-lettered job's query is refused
            if sent again (0: never refused).
    """

    def __init__(
        self,
        client: redis.Redis,
        *,
        stream: str,
        group: str,
        dead_stream: str,
        max_deliveries: int,
        claim_idle_seconds: float,
        quarantine_seconds: float = 0.0,
    ):
        self._r = client
        self.stream = stream
        self.group = group
        self.dead_stream = dead_stream
        self.max_deliveries = max_deliveries
        self.claim_idle_ms = int(claim_idle_seconds * 1000)
        self.quarantine_ms = int(quarantine_seconds * 1000)
        #: Called with the likely cause when this process finds the group
        #: gone and recreates it; the API and the worker post an alert.
        self.on_recreated: Optional[Callable[[str], None]] = None

    @classmethod
    def from_settings(cls, client: Optional[redis.Redis] = None) -> "JobQueue":
        """A queue on the configured stream, group and limits."""
        return cls(
            client if client is not None else redis_client(),
            stream=settings.queue_stream,
            group=settings.queue_group,
            dead_stream=settings.queue_dead_stream,
            max_deliveries=settings.queue_max_deliveries,
            claim_idle_seconds=settings.queue_claim_idle_seconds,
            quarantine_seconds=settings.queue_quarantine_seconds,
        )

    @property
    def client(self) -> redis.Redis:
        """The underlying Redis client."""
        return self._r

    def ping(self) -> bool:
        """Whether Redis answers; the API's readiness check."""
        return bool(self._r.ping())

    def ensure_group(self) -> bool:
        """Create the stream and consumer group if they do not exist yet.

        Idempotent: Redis answers ``BUSYGROUP`` for a group that exists, and
        that is the only error swallowed here.  The group starts at the
        stream's beginning, so jobs added to a stream that had no group
        (the API's ``XADD`` recreates a lost stream, but not its group) are
        delivered.

        Returns:
            Whether this call created the group.  When several processes
            race to recreate a lost group exactly one gets True.
        """
        try:
            self._r.xgroup_create(self.stream, self.group, id="0", mkstream=True)
        except redis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise
            return False
        return True

    def ensure_group_at_startup(self) -> None:
        """:meth:`ensure_group`, logging whether the group was there already."""
        if self.ensure_group():
            logger.info(
                "Created consumer group %s on %s (a new Redis, or one that "
                "lost the queue while nothing was running)",
                self.group,
                self.stream,
            )

    def recover_group(self) -> Optional[str]:
        """Recreate a lost group, and say (log, alert) why it was lost.

        Called when a group command answers ``NOGROUP`` or the monitor
        finds the group missing.  Only the process whose ``XGROUP CREATE``
        wins reports it, so a loss is one log line and one alert however
        many processes notice it.

        Returns:
            The likely cause if this call recreated the group, else None.
        """
        if not self.ensure_group():
            return None
        try:
            cause = RedisHealth.read(self._r).explain_loss()
        except redis.RedisError as exc:
            cause = f"unknown (could not read Redis's state: {exc})"
        logger.error(
            "The job queue's consumer group %s on %s was gone and has been "
            "recreated; any job that was waiting or running when it went is "
            "lost. Likely cause: %s",
            self.group,
            self.stream,
            cause,
        )
        if self.on_recreated is not None:
            try:
                self.on_recreated(cause)
            except Exception:  # an alert failing must not stop the queue
                logger.exception("Reporting the recreated queue failed")
        return cause

    def check_group(self) -> Optional[str]:
        """Recreate the group if it is missing; the monitor's look.

        Returns:
            The likely cause if the group was missing and this call
            recreated it, else None.
        """
        groups = _groups_or_none(lambda: self._r.xinfo_groups(self.stream))
        if any(g["name"] == self.group.encode() for g in groups):
            return None
        return self.recover_group()

    def _regrouping(self, command: Callable[[], _T]) -> _T:
        """Run *command*, recreating the group once if Redis lost it.

        The stream and group are made at startup (:meth:`ensure_group`), but
        a Redis restart without persistence, a ``FLUSHALL`` or an evicted key
        takes both away while the processes run.  Every group command then
        fails with ``NOGROUP``, forever: workers take nothing and the monitor
        cannot look.  Recreating the group here lets them carry on; jobs the
        API added since are on the stream and are delivered from its start.
        """
        try:
            return command()
        except redis.ResponseError as exc:
            if not _is_nogroup(exc):
                raise
            self.recover_group()
            return command()

    def trim(self) -> int:
        """Drop entries every worker is done with; returns how many went.

        An acknowledged entry stays on a stream until it is trimmed, so
        without this the stream grows by every job ever run, and with it
        Redis's memory, toward ``maxmemory`` (where an ``allkeys-*`` policy
        evicts the stream itself) or the container's limit.  Kept: every
        entry not yet delivered and every one still pending, i.e. everything
        from the oldest pending entry, or from just after the group's
        last-delivered id if nothing is pending.  Never trimming past the
        last-delivered id also keeps the group's ``lag``, which KEDA scales
        on, exact.
        """
        groups = _groups_or_none(lambda: self._r.xinfo_groups(self.stream))
        info = next((g for g in groups if g["name"] == self.group.encode()), None)
        if info is None:
            return 0  # no group: nothing is known to be done with
        last_delivered = _bytes(info["last-delivered-id"])
        if last_delivered == b"0-0":
            return 0  # nothing delivered yet
        ms, seq = _stream_id(last_delivered)
        keep_from = (ms, seq + 1)  # everything delivered is done ...
        if int(info["pending"]):
            oldest = self._r.xpending(self.stream, self.group).get("min")
            if oldest is not None:  # ... except what is still running
                keep_from = min(keep_from, _stream_id(_bytes(oldest)))
        minid = f"{keep_from[0]}-{keep_from[1]}"
        return int(self._r.xtrim(self.stream, minid=minid, approximate=False))

    def enqueue(self, job: Job) -> str:
        """Put *job* on the stream and return its entry id."""
        entry_id = _bytes(self._r.xadd(self.stream, {b"job": job.to_bytes()}))
        return entry_id.decode()

    def receive(self, consumer: str, block_seconds: float) -> Optional[Delivery]:
        """Take the next job for *consumer*, or None if none arrived in time.

        A pending job another worker left idle for longer than
        ``claim_idle_seconds`` is taken first; otherwise the call blocks up to
        *block_seconds* for a new entry.
        """
        stale = self._regrouping(lambda: self._claim_stale(consumer))
        if stale is not None:
            return stale
        response = _read_entries(
            self._regrouping(
                lambda: self._r.xreadgroup(
                    self.group,
                    consumer,
                    {self.stream: ">"},
                    count=1,
                    block=int(blocking_slice(self._r, block_seconds) * 1000),
                )
            )
        )
        if not response:
            return None
        entry_id, fields = response[0][1][0]
        return Delivery(entry_id, Job.from_bytes(fields[b"job"]), deliveries=1)

    def _claim_stale(self, consumer: str) -> Optional[Delivery]:
        """Take over one pending job whose worker went quiet, if there is one."""
        entries = _claimed_entries(
            self._r.xautoclaim(
                self.stream,
                self.group,
                consumer,
                min_idle_time=self.claim_idle_ms,
                start_id="0-0",
                count=1,
            )
        )
        if not entries:
            return None
        entry_id, fields = entries[0]
        if fields is None:
            # Redis 6.2 reports an entry deleted from the stream this way;
            # 7.0 drops it from the group itself.  Nothing to run.
            self._r.xack(self.stream, self.group, entry_id)
            return None
        deliveries = self._deliveries(entry_id)
        job = Job.from_bytes(fields[b"job"])
        if deliveries > self.max_deliveries:
            logger.error(
                "job %s delivered %d times (limit %d): dead-lettering it",
                job.job_id,
                deliveries,
                self.max_deliveries,
            )
            self._dead_letter(entry_id, fields, deliveries)
            return Delivery(entry_id, job, deliveries, poisoned=True)
        # A copy of a query dead-lettered while this one was running: it has
        # just killed a worker too, so it is not given another.
        quarantined = self.quarantined(job.query)
        if quarantined is not None:
            logger.error(
                "job %s matches dead-lettered job %s and was abandoned by its "
                "worker: dead-lettering it",
                job.job_id,
                quarantined.job_id,
            )
            self._dead_letter(entry_id, fields, deliveries)
            return Delivery(entry_id, job, deliveries, poisoned=True)
        logger.warning(
            "job %s taken over after %d earlier deliver%s",
            job.job_id,
            deliveries - 1,
            "y" if deliveries == 2 else "ies",
        )
        return Delivery(entry_id, job, deliveries)

    def _deliveries(self, entry_id: bytes) -> int:
        """How many times a pending entry has been delivered."""
        pending = _pending(
            self._r.xpending_range(
                self.stream, self.group, min=entry_id, max=entry_id, count=1
            )
        )
        return pending[0]["times_delivered"] if pending else 1

    def _dead_letter(self, entry_id: bytes, fields: Fields, deliveries: int) -> None:
        """Move an entry to the dead stream and quarantine its query."""
        job = Job.from_bytes(fields[b"job"])
        fingerprint = query_fingerprint(job.query)
        letter: dict[FieldT, EncodableT] = dict(fields.items())
        letter[b"source_id"] = entry_id
        letter[b"deliveries"] = str(deliveries).encode()
        letter[b"dead_at"] = repr(time.time()).encode()
        letter[b"fingerprint"] = fingerprint.encode()
        pipe = self._r.pipeline(transaction=True)
        pipe.xadd(self.dead_stream, letter)
        pipe.xack(self.stream, self.group, entry_id)
        if self.quarantine_ms > 0:
            pipe.set(
                _quarantine_key(self.stream, fingerprint),
                job.job_id,
                px=self.quarantine_ms,
            )
        pipe.execute()

    def quarantined(self, query: QueryDict) -> Optional[Quarantined]:
        """The recent dead letter *query* matches, if any (None when off)."""
        if self.quarantine_ms <= 0:
            return None
        key = _quarantine_key(self.stream, query_fingerprint(query))
        pipe = self._r.pipeline(transaction=False)
        pipe.get(key)
        pipe.pttl(key)
        return _quarantined(pipe.execute())

    def touch(self, entry_id: bytes, consumer: str) -> None:
        """Reset a running job's idle time so no other worker claims it.

        ``XCLAIM ... JUSTID`` re-assigns the entry to the same consumer and
        resets its idle clock without counting as a delivery.
        """
        self._regrouping(
            lambda: self._r.xclaim(
                self.stream,
                self.group,
                consumer,
                min_idle_time=0,
                message_ids=[entry_id],
                justid=True,
            )
        )

    def ack(self, entry_id: bytes) -> None:
        """Mark a job done: its result has been delivered."""
        self._regrouping(lambda: self._r.xack(self.stream, self.group, entry_id))

    def length(self) -> int:
        """Entries on the stream: waiting, running, and finished but not yet trimmed."""
        return int(self._r.xlen(self.stream))

    def oldest_waiting_s(self) -> float:
        """How long the oldest job no worker has taken yet has been waiting.

        A stream entry's id is the Redis server's clock, in milliseconds,
        when it was added, so the age is measured on that clock too: no
        skew between hosts.  Zero when every job has been taken.
        """
        last_delivered = b"0-0"
        for group in _groups_or_none(lambda: self._r.xinfo_groups(self.stream)):
            if group["name"] == self.group.encode():
                last_delivered = group["last-delivered-id"]
        entries = _entries(
            self._r.xrange(self.stream, min=b"(" + last_delivered, max="+", count=1)
        )
        if not entries:
            return 0.0
        entry_id = entries[0][0]
        added_ms = int(entry_id.split(b"-")[0])
        seconds, microseconds = self._r.time()
        return max(0.0, seconds + microseconds / 1e6 - added_ms / 1000.0)

    def pending_entries(self, count: int = 100) -> list[dict]:
        """The jobs delivered and not yet acknowledged, oldest first.

        Each is ``{"entry_id", "consumer", "idle_s", "deliveries"}``.
        """
        return [
            {
                "entry_id": entry["message_id"].decode(),
                "consumer": entry["consumer"].decode(),
                "idle_s": entry["time_since_delivered"] / 1000.0,
                "deliveries": entry["times_delivered"],
            }
            for entry in _pending(
                self._regrouping(
                    lambda: self._r.xpending_range(
                        self.stream, self.group, min="-", max="+", count=count
                    )
                )
            )
        ]

    def dead_letters(self, count: int = 20) -> list[dict]:
        """The most recent dead-lettered jobs, newest first.

        Each is ``{"entry_id", "job_id", "mode", "query", "deliveries",
        "dead_at", "fingerprint"}``; the fingerprint names the query's
        quarantine key, ``<stream>:quarantine:<fingerprint>``.
        """
        letters = []
        for entry_id, fields in _entries(
            self._r.xrevrange(self.dead_stream, count=count)
        ):
            job = Job.from_bytes(fields[b"job"])
            letters.append(
                {
                    "entry_id": entry_id.decode(),
                    "job_id": job.job_id,
                    "mode": job.mode,
                    "query": summarize_query(job.query),
                    "deliveries": int(fields[b"deliveries"]),
                    "dead_at": float(fields[b"dead_at"]),
                    "fingerprint": fields.get(b"fingerprint", b"").decode(),
                }
            )
        return letters

    def find_job(self, job_id: str, scan: int = 1000) -> Optional[tuple[str, Job]]:
        """A job still on a stream, whole, by its id or the start of it.

        Looks at the jobs in flight, then the dead letters (newest first),
        then the rest of the job stream: jobs waiting for a worker and
        finished ones not yet trimmed.  A finished job is gone once
        :meth:`trim` has run.

        Args:
            job_id: The job's id, or a prefix of it (the status page shows
                the first eight characters).
            scan: The most entries read from each stream.

        Returns:
            ``(state, job)``, the state being ``"running"``, ``"dead"`` or
            ``"queued"``; None when no job on a stream matches.
        """
        if not job_id:
            return None
        running = {entry["entry_id"].encode() for entry in self.pending_entries(scan)}
        found: Optional[tuple[str, Job]] = None
        for entry_id, fields in _entries(self._r.xrange(self.stream, count=scan)):
            job = Job.from_bytes(fields[b"job"])
            if job.job_id.startswith(job_id):
                if entry_id in running:
                    return "running", job
                found = found or ("queued", job)
        for _entry_id, fields in _entries(
            self._r.xrevrange(self.dead_stream, count=scan)
        ):
            job = Job.from_bytes(fields[b"job"])
            if job.job_id.startswith(job_id):
                return "dead", job
        return found

    def dead_letter_count(self) -> int:
        """How many jobs have been dead-lettered (the dead stream's length)."""
        return int(self._r.xlen(self.dead_stream))

    def stats(self) -> QueueStats:
        """Lag and pending counts of the consumer group (zero before it exists)."""
        return _group_stats(
            _groups_or_none(lambda: self._r.xinfo_groups(self.stream)), self.group
        )


def _is_nogroup(exc: redis.ResponseError) -> bool:
    """Whether *exc* is Redis saying the stream or its consumer group is missing."""
    return str(exc).startswith("NOGROUP")


def _stream_id(entry_id: bytes) -> tuple[int, int]:
    """A stream entry id as a comparable pair.

    Examples:
        >>> _stream_id(b"1700000000000-12") < _stream_id(b"1700000000001-0")
        True
    """
    ms, _, seq = entry_id.partition(b"-")
    return int(ms), int(seq or 0)


def _is_no_such_key(exc: redis.ResponseError) -> bool:
    """Whether *exc* is ``XINFO`` saying the stream does not exist."""
    return "no such key" in str(exc).lower() and not _is_nogroup(exc)


def _groups_or_none(command: Callable[[], Any]) -> list[dict]:
    """An ``XINFO GROUPS`` reply, empty when the stream does not exist."""
    try:
        return list(command())
    except redis.ResponseError as exc:
        if not _is_no_such_key(exc):
            raise
        return []


def _group_stats(groups: list[dict], group: str) -> QueueStats:
    """*group*'s lag and pending counts out of an ``XINFO GROUPS`` reply."""
    for info in groups:
        if info["name"] == group.encode():
            return QueueStats(
                lag=int(info.get("lag") or 0), pending=int(info["pending"])
            )
    return QueueStats(lag=0, pending=0)


class AsyncJobQueue:
    """The API's side of the job stream, on asyncio.

    What an API request needs from the stream -- put a job on it, check that
    Redis answers, read the group's counts -- without holding a thread while
    Redis answers.  The workers and the status page use :class:`JobQueue`.

    Args:
        client: A ``redis.asyncio.Redis`` returning bytes.
        stream: Stream key the jobs go on.
        group: Consumer group the workers read through.
        quarantine_seconds: As for :class:`JobQueue`; 0 refuses nothing.
    """

    def __init__(
        self,
        client: redis.asyncio.Redis,
        *,
        stream: str,
        group: str,
        quarantine_seconds: float = 0.0,
    ):
        self._r = client
        self.stream = stream
        self.group = group
        self.quarantine_ms = int(quarantine_seconds * 1000)

    @classmethod
    def from_settings(
        cls, client: Optional[redis.asyncio.Redis] = None
    ) -> "AsyncJobQueue":
        """A queue on the configured stream and group."""
        return cls(
            client if client is not None else async_redis_client(),
            stream=settings.queue_stream,
            group=settings.queue_group,
            quarantine_seconds=settings.queue_quarantine_seconds,
        )

    @property
    def client(self) -> redis.asyncio.Redis:
        """The underlying Redis client."""
        return self._r

    async def ping(self) -> bool:
        """Whether Redis answers; the API's readiness check."""
        return bool(await self._r.ping())

    async def enqueue(self, job: Job) -> str:
        """Put *job* on the stream and return its entry id."""
        entry_id = _bytes(await self._r.xadd(self.stream, {b"job": job.to_bytes()}))
        return entry_id.decode()

    async def quarantined(self, query: QueryDict) -> Optional[Quarantined]:
        """The recent dead letter *query* matches, if any (None when off)."""
        if self.quarantine_ms <= 0:
            return None
        key = _quarantine_key(self.stream, query_fingerprint(query))
        pipe = self._r.pipeline(transaction=False)
        pipe.get(key)
        pipe.pttl(key)
        return _quarantined(await pipe.execute())

    async def stats(self) -> QueueStats:
        """Lag and pending counts of the consumer group (zero before it exists)."""
        try:
            groups = await self._r.xinfo_groups(self.stream)
        except redis.ResponseError as exc:
            if not _is_no_such_key(exc):
                raise
            groups = []
        return _group_stats(groups, self.group)


# ---------------------------------------------------------------------------
# Result store
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StoredResult:
    """A job's answer as the store holds it.

    Attributes:
        compressed: The serialized response as one zstd frame.
        size: Its uncompressed length in bytes.
        http_status: The status the API should answer with.
    """

    compressed: bytes
    size: int
    http_status: int

    def decompress(self) -> bytes:
        """The serialized response."""
        body: bytes = zstandard.ZstdDecompressor().decompress(
            self.compressed, max_output_size=self.size
        )
        return body


class _ResultKeys:
    """The keys a job's result lives under, shared by writer and reader."""

    prefix: str

    def _key(self, job_id: str, suffix: str) -> str:
        return f"{self.prefix}:{job_id}:{suffix}"

    def _chunk_keys(self, job_id: str, meta: Fields) -> list[str]:
        """The chunk keys a result's ``meta`` hash describes (none without it)."""
        n_chunks = int(meta[b"chunks"]) if meta else 0
        return [self._key(job_id, f"chunk:{n}") for n in range(n_chunks)]


class ResultStore(_ResultKeys):
    """Results of ``/query`` jobs, kept in Redis until the API collects them.

    A result is one zstd frame stored in ``chunk_bytes`` pieces under
    ``<prefix>:<job_id>:chunk:<n>``, described by a ``<prefix>:<job_id>:meta``
    hash, and announced by a push onto ``<prefix>:<job_id>:done`` that the
    waiting API process blocks on.  Every key carries the TTL, so a result
    nobody collects (the client gave up) expires on its own.

    This is the side the worker writes with; the API collects results with
    a :class:`ResultReader` on the same keys.

    Args:
        client: A ``redis.Redis`` returning bytes.
        prefix: Key prefix.
        ttl_seconds: How long an uncollected result lives.
        chunk_bytes: Largest value written to one key.
        zstd_level: Compression level for the stored frame.
    """

    def __init__(
        self,
        client: redis.Redis,
        *,
        prefix: str = "gandalf:result",
        ttl_seconds: int,
        chunk_bytes: int,
        zstd_level: int,
    ):
        self._r = client
        self.prefix = prefix
        self.ttl = ttl_seconds
        self.chunk_bytes = chunk_bytes
        self.zstd_level = zstd_level

    @classmethod
    def from_settings(cls, client: Optional[redis.Redis] = None) -> "ResultStore":
        """A store with the configured TTL, chunk size and compression level."""
        return cls(
            client if client is not None else redis_client(),
            ttl_seconds=settings.result_ttl_seconds,
            chunk_bytes=settings.result_chunk_bytes,
            zstd_level=settings.compress_zstd_level,
        )

    def put(self, job_id: str, body: bytes, *, http_status: int = 200) -> int:
        """Store a serialized response and wake the waiter.

        Returns:
            The compressed size in bytes.
        """
        compressed = zstandard.ZstdCompressor(level=self.zstd_level).compress(body)
        chunks = [
            compressed[i : i + self.chunk_bytes]
            for i in range(0, len(compressed), self.chunk_bytes)
        ] or [b""]
        pipe = self._r.pipeline(transaction=False)
        for n, chunk in enumerate(chunks):
            pipe.set(self._key(job_id, f"chunk:{n}"), chunk, ex=self.ttl)
        meta = self._key(job_id, "meta")
        pipe.hset(
            meta,
            mapping={
                "chunks": len(chunks),
                "size": len(body),
                "compressed_size": len(compressed),
                "http_status": http_status,
                "content_encoding": "zstd",
            },
        )
        pipe.expire(meta, self.ttl)
        done = self._key(job_id, "done")
        pipe.rpush(done, b"1")
        pipe.expire(done, self.ttl)
        pipe.execute()
        return len(compressed)


class ResultReader(_ResultKeys):
    """The API's side of the :class:`ResultStore`, on asyncio.

    Waits for a job's result, collects it and drops it, without holding a
    thread while it waits: a ``/query`` can wait for as long as its budget
    allows.  Each wait does hold a connection for its ``BLPOP``, so waits
    can have a client of their own, its pool sized for them, and never take
    the connections that enqueue jobs and answer ``/ready``.

    Args:
        client: A ``redis.asyncio.Redis`` returning bytes, for collecting
            and dropping results.
        wait_client: The client the waits block on; *client* by default.
        prefix: Key prefix, as the writing :class:`ResultStore` has it.
    """

    def __init__(
        self,
        client: redis.asyncio.Redis,
        *,
        wait_client: Optional[redis.asyncio.Redis] = None,
        prefix: str = "gandalf:result",
    ):
        self._r = client
        self._waits = wait_client if wait_client is not None else client
        self.prefix = prefix

    @classmethod
    def from_settings(
        cls, client: Optional[redis.asyncio.Redis] = None
    ) -> "ResultReader":
        """A reader of the configured result store.

        Its waits get a client of their own, with a pool of
        ``queue_max_waiting`` connections.
        """
        return cls(
            client if client is not None else async_redis_client(),
            wait_client=async_redis_client(max_connections=settings.queue_max_waiting),
        )

    @property
    def client(self) -> redis.asyncio.Redis:
        """The client results are collected and dropped with."""
        return self._r

    @property
    def wait_client(self) -> redis.asyncio.Redis:
        """The client the waits block on."""
        return self._waits

    async def wait(self, job_id: str, timeout: float) -> Optional[StoredResult]:
        """Wait until the job's result is stored, or *timeout* seconds pass.

        Returns:
            The result, or None if it did not arrive in time.
        """
        key = self._key(job_id, "done")
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            # BLPOP's zero means "forever", so the shortest wait is one tick;
            # each wait stays under the socket timeout (blocking_slice).
            popped = await self._waits.blpop(
                [key], timeout=max(blocking_slice(self._waits, remaining), 0.01)
            )
            if popped is not None:
                return await self.get(job_id)

    async def get(self, job_id: str) -> Optional[StoredResult]:
        """The stored result, or None if there is none (or it expired)."""
        meta = _hash(await self._r.hgetall(self._key(job_id, "meta")))
        if not meta:
            return None
        chunks = _optional_bytes_list(
            await self._r.mget(self._chunk_keys(job_id, meta))
        )
        present = [chunk for chunk in chunks if chunk is not None]
        if len(present) < len(chunks):
            return None
        return StoredResult(
            compressed=b"".join(present),
            size=int(meta[b"size"]),
            http_status=int(meta[b"http_status"]),
        )

    async def delete(self, job_id: str) -> None:
        """Drop a collected result rather than wait for its TTL."""
        meta = _hash(await self._r.hgetall(self._key(job_id, "meta")))
        await self._r.delete(
            self._key(job_id, "meta"),
            self._key(job_id, "done"),
            *self._chunk_keys(job_id, meta),
        )


# ---------------------------------------------------------------------------
# Status: worker registry and job history
# ---------------------------------------------------------------------------


class WorkerRegistry:
    """What each worker last reported about itself.

    A worker writes a hash under ``<prefix>:<name>`` with a TTL and its name
    into a sorted set scored by the report time; a worker that stops
    reporting (it died, or was scaled away without a clean exit) drops out
    when its hash expires.

    Args:
        client: A ``redis.Redis`` returning bytes.
        prefix: Key prefix.
        ttl_seconds: How long a report stays valid without a refresh.
    """

    def __init__(
        self, client: redis.Redis, *, prefix: str = "gandalf:worker", ttl_seconds: float
    ):
        self._r = client
        self.prefix = prefix
        self.ttl = ttl_seconds
        self._index = f"{prefix}:index"

    @classmethod
    def from_settings(cls, client: Optional[redis.Redis] = None) -> "WorkerRegistry":
        """A registry whose reports outlive a few missed keepalives."""
        return cls(
            client if client is not None else redis_client(),
            ttl_seconds=settings.queue_claim_idle_seconds,
        )

    @property
    def client(self) -> redis.Redis:
        """The underlying Redis client."""
        return self._r

    def report(self, name: str, **fields: object) -> None:
        """Record *fields* as *name*'s current state (replacing the last report)."""
        now = time.time()
        mapping: dict[FieldT, EncodableT] = {k: _field(v) for k, v in fields.items()}
        mapping["name"] = name
        mapping["last_seen"] = repr(now)
        key = f"{self.prefix}:{name}"
        pipe = self._r.pipeline(transaction=True)
        pipe.delete(key)
        pipe.hset(key, mapping=mapping)
        pipe.pexpire(key, int(self.ttl * 1000))
        pipe.zadd(self._index, {name: now})
        pipe.execute()

    def get(self, name: str) -> Optional[dict]:
        """*name*'s live report, or None if it has none (never ran, or expired)."""
        fields = _hash(self._r.hgetall(f"{self.prefix}:{name}"))
        return _typed_report(_decode(fields)) if fields else None

    def record_last_words(self, name: str, text: str, ttl_seconds: int = 3600) -> None:
        """Keep why *name* is dying, for its next incarnation to report."""
        self._r.set(f"{self.prefix}:{name}:last_words", text, ex=ttl_seconds)

    def last_words(self, name: str) -> str:
        """What *name*'s previous incarnation recorded as it died, consumed."""
        words = _optional_bytes(self._r.getdel(f"{self.prefix}:{name}:last_words"))
        return words.decode() if words else ""

    def forget(self, name: str) -> None:
        """Drop *name*'s report (a clean exit)."""
        pipe = self._r.pipeline(transaction=True)
        pipe.delete(f"{self.prefix}:{name}")
        pipe.zrem(self._index, name)
        pipe.execute()

    def workers(self) -> list[dict]:
        """Every worker with a live report, most recently seen first."""
        names = _bytes_list(self._r.zrevrange(self._index, 0, -1))
        reports = []
        for raw_name in names:
            name = raw_name.decode()
            fields = _hash(self._r.hgetall(f"{self.prefix}:{name}"))
            if not fields:
                self._r.zrem(self._index, name)  # expired: gone for good
                continue
            reports.append(_typed_report(_decode(fields)))
        return reports


def _field(value: object) -> str:
    """A report value as the string Redis stores."""
    if isinstance(value, (dict, list)):
        data: bytes = orjson.dumps(value)
        return data.decode()
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


_NUMERIC_REPORT_FIELDS = frozenset(
    {
        "pid",
        "jobs_done",
        "started_at",
        "last_seen",
        "job_started_at",
        "rss_anon_kb",
        "startup_anon_kb",
        "max_jobs",
    }
)


def _typed_report(report: dict) -> dict:
    """Numbers back to numbers and the query summary back to a dict."""
    typed: dict = {}
    for key, value in report.items():
        if key in _NUMERIC_REPORT_FIELDS and value != "":
            typed[key] = float(value) if "." in value else int(value)
        elif key == "job_query" and value:
            typed[key] = orjson.loads(value)
        else:
            typed[key] = value
    return typed


#: Latency histogram resolution: buckets per decade of seconds.  Twenty
#: makes each bucket about 12% wide, so a percentile read from one is within
#: about 6% of the true value.
LATENCY_BUCKETS_PER_DECADE = 20
_LATENCY_MIN_BUCKET = -4 * LATENCY_BUCKETS_PER_DECADE  # 0.1 ms and below
_LATENCY_MAX_BUCKET = 6 * LATENCY_BUCKETS_PER_DECADE  # 10^6 s and above


def latency_bucket(seconds: float) -> int:
    """The histogram bucket *seconds* falls in: ``floor(20 log10 s)``, clamped.

    Bucket ``i`` holds ``[10^(i/20), 10^((i+1)/20))`` seconds.

    Examples:
        >>> latency_bucket(1.0), latency_bucket(10.0), latency_bucket(0.5)
        (0, 20, -7)
        >>> latency_bucket(0.0) == latency_bucket(1e-9) == -80
        True
    """
    if seconds <= 0:
        return _LATENCY_MIN_BUCKET
    index = math.floor(math.log10(seconds) * LATENCY_BUCKETS_PER_DECADE)
    return max(_LATENCY_MIN_BUCKET, min(_LATENCY_MAX_BUCKET, index))


def latency_bucket_value(index: int) -> float:
    """A representative value of bucket *index*: its geometric midpoint."""
    return float(10 ** ((index + 0.5) / LATENCY_BUCKETS_PER_DECADE))


# One finished job into its minute's and its hour's counters, atomically:
# the job count, its outcome, its result bytes, a bucket of each latency
# histogram, and each latency's running maximum (which HINCRBY cannot keep).
#   KEYS     the minute's hash, the hour's hash
#   ARGV     ttl, outcome, bytes, duration bucket, duration, wait bucket, wait
#            (a latency's bucket and value are "" when the job had none)
_COUNT_JOB = """
for _, key in ipairs(KEYS) do
  redis.call('HINCRBY', key, 'n', 1)
  redis.call('HINCRBY', key, 'o:' .. ARGV[2], 1)
  redis.call('HINCRBY', key, 'bytes', ARGV[3])
  for i, name in ipairs({'d', 'w'}) do
    local bucket, value = ARGV[2 + 2 * i], ARGV[3 + 2 * i]
    if bucket ~= '' then
      redis.call('HINCRBY', key, name .. ':' .. bucket, 1)
      local top = tonumber(redis.call('HGET', key, name .. 'max') or '-1')
      if tonumber(value) > top then
        redis.call('HSET', key, name .. 'max', value)
      end
    end
  end
  redis.call('EXPIRE', key, ARGV[1])
end
return 1
"""


class JobHistory:
    """The latest finished jobs, and per-minute and per-hour counts of all of them.

    The jobs themselves go on a capped Redis Stream, newest kept, for the
    status page's recent-jobs table.  Every job is also counted into a hash
    per minute and one per hour (``<stream>:m:<epoch minute>``,
    ``<stream>:h:<epoch hour>``, kept ``counter_ttl_seconds``): its outcome,
    result bytes and latency histograms.  Those give the page's counts and
    latencies over any window, however many jobs it held; the hours keep a
    day's window to a couple of dozen reads.

    Args:
        client: A ``redis.Redis`` returning bytes.
        stream: Stream key.
        maxlen: Roughly how many records to keep.
        counter_ttl_seconds: How long a minute's counters live; at least the
            longest window the status page shows (24 hours).
    """

    def __init__(
        self,
        client: redis.Redis,
        *,
        stream: str = "gandalf:jobs:history",
        maxlen: int,
        counter_ttl_seconds: int = 25 * 3600,
    ):
        self._r = client
        self.stream = stream
        self.maxlen = maxlen
        self.counter_ttl = counter_ttl_seconds
        self._count_job = client.register_script(_COUNT_JOB)

    @classmethod
    def from_settings(cls, client: Optional[redis.Redis] = None) -> "JobHistory":
        """A history of the configured length."""
        return cls(
            client if client is not None else redis_client(),
            maxlen=settings.history_maxlen,
        )

    def _bucket_key(self, size: int, start: int) -> str:
        return f"{self.stream}:{'h' if size == 3600 else 'm'}:{start}"

    def record(self, **fields: object) -> None:
        """Append one finished job, and count it in its minute."""
        finished_at = _number(fields.get("finished_at"))
        if finished_at is None:
            finished_at = time.time()
        args: list[EncodableT] = [
            int(self.counter_ttl),
            str(fields.get("outcome") or "error"),
            int(_number(fields.get("bytes")) or 0),
        ]
        for name in ("duration_s", "wait_s"):
            seconds = _number(fields.get(name))
            if seconds is None:
                args += ["", ""]
            else:
                args += [latency_bucket(seconds), repr(seconds)]
        pipe = self._r.pipeline(transaction=False)
        pipe.xadd(
            self.stream,
            {k: _field(v) for k, v in fields.items()},
            maxlen=self.maxlen,
            approximate=True,
        )
        keys = [
            self._bucket_key(size, int(finished_at // size) * size)
            for size in (60, 3600)
        ]
        self._count_job(keys=keys, args=args, client=pipe)
        pipe.execute()

    def recent(self, count: int) -> list[dict]:
        """The newest *count* records, newest first."""
        records = []
        for entry_id, fields in _entries(self._r.xrevrange(self.stream, count=count)):
            record = _typed_history(_decode(fields))
            record["entry_id"] = entry_id.decode()
            records.append(record)
        return records

    def minutes(self, first: int, count: int) -> list[dict]:
        """The counters of *count* minutes from epoch second *first*, oldest first.

        Each is ``{"start", "size", "jobs", "outcomes", "bytes",
        "duration_hist", "wait_hist", "duration_max_s", "wait_max_s"}``; a
        histogram maps a :func:`latency_bucket` index to a count, and a
        minute with no jobs (or whose counters expired) has zeros and Nones.
        """
        return self._buckets(60, first, count)

    def hours(self, first: int, count: int) -> list[dict]:
        """As :meth:`minutes`, for *count* hours from epoch second *first*."""
        return self._buckets(3600, first, count)

    def _buckets(self, size: int, first: int, count: int) -> list[dict]:
        pipe = self._r.pipeline(transaction=False)
        for i in range(count):
            pipe.hgetall(self._bucket_key(size, first + size * i))
        return [
            _bucket_counts(first + size * i, size, _decode(_hash(reply)))
            for i, reply in enumerate(pipe.execute())
        ]


def _number(value: object) -> Optional[float]:
    """*value* as a float, or None if it is missing or not a number."""
    if isinstance(value, bool) or value is None or value == "":
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _bucket_counts(start: int, size: int, fields: dict[str, str]) -> dict:
    """One bucket's counter hash, decoded (see :meth:`JobHistory.minutes`)."""
    counts: dict = {
        "start": start,
        "size": size,
        "jobs": int(fields.get("n", 0)),
        "outcomes": {},
        "bytes": int(fields.get("bytes", 0)),
        "duration_hist": {},
        "wait_hist": {},
        "duration_max_s": float(fields["dmax"]) if "dmax" in fields else None,
        "wait_max_s": float(fields["wmax"]) if "wmax" in fields else None,
    }
    for key, value in fields.items():
        kind, _, rest = key.partition(":")
        if not rest:
            continue
        if kind == "o":
            counts["outcomes"][rest] = int(value)
        elif kind == "d":
            counts["duration_hist"][int(rest)] = int(value)
        elif kind == "w":
            counts["wait_hist"][int(rest)] = int(value)
    return counts


_NUMERIC_HISTORY_FIELDS = frozenset(
    {
        "http_status",
        "deliveries",
        "accepted_at",
        "started_at",
        "finished_at",
        "wait_s",
        "duration_s",
        "bytes",
    }
)


def _typed_history(record: dict) -> dict:
    typed: dict = {}
    for key, value in record.items():
        if key in _NUMERIC_HISTORY_FIELDS and value != "":
            typed[key] = float(value) if "." in value else int(value)
        elif key == "query" and value:
            typed[key] = orjson.loads(value)
        else:
            typed[key] = value
    return typed


# ---------------------------------------------------------------------------
# Keepalive
# ---------------------------------------------------------------------------


@contextmanager
def keepalive(
    queue: JobQueue,
    entry_id: bytes,
    consumer: str,
    interval_seconds: float,
    on_tick: Optional[Callable[[], None]] = None,
) -> Iterator[None]:
    """Refresh a running job's idle time every *interval_seconds*.

    Runs :meth:`JobQueue.touch` on a daemon thread for the duration of the
    block, and *on_tick* with it (the worker uses it to refresh its liveness
    heartbeat during a long query).  A thread rather than a check inside the
    query: the query code knows nothing about the queue.
    """
    stop = threading.Event()

    def _loop() -> None:
        while not stop.wait(interval_seconds):
            queue.touch(entry_id, consumer)
            if on_tick is not None:
                on_tick()

    thread = threading.Thread(target=_loop, daemon=True, name="gandalf-keepalive")
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
