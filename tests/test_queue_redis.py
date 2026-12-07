"""Queue mode against a real Redis: the stream, the result store, the worker.

Marked ``integration`` and deselected by default, since it needs a
``redis-server``.  ``GANDALF_TEST_REDIS_URL`` points at one; without it a
local ``redis-server`` binary is started on a free port for the session (as
in CI).  The outage test always starts its own, so needs the binary either way.

    python -m pytest -m integration tests/test_queue_redis.py
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable

import orjson
import pytest
import redis
import redis.asyncio
import zstandard
from fastapi.testclient import TestClient

import gandalf.server as gandalf_server
from gandalf.config import settings
from gandalf.jobs import (
    AsyncJobQueue,
    Delivery,
    Job,
    JobHistory,
    JobQueue,
    RedisHealth,
    ResultReader,
    ResultStore,
    WorkerRegistry,
    async_redis_client,
)
from gandalf.worker import Worker

from tests.search_fixtures import graph  # noqa: F401

pytestmark = pytest.mark.integration

ONE_HOP = {
    "message": {
        "query_graph": {
            "nodes": {
                "n0": {"ids": ["CHEBI:6801"]},
                "n1": {"categories": ["biolink:Gene"]},
            },
            "edges": {
                "e0": {
                    "subject": "n0",
                    "object": "n1",
                    "predicates": ["biolink:affects"],
                }
            },
        }
    }
}


def _wait_for(predicate: Callable[[], bool], timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


# ---------------------------------------------------------------------------
# Redis
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def redis_url():
    """A Redis to test against: the configured one, or a local server."""
    configured = os.environ.get("GANDALF_TEST_REDIS_URL")
    if configured:
        yield configured
        return
    binary = shutil.which("redis-server")
    if binary is None:
        pytest.fail("set GANDALF_TEST_REDIS_URL or install redis-server")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen(
        [binary, "--port", str(port), "--save", "", "--appendonly", "no"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"redis://127.0.0.1:{port}/0"
    probe = redis.Redis.from_url(url)

    def _up() -> bool:
        try:
            return bool(probe.ping())
        except redis.ConnectionError:
            return False

    assert _wait_for(_up, 10.0), "redis-server did not start"
    try:
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.fixture
def client(redis_url):
    r = redis.Redis.from_url(redis_url)
    r.flushdb()
    yield r
    r.close()


@pytest.fixture
def queue(client):
    q = JobQueue(
        client,
        stream="t:jobs",
        group="t:workers",
        dead_stream="t:dead",
        max_deliveries=2,
        claim_idle_seconds=0.2,
    )
    q.ensure_group()
    q.ensure_group()  # idempotent
    return q


@pytest.fixture
def store(client):
    # Tiny chunks so a small body exercises the chunking.
    return ResultStore(
        client, prefix="t:result", ttl_seconds=60, chunk_bytes=16, zstd_level=3
    )


# ---------------------------------------------------------------------------
# The stream
# ---------------------------------------------------------------------------


def test_enqueue_receive_ack(queue):
    job = Job.new(dict(ONE_HOP), budget=5.0)
    queue.enqueue(job)
    assert queue.stats().lag == 1

    delivery = queue.receive("a", block_seconds=0.1)
    assert delivery is not None
    assert delivery.job == job
    assert delivery.deliveries == 1
    assert not delivery.poisoned
    assert queue.stats() == queue.stats().__class__(lag=0, pending=1)

    queue.ack(delivery.entry_id)
    assert queue.stats().pending == 0
    assert queue.receive("a", block_seconds=0.05) is None


def test_queue_recreates_a_group_redis_lost(queue, client):
    """A Redis restart or flush mid-run takes the group away; it comes back."""
    client.flushdb()
    # Nothing there at all: the counts read as empty rather than failing.
    assert queue.stats() == queue.stats().__class__(lag=0, pending=0)
    assert queue.oldest_waiting_s() == 0.0
    assert queue.pending_entries() == []
    assert queue.receive("a", block_seconds=0.05) is None

    # The API adds a job to the stream (XADD recreates it, but not the group).
    client.flushdb()
    job = Job.new(dict(ONE_HOP), budget=5.0)
    queue.enqueue(job)
    assert queue.pending_entries() == []  # NOGROUP before; group made here
    delivery = queue.receive("a", block_seconds=0.1)
    assert delivery is not None and delivery.job == job

    client.flushdb()
    queue.touch(delivery.entry_id, "a")  # no NOGROUP
    queue.ack(delivery.entry_id)


def test_a_recreated_group_is_reported_once_with_its_cause(queue, client):
    causes = []
    queue.on_recreated = causes.append
    queue.enqueue(Job.new(dict(ONE_HOP)))
    client.flushdb()
    assert queue.receive("a", block_seconds=0.05) is None
    assert queue.receive("a", block_seconds=0.05) is None  # group there now
    assert queue.check_group() is None
    assert len(causes) == 1
    assert "FLUSHDB was called" in causes[0]


def test_redis_health_flags_a_redis_that_can_lose_the_queue(client):
    health = RedisHealth.read(client)
    assert health.run_id and health.uptime_s >= 0
    if health.aof_enabled:
        pytest.skip("GANDALF_TEST_REDIS_URL points at a persistent Redis")
    assert health.persistent is False  # the local server: --save "" --appendonly no
    assert any("persistence is off" in p for p in health.problems())
    assert health.as_dict()["problems"] == health.problems()


def test_trim_keeps_waiting_and_running_jobs(queue):
    for _ in range(4):
        queue.enqueue(Job.new(dict(ONE_HOP)))
    first = queue.receive("a", block_seconds=0.1)  # still running
    second = queue.receive("a", block_seconds=0.1)
    queue.ack(second.entry_id)
    assert queue.trim() == 0  # everything after the running one is kept
    queue.ack(first.entry_id)
    third = queue.receive("a", block_seconds=0.1)  # running
    assert queue.trim() == 2  # the two finished ones
    assert queue.length() == 2
    # The group's lag, KEDA's scaling signal, stays exact.
    assert queue.stats().lag == 1 and queue.stats().pending == 1
    queue.ack(third.entry_id)
    assert queue.receive("a", block_seconds=0.1) is not None


def test_find_job_gives_the_whole_query_of_a_job_on_a_stream(queue):
    big = {"message": {"query_graph": {"nodes": {"n0": {"ids": ["A:1", "A:2"]}}}}}
    running, waiting = Job.new(big), Job.new(dict(ONE_HOP))
    queue.enqueue(running)
    queue.enqueue(waiting)
    queue.receive("a", block_seconds=0.1)
    state, job = queue.find_job(running.job_id[:8])
    assert (state, job.query) == ("running", big)
    assert queue.find_job(waiting.job_id) == ("queued", waiting)
    assert queue.find_job("0" * 32) is None
    assert queue.find_job("") is None


def test_find_job_finds_a_dead_letter(queue):
    job = Job.new(dict(ONE_HOP))
    queue.enqueue(job)
    queue.receive("a", block_seconds=0.1)
    time.sleep(0.25)
    queue.receive("b", block_seconds=0.1)
    time.sleep(0.25)
    assert queue.receive("c", block_seconds=0.1).poisoned
    assert queue.find_job(job.job_id) == ("dead", job)


def test_status_job_serves_the_full_query(api, queue):
    job = Job.new(dict(ONE_HOP), budget=30.0, request_id="req-1")
    queue.enqueue(job)
    resp = api.get(f"/status/jobs/{job.job_id[:8]}")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["query"] == ONE_HOP
    assert (body["job_id"], body["state"], body["timeout"]) == (
        job.job_id,
        "queued",
        30.0,
    )
    assert api.get("/status/jobs/" + "0" * 32).status_code == 404
    assert api.get("/status/jobs/abc").status_code == 400


def test_trim_without_a_group_or_deliveries_does_nothing(queue, client):
    queue.enqueue(Job.new(dict(ONE_HOP)))
    assert queue.trim() == 0
    client.flushdb()
    assert queue.trim() == 0


def test_oldest_waiting_counts_only_jobs_no_worker_has_taken(queue):
    assert queue.oldest_waiting_s() == 0.0  # empty stream
    queue.enqueue(Job.new(dict(ONE_HOP)))
    time.sleep(0.3)
    queue.enqueue(Job.new(dict(ONE_HOP)))
    assert 0.3 <= queue.oldest_waiting_s() < 2.0
    # Once the first is taken, the second is the oldest still waiting.
    assert queue.receive("w", block_seconds=0.1) is not None
    assert queue.oldest_waiting_s() < 0.3
    assert queue.receive("w", block_seconds=0.1) is not None
    assert queue.oldest_waiting_s() == 0.0


def test_stale_job_is_taken_over_then_dead_lettered(queue, client):
    job = Job.new(dict(ONE_HOP))
    queue.enqueue(job)

    first = queue.receive("died-1", block_seconds=0.1)
    assert first is not None and first.deliveries == 1
    time.sleep(0.3)  # past claim_idle_seconds, never acknowledged

    second = queue.receive("survivor", block_seconds=0.1)
    assert second is not None
    assert second.job == job
    assert second.deliveries == 2
    assert not second.poisoned
    time.sleep(0.3)

    third = queue.receive("judge", block_seconds=0.1)
    assert third is not None
    assert third.poisoned
    assert third.deliveries == 3
    # Dead-lettered and acknowledged: nothing pending, one entry on the dead stream.
    assert queue.stats().pending == 0
    dead = client.xrange("t:dead")
    assert len(dead) == 1
    _, fields = dead[0]
    assert Job.from_bytes(fields[b"job"]) == job
    assert fields[b"source_id"] == first.entry_id
    assert fields[b"deliveries"] == b"3"


@pytest.fixture
def quarantining_queue(client):
    q = JobQueue(
        client,
        stream="t:jobs",
        group="t:workers",
        dead_stream="t:dead",
        max_deliveries=2,
        claim_idle_seconds=0.2,
        quarantine_seconds=60,
    )
    q.ensure_group()
    return q


def _dead_letter_one(queue: JobQueue, job: Job) -> None:
    """Enqueue *job* and abandon it until the queue dead-letters it."""
    queue.enqueue(job)
    assert queue.receive("died-1", block_seconds=0.1) is not None
    time.sleep(0.3)
    assert queue.receive("died-2", block_seconds=0.1) is not None
    time.sleep(0.3)
    third = queue.receive("judge", block_seconds=0.1)
    assert third is not None and third.poisoned


def test_a_dead_lettered_query_is_quarantined(quarantining_queue, client):
    job = Job.new(dict(ONE_HOP))
    assert quarantining_queue.quarantined(job.query) is None
    _dead_letter_one(quarantining_queue, job)

    # The same query sent again, with a new timeout, matches; another does not.
    resent = dict(ONE_HOP, parameters={"timeout": 30})
    quarantined = quarantining_queue.quarantined(resent)
    assert quarantined is not None
    assert quarantined.job_id == job.job_id
    assert 0 < quarantined.remaining_s <= 60
    other = orjson.loads(orjson.dumps(ONE_HOP))
    other["message"]["query_graph"]["nodes"]["n0"]["ids"] = ["CHEBI:0000"]
    assert quarantining_queue.quarantined(other) is None
    letter = quarantining_queue.dead_letters()[0]
    assert client.exists(f"t:jobs:quarantine:{letter['fingerprint']}")


def test_quarantine_off_remembers_nothing(queue, client):
    _dead_letter_one(queue, Job.new(dict(ONE_HOP)))
    assert queue.quarantined(dict(ONE_HOP)) is None
    assert not client.keys("t:jobs:quarantine:*")


def test_an_abandoned_copy_of_a_dead_letter_is_not_run_again(quarantining_queue):
    """Two copies queued at once: the second gets no second worker either."""
    first, copy = Job.new(dict(ONE_HOP)), Job.new(dict(ONE_HOP))
    quarantining_queue.enqueue(first)
    quarantining_queue.enqueue(copy)
    assert quarantining_queue.receive("a", block_seconds=0.1).job == first
    assert quarantining_queue.receive("b", block_seconds=0.1).job == copy
    time.sleep(0.3)  # both workers died
    retried = quarantining_queue.receive("c", block_seconds=0.1)
    assert retried is not None and retried.job == first and not retried.poisoned
    time.sleep(0.3)  # and so did the one retrying the first
    judged = quarantining_queue.receive("d", block_seconds=0.1)
    assert judged is not None and judged.job == first and judged.poisoned
    # The copy has been abandoned once, as the first had: dead-lettered now.
    taken = quarantining_queue.receive("e", block_seconds=0.1)
    assert taken is not None and taken.job == copy
    assert taken.poisoned and taken.deliveries == 2
    assert quarantining_queue.dead_letter_count() == 2


def test_a_queued_copy_of_a_dead_letter_is_refused_unrun(
    graph, bmt, quarantining_queue, store, redis_url  # noqa: F811
):
    _dead_letter_one(quarantining_queue, Job.new(dict(ONE_HOP)))
    copy = Job.new(dict(ONE_HOP))
    quarantining_queue.enqueue(copy)
    delivery = quarantining_queue.receive("w", block_seconds=0.1)
    assert delivery is not None and delivery.deliveries == 1
    w = Worker(graph, bmt, quarantining_queue, store, consumer="w")
    w.execute = None  # running it would raise
    assert w.handle(delivery) == "refused"
    assert quarantining_queue.stats().pending == 0
    result = _read(redis_url, lambda r: r.get(copy.job_id))
    assert result is not None and result.http_status == 422
    answered = orjson.loads(result.decompress())
    assert answered["status"] == "Error"
    assert "dead-lettered" in answered["description"]


def test_touch_keeps_a_running_job_from_being_claimed(queue):
    job = Job.new(dict(ONE_HOP))
    queue.enqueue(job)
    running = queue.receive("runner", block_seconds=0.1)
    assert running is not None

    end = time.monotonic() + 0.6
    while time.monotonic() < end:
        queue.touch(running.entry_id, "runner")
        time.sleep(0.05)
    assert queue.receive("thief", block_seconds=0.05) is None

    time.sleep(0.3)  # the runner stopped touching: now it is stale
    claimed = queue.receive("thief", block_seconds=0.1)
    assert claimed is not None and claimed.job == job
    # Touching did not count as deliveries.
    assert claimed.deliveries == 2


# ---------------------------------------------------------------------------
# The result store
# ---------------------------------------------------------------------------


def _read(url: str, use: Callable[[ResultReader], Any]) -> Any:
    """Run ``use(reader)`` on a fresh event loop with its own async client.

    An asyncio Redis client belongs to the loop that first uses it, so each
    ``asyncio.run`` gets a client of its own.
    """

    async def _run():
        reader = ResultReader(redis.asyncio.Redis.from_url(url), prefix="t:result")
        try:
            return await use(reader)
        finally:
            await reader.client.aclose()

    return asyncio.run(_run())


def test_result_store_round_trip_in_chunks(store, client, redis_url):
    body = orjson.dumps({"message": {"results": list(range(200))}})
    compressed_size = store.put("job-1", body, http_status=200)
    assert int(client.hget("t:result:job-1:meta", "chunks")) == -(
        -compressed_size // 16
    )

    async def collect(reader):
        result = await reader.wait("job-1", timeout=1.0)
        await reader.delete("job-1")
        return result, await reader.get("job-1")

    result, after_delete = _read(redis_url, collect)
    assert result is not None
    assert result.http_status == 200
    assert result.size == len(body)
    assert len(result.compressed) == compressed_size
    assert result.decompress() == body
    assert after_delete is None
    assert not client.keys("t:result:job-1:*")


def test_result_store_wait_gives_up(redis_url):
    assert _read(redis_url, lambda r: r.wait("never", timeout=0.05)) is None


# ---------------------------------------------------------------------------
# The worker
# ---------------------------------------------------------------------------


@pytest.fixture
def worker(graph, bmt, queue, store, tmp_path):  # noqa: F811
    """A worker consuming on a thread for the duration of the test."""
    heartbeat = tmp_path / "heartbeat"
    w = Worker(
        graph,
        bmt,
        queue,
        store,
        consumer="w1",
        block_seconds=0.05,
        keepalive_seconds=0.05,
        heartbeat_file=str(heartbeat),
    )
    thread = threading.Thread(target=w.run, daemon=True)
    thread.start()
    assert _wait_for(heartbeat.exists)
    try:
        yield w
    finally:
        w.stop()
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.fixture
def api(graph, bmt, queue, redis_url, monkeypatch):  # noqa: F811
    """The server in queue mode, on the test queue.

    Entered as a context manager so every request runs on one event loop,
    as in a server process: the asyncio Redis client belongs to the loop
    that first uses it.  The lifespan finds the queue already open and
    closes the async client on the way out.
    """
    async_client = async_redis_client(redis_url)
    monkeypatch.setattr(gandalf_server, "GRAPH", graph)
    monkeypatch.setattr(gandalf_server, "BMT", bmt)
    monkeypatch.setattr(gandalf_server, "QUEUE", queue)
    monkeypatch.setattr(
        gandalf_server,
        "AQUEUE",
        AsyncJobQueue(async_client, stream=queue.stream, group=queue.group),
    )
    # The waits get a pool of their own, sized as the server sizes it.
    wait_client = async_redis_client(
        redis_url, max_connections=settings.queue_max_waiting
    )
    monkeypatch.setattr(
        gandalf_server,
        "RESULTS",
        ResultReader(async_client, wait_client=wait_client, prefix="t:result"),
    )
    monkeypatch.setattr(settings, "queue_url", "redis://configured.invalid/0")
    with TestClient(gandalf_server.APP) as client:
        yield client


def _in_process_response(graph, bmt, body):  # noqa: F811
    """What the in-process server answers, for comparison."""
    from gandalf.execute import execute_to_bytes

    return orjson.loads(execute_to_bytes(graph, bmt, dict(body)))


def _without_logs(response: dict) -> dict:
    response = dict(response)
    response.pop("logs", None)
    return response


def test_sync_query_through_the_queue_matches_in_process(
    api, worker, graph, bmt
):  # noqa: F811
    resp = api.post("/query", json=ONE_HOP, headers={"Accept-Encoding": "identity"})
    assert resp.status_code == 200, resp.text
    assert resp.headers.get("content-encoding") != "zstd"
    answered = resp.json()
    assert answered["message"]["results"]
    assert _without_logs(answered) == _without_logs(
        _in_process_response(graph, bmt, ONE_HOP)
    )
    assert worker.jobs_done == 1


def test_sync_query_passes_the_stored_zstd_through(
    api, worker, graph, bmt
):  # noqa: F811
    resp = api.post("/query", json=ONE_HOP, headers={"Accept-Encoding": "zstd"})
    assert resp.status_code == 200
    assert resp.headers["content-encoding"] == "zstd"
    raw = resp.content
    if raw[:4] == b"\x28\xb5\x2f\xfd":  # zstd magic: httpx left it compressed
        raw = zstandard.ZstdDecompressor().decompress(raw, max_output_size=10_000_000)
    assert _without_logs(json.loads(raw)) == _without_logs(
        _in_process_response(graph, bmt, ONE_HOP)
    )


def test_sync_query_validation_errors_never_reach_the_queue(api, queue):
    body = {"message": {"query_graph": {"nodes": {}, "edges": {}}}}
    resp = api.post("/query", json=body)
    assert resp.status_code == 400
    assert queue.stats().lag == 0


def test_sync_query_times_out_when_nobody_answers(api, queue, monkeypatch):
    """No worker: the API waits the budget plus grace, then answers 504."""
    monkeypatch.setattr(settings, "queue_sync_grace_seconds", 0.1)
    body = dict(ONE_HOP)
    body["parameters"] = {"timeout": 1.0}
    t0 = time.monotonic()
    resp = api.post("/query", json=body)
    assert resp.status_code == 504, resp.text
    assert 1.0 <= time.monotonic() - t0 < 5.0
    assert queue.stats().lag == 1  # still there for the next worker


def test_api_refuses_a_quarantined_query_before_enqueueing(
    api, quarantining_queue, monkeypatch
):
    _dead_letter_one(quarantining_queue, Job.new(dict(ONE_HOP)))
    monkeypatch.setattr(gandalf_server.AQUEUE, "quarantine_ms", 60_000)
    monkeypatch.setattr(gandalf_server, "QUEUE", quarantining_queue)
    length = quarantining_queue.length()

    refused = api.post("/query", json=dict(ONE_HOP, parameters={"timeout": 5}))
    assert refused.status_code == 422
    assert "dead-lettered" in refused.json()["detail"]
    callback = dict(ONE_HOP, callback="http://127.0.0.1:9/cb")
    assert api.post("/asyncquery", json=callback).status_code == 422
    assert quarantining_queue.length() == length  # neither reached the stream


def test_ready_reports_the_queue(api, queue):
    assert api.get("/ready").json() == {"status": "ready"}


def test_waiting_queries_hold_no_thread(api, queue, monkeypatch):
    """More queries wait than there are threads or default connections.

    The thread pool has 40 threads.  When each waiting /query held one, the
    41st waited for a thread before it was even enqueued, and so did the
    readiness probe, which took the pod out of the Service under load.  A
    redis-py pool holds 100 connections by default, and each wait holds one,
    so the waits have a pool of their own.
    """
    monkeypatch.setattr(settings, "queue_sync_grace_seconds", 0.1)
    n_queries = 150
    body = dict(ONE_HOP)
    body["parameters"] = {"timeout": 5.0}
    statuses: list[int] = []

    def _query():
        statuses.append(api.post("/query", json=body).status_code)

    threads = [threading.Thread(target=_query) for _ in range(n_queries)]
    for thread in threads:
        thread.start()
    # All of them are enqueued long before the first one gives up.
    assert _wait_for(lambda: queue.stats().lag == n_queries, 3.0)
    t0 = time.monotonic()
    assert api.get("/ready").status_code == 200
    assert api.get("/metrics").status_code == 200
    assert time.monotonic() - t0 < 1.0
    for thread in threads:
        thread.join(timeout=30)
    assert statuses == [504] * n_queries  # nobody ran them


def test_a_query_over_the_waiting_cap_is_not_enqueued(api, queue, monkeypatch):
    """At queue_max_waiting, the next /query is a 503 and never reaches a worker."""
    monkeypatch.setattr(settings, "queue_max_waiting", 3)
    monkeypatch.setattr(settings, "queue_sync_grace_seconds", 0.1)
    body = dict(ONE_HOP)
    body["parameters"] = {"timeout": 3.0}
    statuses: list[int] = []
    threads = [
        threading.Thread(
            target=lambda: statuses.append(api.post("/query", json=body).status_code)
        )
        for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    assert _wait_for(lambda: queue.stats().lag == 3, 2.0)
    # The status page sees them: three clients waiting, the oldest for a while.
    time.sleep(0.2)
    waiting = api.get("/status.json").json()["queue"]
    assert waiting["sync_waiting"] == 3
    assert waiting["oldest_waiting_s"] >= 0.2

    over = api.post("/query", json=body)
    assert over.status_code == 503
    assert over.headers["retry-after"] == "1"
    assert queue.stats().lag == 3
    assert api.get("/ready").status_code == 200

    for thread in threads:
        thread.join(timeout=30)
    assert statuses == [504] * 3
    assert api.post("/query", json=body).status_code == 504  # room again


def test_metrics_report_queue_lag_and_pending(api, queue):
    queue.enqueue(Job.new(dict(ONE_HOP)))
    queue.enqueue(Job.new(dict(ONE_HOP)))
    queue.receive("someone", block_seconds=0.1)
    text = api.get("/metrics").text
    assert "gandalf_queue_lag 1.0" in text
    assert "gandalf_queue_pending 1.0" in text


class _Recorder(BaseHTTPRequestHandler):
    received: list[dict[str, Any]] = []

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("content-length", "0"))
        body = self.rfile.read(length)
        self.__class__.received.append(
            {
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": json.loads(body),
            }
        )
        self.send_response(200)
        self.end_headers()

    def log_message(self, fmt, *args):
        pass


@pytest.fixture
def callback_server():
    _Recorder.received = []
    server = HTTPServer(("127.0.0.1", 0), _Recorder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/callback", _Recorder.received
    finally:
        server.shutdown()


def test_async_query_through_the_queue_posts_the_callback(
    api, worker, callback_server, graph, bmt
):  # noqa: F811
    url, received = callback_server
    body = dict(ONE_HOP)
    body["callback"] = url
    resp = api.post("/asyncquery", json=body)
    assert resp.status_code == 200, resp.text
    accepted = resp.json()
    assert accepted["status"] == "Accepted"
    assert len(accepted["job_id"]) == 32

    assert _wait_for(lambda: len(received) == 1)
    posted = received[0]
    assert posted["headers"]["content-type"] == "application/json"
    assert _without_logs(posted["body"]) == _without_logs(
        _in_process_response(graph, bmt, ONE_HOP)
    )


# ---------------------------------------------------------------------------
# Tracing across the queue
# ---------------------------------------------------------------------------

_TRACEPARENT = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
_TRACE_ID = int("0af7651916cd43dd8448eb211c80319c", 16)
_PARENT_SPAN_ID = int("b7ad6b7169203331", 16)
_PK = "0af76519-16cd-43dd-8448-eb211c80319c"


def _tracing(monkeypatch, app=None):
    """Turn tracing on (instrumenting *app*, if given) and collect the spans.

    Yields an in-memory exporter; the module is reloaded afterwards so later
    tests see tracing off again.
    """
    pytest.importorskip("opentelemetry.instrumentation.fastapi")
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    import gandalf.otel

    monkeypatch.setattr(settings, "otel_enabled", True)
    # No collector in tests; the in-memory exporter is what is read.
    monkeypatch.setattr(settings, "otel_use_console_exporter", True)
    importlib.reload(gandalf.otel)
    gandalf.otel.init_otel(app)
    if app is not None:
        # The instrumentation takes effect when the middleware stack is
        # built, which an app that has served requests already did (a server
        # process instruments before its first request).
        app.middleware_stack = app.build_middleware_stack()
    exporter = InMemorySpanExporter()
    gandalf.otel._provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        yield exporter
    finally:
        if app is not None:
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

            FastAPIInstrumentor.uninstrument_app(app)
        importlib.reload(gandalf.otel)


@pytest.fixture
def traced(monkeypatch):
    """Tracing on in this process, as in a worker; yields the span exporter."""
    yield from _tracing(monkeypatch)


@pytest.fixture
def traced_api(monkeypatch):
    """Tracing on with the API instrumented; yields the span exporter."""
    yield from _tracing(monkeypatch, gandalf_server.APP)


def test_worker_spans_join_the_trace_the_job_carries(
    traced, graph, bmt, queue, store
):  # noqa: F811
    job = Job.new(
        dict(ONE_HOP),
        trace_headers={"traceparent": _TRACEPARENT, "baggage": f"pk={_PK}"},
    )
    queue.enqueue(job)
    delivery = queue.receive("w", block_seconds=0.1)
    assert delivery is not None
    assert Worker(graph, bmt, queue, store, consumer="w").handle(delivery) == "ok"

    spans = {span.name: span for span in traced.get_finished_spans()}
    assert set(spans) == {
        "gandalf.queue_wait",
        "gandalf.job",
        "gandalf.execute",
        "gandalf.deliver",
    }
    assert {span.context.trace_id for span in spans.values()} == {_TRACE_ID}
    wait, handled = spans["gandalf.queue_wait"], spans["gandalf.job"]
    # Both hang off the API's span; the work happens inside the job's.
    assert wait.parent.span_id == handled.parent.span_id == _PARENT_SPAN_ID
    for inner in ("gandalf.execute", "gandalf.deliver"):
        assert spans[inner].parent.span_id == handled.context.span_id
    # Waiting runs from acceptance to pickup; then run, then answer.
    assert wait.start_time == int(job.accepted_at * 1e9)
    assert wait.end_time <= handled.start_time
    assert spans["gandalf.execute"].end_time <= spans["gandalf.deliver"].start_time
    assert spans["gandalf.deliver"].end_time <= handled.end_time
    assert handled.attributes["gandalf.job_id"] == job.job_id
    assert handled.attributes["gandalf.outcome"] == "ok"
    assert handled.attributes["http.status_code"] == 200
    assert handled.attributes["gandalf.result_bytes"] > 0
    assert handled.attributes["pk"] == wait.attributes["pk"] == _PK


def test_a_queued_query_is_one_trace_from_api_to_worker(
    traced_api, api, worker
):  # noqa: F811
    resp = api.post(
        "/query",
        json=ONE_HOP,
        headers={"traceparent": _TRACEPARENT, "baggage": f"pk={_PK}"},
    )
    assert resp.status_code == 200, resp.text

    def _spans() -> dict:
        return {span.name: span for span in traced_api.get_finished_spans()}

    assert _wait_for(lambda: "gandalf.job" in _spans())
    spans = _spans()
    request = spans["POST /query"]
    handled = spans["gandalf.job"]
    assert request.context.trace_id == handled.context.trace_id == _TRACE_ID
    assert handled.parent.span_id == request.context.span_id
    assert spans["gandalf.queue_wait"].parent.span_id == request.context.span_id
    assert request.attributes["gandalf.job_id"] == handled.attributes["gandalf.job_id"]
    assert handled.attributes["pk"] == _PK
    # Only what causality orders: a worker can pick the job up before the
    # API records job.enqueued, and the API can wake on the stored result
    # before the worker closes its deliver span.
    events = {event.name: event.timestamp for event in request.events}
    assert request.start_time <= events["job.enqueued"]
    assert spans["gandalf.deliver"].start_time <= events["job.result_received"]
    assert events["job.result_received"] <= request.end_time


def test_budget_spent_in_the_queue_is_a_timeout_response(
    queue, store, worker, redis_url
):
    job = Job(
        job_id="late", query=dict(ONE_HOP), budget=1.0, accepted_at=time.time() - 5
    )
    queue.enqueue(job)
    result = _read(redis_url, lambda r: r.wait("late", timeout=10.0))
    assert result is not None
    assert result.http_status == 200
    answered = orjson.loads(result.decompress())
    assert answered["status"] == "Timeout"
    assert answered["message"]["results"] == []
    assert answered["message"]["query_graph"] == ONE_HOP["message"]["query_graph"]


def test_poisoned_job_is_answered_with_an_error(
    graph, bmt, queue, store, redis_url  # noqa: F811
):
    """What the worker does with a delivery the queue already dead-lettered."""
    job = Job.new(dict(ONE_HOP))
    queue.enqueue(job)
    delivery = queue.receive("w", block_seconds=0.1)
    assert delivery is not None
    w = Worker(graph, bmt, queue, store, consumer="w")
    outcome = w.handle(Delivery(delivery.entry_id, job, deliveries=3, poisoned=True))
    assert outcome == "poisoned"
    assert queue.stats().pending == 0
    result = _read(redis_url, lambda r: r.get(job.job_id))
    assert result is not None and result.http_status == 500
    answered = orjson.loads(result.decompress())
    assert answered["status"] == "Error"
    assert answered["logs"][0]["level"] == "ERROR"
    assert "2 attempts" in answered["description"]


def test_a_failing_job_is_answered_and_the_worker_lives_on(
    graph, bmt, queue, store, redis_url
):  # noqa: F811
    w = Worker(graph, bmt, queue, store, consumer="w", max_jobs=2, block_seconds=0.05)
    broken = Job.new(
        {
            "message": {
                "query_graph": {
                    "nodes": {"n0": {"ids": ["X:1"]}},
                    "edges": {"e0": {"subject": "n0", "object": "n9"}},
                }
            }
        }
    )
    queue.enqueue(broken)
    good = Job.new(dict(ONE_HOP))
    queue.enqueue(good)

    assert w.run() == 2  # stopped by max_jobs after both
    assert w.recycled  # main() execs a fresh process for it

    failed = _read(redis_url, lambda r: r.get(broken.job_id))
    assert failed is not None and failed.http_status == 500
    assert orjson.loads(failed.decompress())["status"] == "Error"
    ok = _read(redis_url, lambda r: r.get(good.job_id))
    assert ok is not None and ok.http_status == 200
    assert orjson.loads(ok.decompress())["message"]["results"]
    assert queue.stats().pending == 0


def test_stop_finishes_the_current_job_first(
    graph, bmt, queue, store, tmp_path
):  # noqa: F811
    w = Worker(
        graph,
        bmt,
        queue,
        store,
        consumer="w",
        block_seconds=0.05,
        heartbeat_file=str(tmp_path / "hb"),
    )
    thread = threading.Thread(target=w.run, daemon=True)
    thread.start()
    queue.enqueue(Job.new(dict(ONE_HOP)))
    assert _wait_for(lambda: w.jobs_done == 1)
    w.stop()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert (tmp_path / "hb").exists()


# ---------------------------------------------------------------------------
# Status: worker registry, job history, /status.json
# ---------------------------------------------------------------------------


@pytest.fixture
def registry(client):
    return WorkerRegistry(client, prefix="t:worker", ttl_seconds=0.3)


@pytest.fixture
def history(client):
    return JobHistory(client, stream="t:history", maxlen=100)


def test_registry_reports_expire_and_are_typed(registry):
    registry.report(
        "w1",
        pid=12,
        state="running",
        jobs_done=3,
        job_query={"nodes": 2},
        rss_anon_kb=512,
        stopping=False,
    )
    registry.report(
        "w2", pid=13, state="idle", jobs_done=0, rss_anon_kb=256, stopping=False
    )
    reports = {r["name"]: r for r in registry.workers()}
    assert set(reports) == {"w1", "w2"}
    assert reports["w1"]["pid"] == 12 and reports["w1"]["jobs_done"] == 3
    assert reports["w1"]["job_query"] == {"nodes": 2}
    assert reports["w1"]["stopping"] == "false"
    assert isinstance(reports["w1"]["last_seen"], float)

    registry.forget("w2")
    assert [r["name"] for r in registry.workers()] == ["w1"]
    time.sleep(0.4)  # past the TTL with no refresh: a dead worker
    assert registry.workers() == []


def test_history_keeps_newest_first_and_types_numbers(history):
    for i in range(3):
        history.record(
            job_id=f"j{i}",
            outcome="ok",
            duration_s=0.5 * i,
            bytes=100 * i,
            query={"nodes": 1},
        )
    records = history.recent(10)
    assert [r["job_id"] for r in records] == ["j2", "j1", "j0"]
    assert records[0]["duration_s"] == 1.0 and records[0]["bytes"] == 200
    assert records[0]["query"] == {"nodes": 1}
    assert history.recent(1)[0]["job_id"] == "j2"


def test_history_counts_every_job_per_minute(history, client):
    minute = int(time.time() // 60) * 60
    history.record(
        job_id="a",
        outcome="ok",
        finished_at=minute + 1,
        duration_s=2.0,
        wait_s=0.5,
        bytes=10,
    )
    history.record(
        job_id="b",
        outcome="timeout",
        finished_at=minute + 2,
        duration_s=30.0,
        wait_s=0.1,
        bytes=5,
    )
    history.record(job_id="c", outcome="refused", finished_at=minute + 3, bytes=0)
    before, counted = history.minutes(minute - 60, 2)
    assert before["jobs"] == 0 and before["duration_max_s"] is None
    assert counted["start"] == minute
    (hour,) = history.hours(minute // 3600 * 3600, 1)
    assert hour["jobs"] == 3 and hour["duration_max_s"] == 30.0
    assert counted["jobs"] == 3
    assert counted["outcomes"] == {"ok": 1, "timeout": 1, "refused": 1}
    assert counted["bytes"] == 15
    assert sum(counted["duration_hist"].values()) == 2  # "c" had no latencies
    assert counted["duration_max_s"] == 30.0 and counted["wait_max_s"] == 0.5
    ttl = client.ttl(f"t:history:m:{minute}")
    assert 24 * 3600 < ttl <= 25 * 3600
    assert client.ttl(f"t:history:h:{minute // 3600 * 3600}") > 24 * 3600


def test_job_counts_are_not_capped_by_the_history_length(client):
    """The bug: past history_maxlen jobs an hour, "last hour" stopped growing."""
    from gandalf.status import job_statistics

    history = JobHistory(client, stream="t:history", maxlen=50)
    now = time.time()
    # 3000 jobs over the last 50 minutes: far more than the stream keeps.
    for i in range(3000):
        history.record(
            job_id=f"j{i}",
            outcome="ok" if i % 10 else "error",
            finished_at=now - 3000 + i,
            duration_s=1.0 + (i % 100) / 100,
            wait_s=0.2,
            bytes=1,
        )
    assert client.xlen("t:history") < 3000  # the stream was trimmed...
    stats = job_statistics(history, recent=20, now=now)
    hour = stats["windows"]["1h"]
    assert hour["jobs"] == 3000  # ...but every job is counted
    assert hour["failed"] == 300 and hour["bytes"] == 3000
    assert stats["windows"]["24h"]["jobs"] == 3000
    # p95 of 1.00..1.99 s is 1.95 s; the histogram is within its 6%.
    assert hour["duration_p95_s"] == pytest.approx(1.95, rel=0.07)
    assert hour["duration_max_s"] == 1.99
    chart = stats["per_minute"]
    assert len(chart) == 60
    assert sum(b["ok"] + b["timed_out"] + b["failed"] for b in chart) == 3000
    assert [r["job_id"] for r in stats["recent"][:2]] == ["j2999", "j2998"]
    assert len(stats["recent"]) == stats["history_size"] == 20


def test_the_day_counts_the_partial_hour_by_minute(client):
    """24h is whole hours plus the minutes before them: no hour lost or doubled."""
    from gandalf.status import job_statistics

    history = JobHistory(client, stream="t:history", maxlen=50)
    now = (time.time() // 3600) * 3600 + 1800  # half past an hour
    # One job every ten minutes for 25 hours: 6 an hour.
    for i in range(150):
        history.record(job_id=f"j{i}", outcome="ok", finished_at=now - 600 * i - 1)
    day = job_statistics(history, recent=5, now=now)["windows"]["24h"]
    assert day["jobs"] == 144  # jobs within the last 86400 s, exactly
    assert day["per_minute"] == pytest.approx(144 / 1440, rel=0.01)


@pytest.fixture
def reporting_worker(
    graph, bmt, queue, store, registry, history, tmp_path
):  # noqa: F811
    w = Worker(
        graph,
        bmt,
        queue,
        store,
        consumer="w1",
        block_seconds=0.05,
        keepalive_seconds=0.05,
        heartbeat_file=str(tmp_path / "hb"),
        registry=registry,
        history=history,
    )
    thread = threading.Thread(target=w.run, daemon=True)
    thread.start()
    assert _wait_for(lambda: bool(registry.workers()))
    try:
        yield w
    finally:
        w.stop()
        thread.join(timeout=10)


def test_status_json_in_queue_mode(
    api, reporting_worker, registry, history, monkeypatch, callback_server
):
    monkeypatch.setattr(gandalf_server, "WORKERS", registry)
    monkeypatch.setattr(gandalf_server, "HISTORY", history)

    before = api.get("/status.json").json()
    assert before["mode"] == "queue"
    assert before["workers"]["alive"] == 1 and before["workers"]["busy"] == 0
    assert before["workers"]["reports"][0]["name"] == "w1"
    assert before["jobs"]["recent"] == []

    assert api.post("/query", json=ONE_HOP).status_code == 200
    url, received = callback_server
    body = dict(ONE_HOP)
    body["callback"] = url
    api.post("/asyncquery", json=body)
    assert _wait_for(lambda: len(received) == 1)
    assert _wait_for(lambda: len(history.recent(10)) == 2)

    data = api.get("/status.json").json()
    assert data["queue"]["lag"] == 0 and data["queue"]["pending"] == 0
    assert data["queue"]["oldest_waiting_s"] == 0.0
    assert data["queue"]["sync_waiting"] == 0
    assert data["queue"]["dead_letters"] == 0
    recent = data["jobs"]["recent"]
    assert [j["mode"] for j in recent] == ["callback", "sync"]
    assert all(j["outcome"] == "ok" and j["worker"] == "w1" for j in recent)
    assert recent[0]["query"]["ids"] == ["CHEBI:6801"]
    assert recent[0]["bytes"] > 1000 and recent[0]["duration_s"] >= 0
    hour = data["jobs"]["windows"]["1h"]
    assert hour["jobs"] == 2 and hour["outcomes"]["ok"] == 2 and hour["failed"] == 0
    assert sum(b["ok"] for b in data["jobs"]["per_minute"]) == 2
    assert len(data["jobs"]["per_minute"]) == 60
    waited = [b for b in data["jobs"]["per_minute"] if b["wait_max_s"] is not None]
    assert waited and all(b["wait_p50_s"] >= 0 for b in waited)
    worker = data["workers"]["reports"][0]
    assert (
        worker["jobs_done"] == 2
        and worker["last_outcome"] == "ok"
        and worker["state"] == "idle"
    )


def test_status_shows_a_running_job_and_a_dead_letter(
    api, queue, registry, history, graph, bmt, client, monkeypatch
):  # noqa: F811
    monkeypatch.setattr(gandalf_server, "WORKERS", registry)
    monkeypatch.setattr(gandalf_server, "HISTORY", history)
    # A job delivered to a worker that never finishes: in flight on the page.
    stuck = Job.new(dict(ONE_HOP))
    queue.enqueue(stuck)
    delivery = queue.receive("ghost", block_seconds=0.1)
    registry.report(
        "ghost",
        state="running",
        job_id=stuck.job_id,
        job_started_at=time.time() - 5,
        jobs_done=0,
    )
    # And one dead-lettered by a worker that found it poisoned.
    w = Worker(
        graph,
        bmt,
        queue,
        store=ResultStore(client, ttl_seconds=60, chunk_bytes=1024, zstd_level=1),
        consumer="judge",
        registry=registry,
        history=history,
    )
    poisoned = Job.new(dict(ONE_HOP))
    queue.enqueue(poisoned)
    pdelivery = queue.receive("judge", block_seconds=0.1)
    queue._dead_letter(pdelivery.entry_id, {b"job": poisoned.to_bytes()}, 3)
    w.handle(Delivery(pdelivery.entry_id, poisoned, deliveries=3, poisoned=True))

    data = api.get("/status.json").json()
    assert data["queue"]["pending"] == 1
    assert data["queue"]["pending_entries"][0]["consumer"] == "ghost"
    assert data["queue"]["oldest_pending_s"] >= 0
    ghost = next(r for r in data["workers"]["reports"] if r["name"] == "ghost")
    assert ghost["state"] == "running" and ghost["job_elapsed_s"] >= 5
    assert data["queue"]["dead_letters"] == 1
    assert data["queue"]["recent_dead_letters"][0]["job_id"] == poisoned.job_id
    assert data["jobs"]["recent"][0]["outcome"] == "poisoned"
    assert data["jobs"]["windows"]["5m"]["failed"] == 1
    queue.ack(delivery.entry_id)


# ---------------------------------------------------------------------------
# Alerts: the log, throttling, the monitor, the worker's events
# ---------------------------------------------------------------------------

from gandalf.notify import (  # noqa: E402
    BACKLOG_FLAG,
    BACKLOG_SINCE,
    KNOWN_WORKERS,
    LOG_STREAM,
    Event,
    Monitor,
    Notifier,
    SlackWebhook,
    mark_worker_leaving,
    watch_queue,
)
from tests.test_notify import webhook_server  # noqa: E402, F401


@pytest.fixture
def notifier(client, webhook_server):  # noqa: F811
    url, hook = webhook_server
    n = Notifier(
        client,
        webhook=SlackWebhook(url),
        kinds=frozenset(
            {
                "worker_started",
                "worker_stopped",
                "worker_restarted",
                "worker_lost",
                "job_retried",
                "job_dead_lettered",
                "job_failed",
                "queue_backlog",
                "queue_backlog_cleared",
                "queue_stuck",
            }
        ),
        throttle_seconds=0.3,
        log_maxlen=50,
    )
    yield n, hook


def test_alert_log_keeps_every_event_newest_first(notifier):
    n, _ = notifier
    n.emit(Event("worker_started", "Worker started", "w1 up", {"worker": "w1"}))
    n.emit(Event("worker_recycled", "Worker recycled"))  # not a Slack kind here
    recent = n.recent()
    assert [a["kind"] for a in recent] == ["worker_recycled", "worker_started"]
    assert recent[1]["fields"] == {"worker": "w1"}
    assert recent[1]["severity"] == "info"
    assert isinstance(recent[1]["at"], float)


def test_noisy_kinds_are_throttled_and_counted(notifier):
    n, hook = notifier
    sent = [n.emit(Event("job_failed", "Job failed", f"job {i}")) for i in range(3)]
    assert sent == [True, False, False]
    time.sleep(0.35)
    assert n.emit(Event("job_failed", "Job failed", "job 3")) is True
    assert n.webhook.flush(5.0)
    assert len(hook.received) == 2
    assert (
        "_2 similar events since the last message_"
        in hook.received[1]["blocks"][0]["text"]["text"]
    )
    # every one of them is in the log regardless
    assert sum(1 for a in n.recent() if a["kind"] == "job_failed") == 4


def test_unthrottled_kinds_always_send(notifier):
    n, hook = notifier
    assert [n.emit(Event("worker_lost", "Worker lost")) for _ in range(3)] == [True] * 3
    assert n.webhook.flush(5.0)
    assert len(hook.received) == 3


@pytest.fixture
def monitor(client, queue, registry, notifier):
    n, _ = notifier
    m = Monitor(
        client,
        queue,
        registry,
        n,
        interval_seconds=0.2,
        lag_per_worker=2,
        backlog_seconds=0.3,
        stuck_seconds=0.3,
    )
    # The test Redis has no persistence and has just been flushed: take the
    # one-off Redis alerts that causes here, so each test sees only its own.
    m._check_redis()
    return m


def test_monitor_reports_a_worker_that_vanished(monitor, registry):
    registry.report(
        "w1",
        state="running",
        job_id="abcdef0123",
        job_query={"nodes": 2, "edges": 1, "ids": ["X:1"]},
        job_started_at=time.time() - 42,
        jobs_done=7,
        rss_anon_kb=2048 * 1024,
    )
    assert monitor.tick() == []  # learned about w1
    time.sleep(0.4)  # the registry TTL (0.3s) passes without a refresh
    events = monitor.tick()
    assert [e.kind for e in events] == ["worker_lost"]
    lost = events[0]
    assert lost.fields["worker"] == "w1" and lost.fields["jobs done"] == 7
    assert lost.fields["was running"].startswith(
        "abcdef01 (2 nodes / 1 edges, ids X:1) for 4"
    )
    assert lost.fields["anon RSS"] == "2048 MB"
    assert monitor.tick() == []  # reported once


def test_monitor_ignores_a_worker_that_left_on_purpose(monitor, registry, client):
    registry.report("w1", state="idle", jobs_done=1)
    monitor.tick()
    mark_worker_leaving(client, "w1")
    registry.forget("w1")
    assert monitor.tick() == []
    assert not client.hexists(KNOWN_WORKERS, "w1")


def test_monitor_alerts_on_backlog_once_and_on_clearing(monitor, queue, registry):
    registry.report("w1", state="idle", jobs_done=0)
    for _ in range(3):
        queue.enqueue(Job.new(dict(ONE_HOP)))
    assert monitor.tick() == []  # over, but not for long enough yet
    time.sleep(0.35)
    registry.report("w1", state="idle", jobs_done=0)  # outlive the 0.3s TTL
    events = monitor.tick()
    assert [e.kind for e in events] == ["queue_backlog"]
    assert events[0].fields == {
        "waiting": 3,
        "running": 0,
        "workers": 1,
        "threshold": 2,
    }
    assert monitor.tick() == []  # still over, already said
    for _ in range(3):
        d = queue.receive("w1", block_seconds=0.1)
        queue.ack(d.entry_id)
    events = monitor.tick()
    assert [e.kind for e in events] == ["queue_backlog_cleared"]
    assert monitor.tick() == []


def test_monitor_backlog_must_stay_over_the_threshold(monitor, queue, registry, client):
    registry.report("w1", state="idle", jobs_done=0)
    for _ in range(3):
        queue.enqueue(Job.new(dict(ONE_HOP)))
    assert monitor.tick() == []
    time.sleep(0.2)
    # dips under for one look: the spell starts over
    for _ in range(2):
        queue.ack(queue.receive("w1", block_seconds=0.1).entry_id)
    registry.report("w1", state="idle", jobs_done=2)
    assert monitor.tick() == []
    assert not client.exists(BACKLOG_SINCE)
    queue.enqueue(Job.new(dict(ONE_HOP)))
    assert monitor.tick() == []
    time.sleep(0.2)
    registry.report("w1", state="idle", jobs_done=2)
    assert monitor.tick() == []  # 0.2s into the new spell, not 0.4s since the first
    time.sleep(0.15)
    registry.report("w1", state="idle", jobs_done=2)
    assert [e.kind for e in monitor.tick()] == ["queue_backlog"]


def test_monitor_backlog_threshold_scales_with_workers(monitor, queue, registry):
    registry.report("w1", state="idle", jobs_done=0)
    registry.report("w2", state="idle", jobs_done=0)
    for _ in range(3):
        queue.enqueue(Job.new(dict(ONE_HOP)))
    assert monitor.tick() == []
    time.sleep(0.35)
    registry.report("w1", state="idle", jobs_done=0)  # keep both alive
    registry.report("w2", state="idle", jobs_done=0)
    assert monitor.tick() == []  # 3 waiting is under 2 x 2 workers
    queue.enqueue(Job.new(dict(ONE_HOP)))
    assert monitor.tick() == []
    time.sleep(0.2)
    registry.report("w1", state="idle", jobs_done=0)
    registry.report("w2", state="idle", jobs_done=0)
    time.sleep(0.15)
    events = monitor.tick()
    assert [e.kind for e in events] == ["queue_backlog"]
    assert events[0].fields["threshold"] == 4


def test_monitor_alerts_on_a_stuck_job(monitor, queue):
    queue.enqueue(Job.new(dict(ONE_HOP)))
    d = queue.receive("slow", block_seconds=0.1)
    assert monitor.tick() == []
    time.sleep(0.35)
    events = monitor.tick()
    assert [e.kind for e in events] == ["queue_stuck"]
    assert events[0].fields["worker"] == "slow"
    assert monitor.tick() == []  # the same stuck job is not repeated
    queue.ack(d.entry_id)
    assert monitor.tick() == []


def test_monitor_recreates_a_lost_queue_and_says_why(monitor, queue, client):
    watch_queue(queue, monitor.notifier)
    queue.enqueue(Job.new(dict(ONE_HOP)))
    client.flushdb()
    queue.enqueue(Job.new(dict(ONE_HOP)))  # the API's XADD: stream back, group not
    kinds = [e.kind for e in monitor.tick()]
    # The flush took the monitor's own record of Redis too, which reads as
    # a Redis that kept no data; the loss itself comes through the hook.
    assert set(kinds) <= {"redis_restarted", "redis_unsafe"}
    lost = [a for a in monitor.notifier.recent() if a["kind"] == "queue_lost"]
    assert len(lost) == 1
    assert "FLUSHDB was called" in lost[0]["fields"]["cause"]
    assert queue.stats().lag == 1  # the job added after the loss is delivered
    assert monitor.tick() == []
    assert len([a for a in monitor.notifier.recent() if a["kind"] == "queue_lost"]) == 1


def test_monitor_reports_a_redis_restart_once(monitor, client):
    client.set("gandalf:notify:redis_run_id", "an-earlier-run")
    events = monitor.tick()
    assert [e.kind for e in events] == ["redis_restarted"]
    assert events[0].fields["data kept"] == "yes"
    assert monitor.tick() == []


def test_monitor_reports_evictions(monitor, client):
    # A baseline above zero stands in for evictions: Redis's counter is
    # what it is; the alert is on the counter passing what was last seen.
    client.set("gandalf:notify:redis_evicted", -3)
    events = monitor.tick()
    assert [e.kind for e in events] == ["redis_evicting"]
    assert "evicted 3 keys" in events[0].detail
    assert monitor.tick() == []


def test_monitor_trims_finished_jobs(monitor, queue):
    for _ in range(3):
        queue.enqueue(Job.new(dict(ONE_HOP)))
    done = queue.receive("a", block_seconds=0.1)
    queue.ack(done.entry_id)
    monitor.tick()
    assert queue.length() == 2


def test_only_one_monitor_is_active(client, queue, registry, notifier):
    n, _ = notifier
    first = Monitor(
        client,
        queue,
        registry,
        n,
        interval_seconds=0.2,
        lag_per_worker=1,
        backlog_seconds=0,
    )
    second = Monitor(
        client,
        queue,
        registry,
        n,
        interval_seconds=0.2,
        lag_per_worker=1,
        backlog_seconds=0,
    )
    first._check_redis()  # the test Redis's one-off alerts
    queue.enqueue(Job.new(dict(ONE_HOP)))
    assert first.is_leader() is True
    assert second.is_leader() is False
    assert second.tick() == []
    assert [e.kind for e in first.tick()] == ["queue_backlog"]
    client.delete("gandalf:notify:monitor")  # the leader died
    assert second.is_leader() is True


def test_worker_emits_its_lifecycle_and_job_events(
    graph, bmt, queue, store, registry, history, notifier, client
):  # noqa: F811
    n, hook = notifier
    w = Worker(
        graph,
        bmt,
        queue,
        store,
        consumer="w1",
        max_jobs=3,
        block_seconds=0.05,
        registry=registry,
        history=history,
        notifier=n,
    )
    retried = Job.new(dict(ONE_HOP))
    queue.enqueue(retried)
    first = queue.receive("died", block_seconds=0.1)  # a worker took it and died
    assert first.job == retried
    broken = Job.new(
        {
            "message": {
                "query_graph": {
                    "nodes": {"n0": {"ids": ["X:1"]}},
                    "edges": {"e0": {"subject": "n0", "object": "n9"}},
                }
            }
        }
    )
    queue.enqueue(broken)
    queue.enqueue(Job.new(dict(ONE_HOP)))
    time.sleep(0.3)  # past claim_idle_seconds: the abandoned job is claimable

    assert w.run() == 3
    kinds = [a["kind"] for a in reversed(n.recent())]
    assert kinds == [
        "worker_started",
        "job_retried",
        "job_failed",
        "worker_recycled",
    ] or kinds == ["worker_started", "job_failed", "job_retried", "worker_recycled"]
    assert not client.hexists(KNOWN_WORKERS, "w1")
    assert n.webhook.flush(5.0)
    texts = [r["text"] for r in hook.received]
    assert any("Worker started" in t for t in texts)
    assert any("Job retried" in t for t in texts)
    assert any("Job failed" in t for t in texts)
    assert not any("recycled" in t for t in texts)  # not an enabled kind


def test_worker_reports_a_dead_letter(graph, bmt, queue, store, notifier):  # noqa: F811
    n, hook = notifier
    job = Job.new(dict(ONE_HOP))
    queue.enqueue(job)
    delivery = queue.receive("w", block_seconds=0.1)
    w = Worker(graph, bmt, queue, store, consumer="w", notifier=n)
    w.handle(Delivery(delivery.entry_id, job, deliveries=3, poisoned=True))
    assert n.recent()[0]["kind"] == "job_dead_lettered"
    assert n.webhook.flush(5.0)
    assert "Job dead-lettered" in hook.received[0]["text"]


def test_status_json_lists_alerts(api, notifier, monkeypatch):
    n, _ = notifier
    monkeypatch.setattr(gandalf_server, "NOTIFIER", n)
    n.emit(Event("queue_backlog", "Queue backlog", "7 waiting", {"waiting": 7}))
    alerts = api.get("/status.json").json()["alerts"]
    assert alerts["slack"] is True
    assert "worker_lost" in alerts["kinds"]
    assert alerts["recent"][0]["title"] == "Queue backlog"
    assert alerts["recent"][0]["fields"] == {"waiting": 7}


# ---------------------------------------------------------------------------
# Redis timeouts and outages
# ---------------------------------------------------------------------------

from gandalf.jobs import blocking_slice, redis_client  # noqa: E402


def test_redis_client_defaults_and_url_override(redis_url, monkeypatch):
    monkeypatch.setattr(settings, "queue_socket_timeout_seconds", 12.0)
    kwargs = redis_client(redis_url).connection_pool.connection_kwargs
    assert kwargs["socket_timeout"] == 12.0 and kwargs["socket_connect_timeout"] == 5.0
    kwargs = redis_client(
        redis_url + "?socket_timeout=2"
    ).connection_pool.connection_kwargs
    assert kwargs["socket_timeout"] == 2.0  # the URL wins, as redis-py has it


def test_blocking_reads_stay_under_a_short_socket_timeout(redis_url):
    """A ?socket_timeout shorter than the waits raised TimeoutError; now it is sliced."""
    short = redis.Redis.from_url(redis_url + "?socket_timeout=1")
    assert blocking_slice(short, 5.0) == 0.5
    q = JobQueue(
        short,
        stream="t:jobs",
        group="t:workers",
        dead_stream="t:dead",
        max_deliveries=2,
        claim_idle_seconds=1,
    )
    q.ensure_group()
    t0 = time.monotonic()
    assert q.receive("w", block_seconds=5.0) is None  # one slice, no exception
    assert time.monotonic() - t0 < 1.5

    store = ResultStore(
        short, prefix="t:result", ttl_seconds=60, chunk_bytes=1024, zstd_level=1
    )
    short_url = redis_url + "?socket_timeout=1"

    async def _nobody(reader):
        assert blocking_slice(reader.client, 5.0) == 0.5
        return await reader.wait("nobody", timeout=2.2)

    t0 = time.monotonic()
    assert _read(short_url, _nobody) is None  # several slices, no exception
    assert 2.0 <= time.monotonic() - t0 < 3.5

    def _later():
        time.sleep(1.3)
        store.put("late", b'{"ok":1}')

    threading.Thread(target=_later, daemon=True).start()
    result = _read(short_url, lambda r: r.wait("late", timeout=5.0))
    assert result is not None and result.decompress() == b'{"ok":1}'


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _start_redis(port: int) -> subprocess.Popen:
    binary = shutil.which("redis-server")
    if binary is None:
        pytest.fail("redis-server binary needed for the outage test")
    proc = subprocess.Popen(
        [binary, "--port", str(port), "--save", "", "--appendonly", "no"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    probe = redis.Redis(port=port, socket_connect_timeout=0.2)

    def _up() -> bool:
        try:
            return bool(probe.ping())
        except redis.ConnectionError:
            return False

    assert _wait_for(_up, 10.0), "redis-server did not start"
    return proc


def test_worker_survives_a_redis_outage(graph, bmt):  # noqa: F811
    """Redis goes away and comes back; the worker waits it out and keeps working."""
    port = _free_port()
    proc = _start_redis(port)
    url = f"redis://127.0.0.1:{port}/0?socket_timeout=1"
    client = redis_client(url)
    queue = JobQueue(
        client,
        stream="o:jobs",
        group="o:w",
        dead_stream="o:dead",
        max_deliveries=2,
        claim_idle_seconds=5,
    )
    store = ResultStore(
        client, prefix="o:result", ttl_seconds=60, chunk_bytes=1024, zstd_level=1
    )
    registry = WorkerRegistry(client, prefix="o:worker", ttl_seconds=30)
    w = Worker(
        graph,
        bmt,
        queue,
        store,
        consumer="w1",
        block_seconds=0.2,
        keepalive_seconds=0.1,
        registry=registry,
    )
    thread = threading.Thread(target=w.run, daemon=True)
    thread.start()
    try:
        queue.enqueue(Job.new(dict(ONE_HOP)))
        assert _wait_for(lambda: w.jobs_done == 1)

        proc.terminate()
        proc.wait(timeout=10)
        time.sleep(2.5)  # several failed polls: the loop must still be alive
        assert thread.is_alive()

        proc = _start_redis(port)
        queue.ensure_group()  # the group died with the (unpersisted) server
        queue.enqueue(Job.new(dict(ONE_HOP)))
        # the retry backoff was growing during the outage (1, 2, 4 ... up to 30s)
        assert _wait_for(lambda: w.jobs_done == 2, timeout=40.0)
        assert thread.is_alive()
    finally:
        w.stop()
        thread.join(timeout=10)
        proc.terminate()
        proc.wait(timeout=10)


def test_worker_reports_a_restart_after_a_crash(
    graph, bmt, queue, store, registry, notifier
):  # noqa: F811
    """A live report under its own name tells a starting worker its last instance died."""
    n, hook = notifier
    registry.report(
        "w1",
        pid=1,
        state="running",
        started_at=time.time() - 20,
        jobs_done=7,
        job_id="deadbeef0000",
        job_query={"nodes": 3, "edges": 2, "ids": ["CHEBI:6801"]},
        job_started_at=time.time() - 4,
        rss_anon_kb=9 * 1024 * 1024,
        stopping=False,
    )
    w = Worker(
        graph,
        bmt,
        queue,
        store,
        consumer="w1",
        max_jobs=1,
        block_seconds=0.05,
        registry=registry,
        notifier=n,
    )
    queue.enqueue(Job.new(dict(ONE_HOP)))
    assert w.run() == 1
    kinds = [a["kind"] for a in reversed(n.recent())]
    assert kinds == ["worker_restarted", "worker_recycled"]
    restarted = n.recent()[-1]
    assert restarted["severity"] == "critical"
    assert "killed from outside" in restarted["detail"]
    f = restarted["fields"]
    assert f["jobs done"] == 7 and f["was running"].startswith(
        "deadbeef (3 nodes / 2 edges, ids CHEBI:6801)"
    )
    assert f["anon RSS"] == "9216 MB" and f["previous lifetime"].endswith("s")
    assert "died with" not in f


def test_worker_restart_reports_its_last_words(
    graph, bmt, queue, store, registry, notifier
):  # noqa: F811
    n, _ = notifier
    registry.report(
        "w1",
        pid=1,
        state="idle",
        started_at=time.time() - 5,
        jobs_done=0,
        stopping=False,
    )
    registry.record_last_words(
        "w1", "redis.exceptions.TimeoutError: Timeout reading from socket"
    )
    w = Worker(
        graph,
        bmt,
        queue,
        store,
        consumer="w1",
        max_jobs=0,
        block_seconds=0.05,
        registry=registry,
        notifier=n,
    )
    w.notify(w._start_event())
    event = n.recent()[0]
    assert event["kind"] == "worker_restarted"
    assert "died with the error below" in event["detail"]
    assert event["fields"]["died with"].startswith("redis.exceptions.TimeoutError")
    assert registry.last_words("w1") == ""  # consumed


def test_worker_events_are_throttled_per_worker(notifier):
    n, hook = notifier
    sent = [
        n.emit(Event("worker_started", "Worker started", fields={"worker": "flapper"})),
        n.emit(Event("worker_started", "Worker started", fields={"worker": "flapper"})),
        n.emit(Event("worker_started", "Worker started", fields={"worker": "other"})),
        n.emit(
            Event("worker_restarted", "Worker restarted", fields={"worker": "flapper"})
        ),
    ]
    assert sent == [True, False, True, True]


def test_api_answers_503_when_redis_is_gone(api, graph, bmt, monkeypatch):  # noqa: F811
    dead = redis.Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.1)
    monkeypatch.setattr(
        gandalf_server,
        "QUEUE",
        JobQueue(
            dead,
            stream="x",
            group="x",
            dead_stream="x",
            max_deliveries=1,
            claim_idle_seconds=1,
        ),
    )
    dead_async = redis.asyncio.Redis(
        host="127.0.0.1", port=1, socket_connect_timeout=0.1
    )
    monkeypatch.setattr(
        gandalf_server, "AQUEUE", AsyncJobQueue(dead_async, stream="x", group="x")
    )
    monkeypatch.setattr(gandalf_server, "RESULTS", ResultReader(dead_async))
    resp = api.post("/query", json=ONE_HOP)
    assert resp.status_code == 503 and "Queue unavailable" in resp.json()["detail"]
    body = dict(ONE_HOP)
    body["callback"] = "http://cb.invalid/x"
    assert api.post("/asyncquery", json=body).status_code == 503
    assert api.get("/status.json").status_code == 503


def test_worker_back_after_recycling_is_not_a_slack_start(
    graph, bmt, queue, store, registry, notifier
):  # noqa: F811
    """The process that takes over after a recycle is routine, not a new worker."""
    n, hook = notifier

    def worker() -> Worker:
        return Worker(
            graph,
            bmt,
            queue,
            store,
            consumer="w1",
            max_jobs=1,
            block_seconds=0.05,
            registry=registry,
            notifier=n,
        )

    queue.enqueue(Job.new(dict(ONE_HOP)))
    queue.enqueue(Job.new(dict(ONE_HOP)))
    assert worker().run() == 1
    assert worker().run() == 1  # the same pod's next process
    kinds = [a["kind"] for a in reversed(n.recent())]
    assert kinds == [
        "worker_started",
        "worker_recycled",
        "worker_recycled",
        "worker_recycled",
    ]
    assert n.recent()[1]["title"] == "Worker back after recycling"
    assert n.webhook.flush(5.0)
    assert sum("Worker started" in r["text"] for r in hook.received) == 1


def test_a_stopped_worker_is_not_recycled(graph, bmt, queue, store):  # noqa: F811
    """SIGTERM (scale-down, rollout) exits; only the job limit recycles."""
    w = Worker(graph, bmt, queue, store, consumer="w", max_jobs=5, block_seconds=0.05)
    w.stop()
    assert w.run() == 0
    assert not w.recycled


def _start_recycling_worker(redis_url: str, tmp_path) -> subprocess.Popen:
    """Run ``python -m gandalf.worker`` with a one-job limit, so it recycles after each job."""
    from tests.search_fixtures import EDGES_FILE, NODES_FILE
    from gandalf.loader import build_graph_from_jsonl

    graph_dir = tmp_path / "graph"
    build_graph_from_jsonl(EDGES_FILE, NODES_FILE).save_mmap(graph_dir)
    env = {
        **os.environ,
        "GANDALF_GRAPH_PATH": str(graph_dir),
        "GANDALF_QUEUE_URL": redis_url,
        "GANDALF_QUEUE_STREAM": "e2e:jobs",
        "GANDALF_QUEUE_GROUP": "e2e:workers",
        "GANDALF_WORKER_NAME": "e2e",
        "GANDALF_WORKER_MAX_JOBS": "1",
        "GANDALF_WORKER_MAX_JOBS_JITTER": "0",
        "GANDALF_WORKER_METRICS_PORT": "0",
        "GANDALF_WORKER_HEARTBEAT_FILE": str(tmp_path / "heartbeat"),
        "GANDALF_QUEUE_BLOCK_SECONDS": "0.2",
        "GANDALF_OTEL_ENABLED": "false",
    }
    return subprocess.Popen(
        [sys.executable, "-m", "gandalf.worker"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _e2e_queue(client: redis.Redis) -> JobQueue:
    """The queue :func:`_start_recycling_worker`'s worker consumes."""
    queue = JobQueue(
        client,
        stream="e2e:jobs",
        group="e2e:workers",
        dead_stream="e2e:dead",
        max_deliveries=3,
        claim_idle_seconds=45,
    )
    queue.ensure_group()
    return queue


def test_a_recycling_worker_process_execs_in_place(redis_url, client, tmp_path):
    """The real process: at its job limit it replaces itself, same PID.

    The container never stops, so Kubernetes counts no restart and applies
    no crash-loop backoff; the next job is taken by the new image.
    """
    proc = _start_recycling_worker(redis_url, tmp_path)
    try:
        queue = _e2e_queue(client)
        store = ResultStore.from_settings(client)
        registry = WorkerRegistry(client, ttl_seconds=45)
        first, second = Job.new(dict(ONE_HOP)), Job.new(dict(ONE_HOP))
        queue.enqueue(first)
        queue.enqueue(second)

        def answered(job: Job) -> bool:
            return client.exists(store._key(job.job_id, "meta")) > 0

        assert _wait_for(lambda: answered(first) and answered(second), 120.0)
        # Both jobs ran, one per process image, and the process never exited.
        assert proc.poll() is None
        assert _wait_for(lambda: registry.get("e2e") is not None, 30.0)
        report = registry.get("e2e")
        assert report["pid"] == proc.pid
        assert report["jobs_done"] in (0, 1)  # a fresh image's own count
    finally:
        proc.terminate()
        _, err = proc.communicate(timeout=60)
    assert proc.returncode == 0, err.decode()[-3000:]
    # Each new image saw the recycle note and reported a routine comeback.
    assert err.count(b"Worker back after recycling") == 2


def test_a_worker_stopped_while_recycling_stops(redis_url, client, tmp_path):
    """SIGTERM sent as the worker recycles stops the fresh image, too.

    A stop that arrived after ``run`` chose to recycle used to set only the
    old image's flag, which ``exec`` discarded: the fresh image ran on, and
    the pod never stopped.  The signal is sent the moment the worker
    announces the recycle, inside the window between the loop and ``exec``.
    """
    proc = _start_recycling_worker(redis_url, tmp_path)
    assert proc.stderr is not None
    log: list[bytes] = []
    try:
        _e2e_queue(client).enqueue(Job.new(dict(ONE_HOP)))
        for line in proc.stderr:
            log.append(line)
            if b"alert worker_recycled: Worker recycled" in line:
                proc.send_signal(signal.SIGTERM)
                break
        else:
            pytest.fail("the worker exited before it recycled")
        _, err = proc.communicate(timeout=60)
    finally:
        proc.kill()
    # Taken by the old image before it chose not to exec, or by the fresh
    # one as soon as it unblocked the signal: either way the process exits.
    assert proc.returncode == 0, (b"".join(log) + err).decode()[-3000:]


def test_wait_for_redis_waits_quietly_for_a_late_redis():
    """A Redis that comes up late is waited for: one warning, then 'up'."""
    import logging

    from gandalf.jobs import wait_for_redis

    class _Records(logging.Handler):
        def __init__(self) -> None:
            super().__init__(logging.INFO)
            self.records: list[logging.LogRecord] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.records.append(record)

    # Directly on the logger: the app's logging setup may stop propagation.
    caplog = _Records()
    jobs_logger = logging.getLogger("gandalf.jobs")
    old_level = jobs_logger.level
    jobs_logger.addHandler(caplog)
    jobs_logger.setLevel(logging.INFO)
    port = _free_port()
    client = redis.Redis(port=port, socket_connect_timeout=0.2)
    result: list[bool] = []
    thread = threading.Thread(target=lambda: result.append(wait_for_redis(client)))
    thread.start()
    # redis-py retries inside one PING, so an attempt can take seconds; wait
    # for the first failure to be logged, then several more attempts.
    assert _wait_for(
        lambda: any("aiting for Redis" in r.getMessage() for r in caplog.records),
        timeout=15.0,
    )
    time.sleep(2.0)
    assert thread.is_alive()
    proc = _start_redis(port)
    try:
        thread.join(timeout=10)
        assert result == [True]
        waiting = [r for r in caplog.records if "aiting for Redis" in r.getMessage()]
        assert len(waiting) == 1  # not one line per attempt
        assert any("is up after" in r.getMessage() for r in caplog.records)
    finally:
        jobs_logger.removeHandler(caplog)
        jobs_logger.setLevel(old_level)
        proc.terminate()
        proc.wait(timeout=10)


def test_wait_for_redis_ends_on_stop():
    """A stop signal during the wait ends it, and says Redis never answered."""
    from gandalf.jobs import wait_for_redis

    client = redis.Redis(port=_free_port(), socket_connect_timeout=0.2)
    stop = threading.Event()
    threading.Timer(0.5, stop.set).start()
    started = time.monotonic()
    assert wait_for_redis(client, stop) is False
    assert time.monotonic() - started < 5


def test_worker_starts_before_redis_and_waits(graph, bmt):  # noqa: F811
    """A worker started before Redis waits for it instead of dying."""
    port = _free_port()
    url = f"redis://127.0.0.1:{port}/0?socket_timeout=1&socket_connect_timeout=0.2"
    client = redis_client(url)
    queue = JobQueue(
        client,
        stream="s:jobs",
        group="s:w",
        dead_stream="s:dead",
        max_deliveries=2,
        claim_idle_seconds=5,
    )
    store = ResultStore(
        client, prefix="s:result", ttl_seconds=60, chunk_bytes=1024, zstd_level=1
    )
    w = Worker(graph, bmt, queue, store, consumer="w1", block_seconds=0.2)
    thread = threading.Thread(target=w.run, daemon=True)
    thread.start()
    proc = None
    try:
        time.sleep(1.5)
        assert thread.is_alive()
        proc = _start_redis(port)
        queue.enqueue(Job.new(dict(ONE_HOP)))
        assert _wait_for(lambda: w.jobs_done == 1, timeout=20.0)
    finally:
        w.stop()
        thread.join(timeout=10)
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=10)
