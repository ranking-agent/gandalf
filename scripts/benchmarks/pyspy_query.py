#!/usr/bin/env python3
"""Sample one query with py-spy, to see where response building spends its time.

The stage profiler says ``build_response`` is most of a large query; this
says *why*: is it the Python loop in ``_build_response``, the helpers it
calls (edge and node records, results written as JSON), the sheer number of
objects a big response is made of, or ``orjson`` serializing them at the end?

py-spy is a sampling profiler that reads the process from outside, so unlike
cProfile or a line profiler it does not slow the Python loop down and does
not shift the balance between Python code and C code.  Its numbers are
shares of real time.

Each query runs exactly as the server runs it: ``server._prepare_query``,
then ``execute.run_query`` (``lookup``, annotators, submitter aggregator,
``to_fragments``), then ``execute.serialize_response`` (``orjson.dumps``),
then the response dict is freed, all with GC paused as the server pauses it.
The graph load, BMT and warm-up runs are not counted.

Usage::

    pip install py-spy

    # A real graph and a query file (one TRAPI body, or a list of them)
    python scripts/benchmarks/pyspy_query.py run \\
        --graph translatorkg/gandalf_mmap \\
        --queries bench_results/real_queries.json \\
        --query xl_3hop_pathfinder_exact_3 --repeat 5

    # Or the synthetic graph (built and cached on first use)
    python scripts/benchmarks/pyspy_query.py run --synthetic medium \\
        --query 2hop_chemical_gene_disease

    # A live server or queue worker: record it, then analyze the file
    py-spy record --pid <PID> --format raw --duration 60 -o live.txt
    python scripts/benchmarks/pyspy_query.py analyze live.txt

``run`` writes, under ``--out-dir`` (default ``bench_results/pyspy``):

* ``<query>.txt`` -- py-spy's collapsed stacks.  Drop it on
  https://www.speedscope.app for an interactive flame graph (switch to
  "Left Heavy"), or feed it to ``flamegraph.pl`` for an SVG.
* ``<query>.timings.json`` -- wall-clock times and response size per run.

and prints a report:

1. **Wall clock.**  ``run_query``, ``serialize``, freeing the response, the
   response's size, and for scale, ``orjson.loads`` of the same bytes: how
   long C code takes to create every object in a response this size, with no
   Python loop at all.
2. **Phases.**  Each phase's share of the samples, and its time.
3. **Inside _build_response.**  Its time by the function it called (the
   per-result loop lives in helpers such as ``_single_path_json``), by
   innermost Python function, and by the hottest lines of gandalf code, a
   call into numpy or C charged to the gandalf line that made it.
4. **Innermost Python functions** across the whole query, by own time.
5. With ``--native``, the innermost native frames grouped by kind (memory
   allocation, dict/list/str building, zstd, msgpack, LMDB, orjson, the
   interpreter).  This needs a Python built with symbols; on a stripped
   one, most native frames come out as bare addresses.

py-spy needs to ptrace the process.  ``run`` starts the query process as
its own child, which most systems allow; in a container that forbids
ptrace, add ``--cap-add SYS_PTRACE`` (Docker) or the ``SYS_PTRACE``
capability (Kubernetes ``securityContext``), or run as root.
"""

import argparse
import copy
import gc
import json
import linecache
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, NamedTuple, Optional

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_HERE))

DEFAULT_OUT_DIR = _REPO / "bench_results" / "pyspy"

#: A sample counts toward the query when one of these is on its stack.
#: ``_spy_query`` is this script's own; the others are the server's and the
#: queue worker's, for a file recorded with ``py-spy record --pid``.
ANCHORS = (
    "_spy_query",
    "execute_to_bytes",
    "run_query",
    "serialize_response",
    "CustomORJSONResponse.render",
)

#: The phase a sample belongs to: the first of these on its stack, looked
#: for in this order, so a sample in ``_build_response`` under ``lookup`` is
#: ``build_response``, not ``lookup``.
PHASES = (
    ("serialize_response", "serialize (orjson.dumps)"),
    ("CustomORJSONResponse.render", "serialize (orjson.dumps)"),
    ("_free_response", "free the response dict"),
    ("to_fragments", "to_fragments"),
    ("annotate_response", "annotators"),
    ("add_submitter_aggregator", "submitter aggregator"),
    ("_build_response", "build_response"),
    ("reconstruct_paths", "lookup: reconstruct paths"),
    ("query_edge", "lookup: traversal"),
    ("query_subclass_edge", "lookup: traversal"),
    ("lookup", "lookup: other"),
)

#: Inside ``_build_response``, time is also charged to the line of these
#: functions it was spent under, however deep in helpers.
CALL_SITE_FUNCS = ("_build_response", "_single_path_json")

#: Native frames by kind, for ``--native`` recordings: (kind, pattern),
#: first match wins.
NATIVE_KINDS = (
    ("orjson", re.compile(r"orjson", re.I)),
    ("zstd", re.compile(r"zstd", re.I)),
    ("msgpack", re.compile(r"msgpack|unpack_", re.I)),
    ("LMDB", re.compile(r"^mdb_|lmdb", re.I)),
    ("numpy", re.compile(r"numpy|npy_|PyArray|ufunc", re.I)),
    (
        "memory: allocate / free",
        re.compile(
            r"malloc|calloc|realloc|free|mmap|munmap|madvise|brk|PyMem_|"
            r"PyObject_Malloc|PyObject_Free|_PyObject_GC_|dealloc|obmalloc|"
            r"pymalloc|arena|clear_page|page_fault",
            re.I,
        ),
    ),
    (
        "dict / list / str / int objects",
        re.compile(
            r"PyDict|dict_|insertdict|lookdict|PyList|list_|PyTuple|tuple_|"
            r"PyUnicode|unicode_|PyLong|long_|PyBytes|bytes_|PySet|set_",
        ),
    ),
    (
        "interpreter",
        re.compile(r"_PyEval|PyEval|_Py_|PyObject_|PyFrame|frame|vectorcall", re.I),
    ),
)

_FRAME = re.compile(r"^(?P<func>.*?) \((?P<file>[^()]*?)(?::(?P<line>\d+))?\)$")


# ---------------------------------------------------------------------------
# The query process (runs under py-spy)
# ---------------------------------------------------------------------------


def _free_response(holder: list) -> None:
    """Drop the last reference to the response, so freeing it is sampled here."""
    holder.clear()


def _one_query(graph, bmt, body) -> tuple[dict, bytes]:
    """Run one prepared query as the server does; time each part."""
    from gandalf.execute import run_query, serialize_response
    from gandalf.search.gc_utils import gc_disabled

    with gc_disabled():
        t0 = time.perf_counter()
        response = run_query(graph, bmt, body)
        t1 = time.perf_counter()
        data = serialize_response(response)
        t2 = time.perf_counter()
        holder = [response]
        del response
        _free_response(holder)
        t3 = time.perf_counter()
    return {
        "run_query_ms": (t1 - t0) * 1000,
        "serialize_ms": (t2 - t1) * 1000,
        "free_ms": (t3 - t2) * 1000,
    }, data


def _spy_query(graph, bmt, body: dict) -> tuple[dict, bytes]:
    """The measured runs go through here: the analysis keeps only the samples
    with this frame on the stack."""
    return _one_query(graph, bmt, body)


def _warm_query(graph, bmt, body: dict) -> tuple[dict, bytes]:
    return _one_query(graph, bmt, body)


def _shape(data: bytes) -> dict:
    """The response's size, and how long orjson takes to build it as objects."""
    import orjson

    gc.disable()
    try:
        t0 = time.perf_counter()
        parsed = orjson.loads(data)
        loads_ms = (time.perf_counter() - t0) * 1000
        message = parsed.get("message") or {}
        kg = message.get("knowledge_graph") or {}
        shape = {
            "bytes": len(data),
            "results": len(message.get("results") or []),
            "kg_nodes": len(kg.get("nodes") or {}),
            "kg_edges": len(kg.get("edges") or {}),
            "auxiliary_graphs": len(message.get("auxiliary_graphs") or {}),
            "orjson_loads_ms": loads_ms,
        }
        del parsed
    finally:
        gc.enable()
    return shape


def cmd_worker(args) -> int:
    """Load the graph, warm up, then run the measured queries."""
    # The server module loads a graph at import unless told not to.
    os.environ.setdefault("GANDALF_SKIP_PRELOAD", "true")
    from gandalf.biolink import make_toolkit
    from gandalf.graph import CSRGraph
    from gandalf.search import reconstruct
    from gandalf.server import _prepare_query

    if args.path_cap is not None:
        reconstruct.MAX_PATH_LIMIT = args.path_cap
    raw = json.loads(Path(args.body).read_text())
    bmt = make_toolkit()
    graph = CSRGraph.load_mmap(args.graph)

    runs = []
    data = b""
    for i in range(args.warmup + args.repeat):
        body = copy.deepcopy(raw)
        # The deadline is left out: a profiled run must not time out halfway.
        _prepare_query(body)
        gc.collect()
        measured = i >= args.warmup
        timings, data = (_spy_query if measured else _warm_query)(graph, bmt, body)
        label = f"run {i - args.warmup + 1}" if measured else f"warm-up {i + 1}"
        print(
            f"  {label}: run_query {timings['run_query_ms']:.0f} ms, "
            f"serialize {timings['serialize_ms']:.0f} ms, "
            f"free {timings['free_ms']:.0f} ms",
            file=sys.stderr,
            flush=True,
        )
        if measured:
            runs.append(timings)
        del body

    report = {"runs": runs, "shape": _shape(data)}
    Path(args.timings).write_text(json.dumps(report, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Running py-spy
# ---------------------------------------------------------------------------


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "query"


def cmd_run(args) -> int:
    from bench_lookup import resolve_graph

    pyspy = shutil.which("py-spy")
    if pyspy is None:
        sys.exit("py-spy is not installed: pip install py-spy")

    graph_dir, queries = resolve_graph(args)
    if args.query is None:
        if len(queries) != 1:
            sys.exit(
                "pass --query NAME, one of: " + ", ".join(q["name"] for q in queries)
            )
        chosen = queries[0]
    else:
        matching = [q for q in queries if q["name"] == args.query]
        if not matching:
            sys.exit(
                f"no query named {args.query!r}; have: "
                + ", ".join(q["name"] for q in queries)
            )
        chosen = matching[0]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Not Path.with_suffix: a name like "queries.json#2" has a dot of its own.
    stem = _safe_name(chosen["name"])
    body_path = out_dir / f"{stem}.body.json"
    raw_path = out_dir / f"{stem}.txt"
    timings_path = out_dir / f"{stem}.timings.json"
    body_path.write_text(json.dumps(chosen["body"]))

    command = [pyspy, "record", "--format", "raw", "--rate", str(args.rate)]
    # Follow child processes: on Windows a venv's python.exe is a launcher
    # that runs the real interpreter as its child, and holds no Python
    # itself ("Failed to find python version from target process").
    command.append("--subprocesses")
    command += ["--output", str(raw_path)]
    if args.native:
        command.append("--native")
    command += [
        "--",
        sys.executable,
        str(Path(__file__).resolve()),
        "worker",
        "--graph",
        str(graph_dir),
        "--body",
        str(body_path),
        "--timings",
        str(timings_path),
        "--warmup",
        str(args.warmup),
        "--repeat",
        str(args.repeat),
    ]
    if args.path_cap is not None:
        command += ["--path-cap", str(args.path_cap)]

    print(f"Profiling {chosen['name']} on {graph_dir} ...", flush=True)
    completed = subprocess.run(command)
    if completed.returncode != 0 or not raw_path.exists():
        print(
            "\npy-spy failed.  "
            + (
                "If it was refused access to the process, run the terminal "
                "as Administrator."
                if sys.platform == "win32"
                else "If it could not attach (permission denied), the system "
                "forbids ptrace: run as root, or give the container the "
                "SYS_PTRACE capability."
            ),
            file=sys.stderr,
        )
        return completed.returncode or 1

    print()
    print(
        analyze(
            raw_path,
            timings_path=timings_path,
            top=args.top,
            title=chosen["name"],
        )
    )
    print(f"\nFlame graph: open {raw_path} at https://www.speedscope.app")
    return 0


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


class Frame(NamedTuple):
    """One stack frame; *line* is None for a native frame."""

    func: str
    file: str
    line: Optional[int]

    @property
    def is_python(self) -> bool:
        return self.file.endswith(".py") or self.file.startswith("<")

    def label(self) -> str:
        return f"{self.func} ({self.file})"


def parse_frame(text: str) -> Frame:
    """One py-spy frame, ``func (file:line)``.

    >>> parse_frame("_build_response (gandalf/search/lookup.py:2001)")
    Frame(func='_build_response', file='gandalf/search/lookup.py', line=2001)
    >>> parse_frame("PyDict_SetItem (libpython3.12.so.1.0)")
    Frame(func='PyDict_SetItem', file='libpython3.12.so.1.0', line=None)
    >>> parse_frame(r"lookup (C:\\src\\gandalf\\gandalf\\search\\lookup.py:52)")
    Frame(func='lookup', file='C:/src/gandalf/gandalf/search/lookup.py', line=52)
    """
    match = _FRAME.match(text)
    if match is None:
        return Frame(text, "", None)
    line = match.group("line")
    # Paths with forward slashes, whatever the recording's platform
    file = match.group("file").replace("\\", "/")
    return Frame(match.group("func"), file, int(line) if line else None)


def read_samples(path: Path) -> Iterable[tuple[list[Frame], int]]:
    """py-spy's raw (collapsed) format: ``frame;frame;... count`` per line,
    outermost frame first."""
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            stack, _, count = line.rpartition(" ")
            if not stack or not count.isdigit():
                continue
            # py-spy may lead with a process or thread label; it parses as a
            # frame with no file and matches nothing.
            yield [parse_frame(f) for f in stack.split(";")], int(count)


def _phase_of(funcs: set) -> str:
    for func, phase in PHASES:
        if func in funcs:
            return phase
    return "other"


def _native_kind(frame: Frame) -> str:
    """What a native frame is doing, from its symbol and its library.

    >>> _native_kind(Frame("PyDict_SetItem", "libpython3.12.so.1.0", None))
    'dict / list / str / int objects'
    >>> _native_kind(Frame("mapiter_get", "numpy/_core/_multiarray_umath.so", None))
    'numpy'
    >>> _native_kind(Frame("0x17d7a29", "python3.13", None))
    'unresolved address (python3.13)'
    """
    unresolved = re.match(r"^0x[0-9a-f]+$", frame.func) is not None
    # A bare address still names its library, which may say enough.
    text = frame.file if unresolved else f"{frame.func} {frame.file}"
    for kind, pattern in NATIVE_KINDS:
        if pattern.search(text):
            return kind
    return f"unresolved address ({frame.file})" if unresolved else "other native"


def _source(file: str, line: int) -> str:
    """The text of a source line, looked up under the repo or ``sys.path``."""
    candidates = [Path(file), _REPO / file] + [Path(p) / file for p in sys.path if p]
    for candidate in candidates:
        if candidate.is_file():
            return linecache.getline(str(candidate), line).strip()
    return ""


class Profile:
    """The samples of a recording that fall inside a query, aggregated."""

    def __init__(self, path: Path, anchors: Iterable[str] = ANCHORS):
        anchors = set(anchors)
        self.total = 0
        self.in_query = 0
        self.phases: Counter = Counter()
        self.lookup_children: Counter = Counter()
        # Inside _build_response
        self.build = 0
        self.build_hot_lines: Counter = Counter()
        self.build_call_sites: Counter = Counter()
        self.build_callees: Counter = Counter()
        self.build_leaves: Counter = Counter()
        self.build_native: Counter = Counter()
        # The whole query
        self.leaves: Counter = Counter()
        self.native: Counter = Counter()
        self.has_native = False

        for frames, count in read_samples(path):
            self.total += count
            funcs = {f.func for f in frames}
            if not funcs & anchors:
                continue
            self.in_query += count
            phase = _phase_of(funcs)
            self.phases[phase] += count

            python = [f for f in frames if f.is_python]
            native_leaf = frames[-1] if not frames[-1].is_python else None
            if native_leaf is not None and frames[-1].file:
                self.has_native = True
                self.native[_native_kind(native_leaf)] += count
            if python:
                leaf = python[-1]
                self.leaves[(leaf.func, leaf.file)] += count

            if phase == "lookup: other":
                at = max(
                    i
                    for i, f in enumerate(python)
                    if f.func in ("lookup", "_lookup_inner")
                )
                below = python[at + 1 :]
                child = below[0].func if below else f"{python[at].func} (own lines)"
                self.lookup_children[child] += count

            if phase != "build_response":
                continue
            self.build += count
            at = max(i for i, f in enumerate(python) if f.func == "_build_response")
            below = python[at + 1 :]
            if below:
                self.build_callees[below[0].label()] += count
            else:
                self.build_callees["_build_response (own lines)"] += count
            self.build_leaves[python[-1].label()] += count
            # The innermost line of gandalf's own code: a call into numpy, the
            # standard library or C is charged to the line that made it.
            ours = [f for f in python[at:] if _is_gandalf(f.file)]
            hot = ours[-1]
            self.build_hot_lines[(hot.func, hot.file, hot.line)] += count
            # The line of the response builder itself that the time is under,
            # however deep in helpers it was spent.
            site = [f for f in python[at:] if f.func in CALL_SITE_FUNCS][-1]
            self.build_call_sites[(site.func, site.file, site.line)] += count
            if native_leaf is not None and frames[-1].file:
                self.build_native[_native_kind(native_leaf)] += count


def _is_gandalf(file: str) -> bool:
    """Whether a py-spy frame's file is part of the gandalf package."""
    return file.startswith("gandalf/") or "/gandalf/gandalf/" in file


def _ms(share: float, total_ms: Optional[float]) -> str:
    return f"{share * total_ms:>9.0f} ms" if total_ms else ""


def _rows(
    counter: Counter, denominator: int, total_ms: Optional[float], top: int
) -> list[str]:
    lines = []
    for key, count in counter.most_common(top):
        share = count / denominator if denominator else 0.0
        lines.append(f"  {share:>6.1%} {_ms(share, total_ms)}  {key}")
    return lines


def analyze(
    raw_path: Path,
    timings_path: Optional[Path] = None,
    top: int = 15,
    title: Optional[str] = None,
    anchors: Iterable[str] = ANCHORS,
) -> str:
    """The report for one recording, as text."""
    profile = Profile(raw_path, anchors)
    out: list[str] = []
    title = title or raw_path.stem
    out.append(f"== {title}")

    if profile.in_query == 0:
        out.append(
            f"No samples inside a query ({profile.total} in all): none of "
            f"{', '.join(anchors)} was on any stack."
        )
        return "\n".join(out)

    # 1. Wall clock
    query_ms: Optional[float] = None
    if timings_path is not None and timings_path.exists():
        report = json.loads(timings_path.read_text())
        runs, shape = report["runs"], report["shape"]
        med = {
            key: statistics.median(r[key] for r in runs)
            for key in ("run_query_ms", "serialize_ms", "free_ms")
        }
        query_ms = sum(med.values())
        mb = shape["bytes"] / 1e6
        out.append(f"\nWall clock (median of {len(runs)} runs, profiler attached):")
        out.append(f"  run_query               {med['run_query_ms']:>9.0f} ms")
        out.append(
            f"  serialize (orjson)      {med['serialize_ms']:>9.0f} ms"
            f"   {mb / (med['serialize_ms'] / 1000):,.0f} MB/s"
            if med["serialize_ms"]
            else f"  serialize (orjson)      {med['serialize_ms']:>9.0f} ms"
        )
        out.append(f"  free the response       {med['free_ms']:>9.0f} ms")
        out.append(f"  total                   {query_ms:>9.0f} ms")
        out.append(
            f"\nResponse: {mb:,.1f} MB, {shape['results']:,} results, "
            f"{shape['kg_nodes']:,} KG nodes, {shape['kg_edges']:,} KG edges, "
            f"{shape['auxiliary_graphs']:,} auxiliary graphs"
        )
        if shape["results"]:
            out.append(
                f"  {query_ms * 1000 / shape['results']:,.1f} us and "
                f"{shape['bytes'] / shape['results']:,.0f} bytes per result"
            )
        out.append(
            f"  orjson.loads of the same bytes: {shape['orjson_loads_ms']:,.0f} ms "
            "(C code building every object of the response, no Python loop)"
        )

    def share_ms(count: int) -> tuple[float, str]:
        share = count / profile.in_query
        return share, _ms(share, query_ms)

    # 2. Phases
    out.append(
        f"\nPhases ({profile.in_query:,} samples in the query, "
        f"{profile.total:,} recorded):"
    )
    out += _rows(profile.phases, profile.in_query, query_ms, len(profile.phases))
    if profile.lookup_children:
        out.append("\n  lookup: other, by function under lookup():")
        out += [
            "  " + row
            for row in _rows(profile.lookup_children, profile.in_query, query_ms, 8)
        ]

    # 3. Inside _build_response
    if profile.build:
        build_share, build_ms = share_ms(profile.build)
        out.append(
            f"\nInside _build_response ({build_share:.1%} of the query"
            f"{',' if build_ms else ''}{build_ms}); shares are of _build_response:"
        )

        def build_rows(counter: Counter) -> list[str]:
            rows = []
            for key, count in counter.most_common(top):
                _, ms = share_ms(count)
                rows.append(f"    {count / profile.build:>6.1%} {ms}  {key}")
            return rows

        out.append("\n  By the function _build_response called (inclusive):")
        out += build_rows(profile.build_callees)
        out.append("\n  By innermost Python function (own time):")
        out += build_rows(profile.build_leaves)
        out.append(
            "\n  Hottest lines of gandalf code (a call into numpy, the standard "
            "library or C is charged to the line that made it):"
        )
        for (func, file, line), count in profile.build_hot_lines.most_common(top):
            _, ms = share_ms(count)
            text = _source(file, line) if line else ""
            where = f"{Path(file).name}:{line} {func}"
            out.append(
                f"    {count / profile.build:>6.1%} {ms}  {where:<44} {text[:70]}"
            )
        out.append(
            "\n  By line of _build_response / _single_path_json (inclusive: "
            "everything the line called):"
        )
        for (func, file, line), count in profile.build_call_sites.most_common(top):
            _, ms = share_ms(count)
            text = _source(file, line) if line else ""
            where = f"{Path(file).name}:{line} {func}"
            out.append(
                f"    {count / profile.build:>6.1%} {ms}  {where:<44} {text[:70]}"
            )
        if profile.build_native:
            out.append(
                "\n  Innermost native frame, by kind (share of _build_response):"
            )
            out += build_rows(profile.build_native)

    # 4. Whole query, innermost Python function
    out.append("\nInnermost Python functions, whole query (own time):")
    leaves = Counter(
        {f"{func} ({file})": count for (func, file), count in profile.leaves.items()}
    )
    out += _rows(leaves, profile.in_query, query_ms, top)

    # 5. Native
    if profile.has_native:
        out.append("\nInnermost native frame, whole query, by kind:")
        out += _rows(profile.native, profile.in_query, query_ms, top)
    return "\n".join(out)


def cmd_analyze(args) -> int:
    raw = Path(args.raw)
    timings = (
        Path(args.timings)
        if args.timings
        else raw.with_name(raw.name.removesuffix(".txt") + ".timings.json")
    )
    print(
        analyze(
            raw,
            timings_path=timings if timings.exists() else None,
            top=args.top,
            anchors=args.anchor or ANCHORS,
        )
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="profile one query under py-spy and report")
    run.add_argument("--graph", help="graph directory (as written by gandalf-build)")
    run.add_argument("--queries", help="TRAPI request body, or a JSON list of them")
    run.add_argument("--query", help="name of the query to run")
    run.add_argument(
        "--synthetic",
        choices=["tiny", "small", "medium"],
        help="build/reuse a synthetic graph of this size instead of --graph",
    )
    run.add_argument("--seed", type=int, default=42, help="synthetic graph seed")
    run.add_argument("--cache-dir", default=str(_REPO / "bench_results" / "cache"))
    run.add_argument("--rebuild", action="store_true", help="rebuild synthetic graph")
    run.add_argument("--warmup", type=int, default=1, help="unsampled runs first")
    run.add_argument("--repeat", type=int, default=3, help="sampled runs")
    run.add_argument("--rate", type=int, default=250, help="samples per second")
    run.add_argument(
        "--native",
        action="store_true",
        help="also sample native frames (C extensions, the interpreter, malloc)",
    )
    run.add_argument(
        "--path-cap",
        type=int,
        help="override reconstruct.MAX_PATH_LIMIT (default: the server's setting)",
    )
    run.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    run.add_argument("--top", type=int, default=15, help="rows per table")
    run.set_defaults(func=cmd_run)

    analyze_cmd = sub.add_parser(
        "analyze", help="report on a recording (py-spy record --format raw)"
    )
    analyze_cmd.add_argument("raw", help="py-spy raw (collapsed stacks) file")
    analyze_cmd.add_argument(
        "--timings", help="the run's timings JSON (default: next to the raw file)"
    )
    analyze_cmd.add_argument(
        "--anchor",
        action="append",
        help=f"count samples with this function on the stack (default: {', '.join(ANCHORS)})",
    )
    analyze_cmd.add_argument("--top", type=int, default=15, help="rows per table")
    analyze_cmd.set_defaults(func=cmd_analyze)

    worker = sub.add_parser("worker", help=argparse.SUPPRESS)
    worker.add_argument("--graph", required=True)
    worker.add_argument("--body", required=True)
    worker.add_argument("--timings", required=True)
    worker.add_argument("--warmup", type=int, default=1)
    worker.add_argument("--repeat", type=int, default=3)
    worker.add_argument("--path-cap", type=int)
    worker.set_defaults(func=cmd_worker)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
