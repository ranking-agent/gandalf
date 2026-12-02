#!/usr/bin/env python3
"""How small a graph's LMDB stores could be made, measured on a sample.

Edge attributes (``edge_properties.lmdb``) are most of a built graph on
disk.  This reads a sample of a store's records and reports what each way of
storing them would cost for the whole store:

* ``lmdb``: what the store takes now, and how much of that is page padding
  rather than record bytes.
* ``flat``: the records back to back with an offsets array, as
  ``EdgeIdStore`` holds edge IDs.
* ``dedup values``: each distinct record once, and an index per key.
* ``dedup attributes``: each distinct attribute once, each distinct list of
  them once, and an index per key (records that are JSON arrays only).
* ``zstd``: every record compressed on its own, with and without a trained
  dictionary, and in blocks of consecutive records; with how fast each
  decompresses on one core.
* ``dedup attributes + zstd``: the pool of distinct attributes compressed.

For JSON-array records it also lists which ``attribute_type_id`` values hold
the bytes, and how often each repeats.

The sample is runs of consecutive records at even spacing through the key
space, so that it covers the store and still has neighbours to compress
together.  A sample finds fewer repeats than the whole store has, so the
dedup figures are upper bounds on size; the "distinct so far" trend shows
how fast they are still falling.  ``--sample 0`` reads everything.

Reading is random access to a memory-mapped file: run it where the graph is
on local disk, or expect a cold network volume to be slow.

Usage::

    python scripts/benchmarks/attribute_compression.py --graph /data/graph_mmap
    python scripts/benchmarks/attribute_compression.py \
        --lmdb /data/graph_mmap/node_store.lmdb --db properties
    python scripts/benchmarks/attribute_compression.py --graph /data/graph_mmap \
        --sample 2000000 --json compression.json

Needs only ``lmdb``, ``orjson``, ``zstandard`` and ``numpy``.
"""

import argparse
import json
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import lmdb
import numpy as np
import orjson
import zstandard

_MAP_SIZE = 256 * 1024**3
_GB = 1024**3
_MB = 1024**2

#: Bytes per entry of an ``int64`` offsets array, and of a ``uint32`` index.
_OFFSET = 8
_INDEX = 4


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _gb(n: float) -> str:
    return f"{n / _GB:8.2f} GB"


# ---------------------------------------------------------------------------
# Reading the store
# ---------------------------------------------------------------------------


def open_env(path: Path) -> lmdb.Environment:
    """Open a store read-only, as the server does."""
    return lmdb.open(
        str(path),
        readonly=True,
        lock=False,
        readahead=False,
        max_dbs=8,
        map_size=_MAP_SIZE,
    )


def page_usage(stat: dict) -> Dict[str, int]:
    """Bytes of each kind of page a database occupies, from its ``stat``."""
    psize = stat["psize"]
    return {
        "entries": stat["entries"],
        "branch_bytes": stat["branch_pages"] * psize,
        "leaf_bytes": stat["leaf_pages"] * psize,
        "overflow_bytes": stat["overflow_pages"] * psize,
        "total_bytes": (
            stat["branch_pages"] + stat["leaf_pages"] + stat["overflow_pages"]
        )
        * psize,
    }


def sample_runs(
    txn: lmdb.Transaction, entries: int, sample: int, run_length: int
) -> Iterator[List[bytes]]:
    """Yield runs of consecutive values, spread evenly through the keys.

    Everything, in runs of *run_length*, when *sample* is 0 or covers the
    store.  Otherwise the keys must be 4-byte big-endian integers (every
    store Gandalf writes that is worth sampling), and each run starts at the
    first key at or after an evenly spaced index.
    """
    cursor = txn.cursor()
    if not cursor.first():
        return
    everything = sample <= 0 or sample >= entries
    if not everything and len(cursor.key()) != 4:
        _log("  keys are not 4-byte indices: reading the whole database")
        everything = True

    if everything:
        run: List[bytes] = []
        for value in cursor.iternext(keys=False, values=True):
            run.append(bytes(value))
            if len(run) == run_length:
                yield run
                run = []
        if run:
            yield run
        return

    cursor.last()
    last_key = struct.unpack(">I", cursor.key())[0]
    n_runs = max(1, sample // run_length)
    read_up_to = -1
    for start in np.linspace(0, last_key, n_runs, endpoint=False, dtype=np.int64):
        start = max(int(start), read_up_to + 1)
        if not cursor.set_range(struct.pack(">I", start)):
            break
        run = []
        for key, value in cursor.iternext(keys=True, values=True):
            run.append(bytes(value))
            read_up_to = struct.unpack(">I", key)[0]
            if len(run) == run_length:
                break
        if run:
            yield run


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


class Dedup:
    """Counts distinct records, and distinct attributes within them.

    Distinctness is by 64-bit hash, which is exact enough for sizing.  Keeps
    the bytes of distinct attributes up to *keep_bytes*, to compress later.
    """

    def __init__(self, keep_bytes: int):
        self.records = 0
        self.record_bytes = 0
        self.empty_records = 0
        self.lengths: List[int] = []
        self._values: set = set()
        self.distinct_value_bytes = 0

        #: None until the first record says whether records are JSON arrays.
        self.is_json: Optional[bool] = None
        self.attributes = 0
        self.attribute_bytes = 0
        self._attributes: set = set()
        self.distinct_attribute_bytes = 0
        #: Attributes in the distinct records: the size of the list pool.
        self.distinct_value_attributes = 0
        # attribute_type_id -> [count, bytes, distinct count, distinct bytes]
        self.by_type: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0])

        self._keep_bytes = keep_bytes
        self.kept_pool: List[bytes] = []
        self._kept = 0
        #: (records, distinct values, attributes, distinct attributes) as the
        #: sample grew.
        self.trend: List[Tuple[int, int, int, int]] = []

    def add(self, value: bytes) -> None:
        self.records += 1
        self.record_bytes += len(value)
        self.lengths.append(len(value))
        if len(value) <= 2:
            self.empty_records += 1

        new_value = False
        h = hash(value)
        if h not in self._values:
            self._values.add(h)
            self.distinct_value_bytes += len(value)
            new_value = True

        if self.is_json is None:
            self.is_json = _is_attribute_array(value)
        if not self.is_json:
            return
        try:
            attributes = orjson.loads(value)
        except orjson.JSONDecodeError:
            return
        if not isinstance(attributes, list):
            return
        if new_value:
            self.distinct_value_attributes += len(attributes)
        for attribute in attributes:
            raw = orjson.dumps(attribute)
            size = len(raw)
            type_id = (
                str(attribute.get("attribute_type_id", "(none)"))
                if isinstance(attribute, dict)
                else "(not an object)"
            )
            row = self.by_type[type_id]
            row[0] += 1
            row[1] += size
            self.attributes += 1
            self.attribute_bytes += size
            h = hash(raw)
            if h not in self._attributes:
                self._attributes.add(h)
                self.distinct_attribute_bytes += size
                row[2] += 1
                row[3] += size
                if self._kept < self._keep_bytes:
                    self.kept_pool.append(raw)
                    self._kept += size

    def checkpoint(self) -> None:
        self.trend.append(
            (
                self.records,
                len(self._values),
                self.attributes,
                len(self._attributes),
            )
        )

    @property
    def distinct_values(self) -> int:
        return len(self._values)

    @property
    def distinct_attributes(self) -> int:
        return len(self._attributes)


def _is_attribute_array(value: bytes) -> bool:
    """Whether a record is a JSON array, as edge attributes are stored."""
    if not value.startswith(b"["):
        return False
    try:
        return isinstance(orjson.loads(value), list)
    except orjson.JSONDecodeError:
        return False


# ---------------------------------------------------------------------------
# Compression
# ---------------------------------------------------------------------------


def train_dictionary(
    samples: List[bytes], dict_size: int
) -> Optional[zstandard.ZstdCompressionDict]:
    """A dictionary trained on *samples*, or None if there are too few."""
    samples = [s for s in samples if s]
    if len(samples) < 16:
        return None
    try:
        return zstandard.train_dictionary(dict_size, samples)
    except zstandard.ZstdError as exc:
        _log(f"  could not train a dictionary ({exc}); skipping those rows")
        return None


def measure(
    items: List[bytes],
    level: int,
    dictionary: Optional[zstandard.ZstdCompressionDict],
) -> Dict[str, float]:
    """Compress each of *items* on its own; time decompressing them all."""
    raw = sum(len(i) for i in items)
    if dictionary is not None:
        compressor = zstandard.ZstdCompressor(level=level, dict_data=dictionary)
        decompressor = zstandard.ZstdDecompressor(dict_data=dictionary)
    else:
        compressor = zstandard.ZstdCompressor(level=level)
        decompressor = zstandard.ZstdDecompressor()
    started = time.perf_counter()
    compressed = [compressor.compress(i) for i in items]
    compress_seconds = time.perf_counter() - started
    size = sum(len(c) for c in compressed)

    decompress = decompressor.decompress
    started = time.perf_counter()
    for c in compressed:
        decompress(c)
    decompress_seconds = max(time.perf_counter() - started, 1e-9)
    return {
        "raw_bytes": raw,
        "compressed_bytes": size,
        "ratio": raw / size if size else 0.0,
        "compress_mb_s": raw / _MB / max(compress_seconds, 1e-9),
        "decompress_mb_s": raw / _MB / decompress_seconds,
        "decompress_us_per_item": decompress_seconds * 1e6 / max(len(items), 1),
        "items": len(items),
    }


def blocks_of(runs: List[List[bytes]], block: int) -> List[bytes]:
    """Each run's records joined in blocks of *block* consecutive records."""
    out = []
    for run in runs:
        for i in range(0, len(run), block):
            out.append(b"".join(run[i : i + block]))
    return out


def compression_rows(
    runs: List[List[bytes]], levels: List[int], dict_size: int, blocks: List[int]
) -> List[dict]:
    """Every compression variant, trained on even runs and tested on odd."""
    train = [v for run in runs[0::2] for v in run]
    test_runs = runs[1::2] or runs
    test = [v for run in test_runs for v in run]
    dictionary = train_dictionary(train, dict_size)
    rows = []
    for level in levels:
        variants: List[Tuple[str, List[bytes], Optional[object], int]] = [
            ("per record", test, None, 1),
        ]
        if dictionary is not None:
            variants.append(("per record + dictionary", test, dictionary, 1))
        for block in blocks:
            variants.append(
                (
                    f"blocks of {block}" + (" + dictionary" if dictionary else ""),
                    blocks_of(test_runs, block),
                    dictionary,
                    block,
                )
            )
        for name, items, dict_data, block in variants:
            _log(f"  zstd level {level}, {name}...")
            row = measure(items, level, dict_data)  # type: ignore[arg-type]
            row.update(
                {
                    "scheme": name,
                    "level": level,
                    "block": block,
                    "dictionary_bytes": dict_size if dict_data is not None else 0,
                }
            )
            rows.append(row)
    return rows


def pool_compression(
    pool: List[bytes], levels: List[int], dict_size: int
) -> List[dict]:
    """Distinct attributes compressed one by one, with a dictionary."""
    if len(pool) < 64:
        return []
    dictionary = train_dictionary(pool[0::2], dict_size)
    test = pool[1::2]
    rows = []
    for level in levels:
        _log(f"  zstd level {level}, distinct attributes...")
        row = measure(test, level, dictionary)
        row.update({"level": level, "dictionary": dictionary is not None})
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# One database
# ---------------------------------------------------------------------------


def analyse(
    env: lmdb.Environment,
    db_name: Optional[str],
    label: str,
    args: argparse.Namespace,
) -> dict:
    """Sample one database and work out what each scheme would cost."""
    db = env.open_db(db_name.encode(), create=False) if db_name else None
    compress_budget = args.compress_mb * _MB
    dedup = Dedup(keep_bytes=compress_budget)
    compress_runs: List[List[bytes]] = []
    compress_bytes = 0

    with env.begin(db=db, buffers=True) as txn:
        usage = page_usage(txn.stat(db) if db is not None else txn.stat())
        entries = usage["entries"]
        _log(f"{label}: {entries:,} records; sampling...")
        target = entries if args.sample <= 0 else min(args.sample, entries)
        expected_runs = max(1, target // args.run_length)
        # Keep runs for the compression tests evenly through the sample.
        keep_every = 1
        next_report = time.monotonic() + 15
        checkpoints = {max(1, expected_runs * q // 4) for q in (1, 2, 3)}
        run_sizes: List[int] = []
        for n, run in enumerate(
            sample_runs(txn, entries, args.sample, args.run_length), start=1
        ):
            for value in run:
                dedup.add(value)
            run_sizes.append(sum(len(v) for v in run))
            if n % keep_every == 0:
                compress_runs.append(run)
                compress_bytes += run_sizes[-1]
                if compress_bytes > 2 * compress_budget:
                    # Too much kept: thin it out and keep half as often.
                    compress_runs = compress_runs[0::2]
                    compress_bytes = sum(len(v) for r in compress_runs for v in r)
                    keep_every *= 2
            if n in checkpoints:
                dedup.checkpoint()
            if time.monotonic() > next_report:
                _log(f"  {dedup.records:,} of ~{target:,} records read")
                next_report = time.monotonic() + 15
        dedup.checkpoint()

    if dedup.records == 0:
        return {"label": label, "entries": 0}

    scale = entries / dedup.records
    lengths = np.asarray(dedup.lengths)
    value_bytes = dedup.record_bytes * scale
    schemes: List[dict] = []

    def scheme(name: str, size: float, note: str = "", **extra) -> None:
        schemes.append({"scheme": name, "bytes": size, "note": note, **extra})

    scheme("lmdb (now)", usage["total_bytes"])
    scheme("flat blob + offsets", value_bytes + _OFFSET * entries)
    scheme(
        "dedup values",
        (dedup.distinct_value_bytes + _OFFSET * dedup.distinct_values) * scale
        + _INDEX * entries,
        "upper bound",
    )
    pool_bytes = 0.0
    lists_bytes = 0.0
    if dedup.is_json and dedup.attributes:
        pool_bytes = (
            dedup.distinct_attribute_bytes + _OFFSET * dedup.distinct_attributes
        ) * scale
        lists_bytes = (
            _INDEX * dedup.distinct_value_attributes + _OFFSET * dedup.distinct_values
        ) * scale + _INDEX * entries
        scheme("dedup attributes", pool_bytes + lists_bytes, "upper bound")

    levels = [int(x) for x in args.levels.split(",")]
    blocks = [int(x) for x in args.blocks.split(",") if int(x) > 1]
    _log(
        f"  compressing {compress_bytes / _MB:,.0f} MB "
        f"in {len(compress_runs):,} runs..."
    )
    compression = compression_rows(compress_runs, levels, args.dict_size, blocks)
    for row in compression:
        per_item_offsets = _OFFSET * entries / row["block"]
        # A record inside a block needs its position there as well.
        inner = (_INDEX * entries) if row["block"] > 1 else 0
        scheme(
            f"zstd -{row['level']} {row['scheme']}",
            value_bytes / row["ratio"] + per_item_offsets + inner,
            decompress_mb_s=row["decompress_mb_s"],
            ratio=row["ratio"],
        )

    pool_rows = (
        pool_compression(dedup.kept_pool, levels, args.dict_size)
        if dedup.is_json
        else []
    )
    for row in pool_rows:
        scheme(
            f"dedup attributes + zstd -{row['level']}",
            dedup.distinct_attribute_bytes * scale / row["ratio"]
            + _OFFSET * dedup.distinct_attributes * scale
            + lists_bytes,
            "upper bound",
            decompress_mb_s=row["decompress_mb_s"],
            ratio=row["ratio"],
        )

    types = sorted(dedup.by_type.items(), key=lambda kv: -kv[1][1])
    return {
        "label": label,
        "entries": entries,
        "sampled": dedup.records,
        "page_usage": usage,
        "value_bytes": value_bytes,
        "lengths": {
            "mean": float(lengths.mean()),
            "p50": float(np.percentile(lengths, 50)),
            "p90": float(np.percentile(lengths, 90)),
            "p99": float(np.percentile(lengths, 99)),
            "max": int(lengths.max()),
            "empty_fraction": dedup.empty_records / dedup.records,
        },
        "is_json": bool(dedup.is_json),
        "distinct_values": dedup.distinct_values,
        "attributes": dedup.attributes,
        "distinct_attributes": dedup.distinct_attributes,
        "trend": dedup.trend,
        "by_type": [
            {
                "attribute_type_id": type_id,
                "count": row[0],
                "bytes": row[1],
                "distinct": row[2],
                "distinct_bytes": row[3],
            }
            for type_id, row in types
        ],
        "compression": compression,
        "pool_compression": pool_rows,
        "schemes": schemes,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def print_report(result: dict, top_types: int) -> None:
    print(f"\n=== {result['label']} ===")
    if not result.get("entries"):
        print("  empty")
        return
    usage = result["page_usage"]
    entries = result["entries"]
    sampled = result["sampled"]
    print(
        f"  records: {entries:,}   sampled: {sampled:,} "
        f"({100 * sampled / entries:.1f}%)"
    )
    print(
        f"  LMDB pages: {_gb(usage['total_bytes'])}   "
        f"(leaf {_gb(usage['leaf_bytes'])}, overflow {_gb(usage['overflow_bytes'])}, "
        f"branch {_gb(usage['branch_bytes'])})"
    )
    padding = usage["total_bytes"] - result["value_bytes"]
    print(
        f"  record bytes: {_gb(result['value_bytes'])}   "
        f"padding and keys: {_gb(padding)} "
        f"({100 * padding / max(usage['total_bytes'], 1):.0f}% of the pages)"
    )
    lengths = result["lengths"]
    print(
        f"  record size: mean {lengths['mean']:,.0f} B, median {lengths['p50']:,.0f}, "
        f"p90 {lengths['p90']:,.0f}, p99 {lengths['p99']:,.0f}, "
        f"max {lengths['max']:,};  {100 * lengths['empty_fraction']:.1f}% empty"
    )

    print("\n  Repeats in the sample (the whole store repeats at least as much):")
    print(
        f"    distinct records:    {result['distinct_values']:>12,} of {sampled:,} "
        f"({100 * result['distinct_values'] / sampled:.1f}%)"
    )
    if result["attributes"]:
        print(
            f"    distinct attributes: {result['distinct_attributes']:>12,} of "
            f"{result['attributes']:,} "
            f"({100 * result['distinct_attributes'] / result['attributes']:.1f}%)"
        )
    if len(result["trend"]) > 1:
        print("    distinct so far, as the sample grew:")
        for records, values, attributes, distinct_attributes in result["trend"]:
            line = f"      {records:>12,} records: {100 * values / records:5.1f}%"
            if attributes:
                line += (
                    f" of records, {100 * distinct_attributes / attributes:5.1f}% "
                    "of attributes"
                )
            print(line)

    if result["by_type"]:
        total = sum(t["bytes"] for t in result["by_type"]) or 1
        print(f"\n  Attribute types by bytes (top {top_types}):")
        print(
            f"    {'attribute_type_id':<44} {'% bytes':>7} {'mean B':>8} "
            f"{'per rec':>7} {'distinct':>8} {'% left':>7}"
        )
        for t in result["by_type"][:top_types]:
            print(
                f"    {t['attribute_type_id'][:44]:<44} "
                f"{100 * t['bytes'] / total:>6.1f}% "
                f"{t['bytes'] / t['count']:>8,.0f} "
                f"{t['count'] / sampled:>7.2f} "
                f"{100 * t['distinct'] / t['count']:>7.1f}% "
                f"{100 * t['distinct_bytes'] / total:>6.1f}%"
            )
        print(
            "    (distinct: share of that type's attributes that are distinct; "
            "% left: its\n     bytes after deduplication, as a share of all "
            "attribute bytes now)"
        )

    now = usage["total_bytes"] or 1
    print("\n  Whole-store size under each scheme:")
    print(f"    {'scheme':<46} {'size':>11} {'of now':>7} {'decompress':>11}")
    for s in result["schemes"]:
        speed = f"{s['decompress_mb_s']:,.0f} MB/s" if "decompress_mb_s" in s else ""
        note = f"  ({s['note']})" if s["note"] else ""
        print(
            f"    {s['scheme']:<46} {_gb(s['bytes'])} "
            f"{100 * s['bytes'] / now:>6.0f}% {speed:>11}{note}"
        )


def stores_for(args: argparse.Namespace) -> List[Tuple[Path, Optional[str], str]]:
    """(path, sub-database, label) for each store to analyse."""
    if args.lmdb:
        path = Path(args.lmdb)
        label = path.name + (f" [{args.db}]" if args.db else "")
        return [(path, args.db, label)]
    graph = Path(args.graph)
    stores: List[Tuple[Path, Optional[str], str]] = []
    for name, db in (
        ("edge_properties.lmdb", None),
        ("node_store.lmdb", "properties"),
        ("edge_source_urls.lmdb", None),
    ):
        if (graph / name).exists():
            stores.append((graph / name, db, name + (f" [{db}]" if db else "")))
    return stores


def print_file_sizes(graph: Path) -> None:
    """Every file of a graph directory, largest first."""
    files = [(p.stat().st_size, p) for p in graph.rglob("*") if p.is_file()]
    total = sum(size for size, _ in files) or 1
    print(f"=== {graph}: {_gb(total).strip()} on disk ===")
    for size, path in sorted(files, reverse=True)[:20]:
        print(f"  {_gb(size)} {100 * size / total:>5.1f}%  {path.relative_to(graph)}")


def print_node_store_databases(path: Path) -> None:
    """How ``node_store.lmdb``'s pages split between its databases."""
    env = open_env(path)
    try:
        print(f"\n=== {path.name}: pages by database ===")
        with env.begin() as txn:
            for name in ("id_to_idx", "idx_to_id", "properties"):
                try:
                    db = env.open_db(name.encode(), txn=txn, create=False)
                except lmdb.Error:
                    continue
                usage = page_usage(txn.stat(db))
                print(
                    f"  {name:<12} {_gb(usage['total_bytes'])}  "
                    f"{usage['entries']:>13,} records"
                )
    finally:
        env.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--graph", help="a built graph directory")
    source.add_argument("--lmdb", help="one LMDB directory")
    parser.add_argument("--db", help="with --lmdb: the named sub-database to read")
    parser.add_argument(
        "--sample",
        type=int,
        default=500_000,
        help="records to read per store; 0 for all (default: %(default)s)",
    )
    parser.add_argument(
        "--run-length",
        type=int,
        default=64,
        help="consecutive records per sampled run (default: %(default)s)",
    )
    parser.add_argument(
        "--compress-mb",
        type=int,
        default=64,
        help="about how much of the sample to run through zstd, in MB "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--levels", default="3,19", help="zstd levels to try (default: %(default)s)"
    )
    parser.add_argument(
        "--blocks",
        default="16,64",
        help="block sizes, in records, to try (default: %(default)s)",
    )
    parser.add_argument(
        "--dict-size",
        type=int,
        default=112 * 1024,
        help="trained dictionary size in bytes (default: %(default)s)",
    )
    parser.add_argument(
        "--top-types",
        type=int,
        default=20,
        help="attribute types to list (default: %(default)s)",
    )
    parser.add_argument("--json", help="also write the figures to this file")
    args = parser.parse_args(argv)
    if args.run_length < 1:
        parser.error("--run-length must be at least 1")

    stores = stores_for(args)
    if not stores:
        parser.error("no LMDB stores found there")

    if args.graph:
        print_file_sizes(Path(args.graph))
        node_store = Path(args.graph) / "node_store.lmdb"
        if node_store.exists():
            print_node_store_databases(node_store)

    results = []
    for path, db, label in stores:
        env = open_env(path)
        try:
            result = analyse(env, db, label, args)
        finally:
            env.close()
        results.append(result)
        print_report(result, args.top_types)

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))
        print(f"\nFigures written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
