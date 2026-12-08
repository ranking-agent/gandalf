#!/usr/bin/env python3
"""What every file of a built graph holds, and what it could shrink to.

File by file:

* ``.npy`` arrays: dtype and shape, the value range and the narrowest dtype
  that holds it, how much of a float column is NaN (and what it would take
  stored sparsely), and how well the bytes compress, as a sign of how much
  redundancy is left.
* ``.bin`` blobs with their offsets (edge IDs, node IDs, node names): record
  lengths, whether they are all one length, how many are distinct, and zstd
  per record with a trained dictionary.
* compressed record stores (edge attributes, source URLs, node properties;
  a ``.bin`` with a ``.dict`` beside it): how many indices hold a record,
  the records' size before compression, and the ratio.
* LMDB directories (the plugin traversal metadata): the file's size against
  the pages its databases use, and each named database's share.
* ``traversal_metadata.lmdb``: bytes per plugin namespace.
* everything else by size.

Arrays are read whole (memory-mapped), blobs and compression on a sample.
Nothing is written to the graph.

Usage::

    python scripts/benchmarks/graph_footprint.py /data/graph_mmap
    python scripts/benchmarks/graph_footprint.py /data/graph_mmap --json footprint.json

Needs only ``lmdb``, ``zstandard`` and ``numpy``.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import lmdb
import numpy as np
import zstandard

_GB = 1024**3
_MB = 1024**2
_MAP_SIZE = 256 * 1024**3

#: Unsigned then signed integer dtypes, narrowest first.
_UNSIGNED = (np.uint8, np.uint16, np.uint32, np.uint64)
_SIGNED = (np.int8, np.int16, np.int32, np.int64)


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _size(n: float) -> str:
    return f"{n / _GB:7.2f} GB" if n >= 0.1 * _GB else f"{n / _MB:7.1f} MB"


def narrowest_dtype(low: int, high: int) -> np.dtype:
    """The smallest integer dtype holding every value from *low* to *high*.

    >>> narrowest_dtype(0, 300).name, narrowest_dtype(-1, 300).name
    ('uint16', 'int16')
    >>> narrowest_dtype(0, 2**32).name
    'uint64'
    """
    for candidate in _UNSIGNED if low >= 0 else _SIGNED:
        info = np.iinfo(candidate)
        if info.min <= low and high <= info.max:
            return np.dtype(candidate)
    return np.dtype(np.int64)


def zstd_ratio(data: bytes, level: int = 3) -> float:
    """How many times smaller *data* is as one zstd frame."""
    if not data:
        return 1.0
    return len(data) / len(zstandard.ZstdCompressor(level=level).compress(data))


def sample_bytes(array: np.ndarray, budget: int) -> bytes:
    """Up to *budget* bytes of *array*, in eight slices spread through it."""
    flat = array.reshape(-1)
    if flat.nbytes <= budget:
        return flat.tobytes()
    per_slice = max(1, budget // 8 // flat.itemsize)
    starts = np.linspace(0, len(flat) - per_slice, 8, dtype=np.int64)
    return b"".join(flat[s : s + per_slice].tobytes() for s in starts)


# ---------------------------------------------------------------------------
# One kind of file each
# ---------------------------------------------------------------------------


def describe_array(path: Path, sample_budget: int) -> dict:
    """A ``.npy`` file: what it holds and the smaller forms that would too."""
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    out: dict = {
        "kind": "array",
        "bytes": path.stat().st_size,
        "dtype": array.dtype.name,
        "shape": list(array.shape),
        "options": [],
    }
    if array.size == 0:
        return out
    out["zstd_ratio"] = zstd_ratio(sample_bytes(array, sample_budget))

    if array.dtype.kind in "iu":
        low, high = int(array.min()), int(array.max())
        out["min"], out["max"] = low, high
        narrow = narrowest_dtype(low, high)
        if narrow.itemsize < array.dtype.itemsize:
            out["options"].append(
                {"how": f"as {narrow.name}", "bytes": array.size * narrow.itemsize}
            )
    elif array.dtype.kind == "f":
        present = int(np.count_nonzero(~np.isnan(array)))
        out["present"] = present
        out["present_fraction"] = present / array.size
        # Sparse: the indices that have a value (uint32) and the values.
        sparse = present * (4 + array.dtype.itemsize)
        if sparse < array.nbytes:
            out["options"].append(
                {"how": "sparse (index + value)", "bytes": sparse, "present": present}
            )
    return out


def offsets_for(blob: Path) -> Optional[Path]:
    """The offsets array of a blob: ``edge_ids.bin`` -> ``edge_id_offsets.npy``,
    or for a record store ``edge_attributes.bin`` ->
    ``edge_attributes_offsets.npy``."""
    for stem in (blob.stem, blob.stem[:-1]):
        candidate = blob.with_name(stem + "_offsets.npy")
        if candidate.exists():
            return candidate
    return None


def describe_record_store(path: Path, sample: int) -> dict:
    """A compressed record store's blob (see ``gandalf.record_store``)."""
    dictionary = path.with_suffix(".dict").read_bytes()
    out: dict = {
        "kind": "records",
        "bytes": path.stat().st_size,
        "dictionary_bytes": len(dictionary),
        "options": [],
    }
    offsets_path = offsets_for(path)
    if offsets_path is None or not out["bytes"]:
        return out
    offsets = np.load(offsets_path, mmap_mode="r")
    blob = np.memmap(path, dtype=np.uint8, mode="r")
    lengths = np.diff(offsets)
    present = np.flatnonzero(lengths)
    out.update(
        {
            "indices": len(lengths),
            "records": len(present),
            "offsets_file": offsets_path.name,
            "mean_stored_length": float(lengths[present].mean()),
        }
    )
    decompressor = (
        zstandard.ZstdDecompressor(dict_data=zstandard.ZstdCompressionDict(dictionary))
        if dictionary
        else zstandard.ZstdDecompressor()
    )
    picks = present[
        np.unique(
            np.linspace(0, len(present) - 1, min(sample, len(present)), dtype=np.int64)
        )
    ]
    stored = raw = 0
    for i in picks.tolist():
        frame = bytes(blob[offsets[i] : offsets[i + 1]])
        stored += len(frame)
        raw += len(decompressor.decompress(frame))
    out["ratio"] = raw / stored
    out["uncompressed_bytes"] = out["bytes"] * out["ratio"]
    return out


def describe_blob(path: Path, sample: int) -> dict:
    """A ``.bin`` blob of records and its offsets array."""
    out: dict = {"kind": "blob", "bytes": path.stat().st_size, "options": []}
    offsets_path = offsets_for(path)
    if offsets_path is None:
        return out
    offsets = np.load(offsets_path, mmap_mode="r")
    blob = np.memmap(path, dtype=np.uint8, mode="r")
    count = len(offsets) - 1
    if count <= 0:
        return out
    lengths = np.diff(offsets)
    out.update(
        {
            "records": count,
            "offsets_file": offsets_path.name,
            "mean_length": float(lengths.mean()),
            "min_length": int(lengths.min()),
            "max_length": int(lengths.max()),
            "empty_fraction": float(np.count_nonzero(lengths == 0) / count),
        }
    )
    # Records that are present and all one length need no offsets.
    present = lengths[lengths > 0]
    out["fixed_length"] = bool(len(present) and present.min() == present.max())

    picks = np.unique(np.linspace(0, count - 1, min(sample, count), dtype=np.int64))
    records = [bytes(blob[offsets[i] : offsets[i + 1]]) for i in picks]
    records = [r for r in records if r]
    if not records:
        return out
    out["examples"] = [r[:80].decode("utf-8", "replace") for r in records[:3]]
    out["distinct_fraction_in_sample"] = len(set(records)) / len(records)
    raw = sum(len(r) for r in records)
    try:
        dictionary = zstandard.train_dictionary(112 * 1024, records[0::2])
        compressor = zstandard.ZstdCompressor(level=19, dict_data=dictionary)
        test = records[1::2]
        packed = sum(len(compressor.compress(r)) for r in test)
        ratio = sum(len(r) for r in test) / packed
        out["zstd_dictionary_ratio"] = ratio
        out["options"].append(
            {
                "how": "zstd -19 per record + dictionary",
                "bytes": path.stat().st_size / ratio,
            }
        )
    except zstandard.ZstdError:
        pass
    out["zstd_ratio"] = zstd_ratio(b"".join(records)) if raw else 1.0
    return out


def _page_bytes(stat: dict) -> int:
    pages = stat["branch_pages"] + stat["leaf_pages"] + stat["overflow_pages"]
    return int(pages * stat["psize"])


def describe_lmdb(path: Path) -> dict:
    """An LMDB directory: the file against the pages its databases use."""
    data = path / "data.mdb"
    out: dict = {
        "kind": "lmdb",
        "bytes": data.stat().st_size,
        # Windows has no block count; the file's size stands in for it.
        "allocated_bytes": getattr(data.stat(), "st_blocks", 0) * 512
        or data.stat().st_size,
        "databases": {},
        "options": [],
    }
    env = lmdb.open(
        str(path),
        readonly=True,
        lock=False,
        readahead=False,
        max_dbs=16,
        map_size=_MAP_SIZE,
    )
    try:
        info, main = env.info(), env.stat()
        out["extent_bytes"] = (info["last_pgno"] + 1) * main["psize"]
        live = _page_bytes(main)
        out["databases"]["(main)"] = {"bytes": live, "entries": main["entries"]}
        with env.begin() as txn:
            # In an environment with named databases the main database's keys
            # are their names; in any other they are records, and do not open.
            names = []
            cursor = txn.cursor()
            if cursor.first() and main["entries"] <= 16:
                names = [bytes(key) for key in cursor.iternext(values=False)]
            for name in names:
                try:
                    db = env.open_db(name, txn=txn, create=False)
                    stat = txn.stat(db)
                except lmdb.Error:
                    continue
                size = _page_bytes(stat)
                live += size
                out["databases"][name.decode("utf-8", "replace")] = {
                    "bytes": size,
                    "entries": stat["entries"],
                }
        out["live_bytes"] = live
    finally:
        env.close()
    if live < out["bytes"]:
        out["options"].append({"how": "pages in use (compacted)", "bytes": live})
    return out


def traversal_namespaces(path: Path) -> Dict[str, dict]:
    """Records and bytes per plugin namespace of ``traversal_metadata.lmdb``."""
    totals: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    env = lmdb.open(
        str(path), readonly=True, lock=False, readahead=False, map_size=_MAP_SIZE
    )
    try:
        with env.begin(buffers=True) as txn:
            for key, value in txn.cursor():
                namespace = bytes(key).split(b"\x00", 1)[0].decode("utf-8", "replace")
                totals[namespace][0] += 1
                totals[namespace][1] += len(key) + len(value)
    finally:
        env.close()
    return {ns: {"records": r, "bytes": b} for ns, (r, b) in totals.items()}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def describe(graph: Path, args: argparse.Namespace) -> List[dict]:
    """Every top-level entry of *graph*, largest first."""
    entries = []
    for path in sorted(graph.iterdir()):
        _log(f"reading {path.name}...")
        if path.is_dir() and (path / "data.mdb").exists():
            entry = describe_lmdb(path)
            if path.name == "traversal_metadata.lmdb":
                entry["namespaces"] = traversal_namespaces(path)
        elif path.is_dir():
            size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
            entry = {"kind": "directory", "bytes": size, "options": []}
        elif path.suffix == ".npy":
            entry = describe_array(path, args.sample_mb * _MB)
        elif path.suffix == ".bin" and path.with_suffix(".dict").exists():
            entry = describe_record_store(path, args.sample)
        elif path.suffix == ".bin":
            entry = describe_blob(path, args.sample)
        else:
            entry = {"kind": "file", "bytes": path.stat().st_size, "options": []}
        entry["name"] = path.name
        entries.append(entry)
    return sorted(entries, key=lambda e: -e["bytes"])


def detail(entry: dict) -> List[str]:
    """The lines under an entry's row."""
    lines = []
    kind = entry["kind"]
    if kind == "array":
        line = f"{entry['dtype']} {entry['shape']}"
        if "min" in entry:
            line += f", values {entry['min']:,} to {entry['max']:,}"
        if "present_fraction" in entry:
            line += f", {100 * entry['present_fraction']:.1f}% not NaN"
        if "zstd_ratio" in entry:
            line += f", zstd {entry['zstd_ratio']:.1f}x"
        lines.append(line)
    elif kind == "blob" and "records" in entry:
        lines.append(
            f"{entry['records']:,} records, mean {entry['mean_length']:.0f} B "
            f"({entry['min_length']} to {entry['max_length']}), "
            f"{100 * entry['empty_fraction']:.1f}% empty"
            + (", all one length" if entry.get("fixed_length") else "")
        )
        if "distinct_fraction_in_sample" in entry:
            lines.append(
                f"{100 * entry['distinct_fraction_in_sample']:.0f}% distinct in the "
                f"sample; e.g. {entry['examples'][0]}"
            )
    elif kind == "records" and "records" in entry:
        lines.append(
            f"{entry['records']:,} records over {entry['indices']:,} indices, "
            f"mean {entry['mean_stored_length']:.0f} B stored; "
            f"{_size(entry['uncompressed_bytes']).strip()} before compression "
            f"({entry['ratio']:.1f}x)"
        )
    elif kind == "lmdb":
        lines.append(
            f"file {_size(entry['bytes']).strip()}, on disk "
            f"{_size(entry['allocated_bytes']).strip()}, written up to "
            f"{_size(entry['extent_bytes']).strip()}, pages in use "
            f"{_size(entry['live_bytes']).strip()}"
        )
        for name, db in entry["databases"].items():
            if db["bytes"] or len(entry["databases"]) == 1:
                lines.append(
                    f"{name}: {_size(db['bytes']).strip()}, {db['entries']:,} records"
                )
        for name, ns in sorted(
            entry.get("namespaces", {}).items(), key=lambda kv: -kv[1]["bytes"]
        ):
            lines.append(
                f"namespace {name}: {_size(ns['bytes']).strip()}, "
                f"{ns['records']:,} records"
            )
    for option in entry["options"]:
        if option["bytes"] > 0.99 * entry["bytes"]:
            continue  # not a saving worth a line
        lines.append(f"-> {option['how']}: {_size(option['bytes']).strip()}")
    return lines


def print_report(graph: Path, entries: List[dict]) -> None:
    total = sum(e["bytes"] for e in entries) or 1
    print(f"=== {graph}: {_size(total).strip()} ===\n")
    print(f"  {'file':<38} {'size':>10} {'share':>6}")
    for entry in entries:
        print(
            f"  {entry['name'][:38]:<38} {_size(entry['bytes'])} "
            f"{100 * entry['bytes'] / total:>5.1f}%"
        )
        for line in detail(entry):
            print(f"      {line}")

    by_kind: Dict[str, int] = defaultdict(int)
    for entry in entries:
        by_kind[entry["kind"]] += entry["bytes"]
    print("\n  By kind:")
    for kind, size in sorted(by_kind.items(), key=lambda kv: -kv[1]):
        print(f"    {kind:<10} {_size(size)} {100 * size / total:>5.1f}%")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("graph", help="a built graph directory")
    parser.add_argument(
        "--sample",
        type=int,
        default=200_000,
        help="records to read from each blob (default: %(default)s)",
    )
    parser.add_argument(
        "--sample-mb",
        type=int,
        default=64,
        help="how much of each array to compress, in MB (default: %(default)s)",
    )
    parser.add_argument("--json", help="also write the figures to this file")
    args = parser.parse_args(argv)

    graph = Path(args.graph)
    if not graph.is_dir():
        parser.error(f"{graph} is not a directory")
    entries = describe(graph, args)
    print_report(graph, entries)
    if args.json:
        Path(args.json).write_text(json.dumps(entries, indent=1))
        print(f"\nFigures written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
