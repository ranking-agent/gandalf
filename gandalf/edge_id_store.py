"""Original edge IDs, stored as one memory-mapped blob of JSON strings.

Every full response looks up the original ID of each knowledge-graph edge,
millions of them on the largest queries.  They are stored in forward-CSR
order as two files:

- ``edge_ids.bin``: each edge's ID encoded as a JSON string (quotes
  included), back to back.  An edge with no ID has an empty span.
- ``edge_id_offsets.npy``: ``int64``, ``num_edges + 1``; edge *i*'s ID is
  ``blob[offsets[i]:offsets[i + 1]]``.

Both are memory-mapped, so gunicorn workers share one copy in the page
cache, and a batch lookup is two vectorized reads of the offsets plus one
slice per edge.  Storing the JSON lets the response writer copy an ID into
its output as it is; code that needs the Python ``str`` decodes the span.

The build also records, in ``metadata.pkl``, whether the IDs are unique
(``edge_ids_unique``), so a query need not check its own IDs for duplicates,
and whether any needed escaping (``edge_ids_escaped``); if none did, which is
the usual case, each ID decodes as the UTF-8 between its quotes.
"""

import mmap
from pathlib import Path
from typing import Iterable, Optional, Sequence, TypeVar, Union

import numpy as np
import orjson

BLOB_FILE = "edge_ids.bin"
OFFSETS_FILE = "edge_id_offsets.npy"

Blob = Union[bytes, mmap.mmap]

_Store = TypeVar("_Store", bound="EdgeIdStore")


def _encode_id(edge_id) -> bytes:
    """Encode one edge ID as it is stored: a JSON string, or empty for none.

    An ID that is not a string is stored as its ``str``; an
    empty ID counts as no ID, since a response gives such an edge a
    fresh one either way.

    >>> _encode_id("infores:x/1")
    b'"infores:x/1"'
    >>> _encode_id(42)
    b'"42"'
    >>> _encode_id(None), _encode_id("")
    (b'', b'')
    """
    if edge_id is None:
        return b""
    text = edge_id if isinstance(edge_id, str) else str(edge_id)
    return orjson.dumps(text) if text else b""


def ids_unique(ids: Sequence[Optional[str]]) -> bool:
    """Whether the non-empty IDs in *ids* are all distinct.

    Compares 64-bit hashes in a NumPy array rather than building a set of
    tens of millions of strings, and checks only the strings whose hashes
    collide.

    >>> ids_unique(["a", "b", None, "", None])
    True
    >>> ids_unique(["a", "b", "a"])
    False
    """
    present = [i for i in ids if i]
    hashes = np.fromiter(map(hash, present), dtype=np.int64, count=len(present))
    order = np.argsort(hashes, kind="stable")
    ordered = hashes[order]
    clash = np.flatnonzero(ordered[1:] == ordered[:-1])
    if not len(clash):
        return True
    by_hash: dict[int, set] = {}
    for pos in np.union1d(clash, clash + 1).tolist():
        text = present[int(order[pos])]
        seen = by_hash.setdefault(int(ordered[pos]), set())
        if text in seen:
            return False
        seen.add(text)
    return True


def decode_id(span: bytes) -> str:
    r"""Decode one stored (non-empty) ID back to its ``str``.

    orjson escapes only ``"``, ``\`` and control characters, each with a
    backslash, so a span without one is the ID's UTF-8 between quotes, and
    slicing it is about twice as fast as parsing it.

    >>> decode_id(b'"infores:x/1"')
    'infores:x/1'
    >>> decode_id(orjson.dumps('say "hi" \\o/'))
    'say "hi" \\o/'
    """
    if b"\\" in span:
        text: str = orjson.loads(span)
        return text
    return span[1:-1].decode("utf-8")


class EdgeIdStore:
    """Edge IDs by forward-CSR position (see the module docstring).

    >>> store = EdgeIdStore.from_ids(["e1", None, 'say "hi"'])
    >>> store.get(0), store.get(1), store.get(2)
    ('e1', None, 'say "hi"')
    >>> store.get_json_batch(np.array([2, 0, 1]))
    [b'"say \\\\"hi\\\\""', b'"e1"', b'']
    >>> store.get_batch([0, 1, 2])
    {0: 'e1', 2: 'say "hi"'}
    >>> store.metadata()
    {'edge_ids_unique': True, 'edge_ids_escaped': True}
    """

    #: Where :meth:`save` writes the store, and the ``metadata.pkl`` keys
    #: :meth:`metadata` uses (``<prefix>_unique``, ``<prefix>_escaped``).
    blob_file = BLOB_FILE
    offsets_file = OFFSETS_FILE
    metadata_prefix = "edge_ids"
    #: Encodes one value as stored; an empty span means none.
    _encode = staticmethod(_encode_id)

    def __init__(
        self, blob: Blob, offsets: np.ndarray, unique: bool, escaped: bool = True
    ):
        self._blob = blob
        self.offsets = offsets
        #: No two edges share an ID.
        self.unique = unique
        #: Some ID's JSON has an escape; if not, IDs decode without parsing.
        self.escaped = escaped

    def __len__(self) -> int:
        return len(self.offsets) - 1

    @classmethod
    def from_ids(
        cls: type[_Store], ids: Sequence[Optional[str]], chunk: int = 1_000_000
    ) -> _Store:
        """Build from one ID (or None) per edge, in forward-CSR order.

        IDs are encoded *chunk* at a time, so a build holds at most that many
        encoded IDs as separate objects next to the blob.
        """
        offsets = np.zeros(len(ids) + 1, dtype=np.int64)
        pieces = []
        for start in range(0, len(ids), chunk):
            encoded = [cls._encode(i) for i in ids[start : start + chunk]]
            offsets[start + 1 : start + 1 + len(encoded)] = np.fromiter(
                map(len, encoded), dtype=np.int64, count=len(encoded)
            )
            pieces.append(b"".join(encoded))
        np.cumsum(offsets, out=offsets)
        escaped = any(b"\\" in piece for piece in pieces)
        blob = b"".join(pieces)
        return cls(blob, offsets, ids_unique(ids), escaped)

    def metadata(self) -> dict:
        """What :meth:`load` needs back, for the graph's ``metadata.pkl``."""
        prefix = self.metadata_prefix
        return {f"{prefix}_unique": self.unique, f"{prefix}_escaped": self.escaped}

    def save(self, directory: Path) -> None:
        """Write ``edge_ids.bin`` and ``edge_id_offsets.npy`` to *directory*."""
        with open(directory / self.blob_file, "wb") as f:
            f.write(self._blob)
        np.save(directory / self.offsets_file, self.offsets)

    @classmethod
    def load(
        cls: type[_Store], directory: Path, metadata: dict, in_memory: bool = False
    ) -> _Store:
        """Open the files :meth:`save` wrote, memory-mapped unless *in_memory*.

        A memory-mapped store is shared by every process that opens it.
        *metadata* holds what :meth:`metadata` returned when it was saved.
        """
        path = directory / cls.blob_file
        blob: Blob
        if in_memory or path.stat().st_size == 0:
            # mmap cannot map an empty file (a graph whose edges have no IDs)
            blob = path.read_bytes()
        else:
            with open(path, "rb") as f:
                blob = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        offsets = np.load(directory / cls.offsets_file, mmap_mode="r")
        offsets = np.array(offsets) if in_memory else np.asarray(offsets)
        return cls(
            blob,
            offsets,
            metadata[f"{cls.metadata_prefix}_unique"],
            metadata[f"{cls.metadata_prefix}_escaped"],
        )

    def spans(self, indices: np.ndarray) -> tuple[list, list]:
        """Start and end offsets of each edge in *indices*, as Python lists."""
        indices = np.asarray(indices, dtype=np.int64)
        return self.offsets[indices].tolist(), self.offsets[indices + 1].tolist()

    def lengths(self, indices: np.ndarray) -> np.ndarray:
        """Encoded length of each edge's ID in *indices*; 0 means no ID."""
        indices = np.asarray(indices, dtype=np.int64)
        lengths: np.ndarray = self.offsets[indices + 1] - self.offsets[indices]
        return lengths

    def get_json_batch(self, indices: np.ndarray) -> list[bytes]:
        """Each edge's ID as its JSON string, ``b""`` for an edge with none."""
        blob = self._blob
        starts, ends = self.spans(indices)
        return [blob[s:e] for s, e in zip(starts, ends)]

    def decode(self, spans: list[bytes]) -> list[str]:
        """Decode IDs from :meth:`get_json_batch` (none of them empty)."""
        if self.escaped:
            return [decode_id(span) for span in spans]
        return [span[1:-1].decode("utf-8") for span in spans]

    def get(self, index: int) -> Optional[str]:
        """One edge's ID, or None."""
        start, end = int(self.offsets[index]), int(self.offsets[index + 1])
        return decode_id(self._blob[start:end]) if end > start else None

    def get_batch(self, indices: Iterable[int]) -> dict[int, str]:
        """Map each edge in *indices* that has an ID to it."""
        idx = (
            indices.astype(np.int64, copy=False)
            if isinstance(indices, np.ndarray)
            else np.fromiter(indices, dtype=np.int64)
        )
        if self.escaped:
            return {
                i: decode_id(span)
                for i, span in zip(idx.tolist(), self.get_json_batch(idx))
                if span
            }
        blob = self._blob
        starts, ends = self.spans(idx)
        return {
            i: blob[s + 1 : e - 1].decode("utf-8")
            for i, s, e in zip(idx.tolist(), starts, ends)
            if e > s
        }

    def close(self) -> None:
        """Release the memory map, if any."""
        if isinstance(self._blob, mmap.mmap):
            self._blob.close()


class NodeIdStore(EdgeIdStore):
    """Node IDs by node index, stored the same way as edge IDs.

    Read by position when a response names its nodes, and searched by ID
    (:meth:`index_of`) when a query names one.  Written to ``node_ids.bin``
    and ``node_id_offsets.npy``.

    >>> store = NodeIdStore.from_ids(["CHEBI:1", "MONDO:2"])
    >>> store.get_batch([1, 0])
    {1: 'MONDO:2', 0: 'CHEBI:1'}
    >>> store.metadata()
    {'node_ids_unique': True, 'node_ids_escaped': False, 'node_ids_sorted': True}
    """

    blob_file = "node_ids.bin"
    offsets_file = "node_id_offsets.npy"
    metadata_prefix = "node_ids"
    #: Node indices in the order of their stored IDs, written only when the
    #: IDs are not already in that order by index (``gandalf-build`` numbers
    #: nodes in ID order, so its graphs have no such file).
    order_file = "node_id_order.npy"

    def __init__(
        self,
        blob: Blob,
        offsets: np.ndarray,
        unique: bool,
        escaped: bool = True,
        order: Optional[np.ndarray] = None,
    ):
        super().__init__(blob, offsets, unique, escaped)
        #: See ``order_file``; None when index order is ID order.
        self.order = order

    @classmethod
    def from_ids(
        cls, ids: Sequence[Optional[str]], chunk: int = 1_000_000
    ) -> "NodeIdStore":
        store = super().from_ids(ids, chunk)
        store.order = store._sort_order()
        return store

    def _sort_order(self) -> Optional[np.ndarray]:
        """Node indices sorted by stored ID, or None if they already are."""
        spans = self.get_json_batch(np.arange(len(self), dtype=np.int64))
        if all(a <= b for a, b in zip(spans, spans[1:])):
            return None
        order = sorted(range(len(spans)), key=spans.__getitem__)
        return np.array(order, dtype=np.uint32)

    def metadata(self) -> dict:
        return {**super().metadata(), "node_ids_sorted": self.order is None}

    def save(self, directory: Path) -> None:
        super().save(directory)
        if self.order is not None:
            np.save(directory / self.order_file, self.order)
        else:
            (directory / self.order_file).unlink(missing_ok=True)

    @classmethod
    def load(
        cls, directory: Path, metadata: dict, in_memory: bool = False
    ) -> "NodeIdStore":
        store = super().load(directory, metadata, in_memory)
        if not metadata["node_ids_sorted"]:
            order = np.load(directory / cls.order_file, mmap_mode="r")
            store.order = np.array(order) if in_memory else np.asarray(order)
        return store

    def index_of(self, node_id) -> Optional[int]:
        """The index of the node whose ID is *node_id*, or None.

        A binary search of the stored IDs: about twenty reads of the mapped
        blob on a graph of a million nodes, and no table held in memory.

        >>> store = NodeIdStore.from_ids(["MONDO:2", "CHEBI:1", "NCIT:3"])
        >>> [store.index_of(i) for i in ("CHEBI:1", "MONDO:2", "NCIT:3")]
        [1, 0, 2]
        >>> store.index_of("NCIT"), store.index_of("ZZ:9"), store.index_of(None)
        (None, None, None)
        """
        key = self._encode(node_id)
        if not key:
            return None
        blob, offsets, order = self._blob, self.offsets, self.order
        low, high = 0, len(self)
        while low < high:
            middle = (low + high) // 2
            idx = middle if order is None else int(order[middle])
            if blob[int(offsets[idx]) : int(offsets[idx + 1])] < key:
                low = middle + 1
            else:
                high = middle
        if low == len(self):
            return None
        idx = low if order is None else int(order[low])
        found: bool = blob[int(offsets[idx]) : int(offsets[idx + 1])] == key
        return idx if found else None

    @classmethod
    def from_id_map(cls, node_id_to_idx, num_nodes: int) -> "NodeIdStore":
        """Build from ``(node_id, node_idx)`` pairs (a mapping or iterable)."""
        items = (
            node_id_to_idx.items()
            if hasattr(node_id_to_idx, "items")
            else node_id_to_idx
        )
        ids: list = [None] * num_nodes
        for node_id, idx in items:
            ids[idx] = node_id
        return cls.from_ids(ids)


def _encode_name(edge_id) -> bytes:
    """Encode one node name as stored: a JSON string, or empty for none.

    Unlike an ID, an empty name is kept (``b'""'``): a node whose name is
    ``""`` has a ``name`` in its response, one with no name does not.

    >>> _encode_name("aspirin"), _encode_name(""), _encode_name(None)
    (b'"aspirin"', b'""', b'')
    """
    # (The parameter is named as in ``_encode_id``, which this replaces.)
    return b"" if edge_id is None else orjson.dumps(edge_id)


class NodeNameStore(EdgeIdStore):
    """Node names by node index, stored the same way as edge IDs.

    A dehydrated response needs only each node's name and categories; with
    this and the category index it reads neither from the node store.
    Written to ``node_names.bin`` and ``node_name_offsets.npy``.

    >>> store = NodeNameStore.from_names(["aspirin", None, ""])
    >>> store.get_batch(np.array([0, 1, 2]))
    {0: 'aspirin', 2: ''}
    >>> NodeNameStore.from_names(["aspirin", 5]) is None
    True
    """

    blob_file = "node_names.bin"
    offsets_file = "node_name_offsets.npy"
    metadata_prefix = "node_names"
    _encode = staticmethod(_encode_name)

    @classmethod
    def from_names(cls, names: Sequence) -> Optional["NodeNameStore"]:
        """Build from one name (or None) per node, or return None when a name
        is not a string: the store holds strings only, and a graph without
        it reads names from the node store, whatever their type."""
        if any(name is not None and not isinstance(name, str) for name in names):
            return None
        return cls.from_ids(names)
