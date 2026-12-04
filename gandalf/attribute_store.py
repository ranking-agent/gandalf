"""Edge attributes (including publications), stored compressed by edge index.

These are the "cold path" properties — only read during response enrichment,
for the edges of one result set, and by attribute constraints.  Qualifiers
and sources (hot path, needed during traversal filtering) are kept in memory
via the dedup store in graph.py.

Each edge's value is its attributes array, stored as the JSON a TRAPI
response carries.  A full response can then hand the stored bytes to the
serializer as they are (``get_json_batch``) rather than decoding them into
Python objects only to encode them again; readers that need the attributes
themselves parse them with orjson (``get`` / ``get_batch``).

The records live in a :class:`~gandalf.record_store.RecordStore`: one zstd
frame per edge in a memory-mapped blob, keyed by the edge's forward-CSR
position.  Every worker process shares the one copy in the page cache, and a
query decompresses only the edges it returns.
"""

import shutil
from pathlib import Path
from typing import Iterable, Iterator, Optional, Tuple, Union

import orjson

from gandalf.record_store import COMPRESSION_LEVEL, GetRecord, RecordStore


def encode_attributes(attributes) -> bytes:
    """An edge's attributes array as its stored value.

    >>> encode_attributes([{"attribute_type_id": "biolink:x", "value": 1}])
    b'[{"attribute_type_id":"biolink:x","value":1}]'
    """
    data: bytes = orjson.dumps(attributes)
    return data


class EdgeAttributeStore:
    """Each edge's attributes array, as JSON, by forward-CSR position.

    Examples:
        >>> import tempfile
        >>> attributes = [[{"attribute_type_id": "biolink:x", "value": 1}], None]
        >>> with tempfile.TemporaryDirectory() as d:
        ...     with EdgeAttributeStore.from_attributes(d, attributes) as store:
        ...         (store.get(0), store.get(1), store.get_json_batch([1, 0]),
        ...          store.get_attributes_batch([1, 0]))
        ({'attributes': [{'attribute_type_id': 'biolink:x', 'value': 1}]}, {}, \
{0: b'[{"attribute_type_id":"biolink:x","value":1}]'}, \
[[], [{'attribute_type_id': 'biolink:x', 'value': 1}]])
    """

    #: The store's file names start with this (see ``RecordStore.files``).
    stem = "edge_attributes"

    def __init__(self, records: RecordStore, directory: Union[str, Path]):
        self._records = records
        self._directory = Path(directory)

    def __len__(self) -> int:
        return len(self._records)

    @classmethod
    def build(
        cls,
        directory: Union[str, Path],
        count: int,
        get_json: GetRecord,
        level: int = COMPRESSION_LEVEL,
    ) -> "EdgeAttributeStore":
        """Write the store for edges ``0..count-1`` into *directory*.

        Args:
            directory: Where the store's files go.
            count: The number of edges.
            get_json: An edge's stored value (see :func:`encode_attributes`)
                by forward-CSR position, or None to leave the edge out.
            level: zstd compression level.
        """
        records = RecordStore.build(directory, cls.stem, count, get_json, level)
        return cls(records, directory)

    @classmethod
    def from_attributes(
        cls, directory: Union[str, Path], attributes: list
    ) -> "EdgeAttributeStore":
        """Build from one attributes array (or None) per edge."""
        return cls.build(
            directory,
            len(attributes),
            lambda i: None if attributes[i] is None else orjson.dumps(attributes[i]),
        )

    @classmethod
    def exists(cls, directory: Union[str, Path]) -> bool:
        return RecordStore.exists(directory, cls.stem)

    @classmethod
    def load(
        cls, directory: Union[str, Path], in_memory: bool = False
    ) -> "EdgeAttributeStore":
        """Open the store in *directory*, memory-mapped unless *in_memory*."""
        return cls(RecordStore.load(directory, cls.stem, in_memory), directory)

    def save(self, directory: Union[str, Path]) -> None:
        """Copy the store's files into *directory* (unless they are there)."""
        directory = Path(directory)
        if directory.resolve() == self._directory.resolve():
            return
        for name in RecordStore.files(self.stem):
            shutil.copyfile(self._directory / name, directory / name)

    def get(self, edge_idx) -> dict:
        """Get all detail properties for a single edge.

        Returns ``{"attributes": [...]}``, or an empty dict if the edge has no
        stored detail.
        """
        value = self._records.get(int(edge_idx))
        return {} if value is None else {"attributes": orjson.loads(value)}

    def get_batch(self, edge_indices: Iterable[int]) -> dict:
        """Get detail properties for multiple edges.

        Returns dict mapping edge_idx -> ``{"attributes": [...]}`` (missing
        edges are simply absent).
        """
        return {
            idx: {"attributes": orjson.loads(value)}
            for idx, value in self.get_json_batch(edge_indices).items()
        }

    def get_attributes_batch(self, edge_indices: Iterable[int]) -> list:
        """Each edge's decoded attributes list, in the order given.

        An edge with no stored detail gets ``[]``.

        Returns:
            A list parallel to *edge_indices*.
        """
        return [
            [] if value is None else orjson.loads(value)
            for value in self._records.get_many(edge_indices)
        ]

    def get_json_batch(self, edge_indices: Iterable[int]) -> dict:
        """Each edge's attributes as the stored JSON bytes, undecoded.

        Like :meth:`get_batch`, but for a response that serializes the
        attributes straight away: decompressing the bytes is all the work
        per edge.  Edges are read in index order, so a store not yet in the
        page cache is read front to back.

        Returns dict mapping edge_idx -> bytes (missing edges are absent).
        """
        indices = sorted({int(i) for i in edge_indices})
        return {
            idx: value
            for idx, value in zip(indices, self._records.get_many(indices))
            if value is not None
        }

    def items(self) -> Iterator[Tuple[int, bytes]]:
        """``(edge_idx, stored JSON)`` for every edge with a value, in order."""
        return self._records.items()

    def nbytes(self) -> int:
        return self._records.nbytes()

    def close(self) -> None:
        """Release the memory map."""
        self._records.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


class EdgeSourceUrlStore(EdgeAttributeStore):
    """Per-edge ``source_record_urls``, for the edges that have any.

    They are unique per edge, so they are kept out of the interned source
    lists (see ``gandalf.trapi.split_source_record_urls``) and stored the
    way attributes are; an edge without any has no record.
    """

    stem = "edge_source_urls"


def open_if_present(
    cls: type, directory: Union[str, Path], in_memory: bool = False
) -> Optional[EdgeAttributeStore]:
    """The store of class *cls* in *directory*, or None if it has none."""
    if not cls.exists(directory):
        return None
    store: EdgeAttributeStore = cls.load(directory, in_memory)
    return store
