"""Node properties by index and node index by ID, without Python dicts.

Replaces the in-memory dicts (node_id_to_idx, idx_to_node_id,
node_properties) that would take gigabytes of every process's memory on a
large graph, with memory-mapped files every process shares:

- Properties: a :class:`~gandalf.record_store.RecordStore` named
  ``node_properties``, one compressed record per node:
  msgpack({name, categories, attributes}), where ``attributes`` is the JSON
  array a TRAPI response carries, as msgpack ``bin`` (see
  ``encode_properties``).
- IDs: the graph's :class:`~gandalf.edge_id_store.NodeIdStore`
  (``node_ids.bin``), which answers both directions: an index's ID by
  position, and an ID's index by binary search.

Storing a node's attributes as their response JSON lets a full response hand
them to the serializer as they are (``get_batch(attributes_as_json=True)``)
rather than decoding them into Python objects only to encode them again.
Every other reader gets them decoded.
"""

import logging
from pathlib import Path
from typing import Iterator, Optional, Tuple, Union

import msgpack
import orjson

from gandalf.edge_id_store import NodeIdStore
from gandalf.record_store import COMPRESSION_LEVEL, RecordStore

logger = logging.getLogger(__name__)


def encode_properties(props: dict) -> bytes:
    """A node's stored value: its properties, attributes as response JSON.

    >>> value = encode_properties({"name": "x", "attributes": [{"value": 1}]})
    >>> msgpack.unpackb(value)
    {'name': 'x', 'attributes': b'[{"value":1}]'}
    >>> decode_properties(value)
    {'name': 'x', 'attributes': [{'value': 1}]}
    """
    stored = dict(props)
    if "attributes" in stored:
        stored["attributes"] = orjson.dumps(stored["attributes"])
    data: bytes = msgpack.packb(stored, use_bin_type=True)
    return data


def decode_properties(value, attributes_as_json: bool = False) -> dict:
    """A node's properties from its stored value.

    With *attributes_as_json*, the attributes stay the stored JSON ``bytes``.

    >>> decode_properties(encode_properties({"attributes": []}), True)
    {'attributes': b'[]'}
    """
    props: dict = msgpack.unpackb(value, raw=False)
    if not attributes_as_json:
        attributes = props.get("attributes")
        if type(attributes) is bytes:
            props["attributes"] = orjson.loads(attributes)
    return props


class NodeStore:
    """Node properties and ID mappings, read from memory-mapped files.

    Provides dict-like access with no private memory beyond the records a
    caller reads.

    Examples:
        >>> import tempfile
        >>> ids = NodeIdStore.from_ids(["CHEBI:1", "MONDO:2"])
        >>> properties = {1: {"name": "flu", "categories": ["biolink:Disease"]}}
        >>> with tempfile.TemporaryDirectory() as d:
        ...     with NodeStore.build(d, ids, properties) as store:
        ...         (store.get_node_idx("MONDO:2"), store.get_node_id(0),
        ...          store.get_property(1, "name"), store.get_properties(0),
        ...          store.get_batch([1, 0]))
        (1, 'CHEBI:1', 'flu', {}, {1: {'name': 'flu', 'categories': ['biolink:Disease']}})
    """

    #: The property records' file names start with this.
    stem = "node_properties"

    def __init__(self, records: RecordStore, node_ids: NodeIdStore):
        self._records = records
        self._node_ids = node_ids

    @classmethod
    def build(
        cls,
        directory: Union[str, Path],
        node_ids: NodeIdStore,
        node_properties: dict,
        level: int = COMPRESSION_LEVEL,
    ) -> "NodeStore":
        """Write the property records into *directory* and open the store.

        Args:
            directory: Where the records go.
            node_ids: The graph's node IDs (saved by the caller).
            node_properties: Dict mapping node_idx to property dicts.
            level: zstd compression level.
        """
        logger.debug(
            "  NodeStore: writing %s node properties...", f"{len(node_properties):,}"
        )

        def record(node_idx: int) -> Optional[bytes]:
            props = node_properties.get(node_idx)
            return None if props is None else encode_properties(props)

        records = RecordStore.build(directory, cls.stem, len(node_ids), record, level)
        return cls(records, node_ids)

    @classmethod
    def load(
        cls, directory: Union[str, Path], node_ids: NodeIdStore, in_memory: bool = False
    ) -> "NodeStore":
        """Open the records in *directory*, memory-mapped unless *in_memory*."""
        return cls(RecordStore.load(directory, cls.stem, in_memory), node_ids)

    def __len__(self) -> int:
        return len(self._node_ids)

    def get_node_idx(self, node_id: str) -> Optional[int]:
        """Look up integer index for a node ID string."""
        return self._node_ids.index_of(node_id)

    def get_node_id(self, node_idx: int) -> Optional[str]:
        """Look up original node ID string for an integer index."""
        if not 0 <= node_idx < len(self._node_ids):
            return None
        return self._node_ids.get(int(node_idx))

    def get_properties(self, node_idx: int) -> dict:
        """Get all properties for a node as a dict."""
        if not 0 <= node_idx < len(self._records):
            return {}
        value = self._records.get(int(node_idx))
        return {} if value is None else decode_properties(value)

    def get_property(self, node_idx: int, key: str, default=None):
        """Get a specific property for a node."""
        props = self.get_properties(node_idx)
        return props.get(key, default)

    def get_batch(self, node_indices, attributes_as_json: bool = False) -> dict:
        """Get properties for many nodes.

        Nodes are read in index order, so a store not yet in the page cache
        is read front to back.

        Returns dict mapping node_idx -> properties dict (missing nodes
        are simply absent).  With *attributes_as_json*, each node's
        ``attributes`` is the stored JSON ``bytes`` (see
        :func:`decode_properties`).
        """
        indices = sorted({int(i) for i in node_indices})
        return {
            idx: decode_properties(value, attributes_as_json)
            for idx, value in zip(indices, self._records.get_many(indices))
            if value is not None
        }

    def get_node_ids_batch(self, node_indices) -> dict:
        """Get original ID strings for many node indices.

        Returns dict mapping node_idx -> node_id string.
        """
        count = len(self._node_ids)
        return self._node_ids.get_batch(
            sorted({int(i) for i in node_indices if 0 <= int(i) < count})
        )

    def iter_id_to_idx(self) -> Iterator[Tuple[str, int]]:
        """Iterate all (node_id, node_idx) pairs. For build-time use."""
        for node_idx in range(len(self._node_ids)):
            node_id = self._node_ids.get(node_idx)
            if node_id is not None:
                yield node_id, node_idx

    def iter_properties(self) -> Iterator[Tuple[int, dict]]:
        """Iterate all (node_idx, properties) pairs. For build-time use."""
        for node_idx, value in self._records.items():
            yield node_idx, decode_properties(value)

    def close(self):
        """Release the property records' memory map (the IDs are the graph's)."""
        self._records.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
