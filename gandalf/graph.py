"""Main Gandalf CSR Graph class."""

import json
import logging
import pickle
import shutil
import time
from pathlib import Path
from typing import Literal, Optional, Union

import orjson
import numpy as np

from gandalf.config import settings
from gandalf.edge_id_store import (
    EDGE_IDS_FORMAT,
    OFFSETS_FILE,
    EdgeIdStore,
    NodeIdStore,
    NodeNameStore,
)
from gandalf.memory import MemoryLedger
from gandalf.lmdb_store import EDGE_ATTRIBUTES_FORMAT, LMDBPropertyStore
from gandalf.node_categories import METADATA_KEY as NODE_CATEGORY_SETS_KEY
from gandalf.node_categories import NODE_SETS_FILE, NodeCategoryIndex
from gandalf.attribute_columns import (
    AttributeColumns,
    edge_items_from_lmdb,
    node_items_from_dict,
)
from gandalf.node_store import NodeStore

logger = logging.getLogger(__name__)


class GraphFormatError(RuntimeError):
    """Raised when a serialized graph is too old for this version of gandalf."""


def _load_npy(path: Path, mmap_mode: Literal["r+", "r", "w+", "c"] = "r") -> np.ndarray:
    """Load a .npy file, optionally copying into RAM instead of memory-mapping.

    A memory-mapped array is returned as a plain ``ndarray`` view of the
    same mapping (no copy; the mmap stays alive through ``.base``).
    ``np.memmap`` overrides ``__getitem__`` in Python, which makes every
    scalar index about 3x slower than on an ``ndarray`` -- and traversal
    indexes the CSR arrays one element at a time.
    """
    arr: np.ndarray = np.load(path, mmap_mode=mmap_mode)
    if settings.load_mmaps_into_memory:
        return np.array(arr)
    return np.asarray(arr)


# Biolink's own "we don't know" member of both KnowledgeLevelEnum and
# AgentTypeEnum. TRAPI 2.0 requires knowledge_level and agent_type on every
# Edge, so a source that omits them still has to serve something valid.
NOT_PROVIDED = "not_provided"

# Distinct interned source lists above which a load warns: the pools are
# meant to hold a few thousand entries, not one per edge.
_POOL_SIZE_WARNING = 200_000

# Index width for the (knowledge_level, agent_type) pool. Both are small
# Biolink enums, so the pool holds a few dozen pairs at most and int16 keeps
# the per-edge array a quarter the size of the int32 arrays used for the
# far more varied source and qualifier pools.
_KL_AT_IDX_DTYPE = np.int16
_KL_AT_POOL_LIMIT = np.iinfo(_KL_AT_IDX_DTYPE).max


def kl_at_pair(props: dict) -> tuple:
    """Return the ``(knowledge_level, agent_type)`` pair for a normalized edge.

    TRAPI 2.0 requires both on every Edge, so a source that recorded neither
    still yields the Biolink ``not_provided`` value rather than a gap.

    Examples:
        >>> kl_at_pair({"knowledge_level": "prediction", "agent_type": "computational_model"})
        ('prediction', 'computational_model')
        >>> kl_at_pair({})
        ('not_provided', 'not_provided')
        >>> kl_at_pair({"knowledge_level": None, "agent_type": "manual_agent"})
        ('not_provided', 'manual_agent')
    """
    return (
        props.get("knowledge_level") or NOT_PROVIDED,
        props.get("agent_type") or NOT_PROVIDED,
    )


def _new_kl_at_index(pool: list, kl_at: tuple) -> int:
    """Append ``kl_at`` to ``pool`` and return its index, guarding the width.

    The index array is int16 (see ``_KL_AT_IDX_DTYPE``), which comfortably
    holds every combination of the two Biolink enums. A source feeding in
    free-text values could still overflow it, and silently wrapping would
    mislabel edges, so fail loudly instead.
    """
    if len(pool) >= _KL_AT_POOL_LIMIT:
        raise GraphFormatError(
            f"more than {_KL_AT_POOL_LIMIT} distinct (knowledge_level, "
            f"agent_type) pairs; these are small Biolink enums, so the source "
            f"data is most likely carrying free text in one of them"
        )
    pool.append(kl_at)
    return len(pool) - 1


def _meta_attributes(attr_set) -> list:
    """Build the MetaAttribute list for one meta-KG node category or edge triple.

    ``attribute_source`` and ``constraint_name`` are both ``type: string`` in
    TRAPI 2.0, which since 3.1 admits no null, so each is included only when
    the scan actually found a value.

    Args:
        attr_set: Set of ``(attribute_type_id, attribute_source,
            original_attribute_name)`` triples collected during the scan.

    Returns:
        MetaAttribute dicts, ordered for a stable meta-KG.
    """
    attributes = []
    for type_id, source, orig_name in sorted(attr_set):
        attribute = {
            "attribute_type_id": type_id,
            "original_attribute_names": [orig_name],
            "constraint_use": False,
        }
        if source is not None:
            attribute["attribute_source"] = source
        attributes.append(attribute)
    return attributes


class EdgePropertyStore:
    """Memory-efficient storage for qualifier and source dedup via interning.

    Qualifiers, sources and the (knowledge_level, agent_type) pair are the
    "hot path" data — accessed during traversal for every predicate-matching
    edge, and required on every TRAPI 2.0 Edge. They have very high
    deduplication ratios (~10K unique qualifier combos, ~50 unique source
    configs, a few dozen knowledge_level/agent_type pairs) so the pools are
    tiny and shared across workers via fork COW.

    The wrapper dicts returned by _get_props() contain only references to
    long-lived pool objects, so they are freed by refcount (no GC cycles).

    Other "cold path" data (attributes, which include publications) lives
    in LMDBPropertyStore (disk-backed, accessed only during response enrichment).
    """

    __slots__ = (
        "_sources_pool",
        "_quals_pool",
        "_kl_at_pool",
        "_sources_idx",
        "_quals_idx",
        "_kl_at_idx",
    )

    def __init__(self):
        self._sources_pool = []
        self._quals_pool = []
        self._kl_at_pool = []
        self._sources_idx = None
        self._quals_idx = None
        self._kl_at_idx = None

    @staticmethod
    def _make_hashable(obj):
        """Convert a JSON-compatible value to a hashable key for interning."""
        if isinstance(obj, dict):
            return tuple(
                sorted((k, EdgePropertyStore._make_hashable(v)) for k, v in obj.items())
            )
        elif isinstance(obj, (list, tuple)):
            return tuple(EdgePropertyStore._make_hashable(item) for item in obj)
        return obj

    @classmethod
    def from_property_list(cls, props_list):
        """Build an EdgePropertyStore from a list of property dicts.

        Args:
            props_list: List of dicts, each with keys like 'sources',
                        'qualifiers', 'knowledge_level', 'agent_type'. Only
                        these fields are stored; publications/attributes
                        belong in LMDBPropertyStore.
        """
        store = cls()
        n = len(props_list)

        sources_intern = {}
        quals_intern = {}
        kl_at_intern = {}

        sources_indices = np.empty(n, dtype=np.int32)
        quals_indices = np.empty(n, dtype=np.int32)
        kl_at_indices = np.empty(n, dtype=_KL_AT_IDX_DTYPE)

        for i, props in enumerate(props_list):
            # Intern sources
            sources = props.get("sources", [])
            sources_key = cls._make_hashable(sources)
            if sources_key not in sources_intern:
                sources_intern[sources_key] = len(store._sources_pool)
                store._sources_pool.append(sources)
            sources_indices[i] = sources_intern[sources_key]

            # Intern qualifiers
            quals = props.get("qualifiers", [])
            quals_key = cls._make_hashable(quals)
            if quals_key not in quals_intern:
                quals_intern[quals_key] = len(store._quals_pool)
                store._quals_pool.append(quals)
            quals_indices[i] = quals_intern[quals_key]

            # Intern the (knowledge_level, agent_type) pair
            kl_at = kl_at_pair(props)
            if kl_at not in kl_at_intern:
                kl_at_intern[kl_at] = _new_kl_at_index(store._kl_at_pool, kl_at)
            kl_at_indices[i] = kl_at_intern[kl_at]

        store._sources_idx = sources_indices
        store._quals_idx = quals_indices
        store._kl_at_idx = kl_at_indices

        return store

    def __len__(self):
        if self._quals_idx is None:
            return 0
        return len(self._quals_idx)

    def __getitem__(self, key):
        if isinstance(key, slice):
            indices = range(*key.indices(len(self)))
            return [self._get_props(i) for i in indices]
        return self._get_props(key)

    def _get_props(self, idx):
        """Get qualifier and source properties for an edge at the given index.

        Returns a dict with pool references (no new allocations beyond the
        wrapper dict itself, which is cycle-free and freed by refcount).

        This runs once per candidate edge during traversal, so it carries only
        what filtering needs to look at for every edge.  knowledge_level and
        agent_type are read through :meth:`get_kl_at` by the few callers that
        want them, rather than assembled here for the many that do not.
        """
        return {
            "sources": self._sources_pool[self._sources_idx[idx]],
            "qualifiers": self._quals_pool[self._quals_idx[idx]],
        }

    def get_qualifiers(self, idx):
        """Get just the qualifiers for an edge. Zero-alloc pool reference."""
        return self._quals_pool[self._quals_idx[idx]]

    def get_sources(self, idx):
        """Get just the sources for an edge. Zero-alloc pool reference."""
        return self._sources_pool[self._sources_idx[idx]]

    def pool_indices(self, idx) -> tuple[int, int]:
        """The ``(qualifiers, sources)`` pool indices of an edge.

        Edges with equal indices carry the very same qualifier and source
        lists, so anything derived from those lists can be computed once per
        pair -- a few thousand pairs even on a graph of tens of millions of
        edges.
        """
        return int(self._quals_idx[idx]), int(self._sources_idx[idx])

    def pools_for(self, edge_idxes: np.ndarray) -> tuple:
        """Everything an Edge is built from for *edge_idxes*, for
        ``gandalf_native.build_edges``: each edge's qualifiers, sources and
        (knowledge_level, agent_type) pool codes as int64 arrays, then the
        three pools themselves (shared, never to be changed)."""
        return (
            np.asarray(self._quals_idx[edge_idxes], dtype=np.int64),
            np.asarray(self._sources_idx[edge_idxes], dtype=np.int64),
            np.asarray(self._kl_at_idx[edge_idxes], dtype=np.int64),
            self._quals_pool,
            self._sources_pool,
            self._kl_at_pool,
        )

    def pool_index_arrays(
        self, edge_idxes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`pool_indices` for many edges: two arrays parallel to them."""
        return (
            np.asarray(self._quals_idx[edge_idxes], dtype=np.int64),
            np.asarray(self._sources_idx[edge_idxes], dtype=np.int64),
        )

    def pool_mask(self, field: str, edge_idxes: np.ndarray, test) -> np.ndarray:
        """Whether each edge's interned *field* value passes *test*.

        *test* runs once per distinct value among the edges -- a few thousand
        at most, however many edges share them -- rather than once per edge.

        Args:
            field: ``"qualifiers"``, ``"sources"`` or ``"kl_at"`` (the
                ``(knowledge_level, agent_type)`` pair).
            edge_idxes: Forward-CSR positions of the edges to test.
            test: ``value -> bool``, given the pool's own object (do not
                change it).

        Returns:
            A boolean array parallel to *edge_idxes*.
        """
        indices, pool = {
            "qualifiers": (self._quals_idx, self._quals_pool),
            "sources": (self._sources_idx, self._sources_pool),
            "kl_at": (self._kl_at_idx, self._kl_at_pool),
        }[field]
        codes, inverse = np.unique(indices[edge_idxes], return_inverse=True)
        passed = np.fromiter(
            (test(pool[code]) for code in codes.tolist()),
            dtype=np.bool_,
            count=len(codes),
        )
        mask: np.ndarray = passed[inverse]
        return mask

    def get_kl_at(self, idx):
        """Get the ``(knowledge_level, agent_type)`` pair for an edge.

        Both are required TRAPI 2.0 Edge properties, and they are always read
        together, so they share one interned pool and one index array.
        """
        return self._kl_at_pool[self._kl_at_idx[idx]]

    def get_field(self, idx, key, default=None):
        """Get a single field value without creating a full dict."""
        if key == "sources":
            return self._sources_pool[self._sources_idx[idx]]
        elif key == "qualifiers":
            return self._quals_pool[self._quals_idx[idx]]
        elif key == "knowledge_level":
            return self._kl_at_pool[self._kl_at_idx[idx]][0]
        elif key == "agent_type":
            return self._kl_at_pool[self._kl_at_idx[idx]][1]
        return default

    def dedup_stats(self):
        """Return statistics about deduplication effectiveness."""
        n = len(self)
        return {
            "total_edges": n,
            "unique_sources": len(self._sources_pool),
            "unique_qualifiers": len(self._quals_pool),
            "unique_knowledge_level_agent_type": len(self._kl_at_pool),
        }

    def save_mmap(self, directory: Path):
        """Save to directory as mmap-friendly files."""
        np.save(directory / "edge_sources_idx.npy", self._sources_idx)
        np.save(directory / "edge_quals_idx.npy", self._quals_idx)
        np.save(directory / "edge_kl_at_idx.npy", self._kl_at_idx)

        pools = {
            "sources_pool": self._sources_pool,
            "quals_pool": self._quals_pool,
            "kl_at_pool": self._kl_at_pool,
        }
        with open(directory / "edge_property_pools.pkl", "wb") as f:
            pickle.dump(pools, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load_mmap(cls, directory: Path, mmap_mode: Literal["r+", "r", "w+", "c"] = "r"):
        """Load from directory, memory-mapping the index arrays.

        Raises:
            GraphFormatError: if the saved graph predates TRAPI 2.0 support and
                so carries no knowledge_level / agent_type for its edges, or
                carries only half of them (index without pool).
        """
        store = cls()

        store._sources_idx = _load_npy(
            directory / "edge_sources_idx.npy", mmap_mode=mmap_mode
        )
        store._quals_idx = _load_npy(
            directory / "edge_quals_idx.npy", mmap_mode=mmap_mode
        )

        kl_at_idx_path = directory / "edge_kl_at_idx.npy"
        if not kl_at_idx_path.exists():
            raise GraphFormatError(
                f"{directory} was built before TRAPI 2.0 support and stores no "
                f"knowledge_level / agent_type for its edges, both of which "
                f"TRAPI 2.0 requires on every Edge. Rebuild the graph with "
                f"gandalf-build to serve it."
            )
        store._kl_at_idx = _load_npy(kl_at_idx_path, mmap_mode=mmap_mode)

        with open(directory / "edge_property_pools.pkl", "rb") as f:
            pools = pickle.load(f)
        if "kl_at_pool" not in pools:
            # The index array is there but its pool is not, so the files
            # come from different builds (or a pre-release build of 2.0
            # support); the index cannot be interpreted either way.
            raise GraphFormatError(
                f"{directory} has edge_kl_at_idx.npy but its "
                f"edge_property_pools.pkl holds no knowledge_level / "
                f"agent_type pool (it has: {sorted(pools)}), so its files come "
                f"from mismatched gandalf versions. Rebuild the graph with "
                f"gandalf-build to serve it."
            )

        store._sources_pool = pools["sources_pool"]
        store._quals_pool = pools["quals_pool"]
        # Pickle round-trips the pairs as lists; normalize back to tuples so
        # ``get_kl_at`` always returns the same shape.
        store._kl_at_pool = [tuple(pair) for pair in pools["kl_at_pool"]]

        return store


class EdgePropertyStoreBuilder:
    """Incrementally builds an EdgePropertyStore one edge at a time.

    Pre-allocates numpy index arrays (edge count known from pass 1),
    fills them during pass 2 streaming, and supports reorder() for
    CSR sort alignment.
    """

    def __init__(self, num_edges):
        self._sources_pool = []
        self._quals_pool = []
        self._kl_at_pool = []
        self._sources_intern = {}
        self._quals_intern = {}
        self._kl_at_intern = {}
        self._sources_idx = np.empty(num_edges, dtype=np.int32)
        self._quals_idx = np.empty(num_edges, dtype=np.int32)
        self._kl_at_idx = np.empty(num_edges, dtype=_KL_AT_IDX_DTYPE)

    def add(self, pos, props):
        """Intern one edge's hot-path properties at position pos.

        Covers sources, qualifiers, and the (knowledge_level, agent_type) pair
        that TRAPI 2.0 requires on every Edge.
        """
        # Intern sources
        sources = props.get("sources", [])
        sources_key = EdgePropertyStore._make_hashable(sources)
        if sources_key not in self._sources_intern:
            self._sources_intern[sources_key] = len(self._sources_pool)
            self._sources_pool.append(sources)
        self._sources_idx[pos] = self._sources_intern[sources_key]

        # Intern qualifiers
        quals = props.get("qualifiers", [])
        quals_key = EdgePropertyStore._make_hashable(quals)
        if quals_key not in self._quals_intern:
            self._quals_intern[quals_key] = len(self._quals_pool)
            self._quals_pool.append(quals)
        self._quals_idx[pos] = self._quals_intern[quals_key]

        # Intern the (knowledge_level, agent_type) pair
        kl_at = kl_at_pair(props)
        if kl_at not in self._kl_at_intern:
            self._kl_at_intern[kl_at] = _new_kl_at_index(self._kl_at_pool, kl_at)
        self._kl_at_idx[pos] = self._kl_at_intern[kl_at]

    def reorder(self, permutation):
        """Reorder index arrays to match CSR sort order."""
        self._sources_idx = self._sources_idx[permutation]
        self._quals_idx = self._quals_idx[permutation]
        self._kl_at_idx = self._kl_at_idx[permutation]

    def build(self):
        """Finalize to an EdgePropertyStore."""
        store = EdgePropertyStore()
        store._sources_pool = self._sources_pool
        store._quals_pool = self._quals_pool
        store._kl_at_pool = self._kl_at_pool
        store._sources_idx = self._sources_idx
        store._quals_idx = self._quals_idx
        store._kl_at_idx = self._kl_at_idx
        # Free intern dicts
        self._sources_intern = None
        self._quals_intern = None
        self._kl_at_intern = None
        return store


class CSRGraph:
    """
    Compressed Sparse Row graph representation for fast neighbor lookups.

    Maintains two CSR structures:
    - Forward: node -> outgoing edges (who does this node point to?)
    - Reverse: node -> incoming edges (who points to this node?)

    Edge properties are stored in two tiers:
    - Hot path (qualifiers, sources): in-memory dedup store (EdgePropertyStore)
    - Cold path (attributes, including publications): disk-backed LMDB (LMDBPropertyStore)
    """

    #: What each stage of ``load_mmap`` cost in private memory; empty for a
    #: graph built in memory.
    load_memory: "MemoryLedger"

    def __init__(
        self,
        num_nodes,
        edges,
        edge_predicates,
        node_id_to_idx,
        predicate_to_idx,
        edge_properties=None,
        node_properties=None,
    ):
        """
        Args:
            num_nodes: Total number of unique nodes
            edges: List of (src_idx, dst_idx) tuples using integer indices
            edge_predicates: List of predicate IDs (parallel to edges list)
            node_id_to_idx: Dict mapping original node IDs to integer indices
            predicate_to_id: Dict mapping predicate strings to integer IDs
            edge_properties: Dict mapping (src_idx, dst_idx, pred_idx) -> properties dict
            node_properties: Dict mapping node_idx -> properties dict
        """
        self.num_nodes = num_nodes
        self.node_id_to_idx = node_id_to_idx
        self.idx_to_node_id = {idx: nid for nid, idx in node_id_to_idx.items()}
        self.node_properties = node_properties or {}

        # Plugin-owned per-node metadata used only for path-traversal
        # filtering. Backed by an LMDB env (lazy temp dir at build time;
        # readonly mmap of the saved env after load_mmap). Read by
        # NodeFilter closures during traversal. **Never** read by
        # enrichment / response-building code: this store is invisible to
        # TRAPI clients.
        from gandalf.plugins.traversal_metadata_store import TraversalMetadataStore

        self.traversal_metadata = TraversalMetadataStore.open_writable()

        # Predicate vocabulary
        self.predicate_to_idx = predicate_to_idx
        self.id_to_predicate = {idx: pred for pred, idx in predicate_to_idx.items()}

        # Node store (LMDB) — None when using in-memory dicts (build time)
        self.node_store = None

        # Per-node category index — written by save_mmap, mapped by
        # load_mmap; None for a graph still held in memory (its node
        # properties may yet change) or saved before the index existed.
        self.node_categories: Optional[NodeCategoryIndex] = None

        # Columns of the attribute values filters read (see
        # gandalf.attribute_columns) — written by save_mmap, mapped by
        # load_mmap; None when absent, and filters then read the records.
        self.attribute_columns: Optional[AttributeColumns] = None

        # Node IDs by index as a memory-mapped blob, read when building a
        # response — written by save_mmap, mapped by load_mmap; None when
        # absent, and the node store's LMDB answers instead.
        self.node_id_store: Optional[NodeIdStore] = None

        # Node names by index, memory-mapped the same way; with the
        # category index, a dehydrated response reads no node records.
        self.node_name_store: Optional[NodeNameStore] = None

        # LMDB store (cold path) — set later by loader or load_mmap
        self.lmdb_store = None

        # Edge IDs from the original data — set later by loader or load_mmap
        self.edge_id_store: Optional[EdgeIdStore] = None

        # Graph Metadata - set later by loader or load_mmap
        self.meta_kg = None
        self.sri_testing_data = None
        self.graph_metadata = None
        self.load_memory = MemoryLedger()
        # Per-edge source_record_urls, kept out of the interned source lists;
        # None for a graph that has none (or kept them in the pool).
        self.source_urls_store = None

        # Build both forward and reverse CSR structures
        logger.debug("Building forward CSR...")
        self._build_forward_csr(edges, edge_predicates, edge_properties)

        logger.debug("Building reverse CSR...")
        self._build_reverse_csr(edges, edge_predicates)

        self.build_metadata()

    def _build_forward_csr(self, edges, edge_predicates, edge_properties):
        """Build forward adjacency list (source -> targets)."""
        # Sort edges by source for CSR construction
        edges_with_props = [
            (
                src,
                dst,
                pred_id,
                edge_properties.get((src, dst, pred_id), {}) if edge_properties else {},
            )
            for (src, dst), pred_id in zip(edges, edge_predicates)
        ]
        edges_with_props.sort(key=lambda x: (x[0], x[1], x[2]))

        # Build forward CSR arrays
        self.fwd_targets = np.array(
            [dst for src, dst, _, _ in edges_with_props], dtype=np.int32
        )
        self.fwd_predicates = np.array(
            [pred_id for src, dst, pred_id, _ in edges_with_props], dtype=np.int32
        )

        # Build deduplicated edge property store (qualifiers + sources only)
        props_list = [props for _, _, _, props in edges_with_props]
        self.edge_properties = EdgePropertyStore.from_property_list(props_list)

        stats = self.edge_properties.dedup_stats()
        logger.debug(
            "  Edge property dedup: %s edges -> "
            "%s unique source configs, "
            "%s unique qualifier combos",
            stats["total_edges"],
            stats["unique_sources"],
            stats["unique_qualifiers"],
        )

        # Build forward offsets
        self.fwd_offsets = np.zeros(self.num_nodes + 1, dtype=np.int64)

        if len(edges_with_props) > 0:
            current_src = 0
            for i, (src, dst, _, _) in enumerate(edges_with_props):
                while current_src < src:
                    self.fwd_offsets[current_src + 1] = i
                    current_src += 1
                self.fwd_offsets[src + 1] = i + 1

            for i in range(current_src + 1, self.num_nodes + 1):
                self.fwd_offsets[i] = len(edges_with_props)

    def _build_reverse_csr(self, edges, edge_predicates):
        """Build reverse adjacency list (target -> sources).

        Also builds ``rev_to_fwd`` – an int32 array that maps each reverse-CSR
        position to its corresponding forward-CSR position.  This enables O(1)
        property lookups for reverse-direction traversals and correctly handles
        duplicate (src, dst, pred) edges with different qualifiers / sources.
        """
        num_edges = len(edges)
        # Create reverse edges with original index for rev_to_fwd mapping
        # (dst, src, pred_id, original_index)
        reverse_edges = [
            (dst, src, pred_id, orig_idx)
            for orig_idx, ((src, dst), pred_id) in enumerate(
                zip(edges, edge_predicates)
            )
        ]
        reverse_edges.sort(key=lambda x: (x[0], x[1], x[2]))

        # Build reverse CSR arrays
        self.rev_sources = np.array(
            [src for dst, src, _, _ in reverse_edges], dtype=np.int32
        )
        self.rev_predicates = np.array(
            [pred_id for dst, src, pred_id, _ in reverse_edges], dtype=np.int32
        )

        # Build rev_to_fwd: map each reverse position to its forward position.
        # The forward CSR was built from edges sorted by (src, dst, pred).
        # We need to map each original edge index to its forward position.
        # _fwd_sort_order[orig_idx] = forward CSR position of that edge.
        if hasattr(self, "_fwd_sort_order") and self._fwd_sort_order is not None:
            fwd_pos = self._fwd_sort_order  # already inverse-mapped
        else:
            # Fallback: build fwd_pos from the forward CSR structure.
            # For each forward position, determine which original edge it is.
            fwd_pos = np.empty(num_edges, dtype=np.int32)
            # In the constructor path, edges were sorted by (src,dst,pred)
            # so we need to compute the sort permutation and invert it.
            sorted_edges = sorted(
                range(num_edges),
                key=lambda i: (edges[i][0], edges[i][1], int(edge_predicates[i])),
            )
            for fwd_idx, orig_idx in enumerate(sorted_edges):
                fwd_pos[orig_idx] = fwd_idx

        self.rev_to_fwd = np.array(
            [fwd_pos[orig_idx] for _, _, _, orig_idx in reverse_edges],
            dtype=np.int32,
        )

        # Build reverse offsets
        self.rev_offsets = np.zeros(self.num_nodes + 1, dtype=np.int64)

        if len(reverse_edges) > 0:
            current_dst = 0
            for i, (dst, src, _, _) in enumerate(reverse_edges):
                while current_dst < dst:
                    self.rev_offsets[current_dst + 1] = i
                    current_dst += 1
                self.rev_offsets[dst + 1] = i + 1

            for i in range(current_dst + 1, self.num_nodes + 1):
                self.rev_offsets[i] = len(reverse_edges)

    def _rebuild_rev_to_fwd(self):
        """Rebuild ``rev_to_fwd`` from existing forward and reverse CSR arrays.

        For each reverse-CSR position, find the corresponding forward-CSR
        position by matching (src, dst, pred) and tracking ordinal within
        groups of duplicate edges.
        """
        num_edges = len(self.fwd_targets)
        self.rev_to_fwd = np.empty(num_edges, dtype=np.int32)

        for node_idx in range(self.num_nodes):
            rev_start = int(self.rev_offsets[node_idx])
            rev_end = int(self.rev_offsets[node_idx + 1])

            # For each reverse edge to this node, find the matching forward position.
            # Track how many times we've seen each (src, pred) pair to handle duplicates.
            seen_counts = {}
            for rev_pos in range(rev_start, rev_end):
                src = int(self.rev_sources[rev_pos])
                pred = int(self.rev_predicates[rev_pos])
                key = (src, pred)
                ordinal = seen_counts.get(key, 0)
                seen_counts[key] = ordinal + 1

                # Find the (ordinal)-th forward edge with this (src, dst=node_idx, pred)
                fwd_start = int(self.fwd_offsets[src])
                fwd_end = int(self.fwd_offsets[src + 1])
                count = 0
                for fwd_pos in range(fwd_start, fwd_end):
                    if (
                        int(self.fwd_targets[fwd_pos]) == node_idx
                        and int(self.fwd_predicates[fwd_pos]) == pred
                    ):
                        if count == ordinal:
                            self.rev_to_fwd[rev_pos] = fwd_pos
                            break
                        count += 1

    # ------------------------------------------------------------------
    # Binary search edge lookup (replaces edge_prop_index dict, saves ~7GB)
    # ------------------------------------------------------------------

    def _find_edge_index(self, src_idx, dst_idx, pred_id):
        """Find CSR array index for an edge (src, dst, pred).

        Since forward edges are sorted by (src, dst, pred), this uses
        binary search within the source node's edge range.

        Returns edge array index, or None if not found.
        Typical cost: O(log(degree)), ~4-5 comparisons for avg degree 19.
        """
        start = int(self.fwd_offsets[src_idx])
        end = int(self.fwd_offsets[src_idx + 1])

        if start == end:
            return None

        # Binary search for dst_idx within targets[start:end]
        targets_slice = self.fwd_targets[start:end]
        left = int(np.searchsorted(targets_slice, dst_idx, side="left"))
        right = int(np.searchsorted(targets_slice, dst_idx, side="right"))

        if left == right:
            return None  # dst_idx not found

        # Linear scan within the (typically 1-3) edges to same dst for pred_id
        for i in range(start + left, start + right):
            if self.fwd_predicates[i] == pred_id:
                return i

        return None

    # ------------------------------------------------------------------
    # Neighbor queries
    # ------------------------------------------------------------------

    def neighbors(self, node_idx, predicate_filter=None):
        """
        Get neighbor indices for a node index (nodes this node points TO)
        """
        start = self.fwd_offsets[node_idx]
        end = self.fwd_offsets[node_idx + 1]

        if predicate_filter is None:
            return self.fwd_targets[start:end]
        else:
            pred_id = self.predicate_to_idx.get(predicate_filter)
            if pred_id is None:
                return np.array([], dtype=np.int32)

            neighbors = self.fwd_targets[start:end]
            predicates = self.fwd_predicates[start:end]
            mask = predicates == pred_id
            return neighbors[mask]

    def incoming_neighbors(self, node_idx, predicate_filter=None):
        """
        Get incoming neighbors (nodes that point TO this node).
        """
        start = self.rev_offsets[node_idx]
        end = self.rev_offsets[node_idx + 1]

        if predicate_filter is None:
            return self.rev_sources[start:end]
        else:
            pred_id = self.predicate_to_idx.get(predicate_filter)
            if pred_id is None:
                return np.array([], dtype=np.int32)

            sources = self.rev_sources[start:end]
            predicates = self.rev_predicates[start:end]
            mask = predicates == pred_id
            return sources[mask]

    def predicate_mask(self, predicates) -> np.ndarray:
        """Boolean lookup table over predicate ids, True for *predicates*.

        Indexing it with a slice of a CSR predicate array filters that slice
        in one vectorized step.  Build it once per query and pass it to the
        ``*_with_properties`` methods as ``predicate_mask``.  Predicates the
        graph does not contain are ignored.
        """
        size = max(self.id_to_predicate, default=-1) + 1
        mask = np.zeros(size, dtype=np.bool_)
        for predicate in predicates:
            pred_id = self.predicate_to_idx.get(predicate)
            if pred_id is not None:
                mask[pred_id] = True
        return mask

    def _positions_with_predicates(
        self, predicates: np.ndarray, start: int, end: int, predicate_filter, mask
    ) -> tuple[np.ndarray, np.ndarray]:
        """Positions in ``[start, end)`` whose predicate passes, and those predicates.

        *mask* (from :meth:`predicate_mask`) takes precedence over
        *predicate_filter* (a collection of predicate strings); with neither,
        every position passes.
        """
        pred_ids = predicates[start:end]
        if mask is None and predicate_filter is not None:
            mask = self.predicate_mask(predicate_filter)
        if mask is None:
            return np.arange(start, end), pred_ids
        keep = np.flatnonzero(mask[pred_ids])
        return keep + start, pred_ids[keep]

    def edges_of(
        self,
        node_idxes: np.ndarray,
        incoming: bool = False,
        predicate_mask: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Every edge out of (or into) each of *node_idxes*, as parallel arrays.

        The array form of :meth:`neighbors_with_properties` /
        :meth:`incoming_neighbors_with_properties` for many nodes at once:
        no Python object is made per edge, so a traversal costs a few array
        operations whatever the nodes' degrees.

        Args:
            node_idxes: Node indices (an integer array).
            incoming: Read each node's incoming edges rather than its
                outgoing ones.
            predicate_mask: Optional :meth:`predicate_mask`; edges whose
                predicate it rejects are left out.

        Returns:
            ``(owner, other, pred_ids, fwd_edge_idx)``: for each edge, the
            position in *node_idxes* of the node it was read from, the node
            at its other end, its predicate id, and its forward-CSR position.
            Edges come node by node in the order given, and in CSR order
            within a node.
        """
        if incoming:
            offsets, predicates = self.rev_offsets, self.rev_predicates
        else:
            offsets, predicates = self.fwd_offsets, self.fwd_predicates

        if len(node_idxes) == 1:
            # One node's edges are a slice: no index arrays over the edges
            # the predicate mask is about to reject.
            node_idx = int(node_idxes[0])
            start, end = int(offsets[node_idx]), int(offsets[node_idx + 1])
            positions, pred_ids = self._positions_with_predicates(
                predicates, start, end, None, predicate_mask
            )
            owner = np.zeros(len(positions), dtype=np.int64)
        else:
            starts = offsets[node_idxes]
            counts = offsets[node_idxes + 1] - starts
            owner = np.repeat(np.arange(len(node_idxes)), counts)
            # Each node's run of consecutive positions, laid end to end.
            positions = np.arange(len(owner)) + np.repeat(
                starts - (np.cumsum(counts) - counts), counts
            )
            pred_ids = predicates[positions]
            if predicate_mask is not None:
                keep = predicate_mask[pred_ids]
                owner, positions, pred_ids = (
                    owner[keep],
                    positions[keep],
                    pred_ids[keep],
                )

        if incoming:
            return (
                owner,
                self.rev_sources[positions],
                pred_ids,
                self.rev_to_fwd[positions],
            )
        return owner, self.fwd_targets[positions], pred_ids, positions

    def neighbors_with_properties(
        self,
        node_idx: int,
        predicate_filter: Optional[list] = None,
        predicate_mask: Optional[np.ndarray] = None,
    ):
        """Get neighbors with edge properties (qualifiers + sources).

        Predicate filtering is done FIRST (vectorized over the CSR arrays),
        then qualifier/source properties are fetched only for matching
        edges — avoiding unnecessary dedup store lookups.

        Args:
            node_idx: Source node index.
            predicate_filter: Optional collection of allowed predicate strings.
            predicate_mask: Optional precomputed :meth:`predicate_mask`;
                cheaper than ``predicate_filter`` when calling once per node.

        Returns list of (neighbor_idx, predicate_str, edge_props, fwd_edge_idx)
        tuples where edge_props = {"qualifiers": [...], "sources": [...]}.
        The dict values are pool references (zero GC pressure).
        ``fwd_edge_idx`` is the forward-CSR array position — unique per edge
        even when (src, dst, pred) repeats with different qualifiers/sources.
        """
        start = int(self.fwd_offsets[node_idx])
        end = int(self.fwd_offsets[node_idx + 1])
        positions, pred_ids = self._positions_with_predicates(
            self.fwd_predicates, start, end, predicate_filter, predicate_mask
        )

        id_to_predicate = self.id_to_predicate
        get_props = self.edge_properties._get_props
        return [
            (target, id_to_predicate[pred_id], get_props(pos), pos)
            for target, pred_id, pos in zip(
                self.fwd_targets[positions].tolist(),
                pred_ids.tolist(),
                positions.tolist(),
            )
        ]

    def neighbors_filtered_by_targets(
        self,
        node_idx: int,
        target_set: set,
        predicate_filter: Optional[set] = None,
        predicate_mask: Optional[np.ndarray] = None,
    ):
        """Get outgoing neighbors that are in *target_set*, with properties.

        Unlike ``neighbors_with_properties``, this skips property lookups
        entirely for edges whose target is not in ``target_set``.  When only
        a small fraction of neighbors match, this avoids millions of
        unnecessary dict allocations and dramatically reduces memory pressure.

        Args:
            node_idx: Source node index.
            target_set: Set of target node indices to keep.
            predicate_filter: Optional set of allowed predicate strings.
            predicate_mask: Optional precomputed :meth:`predicate_mask`.

        Returns:
            List of (target_idx, predicate_str, edge_props, fwd_edge_idx) tuples
            for edges whose target is in *target_set*.
        """
        start = int(self.fwd_offsets[node_idx])
        end = int(self.fwd_offsets[node_idx + 1])
        positions, pred_ids = self._positions_with_predicates(
            self.fwd_predicates, start, end, predicate_filter, predicate_mask
        )

        id_to_predicate = self.id_to_predicate
        get_props = self.edge_properties._get_props
        return [
            (target, id_to_predicate[pred_id], get_props(pos), pos)
            for target, pred_id, pos in zip(
                self.fwd_targets[positions].tolist(),
                pred_ids.tolist(),
                positions.tolist(),
            )
            if target in target_set
        ]

    def incoming_neighbors_with_properties(
        self,
        node_idx,
        predicate_filter: Optional[list] = None,
        predicate_mask: Optional[np.ndarray] = None,
    ):
        """Get incoming neighbors with edge properties (qualifiers + sources).

        Uses the ``rev_to_fwd`` mapping for O(1) property lookup.  This
        correctly handles duplicate (src, dst, pred) edges that differ only
        in qualifiers / sources — each reverse-CSR position maps to its own
        unique forward-CSR position.  Filtering arguments are as for
        :meth:`neighbors_with_properties`.

        Returns list of (src_idx, predicate, edge_props, fwd_edge_idx) tuples.
        """
        start = int(self.rev_offsets[node_idx])
        end = int(self.rev_offsets[node_idx + 1])
        positions, pred_ids = self._positions_with_predicates(
            self.rev_predicates, start, end, predicate_filter, predicate_mask
        )

        id_to_predicate = self.id_to_predicate
        get_props = self.edge_properties._get_props
        return [
            (src_idx, id_to_predicate[pred_id], get_props(fwd_idx), fwd_idx)
            for src_idx, pred_id, fwd_idx in zip(
                self.rev_sources[positions].tolist(),
                pred_ids.tolist(),
                self.rev_to_fwd[positions].tolist(),
            )
        ]

    def get_edges(self, node_idx):
        """Get all edges from a node as (neighbor_idx, predicate_str) tuples."""
        start = self.fwd_offsets[node_idx]
        end = self.fwd_offsets[node_idx + 1]

        neighbors = self.fwd_targets[start:end]
        pred_ids = self.fwd_predicates[start:end]

        return [
            (int(neighbor), self.id_to_predicate[int(pred_id)])
            for neighbor, pred_id in zip(neighbors, pred_ids)
        ]

    def get_incoming_edges(self, node_idx):
        """Get all incoming edges to a node as (source_idx, predicate_str) tuples."""
        start = self.rev_offsets[node_idx]
        end = self.rev_offsets[node_idx + 1]

        sources = self.rev_sources[start:end]
        pred_ids = self.rev_predicates[start:end]

        return [
            (int(source), self.id_to_predicate[int(pred_id)])
            for source, pred_id in zip(sources, pred_ids)
        ]

    # ------------------------------------------------------------------
    # Edge property accessors
    # ------------------------------------------------------------------

    def get_edge_property(self, src_idx, dst_idx, predicate, key, default=None):
        """Get a specific property for an edge.

        For 'qualifiers', 'sources', 'knowledge_level' and 'agent_type':
        O(log(degree)) via dedup store.
        For 'attributes': O(log(degree)) + LMDB lookup.
        """
        if key == "predicate":
            return predicate

        pred_id = self.predicate_to_idx.get(predicate)
        if pred_id is None:
            return default

        edge_idx = self._find_edge_index(src_idx, dst_idx, pred_id)
        if edge_idx is None:
            return default

        # Hot path fields from dedup store
        result = self.edge_properties.get_field(edge_idx, key)
        if result is not None:
            return result

        # Cold path fields from LMDB
        if self.lmdb_store is not None:
            detail = self.lmdb_store.get(edge_idx)
            return detail.get(key, default)

        return default

    def get_all_edge_properties(self, src_idx, dst_idx, predicate):
        """Get all properties for an edge.

        Merges hot-path (qualifiers, sources, knowledge_level, agent_type
        from the dedup store) with cold-path (attributes from LMDB).
        """
        pred_id = self.predicate_to_idx.get(predicate)
        if pred_id is None:
            return {}

        edge_idx = self._find_edge_index(src_idx, dst_idx, pred_id)
        if edge_idx is None:
            return {}

        # Start with hot-path data (pool references, no GC pressure)
        props = self.edge_properties._get_props(edge_idx)
        props["knowledge_level"], props["agent_type"] = self.edge_properties.get_kl_at(
            edge_idx
        )

        # Merge cold-path data from LMDB
        if self.lmdb_store is not None:
            detail = self.lmdb_store.get(edge_idx)
            props.update(detail)

        props["predicate"] = predicate
        return props

    def get_edge_properties_by_index(self, fwd_edge_idx, lmdb_detail=None):
        """Get all properties for an edge by its forward-CSR array position.

        This is O(1) for hot-path data (qualifiers, sources, knowledge_level,
        agent_type) and a single LMDB lookup for cold-path data (attributes).  Prefer
        this over ``get_all_edge_properties`` when you already have the
        forward edge index (e.g. from ``neighbors_with_properties``).

        When the cold-path detail has already been fetched in bulk (e.g.
        via :meth:`LMDBPropertyStore.get_batch`), pass it as *lmdb_detail*
        to skip the per-edge LMDB lookup.  Pass an empty dict for edges
        with no stored detail.
        """
        fwd_edge_idx = int(fwd_edge_idx)
        props = self.edge_properties._get_props(fwd_edge_idx)
        props["knowledge_level"], props["agent_type"] = self.edge_properties.get_kl_at(
            fwd_edge_idx
        )

        pred_id = int(self.fwd_predicates[fwd_edge_idx])
        props["predicate"] = self.id_to_predicate[pred_id]

        if lmdb_detail is not None:
            props.update(lmdb_detail)
        elif self.lmdb_store is not None:
            detail = self.lmdb_store.get(fwd_edge_idx)
            props.update(detail)

        return props

    def get_edge_ids_batch(self, fwd_edge_indices):
        """Batch-fetch original edge IDs for many forward-CSR positions.

        Returns dict mapping fwd_edge_idx -> edge ID string, for the edges
        that have one.
        """
        if self.edge_id_store is None:
            return {}
        return self.edge_id_store.get_batch(fwd_edge_indices)

    def get_edge_id(self, fwd_edge_idx):
        """Return the original edge ID for a forward-CSR position, or None."""
        if self.edge_id_store is None:
            return None
        return self.edge_id_store.get(int(fwd_edge_idx))

    def get_all_edges_between(
        self, src_idx, dst_idx, predicate_filter: Optional[list] = None
    ):
        """Get all edges (with different predicates or qualifiers) between two nodes."""
        start = int(self.fwd_offsets[src_idx])
        end = int(self.fwd_offsets[src_idx + 1])

        result = []
        for pos in range(start, end):
            if int(self.fwd_targets[pos]) == dst_idx:
                pred_id = int(self.fwd_predicates[pos])
                predicate_str = self.id_to_predicate[pred_id]
                if predicate_filter is None or predicate_str in predicate_filter:
                    props = self.edge_properties._get_props(pos)
                    result.append((predicate_str, props))

        return result

    # ------------------------------------------------------------------
    # Node property accessors
    # ------------------------------------------------------------------

    def get_node_property(self, node_idx, key, default=None):
        """Get a specific property for a node"""
        if self.node_store is not None:
            return self.node_store.get_property(node_idx, key, default)
        return self.node_properties.get(node_idx, {}).get(key, default)

    def get_all_node_properties(self, node_idx):
        """Get all properties for a node as a dict"""
        if self.node_store is not None:
            return self.node_store.get_properties(node_idx)
        return self.node_properties.get(node_idx, {})

    def get_all_node_properties_batch(self, node_indices, attributes_as_json=False):
        """Batch-fetch properties for many nodes in one LMDB transaction.

        Returns dict mapping node_idx -> properties dict.  Falls back to
        the in-memory node_properties dict when the graph was loaded
        without a NodeStore.  With *attributes_as_json*, each node's
        ``attributes`` may be the JSON stored in the node store (``bytes``)
        rather than a list (see ``NodeStore.get_batch``).
        """
        if self.node_store is not None:
            return self.node_store.get_batch(
                node_indices, attributes_as_json=attributes_as_json
            )
        return {int(n): self.node_properties.get(int(n), {}) for n in node_indices}

    def get_node_ids_batch(self, node_indices):
        """Batch-fetch original ID strings for many node indices.

        Returns dict mapping node_idx -> node_id string.  Falls back to
        the in-memory idx_to_node_id dict when loaded without a NodeStore.
        """
        node_id_store = getattr(self, "node_id_store", None)
        if node_id_store is not None:
            idx = (
                node_indices
                if isinstance(node_indices, np.ndarray)
                else np.fromiter(node_indices, dtype=np.int64)
            )
            return node_id_store.get_batch(np.unique(idx))
        if self.node_store is not None:
            return self.node_store.get_node_ids_batch(node_indices)
        return {int(n): self.idx_to_node_id.get(int(n)) for n in node_indices}

    def degree(self, node_idx, predicate_filter=None):
        """Get degree of a node, optionally filtered by predicate."""
        if predicate_filter is None:
            return self.fwd_offsets[node_idx + 1] - self.fwd_offsets[node_idx]
        else:
            return len(self.neighbors(node_idx, predicate_filter=predicate_filter))

    def get_node_idx(self, node_id):
        """Convert original node ID to internal index"""
        if self.node_store is not None:
            return self.node_store.get_node_idx(node_id)
        return self.node_id_to_idx.get(node_id)

    def get_node_id(self, node_idx):
        """Convert internal index to original node ID"""
        node_id_store = getattr(self, "node_id_store", None)
        if node_id_store is not None:
            if not 0 <= node_idx < len(node_id_store):
                return None
            return node_id_store.get(int(node_idx))
        if self.node_store is not None:
            return self.node_store.get_node_id(node_idx)
        return self.idx_to_node_id.get(node_idx)

    def most_specific_categories(self, bmt) -> dict:
        """Per-graph cache of each category list's most specific categories.

        Keyed by index into ``node_categories.category_sets``, filled lazily
        by the caller, and reset when a different *bmt* asks: the answer
        depends on the Biolink model.  Resolving a list costs BMT calls, so
        across queries each distinct list is resolved once, not once per
        query.
        """
        cached = getattr(self, "_most_specific_categories", None)
        if cached is None or cached[0] is not bmt:
            cached = (bmt, {})
            self._most_specific_categories: tuple = cached
        table: dict = cached[1]
        return table

    def get_predicate_stats(self):
        """Get statistics about predicate usage"""
        pred_counts = {}
        for pred_id in self.fwd_predicates:
            pred_str = self.id_to_predicate[int(pred_id)]
            pred_counts[pred_str] = pred_counts.get(pred_str, 0) + 1

        return sorted(pred_counts.items(), key=lambda x: x[1], reverse=True)

    # ------------------------------------------------------------------
    # Metadata (Plater-compatible pre-computed summaries)
    # ------------------------------------------------------------------

    def _build_node_categories(self):
        """Pre-extract the primary category for each node."""
        node_categories = {}
        for node_idx in range(self.num_nodes):
            props = self.get_all_node_properties(node_idx)
            cats = props.get("categories", ["biolink:NamedThing"])
            node_categories[node_idx] = cats[0] if cats else "biolink:NamedThing"
        return node_categories

    def _build_category_prefixes(self, node_categories):
        """Collect ID prefixes per category."""
        category_prefixes = {}
        id_iter = (
            self.node_store.iter_id_to_idx()
            if self.node_store is not None
            else self.node_id_to_idx.items()
        )
        for node_id, node_idx in id_iter:
            cat = node_categories[node_idx]
            prefix = node_id.split(":")[0] if ":" in node_id else node_id
            if cat not in category_prefixes:
                category_prefixes[cat] = set()
            category_prefixes[cat].add(prefix)
        return category_prefixes

    def _scan_edge_triples(self, node_categories):
        """Single pass over forward edges to collect triple counts and examples."""
        triple_counts = {}
        triple_examples = {}

        for src_idx in range(self.num_nodes):
            start = int(self.fwd_offsets[src_idx])
            end = int(self.fwd_offsets[src_idx + 1])
            if start == end:
                continue

            subj_cat = node_categories[src_idx]

            for pos in range(start, end):
                tgt_idx = int(self.fwd_targets[pos])
                pred_id = int(self.fwd_predicates[pos])
                pred = self.id_to_predicate[pred_id]
                obj_cat = node_categories[tgt_idx]

                key = (subj_cat, pred, obj_cat)
                triple_counts[key] = triple_counts.get(key, 0) + 1

                if key not in triple_examples:
                    triple_examples[key] = (
                        self.get_node_id(src_idx),
                        self.get_node_id(tgt_idx),
                    )

        return triple_counts, triple_examples

    def build_meta_kg(self, node_categories, category_prefixes, triple_counts):
        """Build the TRAPI MetaKnowledgeGraph with full attribute metadata.

        Scans all nodes and edges to produce:
        - nodes: keyed by category, with id_prefixes and attribute descriptors
        - edges: list of (subject, predicate, object) with attribute and qualifier
                 descriptors

        This is the expensive step (full LMDB scan for edge attributes).
        The result is stored as self.meta_kg and can be persisted as meta_kg.json.
        """
        logger.info("Building meta knowledge graph...")
        t0 = time.perf_counter()

        # -- Node attributes: collect unique (attribute_type_id, attribute_source,
        #    original_attribute_name) tuples per category.
        #    Each unique original_attribute_name gets its own descriptor entry.
        # cat -> set of (type_id, source, orig_name)
        cat_attr_set = {}
        for node_idx in range(self.num_nodes):
            props = self.get_all_node_properties(node_idx)
            cat = node_categories[node_idx]
            if cat not in cat_attr_set:
                cat_attr_set[cat] = set()
            for attr in props.get("attributes", []):
                type_id = attr.get("attribute_type_id", "biolink:Attribute")
                source = attr.get("attribute_source", None)
                orig_name = attr.get("original_attribute_name")
                if orig_name:
                    cat_attr_set[cat].add((type_id, source, orig_name))

        meta_nodes = {}
        for cat, prefixes in category_prefixes.items():
            attrs = _meta_attributes(cat_attr_set.get(cat, set()))
            meta_nodes[cat] = {
                "id_prefixes": sorted(prefixes),
                "attributes": attrs,
            }

        # -- Edge attributes: full scan of LMDB + hot-path qualifiers --
        # triple_key -> set of (type_id, source, orig_name)
        triple_attr_set = {key: set() for key in triple_counts}
        # triple_key -> dict of qualifier_type_id -> set of qualifier_values
        triple_qual_map = {key: {} for key in triple_counts}

        # Build a mapping from edge position -> triple key for the full scan
        edge_to_triple = {}
        for src_idx in range(self.num_nodes):
            start = int(self.fwd_offsets[src_idx])
            end = int(self.fwd_offsets[src_idx + 1])
            if start == end:
                continue
            subj_cat = node_categories[src_idx]
            for pos in range(start, end):
                tgt_idx = int(self.fwd_targets[pos])
                pred_id = int(self.fwd_predicates[pos])
                pred = self.id_to_predicate[pred_id]
                obj_cat = node_categories[tgt_idx]
                edge_to_triple[pos] = (subj_cat, pred, obj_cat)

                # Collect qualifiers from hot-path store
                if isinstance(self.edge_properties, EdgePropertyStore):
                    quals = self.edge_properties.get_qualifiers(pos)
                    for q in quals:
                        qtype = q.get("qualifier_type_id")
                        if qtype:
                            qval = q.get("qualifier_value")
                            qual_dict = triple_qual_map[(subj_cat, pred, obj_cat)]
                            if qtype not in qual_dict:
                                qual_dict[qtype] = set()
                            # qualifier_value is always a scalar string (the
                            # loader coerces non-strings to JSON strings), so it
                            # is safe to collect directly.
                            if qval is not None:
                                qual_dict[qtype].add(qval)

        # Full scan of LMDB for edge attribute types
        if self.lmdb_store is not None:
            logger.debug("  Scanning LMDB for edge attribute types...")
            with self.lmdb_store._env.begin(buffers=True) as txn:
                cursor = txn.cursor()
                for key_buf, val_buf in cursor:
                    edge_idx = int.from_bytes(bytes(key_buf), "big")
                    triple_key = edge_to_triple.get(edge_idx)
                    if triple_key is None:
                        continue
                    for attr in orjson.loads(val_buf):
                        type_id = attr.get("attribute_type_id", "biolink:Attribute")
                        source = attr.get("attribute_source", None)
                        orig_name = attr.get("original_attribute_name")
                        if orig_name:
                            triple_attr_set[triple_key].add(
                                (type_id, source, orig_name)
                            )

        del edge_to_triple

        meta_edges = []
        for subj_cat, pred, obj_cat in sorted(triple_counts):
            triple_key = (subj_cat, pred, obj_cat)
            attrs = _meta_attributes(triple_attr_set.get(triple_key, set()))
            # Add qualifier type IDs as attributes in the qualifiers list
            qualifiers = []
            for qtype in sorted(triple_qual_map.get(triple_key, {})):
                qualifiers.append(
                    {
                        "qualifier_type_id": qtype,
                        "applicable_values": sorted(triple_qual_map[triple_key][qtype]),
                    }
                )

            meta_edge = {
                "subject": subj_cat,
                "predicate": pred,
                "object": obj_cat,
                "attributes": attrs,
            }
            # MetaEdge.qualifiers has a minItems of 1, so a triple with no
            # qualifiers carries no qualifiers property.
            if qualifiers:
                meta_edge["qualifiers"] = qualifiers
            meta_edges.append(meta_edge)

        self.meta_kg = {"nodes": meta_nodes, "edges": meta_edges}

        t1 = time.perf_counter()
        logger.debug(
            "  Meta KG built in %.2fs: %s edge triples, %s categories",
            t1 - t0,
            len(triple_counts),
            len(category_prefixes),
        )

    def build_metadata(self):
        """Pre-compute Plater-compatible metadata from the CSR graph.

        Builds (if not already present):
        - meta_kg: TRAPI MetaKnowledgeGraph (via build_meta_kg if not already set)
        - sri_testing_data: One representative edge per (subj_cat, pred, obj_cat) triple

        Ideally both are created offline during graph building and loaded
        from disk.  This method only regenerates them as a fallback.
        """
        # If both are already loaded (e.g. from disk), nothing to do.
        if (
            getattr(self, "meta_kg", None) is not None
            and getattr(self, "sri_testing_data", None) is not None
        ):
            return

        logger.warning(
            "meta_kg and/or sri_testing_data not pre-loaded; "
            "generating on the fly (consider building offline first)"
        )

        t0 = time.perf_counter()

        node_categories = self._build_node_categories()
        category_prefixes = self._build_category_prefixes(node_categories)
        triple_counts, triple_examples = self._scan_edge_triples(node_categories)

        # Build meta_kg if not already loaded from disk
        if not hasattr(self, "meta_kg") or self.meta_kg is None:
            self.build_meta_kg(node_categories, category_prefixes, triple_counts)

        # Build SRI testing data if not already loaded from disk
        if not hasattr(self, "sri_testing_data") or self.sri_testing_data is None:
            logger.info("Building sri testing data...")
            self.sri_testing_data = {
                "edges": [
                    {
                        "subject_category": subj_cat,
                        "object_category": obj_cat,
                        "predicate": pred,
                        "subject_id": example[0],
                        "object_id": example[1],
                    }
                    for (subj_cat, pred, obj_cat), example in triple_examples.items()
                ]
            }

        t1 = time.perf_counter()
        logger.info(
            "  Metadata built in %.2fs: " "%s unique triples, " "%s categories",
            t1 - t0,
            len(triple_counts),
            len(category_prefixes),
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def save_mmap(self, directory: Union[str, Path]):
        """Save graph in memory-mappable format for fast loading.

        Creates a directory with separate files:
        - NumPy arrays as .npy files (can be memory-mapped)
        - Metadata dictionaries as pickle
        - Edge qualifier/source dedup store (mmap-friendly)
        - Edge detail properties as LMDB (if present)
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        logger.info("Saving graph to %s (mmap format)...", directory)
        t0 = time.perf_counter()

        # Save NumPy arrays as .npy files (memory-mappable)
        np.save(directory / "fwd_targets.npy", self.fwd_targets)
        np.save(directory / "fwd_predicates.npy", self.fwd_predicates)
        np.save(directory / "fwd_offsets.npy", self.fwd_offsets)
        np.save(directory / "rev_sources.npy", self.rev_sources)
        np.save(directory / "rev_predicates.npy", self.rev_predicates)
        np.save(directory / "rev_offsets.npy", self.rev_offsets)
        np.save(directory / "rev_to_fwd.npy", self.rev_to_fwd)

        # Node ID mappings and properties, as they go into the node store
        node_id_to_idx = (
            dict(self.node_store.iter_id_to_idx())
            if isinstance(getattr(self, "node_store", None), NodeStore)
            else self.node_id_to_idx
        )
        node_properties = (
            dict(self.node_store.iter_properties())
            if isinstance(getattr(self, "node_store", None), NodeStore)
            else self.node_properties
        )

        # Each node's categories as an index into the distinct category
        # lists, so a traversal filters nodes by category without reading
        # their records (see gandalf.node_categories)
        node_categories = NodeCategoryIndex.build(self.num_nodes, node_properties)
        node_categories.save(directory)

        # The attribute values filters read, as memory-mapped columns
        # (see gandalf.attribute_columns)
        t_columns = time.perf_counter()
        attribute_columns = AttributeColumns.build(
            self.num_nodes,
            node_items_from_dict(node_properties),
            len(self.fwd_targets),
            (
                edge_items_from_lmdb(self.lmdb_store)
                if self.lmdb_store is not None
                else None
            ),
        )
        columns_metadata = attribute_columns.save(directory)
        node_id_store = NodeIdStore.from_id_map(node_id_to_idx, self.num_nodes)
        node_id_store.save(directory)
        columns_metadata.update(node_id_store.metadata())
        node_name_store = NodeNameStore.from_names(
            [node_properties.get(idx, {}).get("name") for idx in range(self.num_nodes)]
        )
        if node_name_store is not None:
            node_name_store.save(directory)
            columns_metadata.update(node_name_store.metadata())
        logger.info(
            "  Attribute columns: %.1f MB in %.1fs",
            attribute_columns.nbytes() / 2**20,
            time.perf_counter() - t_columns,
        )

        # Save small metadata as pickle (predicates + num_nodes only)
        metadata = {
            "num_nodes": self.num_nodes,
            "predicate_to_idx": self.predicate_to_idx,
            "edge_attributes_format": EDGE_ATTRIBUTES_FORMAT,
            "edge_ids_format": EDGE_IDS_FORMAT,
            **node_categories.metadata(),
            **columns_metadata,
        }
        if self.edge_id_store is not None:
            metadata.update(self.edge_id_store.metadata())
        with open(directory / "metadata.pkl", "wb") as f:
            pickle.dump(metadata, f, protocol=pickle.HIGHEST_PROTOCOL)

        # Save node ID mappings and properties as LMDB
        NodeStore.build(
            directory / "node_store.lmdb",
            node_id_to_idx,
            node_properties,
        )

        # Save hot-path edge properties (qualifier + source dedup store)
        if isinstance(self.edge_properties, EdgePropertyStore):
            self.edge_properties.save_mmap(directory)
        else:
            # Legacy fallback: pickle the whole thing
            with open(directory / "edge_properties.pkl", "wb") as f:
                pickle.dump(self.edge_properties, f, protocol=pickle.HIGHEST_PROTOCOL)

        # Save edge IDs as a JSON blob + offsets (see gandalf.edge_id_store)
        if self.edge_id_store is not None:
            self.edge_id_store.save(directory)

        # Save meta_kg as JSON for fast loading at query time
        if hasattr(self, "meta_kg") and self.meta_kg is not None:
            with open(directory / "meta_kg.json", "w", encoding="utf-8") as f:
                json.dump(self.meta_kg, f, separators=(",", ":"))

        # Save sri_testing_data as JSON for fast loading at query time
        if hasattr(self, "sri_testing_data") and self.sri_testing_data is not None:
            with open(directory / "sri_testing_data.json", "w", encoding="utf-8") as f:
                json.dump(self.sri_testing_data, f, separators=(",", ":"))

        # Copy LMDB stores if present
        for store, name in (
            (self.lmdb_store, "edge_properties.lmdb"),
            (getattr(self, "source_urls_store", None), "edge_source_urls.lmdb"),
        ):
            if store is None:
                continue
            lmdb_src = store._path
            lmdb_dst = directory / name
            if lmdb_src.resolve() != lmdb_dst.resolve():
                if lmdb_dst.exists():
                    shutil.rmtree(lmdb_dst)
                shutil.copytree(lmdb_src, lmdb_dst)

        # Persist plugin-owned traversal metadata so it does not have to be
        # recomputed on every load. Stored as an LMDB env at
        # ``<directory>/traversal_metadata.lmdb``; no-op when no plugin
        # wrote anything.
        store = getattr(self, "traversal_metadata", None)
        if store is not None:
            store.save_to(directory)

        t1 = time.perf_counter()
        logger.info("Graph saved in %.2fs", t1 - t0)

        # Print file sizes
        total_size = 0
        for entry in sorted(directory.iterdir()):
            if entry.is_file():
                size = entry.stat().st_size
                total_size += size
                logger.debug("  %s: %.1f MB", entry.name, size / 1024 / 1024)
            elif entry.is_dir():
                dir_size = sum(
                    ff.stat().st_size for ff in entry.iterdir() if ff.is_file()
                )
                total_size += dir_size
                logger.debug("  %s/: %.1f MB", entry.name, dir_size / 1024 / 1024)
        logger.debug("  Total: %.1f MB", total_size / 1024 / 1024)

    @staticmethod
    def load_mmap(
        directory: Union[str, Path],
        mmap_mode: Literal["r+", "r", "w+", "c"] = "r",
        serve_metadata: bool = True,
    ):
        """Load graph from memory-mapped format.

        Supports both the new hybrid format (dedup store + LMDB) and
        the legacy format (full EdgePropertyStore with pubs/sources/quals).

        Args:
            directory: The saved graph.
            mmap_mode: How the NumPy arrays are mapped.
            serve_metadata: Load ``meta_kg.json`` and ``sri_testing_data.json``
                (and build them if missing).  Only the HTTP endpoints serve
                them; a queue worker passes False and saves their private
                memory, which on a large graph is hundreds of megabytes.

        The anonymous memory each stage of the load took is recorded on
        ``graph.load_memory`` (a :class:`~gandalf.memory.MemoryLedger`) and
        logged, since a mapped graph should take almost none: a stage that
        does is a legacy file format or a metadata JSON.
        """
        directory = Path(directory)
        logger.info(
            "Loading graph from %s (mmap_mode=%s, in_memory=%s)...",
            directory,
            mmap_mode,
            settings.load_mmaps_into_memory,
        )
        t0 = time.perf_counter()
        ledger = MemoryLedger()

        graph = CSRGraph.__new__(CSRGraph)
        graph.load_memory = ledger

        # Open plugin-owned traversal metadata if persisted at save time.
        # Missing namespaces (legacy graphs or newly-registered plugins)
        # are filled in by ``run_enrichers`` below; for that we need a
        # writable store, so legacy graphs fall back to a temp env.
        from gandalf.plugins.traversal_metadata_store import TraversalMetadataStore

        traversal_metadata_path = directory / "traversal_metadata.lmdb"
        if traversal_metadata_path.exists():
            graph.traversal_metadata = TraversalMetadataStore.open_readonly(
                traversal_metadata_path
            )
            logger.info(
                "  Opened traversal metadata at %s", traversal_metadata_path.name
            )
        else:
            graph.traversal_metadata = TraversalMetadataStore.open_writable()

        # Load NumPy arrays (memory-mapped or copied into RAM)
        graph.fwd_targets = _load_npy(
            directory / "fwd_targets.npy", mmap_mode=mmap_mode
        )
        graph.fwd_predicates = _load_npy(
            directory / "fwd_predicates.npy", mmap_mode=mmap_mode
        )
        graph.fwd_offsets = _load_npy(
            directory / "fwd_offsets.npy", mmap_mode=mmap_mode
        )
        graph.rev_sources = _load_npy(
            directory / "rev_sources.npy", mmap_mode=mmap_mode
        )
        graph.rev_predicates = _load_npy(
            directory / "rev_predicates.npy", mmap_mode=mmap_mode
        )
        graph.rev_offsets = _load_npy(
            directory / "rev_offsets.npy", mmap_mode=mmap_mode
        )
        rev_to_fwd_path = directory / "rev_to_fwd.npy"
        if rev_to_fwd_path.exists():
            graph.rev_to_fwd = _load_npy(rev_to_fwd_path, mmap_mode=mmap_mode)
        else:
            graph.rev_to_fwd = None  # rebuilt after full load
        ledger.mark("csr arrays")

        # Load metadata
        with open(directory / "metadata.pkl", "rb") as f:
            metadata = pickle.load(f)
        ledger.mark("metadata.pkl")

        graph.num_nodes = metadata["num_nodes"]
        graph.predicate_to_idx = metadata["predicate_to_idx"]
        graph.id_to_predicate = {
            idx: pred for pred, idx in graph.predicate_to_idx.items()
        }

        # Load node store (LMDB) or fall back to legacy pickle
        node_store_path = directory / "node_store.lmdb"
        if node_store_path.exists():
            graph.node_store = NodeStore(node_store_path, readonly=True)
            # No in-memory dicts needed
            graph.node_id_to_idx = None
            graph.idx_to_node_id = None
            graph.node_properties = None
        else:
            # Legacy: node data was in metadata.pkl
            logger.warning(
                "%s has no node_store.lmdb: node ids and properties are held "
                "as Python objects in every process (gigabytes on a large "
                "graph). Rebuild the graph with gandalf-build.",
                directory,
            )
            graph.node_store = None
            graph.node_id_to_idx = metadata["node_id_to_idx"]
            graph.idx_to_node_id = {
                idx: nid for nid, idx in graph.node_id_to_idx.items()
            }
            graph.node_properties = metadata["node_properties"]

        # Per-node category index (absent from a graph saved before it existed)
        node_sets_path = directory / NODE_SETS_FILE
        if node_sets_path.exists() and NODE_CATEGORY_SETS_KEY in metadata:
            graph.node_categories = NodeCategoryIndex(
                _load_npy(node_sets_path, mmap_mode=mmap_mode),
                metadata[NODE_CATEGORY_SETS_KEY],
            )
        else:
            logger.info(
                "  %s has no %s: a query node's categories are checked by "
                "reading each candidate node's record. Rebuild the graph with "
                "gandalf-build to check them from a mapped index instead.",
                directory,
                NODE_SETS_FILE,
            )
            graph.node_categories = None
        graph.attribute_columns = AttributeColumns.load(
            directory, metadata, lambda path: _load_npy(path, mmap_mode=mmap_mode)
        )
        node_ids_key = f"{NodeIdStore.metadata_prefix}_unique"
        graph.node_id_store = (
            NodeIdStore.load(
                directory, metadata, in_memory=settings.load_mmaps_into_memory
            )
            if node_ids_key in metadata
            and (directory / NodeIdStore.offsets_file).exists()
            else None
        )
        node_names_key = f"{NodeNameStore.metadata_prefix}_unique"
        graph.node_name_store = (
            NodeNameStore.load(
                directory, metadata, in_memory=settings.load_mmaps_into_memory
            )
            if node_names_key in metadata
            and (directory / NodeNameStore.offsets_file).exists()
            else None
        )
        if graph.attribute_columns is None:
            logger.info(
                "  %s has no attribute columns: attribute filters read each "
                "candidate's record. Run python -m gandalf.attribute_columns "
                "on it, or rebuild it with gandalf-build, to add them.",
                directory,
            )
        ledger.mark("node store")

        # Load edge properties - detect format
        t_props_start = time.perf_counter()
        lmdb_path = directory / "edge_properties.lmdb"

        if (directory / "edge_property_pools.pkl").exists():
            # New or legacy dedup format
            graph.edge_properties = EdgePropertyStore.load_mmap(
                directory, mmap_mode=mmap_mode
            )
        elif (directory / "edge_properties.pkl").exists():
            # Legacy format: one big pickle
            with open(directory / "edge_properties.pkl", "rb") as f:
                graph.edge_properties = pickle.load(f)
            if isinstance(graph.edge_properties, list):
                logger.debug("  Converting edge properties to deduplicated format...")
                graph.edge_properties = EdgePropertyStore.from_property_list(
                    graph.edge_properties
                )
        else:
            raise FileNotFoundError(f"No edge property files found in {directory}")
        ledger.mark("edge property pools")

        # Load LMDB store if present
        if lmdb_path.exists():
            stored_format = metadata.get("edge_attributes_format")
            if stored_format != EDGE_ATTRIBUTES_FORMAT:
                raise GraphFormatError(
                    f"{directory} stores its edge attributes as "
                    f"{stored_format or 'msgpack'}, from before gandalf stored "
                    f"them as {EDGE_ATTRIBUTES_FORMAT}. Rebuild the graph with "
                    f"gandalf-build to serve it."
                )
            graph.lmdb_store = LMDBPropertyStore(lmdb_path, readonly=True)
        else:
            graph.lmdb_store = None

        source_urls_path = directory / "edge_source_urls.lmdb"
        graph.source_urls_store = (
            LMDBPropertyStore(source_urls_path, readonly=True)
            if source_urls_path.exists()
            else None
        )

        # Load edge IDs (a memory-mapped JSON blob; see gandalf.edge_id_store)
        if metadata.get("edge_ids_format") != EDGE_IDS_FORMAT:
            raise GraphFormatError(
                f"{directory} was built before gandalf stored edge IDs as a "
                f"memory-mapped {EDGE_IDS_FORMAT} (it keeps them in "
                f"edge_ids.lmdb). Rebuild the graph with gandalf-build to "
                f"serve it."
            )
        if (directory / OFFSETS_FILE).exists():
            graph.edge_id_store = EdgeIdStore.load(
                directory, metadata, in_memory=settings.load_mmaps_into_memory
            )
        else:
            graph.edge_id_store = None
        ledger.mark("edge ids")

        t_props_end = time.perf_counter()

        if isinstance(graph.edge_properties, EdgePropertyStore):
            stats = graph.edge_properties.dedup_stats()
            logger.info(
                "  Edge property dedup: %s edges -> "
                "%s unique source configs, "
                "%s unique qualifier combos",
                f"{stats['total_edges']:,}",
                f"{stats['unique_sources']:,}",
                f"{stats['unique_qualifiers']:,}",
            )
            if stats["unique_sources"] > _POOL_SIZE_WARNING:
                logger.warning(
                    "%s interns %s distinct source lists, held as Python "
                    "objects in every process. A graph built before "
                    "source_record_urls were stored off the hot path keeps "
                    "one list per edge that has them; rebuild the graph with "
                    "gandalf-build to shrink it.",
                    directory,
                    f"{stats['unique_sources']:,}",
                )

        if graph.lmdb_store is not None:
            logger.debug("  LMDB detail store: %s", lmdb_path)

        # Rebuild rev_to_fwd if not present (legacy format)
        if graph.rev_to_fwd is None:
            logger.warning(
                "%s has no rev_to_fwd.npy: rebuilding it in memory in every "
                "process. Rebuild the graph with gandalf-build to map it.",
                directory,
            )
            graph._rebuild_rev_to_fwd()
            ledger.mark("rev_to_fwd rebuild")

        t1 = time.perf_counter()
        logger.info(
            "Graph loaded in %.2fs " "(edge_properties: %.2fs)",
            t1 - t0,
            t_props_end - t_props_start,
        )
        logger.info(
            "  %s nodes, %s edges, " "%s predicates",
            graph.num_nodes,
            len(graph.fwd_targets),
            len(graph.predicate_to_idx),
        )

        # Load pre-computed meta_kg from disk if available (avoids
        # expensive full LMDB scan at query-time startup).
        meta_kg_path = directory / "meta_kg.json"
        if not serve_metadata:
            graph.meta_kg = None  # not loaded: this process does not serve it
        elif meta_kg_path.exists():
            with open(meta_kg_path, "r", encoding="utf-8") as f:
                graph.meta_kg = json.load(f)
            logger.info("  Loaded meta_kg from %s", meta_kg_path)
        else:
            graph.meta_kg = None  # will be built by build_metadata()
        ledger.mark("meta_kg.json")

        # Load pre-computed sri_testing_data from disk if available.
        sri_testing_path = directory / "sri_testing_data.json"
        if not serve_metadata:
            graph.sri_testing_data = None
        elif sri_testing_path.exists():
            with open(sri_testing_path, "r", encoding="utf-8") as f:
                graph.sri_testing_data = json.load(f)
            logger.info("  Loaded sri_testing_data from %s", sri_testing_path)
        else:
            graph.sri_testing_data = None  # will be built by build_metadata()
        ledger.mark("sri_testing_data.json")

        metadata_path = directory / "graph-metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                graph.graph_metadata = json.load(f)
            logger.info("  Loaded metadata from %s", metadata_path)
        else:
            graph.graph_metadata = None

        if serve_metadata:
            graph.build_metadata()
            ledger.mark("build_metadata (missing JSON)")

        # Run plugin enrichers so traversal_metadata is populated before any
        # query is executed against this graph.
        from gandalf.plugins.enrichers import run_enrichers

        run_enrichers(graph)
        ledger.mark("plugin enrichers")

        logger.info("  Private memory taken by the load: %s", ledger.summary())
        return graph
