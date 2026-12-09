"""Load nodes and edges into Gandalf.

Three-pass streaming loader that keeps peak memory at ~3-4GB for 38M edges:

Pass 1: Stream edge triples to collect vocabularies (node IDs, predicates,
        edge count).
Pass 2: Stream edges again, converting each to integer indices stored in
        pre-allocated numpy arrays. Simultaneously interns qualifier/source and
        knowledge_level/agent_type data into the EdgePropertyStoreBuilder and
        spools attributes to a scratch file in original line order.
Pass 3: Sort numpy arrays by (src, dst, pred) via np.lexsort. Compress the
        spooled attributes in CSR-sorted order into the edge attribute store,
        where a record's index is its CSR edge index (zero indirection at
        query time). Reorder the hot-path dedup indices to match. Build CSR
        offset arrays.

The build core (``_build_graph_from_source``) is agnostic to where records come
from: it consumes an abstract ``GraphSource`` of *already-normalized* nodes and
edges. Two thin wrappers select a source:

  * ``build_graph_from_jsonl`` reads KGX jsonl and normalizes (``KGXJsonlSource``).
  * ``build_graph_from_mongo`` reads pre-normalized documents (``MongoSource``).

Normalization itself lives in ``gandalf.normalize``; record validation lives in
``gandalf.sources.base``.

Node annotation (``annotate_nodes=True``) is an optional build-time step: node
IDs are resolved through the Translator Annotator service and whatever it
returns is stored on the node as a ``biothings_annotations`` TRAPI attribute.
See ``gandalf.node_annotations``.
"""

import tempfile
from pathlib import Path
from typing import Optional, Union

import numpy as np

from gandalf.biolink import NAMED_THING
from gandalf.graph import CSRGraph, EdgePropertyStoreBuilder
from gandalf.edge_id_store import EdgeIdStore
from gandalf.attribute_store import (
    EdgeAttributeStore,
    EdgeSourceUrlStore,
    encode_attributes,
)
from gandalf.node_annotations import (
    DEFAULT_ANNOTATION_ATTEMPTS,
    DEFAULT_ANNOTATION_CONCURRENCY,
    DEFAULT_ANNOTATION_BATCH_SIZE,
    annotate_node_properties,
)
from gandalf.record_store import RecordSpool
from gandalf.sources import GraphSource, KGXJsonlSource
from gandalf.trapi import prune_retrieval_sources, split_source_record_urls

import logging
import orjson

logger = logging.getLogger(__name__)


def _build_graph_from_source(
    source: GraphSource,
    annotate_nodes: bool = False,
    annotation_batch_size: int = DEFAULT_ANNOTATION_BATCH_SIZE,
    annotation_attempts: int = DEFAULT_ANNOTATION_ATTEMPTS,
    annotation_cache: Optional[Union[str, Path]] = None,
    annotation_concurrency: int = DEFAULT_ANNOTATION_CONCURRENCY,
) -> CSRGraph:
    """Build a CSR graph from a :class:`GraphSource` using three-pass streaming.

    The source yields already-normalized, validated node and edge records (see
    ``gandalf.sources.base`` for the contract). Peak memory: ~3-4GB for 38M
    edges.

    Args:
        source: Yields normalized node and edge records.
        annotate_nodes: Look every node up through the Translator Annotator
            (``biothings_annotator``) and store the result as a
            ``biothings_annotations`` node attribute. Requires network access
            and the optional ``biothings_annotator`` package.
        annotation_batch_size: CURIEs per Annotator request.
        annotation_attempts: Tries per Annotator request before it is split
            to isolate the CURIEs the service rejects.
        annotation_cache: A JSON-lines file of answers so far, read first and
            extended as the run goes (``gandalf.node_annotations.AnnotationCache``).
        annotation_concurrency: Annotator requests in flight at once.
    """
    # =================================================================
    # Pass 1: Vocabulary collection
    # =================================================================
    logger.info("Pass 1: Collecting vocabularies...")

    node_ids = set()
    predicates = set()
    edge_count = 0

    for subject, object_, predicate in source.iter_edge_triples():
        node_ids.add(subject)
        node_ids.add(object_)
        predicates.add(predicate)
        edge_count += 1

        if edge_count % 1_000_000 == 0:
            logger.debug("  %s edges scanned...", f"{edge_count:,}")

    logger.info(
        "  Found %s unique nodes, %s predicates, %s edges",
        f"{len(node_ids):,}",
        f"{len(predicates):,}",
        f"{edge_count:,}",
    )

    # Build vocabulary mappings
    node_id_to_idx = {nid: idx for idx, nid in enumerate(sorted(node_ids))}
    predicate_to_idx = {pred: idx for idx, pred in enumerate(sorted(predicates))}
    num_nodes = len(node_ids)
    del node_ids  # Free ~2GB immediately

    # Load node properties (records are already normalized + validated)
    node_properties = {}
    logger.debug("Reading node properties...")
    for node_data in source.iter_nodes():
        idx = node_id_to_idx.get(node_data["id"])
        if idx is not None:
            # No "name" key for a nameless node: TRAPI 2.0 admits no nulls, so
            # an absent name must stay absent all the way to the response.
            props = {
                "categories": node_data.get("categories") or [NAMED_THING],
                "attributes": node_data.get("attributes", []),
            }
            name = node_data.get("name")
            if name is not None:
                props["name"] = name
            node_properties[idx] = props
    if node_properties:
        logger.debug("  Loaded properties for %s nodes", f"{len(node_properties):,}")

    # Optional: enrich nodes with annotations from the Translator Annotator.
    # Done here, before the properties are frozen into the graph, so the
    # annotations travel with the graph and cost nothing at query time.
    if annotate_nodes:
        annotated = annotate_node_properties(
            node_properties,
            node_id_to_idx,
            batch_size=annotation_batch_size,
            attempts=annotation_attempts,
            cache_path=annotation_cache,
            concurrency=annotation_concurrency,
        )
        logger.info("  Annotated %s nodes", f"{annotated:,}")

    # =================================================================
    # Pass 2: Build arrays + dedup store + spooled attributes
    # =================================================================
    logger.info(
        "Pass 2: Building arrays and property stores (%s edges)...", f"{edge_count:,}"
    )

    # Pre-allocate numpy arrays
    src_indices = np.empty(edge_count, dtype=np.int32)
    dst_indices = np.empty(edge_count, dtype=np.int32)
    pred_indices = np.empty(edge_count, dtype=np.int32)

    # Edge IDs from the normalized "id" field (indexed by original iteration order)
    edge_ids = [None] * edge_count

    # Incremental dedup builder for qualifiers + sources (hot path)
    prop_builder = EdgePropertyStoreBuilder(edge_count)

    # Scratch files for cold-path properties (publications, attributes), in
    # the order the edges arrive; pass 3 compresses them in CSR order.
    temp_dir = tempfile.mkdtemp(prefix="gandalf_build_")
    attribute_spool = RecordSpool(Path(temp_dir) / "attributes.tmp", edge_count)
    # Per-edge source_record_urls: unique per edge, so kept out of the
    # interned source lists (see gandalf.trapi.split_source_record_urls) in
    # a sparse cold store of their own.
    urls_spool = RecordSpool(Path(temp_dir) / "source_urls.tmp", edge_count)

    try:
        for i, edge in enumerate(source.iter_edges()):
            # Fill numpy arrays
            src_indices[i] = node_id_to_idx[edge["subject"]]
            dst_indices[i] = node_id_to_idx[edge["object"]]
            pred_indices[i] = predicate_to_idx[edge["predicate"]]

            # Capture edge ID from the normalized record (if present)
            edge_ids[i] = edge.get("id")

            # Hot path: intern qualifiers, sources and the knowledge_level /
            # agent_type pair TRAPI 2.0 requires on every Edge (already
            # normalized; a source that omits either yields "not_provided").
            hot_sources, record_urls = split_source_record_urls(edge["sources"])
            prop_builder.add(
                i,
                {
                    "sources": prune_retrieval_sources(hot_sources),
                    "qualifiers": edge["qualifiers"],
                    "knowledge_level": edge.get("knowledge_level"),
                    "agent_type": edge.get("agent_type"),
                },
            )

            # Cold path: spool the attributes, as the JSON a response
            # carries (publications are included in the attributes list)
            attribute_spool.add(i, encode_attributes(edge["attributes"]))
            if record_urls:
                urls_spool.add(i, orjson.dumps(record_urls))

            if (i + 1) % 1_000_000 == 0:
                logger.debug(
                    "  %s/%s edges processed...", f"{i + 1:,}", f"{edge_count:,}"
                )
        attribute_spool.finish()
        urls_spool.finish()
    except BaseException:
        attribute_spool.close()
        urls_spool.close()
        raise

    logger.debug("  Arrays built and attributes spooled")

    # =================================================================
    # Pass 3: Sort, compress attributes, build CSR
    # =================================================================
    logger.info("Pass 3: Sorting and building CSR structure...")

    # Sort by (src, dst, pred) using lexsort (last key is primary)
    sort_order = np.lexsort((pred_indices, dst_indices, src_indices))

    # Reorder numpy arrays
    src_sorted = src_indices[sort_order]
    dst_sorted = dst_indices[sort_order]
    pred_sorted = pred_indices[sort_order]

    # Free unsorted arrays
    del src_indices, dst_indices, pred_indices

    # Reorder edge IDs to match CSR sort order
    edge_ids_sorted = [edge_ids[sort_order[j]] for j in range(edge_count)]
    del edge_ids

    # Reorder dedup store indices to match CSR order
    prop_builder.reorder(sort_order)
    edge_properties = prop_builder.build()
    del prop_builder

    stats = edge_properties.dedup_stats()
    logger.debug(
        "  Edge property dedup: %s edges -> %s unique source configs, %s unique qualifier combos",
        f"{stats['total_edges']:,}",
        f"{stats['unique_sources']:,}",
        f"{stats['unique_qualifiers']:,}",
    )

    # Compress the spooled attributes in CSR-sorted order.  This is the
    # expensive build-time step, but it makes a record's index its CSR edge
    # index, with zero indirection at query time.
    logger.info("  Compressing the attributes of %s edges...", f"{edge_count:,}")
    try:
        attribute_store = EdgeAttributeStore.build(
            temp_dir,
            edge_count,
            lambda csr_pos: attribute_spool.get(int(sort_order[csr_pos])),
        )
        source_urls_store = None
        if urls_spool.records:
            logger.info(
                "  %s edges carry source_record_urls; storing them off the hot path",
                f"{urls_spool.records:,}",
            )
            source_urls_store = EdgeSourceUrlStore.build(
                temp_dir,
                edge_count,
                lambda csr_pos: urls_spool.get(int(sort_order[csr_pos])),
            )
    finally:
        attribute_spool.close()
        urls_spool.close()
    # NOTE: sort_order is kept alive — needed for rev_to_fwd mapping below.

    # Build CSR offset arrays using searchsorted
    logger.debug("  Building CSR offsets...")
    fwd_offsets = np.zeros(num_nodes + 1, dtype=np.int64)
    if edge_count > 0:
        boundaries = np.searchsorted(src_sorted, np.arange(num_nodes + 1))
        fwd_offsets = boundaries.astype(np.int64)
    del src_sorted

    # Build reverse CSR: sort edges by (dst, src, pred)
    logger.debug("  Building reverse CSR...")
    # Reconstruct per-edge source node IDs from forward CSR offsets
    edge_src = np.empty(edge_count, dtype=np.int32)
    for node_idx in range(num_nodes):
        start = int(fwd_offsets[node_idx])
        end = int(fwd_offsets[node_idx + 1])
        edge_src[start:end] = node_idx

    rev_order = np.lexsort((pred_sorted, edge_src, dst_sorted))

    rev_dst_sorted = dst_sorted[rev_order]
    rev_sources = edge_src[rev_order]
    rev_predicates = pred_sorted[rev_order]

    rev_offsets = np.zeros(num_nodes + 1, dtype=np.int64)
    if edge_count > 0:
        boundaries = np.searchsorted(rev_dst_sorted, np.arange(num_nodes + 1))
        rev_offsets = boundaries.astype(np.int64)

    # Build rev_to_fwd mapping: for each reverse-CSR position, store the
    # corresponding forward-CSR position.  Forward positions are simply
    # 0..E-1 (the arrays are already in forward-sorted order).  The
    # inverse of sort_order maps original-edge-index → forward position.
    logger.debug("  Building rev_to_fwd mapping...")
    fwd_pos = np.empty(edge_count, dtype=np.int32)
    fwd_pos[sort_order] = np.arange(edge_count, dtype=np.int32)
    rev_to_fwd = rev_order.astype(np.int32)
    del fwd_pos, sort_order

    del edge_src, rev_dst_sorted, rev_order

    # Assemble the graph
    logger.debug("  Assembling graph...")
    graph = CSRGraph.__new__(CSRGraph)
    graph.num_nodes = num_nodes
    graph.node_id_to_idx = node_id_to_idx
    graph.idx_to_node_id = {idx: nid for nid, idx in node_id_to_idx.items()}
    graph.predicate_to_idx = predicate_to_idx
    graph.id_to_predicate = {idx: pred for pred, idx in predicate_to_idx.items()}
    graph.node_properties = node_properties
    graph.node_store = None
    graph.node_categories = None  # written by save_mmap
    graph.attribute_columns = None  # written by save_mmap
    graph.node_id_store = None  # written by save_mmap
    graph.node_name_store = None  # written by save_mmap

    graph.fwd_targets = dst_sorted
    graph.fwd_predicates = pred_sorted
    graph.fwd_offsets = fwd_offsets

    graph.rev_sources = rev_sources
    graph.rev_predicates = rev_predicates
    graph.rev_offsets = rev_offsets
    graph.rev_to_fwd = rev_to_fwd

    graph.edge_properties = edge_properties
    graph.edge_id_store = EdgeIdStore.from_ids(edge_ids_sorted)
    del edge_ids_sorted
    graph.attribute_store = attribute_store
    graph.source_urls_store = source_urls_store

    # Print statistics
    degrees = [graph.degree(i) for i in range(min(1000, graph.num_nodes))]
    if degrees:
        logger.info("Graph statistics:")
        logger.info("  Nodes: %s", f"{graph.num_nodes:,}")
        logger.info("  Edges: %s", f"{len(graph.fwd_targets):,}")
        logger.info("  Unique predicates: %s", f"{len(predicate_to_idx):,}")
        logger.info("  Avg degree (sampled): %.1f", np.mean(degrees))
        logger.info("  Max degree (sampled): %s", np.max(degrees))
        memory_mb = (
            (
                graph.fwd_targets.nbytes
                + graph.fwd_offsets.nbytes
                + graph.fwd_predicates.nbytes
            )
            / 1024
            / 1024
        )
        logger.info("  CSR memory usage: ~%.1f MB", memory_mb)

    graph.build_metadata()

    # Initialize the plugin-owned traversal metadata store. Bypassing
    # ``__init__`` via ``__new__`` above means we have to set this
    # explicitly before ``run_enrichers`` reads it.
    from gandalf.plugins.traversal_metadata_store import TraversalMetadataStore

    graph.traversal_metadata = TraversalMetadataStore.open_writable()

    # Run plugin enrichers so traversal_metadata is populated before any
    # query is executed against this graph.
    from gandalf.plugins.enrichers import run_enrichers

    run_enrichers(graph)

    return graph


def build_graph_from_jsonl(
    edge_jsonl_path,
    node_jsonl_path,
    annotate_nodes: bool = False,
    annotation_batch_size: int = DEFAULT_ANNOTATION_BATCH_SIZE,
    annotation_attempts: int = DEFAULT_ANNOTATION_ATTEMPTS,
    annotation_cache: Optional[Union[str, Path]] = None,
    annotation_concurrency: int = DEFAULT_ANNOTATION_CONCURRENCY,
) -> CSRGraph:
    """Build a CSR graph from KGX jsonl files.

    Reads ``edge_jsonl_path`` / ``node_jsonl_path`` and applies gandalf's
    normalization, then builds the graph. ``node_jsonl_path`` may be falsy to
    build from edge endpoints only.

    Args:
        edge_jsonl_path: Path to the KGX edges jsonl file.
        node_jsonl_path: Path to the KGX nodes jsonl file, or falsy.
        annotate_nodes: Annotate nodes via ``biothings_annotator`` (see
            :func:`gandalf.node_annotations.annotate_node_properties`).
        annotation_batch_size: CURIEs per Annotator request.
        annotation_attempts: Tries per Annotator request before it is split.
        annotation_cache: JSON-lines file of answers so far, read and extended.
        annotation_concurrency: Annotator requests in flight at once.
    """
    source = KGXJsonlSource(edge_jsonl_path, node_jsonl_path)
    return _build_graph_from_source(
        source,
        annotate_nodes=annotate_nodes,
        annotation_batch_size=annotation_batch_size,
        annotation_attempts=annotation_attempts,
        annotation_cache=annotation_cache,
        annotation_concurrency=annotation_concurrency,
    )


def build_graph_from_mongo(
    *,
    mongo_uri: str,
    db: str,
    nodes_collection: str,
    edges_collection: str,
    annotate_nodes: bool = False,
    annotation_batch_size: int = DEFAULT_ANNOTATION_BATCH_SIZE,
    annotation_attempts: int = DEFAULT_ANNOTATION_ATTEMPTS,
    annotation_cache: Optional[Union[str, Path]] = None,
    annotation_concurrency: int = DEFAULT_ANNOTATION_CONCURRENCY,
) -> CSRGraph:
    """Build a CSR graph from already-normalized documents in MongoDB.

    The documents must already be in gandalf's normalized form (see
    ``gandalf.sources.base``); no normalization is applied. Requires ``pymongo``
    (install the ``mongo`` extra).

    Args:
        mongo_uri: MongoDB connection URI.
        db: Database name.
        nodes_collection: Collection of normalized node documents.
        edges_collection: Collection of normalized edge documents.
        annotate_nodes: Annotate nodes via ``biothings_annotator`` (see
            :func:`gandalf.node_annotations.annotate_node_properties`).
        annotation_batch_size: CURIEs per Annotator request.
        annotation_concurrency: Annotator requests in flight at once.
    """
    from gandalf.sources.mongo import MongoSource

    source = MongoSource(
        uri=mongo_uri,
        db=db,
        nodes_collection=nodes_collection,
        edges_collection=edges_collection,
    )
    try:
        return _build_graph_from_source(
            source,
            annotate_nodes=annotate_nodes,
            annotation_batch_size=annotation_batch_size,
            annotation_attempts=annotation_attempts,
            annotation_cache=annotation_cache,
            annotation_concurrency=annotation_concurrency,
        )
    finally:
        source.close()
