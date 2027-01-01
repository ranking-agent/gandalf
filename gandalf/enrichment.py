"""Enrich a TRAPI knowledge graph with full node and edge properties.

After ``lookup()`` builds a TRAPI response, the knowledge-graph nodes and
edges may be missing some properties — especially in *lightweight* mode
(>50 000 paths) where edge attribute lookups are skipped entirely.

``enrich_knowledge_graph()`` takes a TRAPI message **and** the backing
``CSRGraph`` and walks every node / edge in ``message.knowledge_graph``,
attaching all available properties from the graph's in-memory stores and
cold-path attribute store.
"""

from __future__ import annotations

import numpy as np
import orjson

from translator_tom.model_dicts import EdgeDict, NodeDict, QueryDict, ResponseDict

from gandalf.graph import NOT_PROVIDED, CSRGraph
from gandalf.profiler import current_profiler
from gandalf.trapi import (
    drop_null_properties,
    ensure_node_category,
    prune_edge,
    with_source_record_urls,
)


def enrich_knowledge_graph(
    message: QueryDict | ResponseDict, graph: CSRGraph
) -> QueryDict | ResponseDict:
    """Attach all available properties to knowledge-graph nodes and edges.

    The function mutates *message* in place **and** returns it for
    convenience.

    Node properties added (when present in the graph):
        * ``name``
        * ``categories``
        * ``attributes`` — TRAPI Attribute objects (defaults to ``[]``)

    Edge properties added (when present in the graph):
        * ``sources``         — from the in-memory dedup store (hot path)
        * ``qualifiers``      — from the in-memory dedup store (hot path)
        * ``knowledge_level`` — from the in-memory dedup store (hot path)
        * ``agent_type``      — from the in-memory dedup store (hot path)
        * ``attributes``      — from the attribute store (cold path; includes publications)

    Takes the whole request or response -- the object with a ``message``, not
    the message itself -- because the ``rehydrate`` endpoint hands it the
    client's request.

    Args:
        message: A TRAPI Query or Response dict that contains at least
            ``message["knowledge_graph"]["nodes"]`` and
            ``message["knowledge_graph"]["edges"]``.
        graph: The :class:`CSRGraph` instance that was used to produce the
            message (needed to look up properties).

    Returns:
        The same *message* dict, now enriched.
    """
    kg = message.get("message", {}).get("knowledge_graph", {})

    prof = current_profiler()
    nodes = kg.get("nodes", {})
    edges = kg.get("edges", {})
    with prof.stage("enrich", n_nodes=len(nodes), n_edges=len(edges)):
        with prof.stage("enrich_nodes", n_nodes=len(nodes)):
            _enrich_nodes(nodes, graph)
        with prof.stage("enrich_edges", n_edges=len(edges)):
            _enrich_edges(edges, graph)

    return message


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _enrich_nodes(nodes: dict[str, NodeDict], graph: CSRGraph) -> None:
    """Fill in missing properties for every node in the knowledge graph."""
    for node_id, node in nodes.items():
        # A client can hand back a node with a property present but null, or
        # with an empty categories list.  TRAPI 2.0 admits neither, and both
        # have to read as "absent" so the stored value fills them rather than
        # passing the client's value through.  (categories is a required
        # property, so an empty one is overwritten rather than deleted.)
        drop_null_properties(node)
        wants_categories = not node.get("categories")

        node_idx = graph.get_node_idx(node_id)
        # A node the graph does not know (e.g. a synthetic inferred node) has
        # nothing to fill from, but still has to be served validly.
        stored = graph.get_all_node_properties(node_idx) if node_idx is not None else {}

        if stored:
            # Populate fields that are absent from the KG node
            if "name" not in node and "name" in stored:
                node["name"] = stored["name"]

            if wants_categories and stored.get("categories"):
                node["categories"] = stored["categories"]

            # Attributes should always be a list
            if "attributes" not in node:
                node["attributes"] = stored.get("attributes", [])

        # categories is required with a minItems of 1, so it cannot be left
        # empty even when the graph had nothing more specific to offer.
        ensure_node_category(node)


def _enrich_edges(edges: dict[str, EdgeDict], graph: CSRGraph) -> None:
    """Fill in missing properties for every edge in the knowledge graph.

    To resolve edge properties we need the forward-CSR edge index.  We
    locate it by looking up the (subject → object) adjacency list in the
    CSR and matching on predicate (and qualifiers when already present).
    """
    # Batch-collect the forward edge indices we need to fetch from the attribute store
    # so we can do a single batch read instead of one-at-a-time.
    edge_idx_map: dict[str, int] = {}  # edge_uuid -> fwd_edge_idx

    for edge_uuid, edge in edges.items():
        subj_id = edge.get("subject")
        obj_id = edge.get("object")
        predicate = edge.get("predicate")

        if subj_id is None or obj_id is None or predicate is None:
            continue

        subj_idx = graph.get_node_idx(subj_id)
        obj_idx = graph.get_node_idx(obj_id)
        if subj_idx is None or obj_idx is None:
            continue

        fwd_idx = _find_fwd_edge_idx(graph, subj_idx, obj_idx, predicate, edge)
        if fwd_idx is not None:
            edge_idx_map[edge_uuid] = fwd_idx

    # Batch read for cold-path properties (attributes)
    attribute_results: dict[int, dict] = {}
    urls_results: dict[int, bytes] = {}
    if edge_idx_map:
        unique_indices = list(set(edge_idx_map.values()))
        if graph.attribute_store is not None:
            attribute_results = graph.attribute_store.get_batch(unique_indices)
        urls_store = getattr(graph, "source_urls_store", None)
        if urls_store is not None:
            urls_results = urls_store.get_json_batch(unique_indices)

    # Now enrich each edge
    for edge_uuid, edge in edges.items():
        # As for nodes: a client-supplied null must read as absent.
        drop_null_properties(edge)
        fwd_idx = edge_idx_map.get(edge_uuid)
        if fwd_idx is None:
            # Could not resolve — ensure defaults are present.  TRAPI 2.0
            # requires knowledge_level and agent_type on every Edge, so an
            # unresolvable edge still gets the Biolink "not_provided" value.
            edge.setdefault("sources", [])
            edge.setdefault("attributes", [])
            edge.setdefault("knowledge_level", NOT_PROVIDED)
            edge.setdefault("agent_type", NOT_PROVIDED)
            # No qualifiers default: the property is optional in TRAPI 2.0 and
            # an empty list is not a valid value for it.
            prune_edge(edge)
            continue

        # Hot-path properties (in-memory dedup store)
        if "sources" not in edge:
            sources = graph.edge_properties.get_sources(fwd_idx)
            record_urls = urls_results.get(fwd_idx)
            if record_urls is not None:
                sources = with_source_record_urls(sources, orjson.loads(record_urls))
            edge["sources"] = sources

        if "qualifiers" not in edge:
            edge["qualifiers"] = graph.edge_properties.get_qualifiers(fwd_idx)

        if "knowledge_level" not in edge or "agent_type" not in edge:
            knowledge_level, agent_type = graph.edge_properties.get_kl_at(fwd_idx)
            edge.setdefault("knowledge_level", knowledge_level)
            edge.setdefault("agent_type", agent_type)

        # Cold-path properties (attribute store)
        detail = attribute_results.get(fwd_idx, {})

        if "attributes" not in edge:
            edge["attributes"] = detail.get("attributes", [])

        prune_edge(edge)


def _find_fwd_edge_idx(
    graph: CSRGraph,
    subj_idx: int,
    obj_idx: int,
    predicate: str,
    edge: dict,
) -> int | None:
    """Return the forward-CSR position for an edge, or *None*.

    Binary-searches the forward adjacency list of *subj_idx*, which every
    builder sorts by (object, predicate), for the run of entries that point
    to *obj_idx* with the matching predicate: a hub has too many edges to
    walk once per edge looked up.  When multiple parallel edges exist (same
    subject/predicate/object but different qualifiers or sources), we
    disambiguate using the qualifier and source data already present on
    *edge*.
    """
    pred_idx = graph.predicate_to_idx.get(predicate)
    if pred_idx is None:
        return None

    start = int(graph.fwd_offsets[subj_idx])
    end = int(graph.fwd_offsets[subj_idx + 1])

    lo, hi = _equal_run(graph.fwd_targets, obj_idx, start, end)
    lo, hi = _equal_run(graph.fwd_predicates, pred_idx, lo, hi)
    candidates = range(lo, hi)

    if not candidates:
        return None

    if len(candidates) == 1:
        return candidates[0]

    # Multiple parallel edges — try to disambiguate using qualifiers/sources
    # already present on the edge dict.
    edge_quals = edge.get("qualifiers")
    edge_sources = edge.get("sources")

    if edge_quals is not None or edge_sources is not None:
        for pos in candidates:
            match = True
            if edge_quals is not None:
                stored_quals = graph.edge_properties.get_qualifiers(pos)
                if _normalize_quals(stored_quals) != _normalize_quals(edge_quals):
                    match = False
            if match and edge_sources is not None:
                stored_sources = graph.edge_properties.get_sources(pos)
                if _normalize_sources(stored_sources) != _normalize_sources(
                    edge_sources
                ):
                    match = False
            if match:
                return pos

    # Fall back to the first candidate
    return candidates[0]


def _equal_run(values: np.ndarray, value: int, lo: int, hi: int) -> tuple[int, int]:
    """Return the bounds of the run equal to *value* in sorted ``values[lo:hi]``."""
    window = values[lo:hi]
    # In the array's own dtype: given a plain int, NumPy copies the whole
    # window to int64 first, which is linear in the degree again.
    key = values.dtype.type(value)
    left = int(window.searchsorted(key, side="left"))
    right = int(window.searchsorted(key, side="right"))
    return lo + left, lo + right


def _normalize_quals(quals: list) -> frozenset:
    """Create a hashable representation of a qualifier list for comparison."""
    return frozenset(
        (q.get("qualifier_type_id", ""), q.get("qualifier_value", ""))
        for q in (quals or [])
    )


def _normalize_sources(sources: list) -> frozenset:
    """Create a hashable representation of a source list for comparison."""
    return frozenset(
        (s.get("resource_id", ""), s.get("resource_role", "")) for s in (sources or [])
    )
