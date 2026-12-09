"""Main TRAPI query lookup implementation."""

import copy
import logging
import time
import uuid
import weakref
from collections import defaultdict
from typing import Any, Optional, Union, cast

import numpy as np
import orjson

logger = logging.getLogger(__name__)

from gandalf.biolink import make_toolkit
from gandalf.config import settings
from gandalf.logging_config import TRAPILogCollector, make_query_logger
from gandalf.profiler import (
    NullProfiler,
    Profiler,
    current_profiler,
    install_store_hook,
    restore_store_hook,
    set_profiler,
)
from gandalf.graph import NOT_PROVIDED
from gandalf.query_planner import get_next_qedge, remove_orphaned
from translator_tom.model_dicts import QueryDict

from gandalf.trapi import (
    EMPTY_FORBIDDEN_EDGE_PROPERTIES,
    Deadline,
    InFlightEdge,
    QueryTimeout,
    QueryTooLarge,
    finalize_response,
    prune_edge,
    timeout_response,
    too_large_response,
    with_source_record_urls,
)
from gandalf.search.edge_constraints import EdgeConstraints
from gandalf.search.expanders import PredicateExpander, QualifierExpander
from gandalf.search.gc_utils import GCMonitor, pause_gc, resume_gc
from gandalf.search.node_filters import build_node_filters
from gandalf.search.edge_matches import EdgeMatches
from gandalf.search.query_edge import query_edge, query_subclass_edge
from gandalf.search.reconstruct import reconstruct_paths


def lookup(
    graph,
    query: QueryDict,
    bmt=None,
    subclass=True,
    subclass_depth=1,
    filter_config: Optional[dict] = None,
    log_level=None,
    dehydrated=None,
    profile=False,
    deadline=None,
    attributes_as_json: bool = False,
    results_as_json: bool = False,
    kg_edges_as_json: bool = False,
    pairs: Optional[list] = None,
    exclude_results: bool = False,
    subclass_qnodes: Optional[list] = None,
):
    """Take an arbitrary Translator query graph and return all matching paths.

    Args:
        graph: CSRGraph instance
        query: Full TRAPI request dict containing message.query_graph
        bmt: Biolink Model Toolkit instance (optional, will create if not provided)
        subclass: If True, expand pinned nodes to include subclass descendants
        subclass_depth: Maximum number of subclass_of hops to traverse (default 1)
        subclass_qnodes: With ``subclass``, the pinned qnodes to expand; the
            others match their own ids only.  None expands every pinned qnode.
        filter_config: Optional dict of plugin-defined node filter settings
            (e.g. ``{"max_node_degree": 50, "min_information_content": 0.8}``).
            Each registered NodeFilter plugin reads its own key. Unknown keys
            are ignored.
        log_level: If set, temporarily adjust the gandalf logger to this level
            (e.g. ``"DEBUG"``) for the duration of the query.
        dehydrated: If True, force a dehydrated (lightweight) response that
            skips edge attribute enrichment regardless of result size.
            If False, force full enrichment.  If None (default), automatically
            enable lightweight mode when path count exceeds the large result
            threshold.
        attributes_as_json: If True, each real edge's and each node's
            ``attributes`` in a full response is ``bytes`` -- the JSON stored
            in the graph, not decoded -- for a caller that serializes with
            orjson after :func:`~gandalf.trapi.to_fragments`, as the server
            does.  Decoding and re-encoding them costs more than any other
            step of a large full response.  Read one through
            :func:`~gandalf.trapi.edge_attributes` /
            :func:`~gandalf.trapi.node_attributes`.  (A node store written
            before node attributes were stored as JSON still gives lists.)
            If False (default), they are plain lists.
        results_as_json: If True, results whose edges all have IDs --
            nearly all of them on a large query, inferred (subclass) edges
            included -- are written straight to JSON, all at once, rather than built one by
            one as dicts: ``message["results"]`` then holds ``bytes``
            entries, each a run of consecutive results, among the results
            still built as dicts, for a caller that serializes with orjson
            after :func:`~gandalf.trapi.to_fragments`, as the server does.
            Read them through :func:`~gandalf.trapi.response_results`.  The
            serialized response is byte-identical either way.  If False
            (default), every result is a dict.
        kg_edges_as_json: If True, and results are written as JSON
            (*results_as_json*; in a full response *attributes_as_json*
            too), the knowledge-graph edges are as well:
            ``message["knowledge_graph"]["edges"]`` is then ``bytes``, the
            whole JSON object, written from each edge's stored parts
            without building a dict per edge.  Read or change the edges
            through :func:`~gandalf.trapi.knowledge_graph_edges`, add to
            them with :func:`~gandalf.trapi.add_knowledge_graph_edges`.
            The serialized response is byte-identical either way.  A query
            whose results are not written as JSON keeps a dict of edges.
        pairs: Optional ``[subject_id, object_id]`` pairs restricting a
            one-hop query whose ends are both pinned: an edge matches only
            between the two ids of a listed pair, rather than between any
            pinned subject and any pinned object.  Pinning n subjects and m
            objects to get k specific pairs otherwise returns the edges of
            all n * m pairs.  The pair is in query direction, so an edge
            matched through its inverse counts for the pair it answers.
            ``request_validation.validate_pairs`` holds the request shape it
            needs (one edge, both ends pinned, no subclass expansion).
        exclude_results: If True, leave ``results`` empty; the rest of the
            message (knowledge graph, auxiliary graphs) is built as usual,
            for a caller that only wants the edges.
        profile: If True, capture per-stage timings (BMT init, per-qedge
            query, path reconstruction, response building, attribute enrichment,
            annotators) and append them to ``response["logs"]`` as TRAPI
            ``LogEntry`` dicts with ``code`` ``ProfileStage``/``ProfileSummary``.
        deadline: Optional :class:`~gandalf.trapi.Deadline` carrying the
            client's ``parameters.timeout`` budget.  When it is exhausted the
            query stops and returns a Response with a ``Timeout`` status
            rather than partial results.

    Returns:
        Complete TRAPI 2.0 Response dict: ``message`` (query_graph,
        knowledge_graph, results), the version metadata, an echo of the
        request's ``parameters``, and a ``logs`` list of TRAPI LogEntry dicts.
    """
    t_start = time.perf_counter()

    # Collect TRAPI-spec log entries during query execution.
    #
    # The collector is attached to a logger owned by this query, not to the
    # shared "gandalf" logger.  Queries run concurrently in the worker's thread
    # pool, and a handler on the shared logger receives records from *every*
    # in-flight query -- so one caller's TRAPI logs would contain another's.
    # For the same reason the verbosity is set on this logger rather than on
    # the shared one, whose level is global state that concurrent queries would
    # race to save and restore.  Records still propagate to "gandalf" for
    # stderr output.
    query_logger = make_query_logger(uuid.uuid4().hex[:8])
    if log_level is not None:
        query_logger.setLevel(log_level)
    log_collector = TRAPILogCollector()
    query_logger.addHandler(log_collector)

    # Start GC monitoring to track collection events
    gc_monitor = GCMonitor(logger=query_logger)
    gc_monitor.start()

    # Pause GC for the entire query to prevent expensive collections while
    # it builds millions of objects (and, unless the graph was frozen,
    # Gen 2 scans of its long-lived numpy/CSR arrays that collect nothing).
    # The pause is shared with concurrent queries and with a caller that
    # holds it past the return -- the server does, until the response has
    # been serialized and freed (see gc_utils.pause_gc).
    pause_gc()

    node_filters = build_node_filters(filter_config or {})

    if deadline is None:
        deadline = Deadline(None)

    prof: Union[Profiler, NullProfiler] = (
        Profiler(root_name="lookup") if profile else NullProfiler()
    )
    store_originals = None

    try:
        with set_profiler(prof):
            if profile:
                store_originals = install_store_hook(
                    getattr(graph, "attribute_store", None)
                )
                if (
                    store_originals is None
                    and getattr(graph, "attribute_store", None) is not None
                ):
                    prof.add_metric(
                        "store_hook_skipped",
                        "another_profile_already_active",
                    )
            try:
                response = _lookup_inner(
                    graph,
                    query,
                    bmt,
                    subclass,
                    subclass_depth,
                    t_start,
                    gc_monitor,
                    node_filters=node_filters,
                    dehydrated=dehydrated,
                    logger=query_logger,
                    deadline=deadline,
                    attributes_as_json=attributes_as_json,
                    results_as_json=results_as_json,
                    kg_edges_as_json=kg_edges_as_json,
                    pairs=pairs,
                    exclude_results=exclude_results,
                    subclass_qnodes=subclass_qnodes,
                )
            except QueryTimeout as exc:
                # Report the overrun as a TRAPI outcome rather than an error:
                # the client asked for a budget and gets back a Response that
                # says the budget ran out, with the logs from the work done.
                query_logger.error("%s", exc)
                logs = log_collector.get_logs()
                if profile:
                    logs.extend(prof.to_log_entries())
                return timeout_response(query, deadline, logs, graph=graph)
            except QueryTooLarge as exc:
                # Refused, not truncated: a partial result set would look
                # complete to the client.
                query_logger.error("%s", exc)
                logs = log_collector.get_logs()
                if profile:
                    logs.extend(prof.to_log_entries())
                return too_large_response(query, str(exc), logs, graph=graph)

            logs = log_collector.get_logs()
            if profile:
                logs.extend(prof.to_log_entries())
            response["logs"] = logs
        return finalize_response(response, query, graph=graph)
    finally:
        if store_originals is not None:
            restore_store_hook(getattr(graph, "attribute_store", None), store_originals)
        # No handler to detach and no level to restore: query_logger is private
        # to this call and is discarded with it.
        gc_monitor.stop()
        resume_gc()


def _lookup_inner(
    graph,
    query,
    bmt,
    subclass,
    subclass_depth,
    t_start,
    gc_monitor,
    node_filters=None,
    dehydrated=None,
    logger: Optional[logging.Logger] = None,
    deadline=None,
    attributes_as_json: bool = False,
    results_as_json: bool = False,
    kg_edges_as_json: bool = False,
    pairs: Optional[list] = None,
    exclude_results: bool = False,
    subclass_qnodes: Optional[list] = None,
):
    """Inner implementation of lookup with all the core logic.

    Args:
        logger: Logger to emit this query's records to.  ``lookup`` passes the
            query's own logger so that entries reach that query's TRAPI logs
            and no other's.  Defaults to the module logger.
        deadline: The query's :class:`~gandalf.trapi.Deadline`.  Checked at
            stage boundaries; raises :class:`~gandalf.trapi.QueryTimeout` once
            the budget is spent.
    """
    if deadline is None:
        deadline = Deadline(None)
    logger = logger if logger is not None else logging.getLogger(__name__)
    logger.info("Starting lookup.")
    prof = current_profiler()

    with prof.stage("bmt_init"):
        if bmt is None:
            bmt = make_toolkit()
            t_bmt = time.perf_counter()
            logger.warning("BMT initialization: %.2fs", t_bmt - t_start)
        else:
            logger.debug("Using provided BMT instance")

    # Expanders for symmetric/inverse predicates and the qualifier value
    # hierarchy, shared by every query on this BMT so their caches persist
    predicate_expander, qualifier_expander = _expanders_for(bmt)

    original_query_graph = query["message"]["query_graph"]
    query_graph = copy.deepcopy(original_query_graph)
    subqgraph = copy.deepcopy(query_graph)

    # Node filters are for the nodes a query leaves open, so the qnodes it
    # pins are never filtered.  The subclass rewrite below unpins each of
    # them, keeping its ID, until its subclass edge binds it.
    pinned_qnodes = {
        qnode_id for qnode_id, qnode in subqgraph["nodes"].items() if qnode.get("ids")
    }

    # Rewrite query graph for subclass expansion if requested
    if subclass and subqgraph["edges"]:
        with prof.stage("subclass_rewrite", depth=subclass_depth):
            logger.debug(
                "Rewriting query graph for subclass expansion (depth=%s)",
                subclass_depth,
            )
            _rewrite_for_subclass(
                subqgraph, subclass_depth=subclass_depth, qnodes=subclass_qnodes
            )
            # Use the rewritten graph as the query graph for the rest of the pipeline
            query_graph = copy.deepcopy(subqgraph)

    # Store results for each edge query
    # edge_id -> EdgeMatches
    edge_results: dict[str, EdgeMatches] = {}

    # Store inverse predicates for each edge (needed for path reconstruction)
    # edge_id -> set of inverse predicates
    edge_inverse_preds: dict[str, set] = {}

    # Track original query graph structure for path reconstruction
    original_edges = list(query_graph["edges"].keys())
    original_nodes = set(query_graph["nodes"].keys())

    logger.debug(
        "Query graph: %s nodes, %s edges", len(original_nodes), len(original_edges)
    )

    # Graph node indices bound to each qnode: a pinned qnode's ids to start
    # with, then whatever each processed edge connected it to.  Bindings are
    # carried between edges as indices -- never as node ID strings, which
    # would cost a node-store read per node to produce and another to turn
    # back into an index for the next edge.  A pinned qnode whose ids are
    # all unknown to the graph is bound to nothing (not left unpinned).
    bound_idxes: dict[str, Union[list[int], np.ndarray]] = {
        qnode_id: _resolve_node_idxes(graph, qnode["ids"])
        for qnode_id, qnode in subqgraph["nodes"].items()
        if len(qnode.get("ids", [])) > 0
    }
    # The pairs, as each subject's allowed objects by graph index.
    pair_targets = _resolve_pairs(graph, pairs) if pairs is not None else None
    # Binding counts that replace a qnode's own ids for the query planner:
    # set once an edge query has discovered the qnode's nodes.
    discovered_counts: dict[str, int] = {}
    # What a traversal from each bound qnode would read, for the planner.
    scan_costs: dict[str, int] = {
        qnode_id: _scan_cost(graph, idxes) for qnode_id, idxes in bound_idxes.items()
    }

    # Process edges one at a time
    while len(subqgraph["edges"].keys()) > 0:
        deadline.check("edge query")

        # Get next edge to query
        next_edge_id, next_edge = get_next_qedge(
            subqgraph, discovered_counts, scan_costs
        )

        qedge_cm = prof.stage("qedge", qedge_id=next_edge_id)
        qedge_cm.__enter__()

        logger.debug(
            "Processing edge '%s': %s -> %s",
            next_edge_id,
            next_edge["subject"],
            next_edge["object"],
        )

        # Get node constraints
        start_node = subqgraph["nodes"][next_edge["subject"]]
        end_node = subqgraph["nodes"][next_edge["object"]]

        # Node indices bound to each end, or None where the end is unpinned
        start_node_idxes = bound_idxes.get(next_edge["subject"])
        end_node_idxes = bound_idxes.get(next_edge["object"])

        # Handle subclass edges with dedicated traversal
        if next_edge.get("_subclass"):
            subclass_edge_depth = next_edge.get("_subclass_depth", 1)
            edge_matches = query_subclass_edge(
                graph,
                start_node_idxes,
                end_node_idxes,
                subclass_edge_depth,
                logger=logger,
            )
            edge_inverse_preds[next_edge_id] = set()
        else:
            # Get allowed predicates using reasoner-transpiler rules:
            # 1. Handle 'related_to' as "any predicate"
            # 2. Expand to descendants filtered to canonical OR symmetric only
            # 3. Also expand inverse predicates for bidirectional matching
            query_predicates = next_edge.get("predicates", [])
            forward_predicates, inverse_predicates = (
                predicate_expander.expand_predicates(query_predicates)
            )

            # Forward predicates are used for direct edge matching
            # Inverse predicates are used for reverse direction matching
            # Keep them separate to avoid confusion in reverse_pred_map construction
            allowed_predicates = forward_predicates

            if query_predicates:
                logger.debug("  Query predicates: %s", query_predicates)
                logger.debug(
                    "  Expanded to %s forward, %s inverse predicates",
                    len(forward_predicates),
                    len(inverse_predicates) if inverse_predicates is not None else 0,
                )

            # Store inverse predicates for this edge (for path reconstruction)
            edge_inverse_preds[next_edge_id] = (
                set(inverse_predicates) if inverse_predicates is not None else set()
            )

            # Parse this edge's TRAPI constraints object, expanding each
            # qualifier value to its Biolink descendants so a query for a
            # parent value also matches edges carrying a child value.
            edge_constraints = EdgeConstraints.parse(next_edge)
            if edge_constraints.qualifiers:
                edge_constraints = edge_constraints.with_qualifiers(
                    qualifier_expander.expand_qualifier_constraints(
                        list(edge_constraints.qualifiers)
                    )
                )

            # Node constraints stay per-endpoint (TRAPI QNode.constraints)
            start_node_constraints = start_node.get("constraints", [])
            end_node_constraints = end_node.get("constraints", [])

            # query_edge filters only the unpinned end, which may still be a
            # qnode the query pinned (see pinned_qnodes).
            unpinned_end = (
                next_edge["subject"]
                if start_node_idxes is None
                else next_edge["object"]
            )
            edge_node_filters = [] if unpinned_end in pinned_qnodes else node_filters

            # Query for matching edges
            edge_matches = query_edge(
                graph,
                start_node_idxes,
                end_node_idxes,
                start_node.get("categories", []),
                end_node.get("categories", []),
                allowed_predicates,
                edge_constraints,
                inverse_predicates=inverse_predicates,
                node_filters=edge_node_filters,
                start_node_constraints=start_node_constraints,
                end_node_constraints=end_node_constraints,
                pair_targets=pair_targets,
                logger=logger,
                deadline=deadline,
            )

        # Store results for this edge
        edge_results[next_edge_id] = edge_matches
        prof.add_metric("matches", len(edge_matches))

        logger.debug("  Found %s matching edges", f"{len(edge_matches):,}")

        if len(edge_matches) <= 0:
            logger.info("Found no edge matches, returning 0 results.")
            original_edges = []
            qedge_cm.__exit__(None, None, None)
            break

        # Remove processed edge
        subqgraph["edges"].pop(next_edge_id)

        # Remove orphaned nodes
        remove_orphaned(subqgraph)

        # Bind both ends to the nodes this edge discovered, for the edges
        # still to be queried -- an end no remaining edge touches needs no
        # binding.  A match found through the inverse lookup is stored the
        # other way round from the query, so each end is read in the query's
        # direction.  The nodes are kept sorted: the next edge then reads
        # the graph's arrays in index order, which is the order they are
        # laid out in on disk.
        for qnode_id, side in (
            (next_edge["subject"], "query_subj"),
            (next_edge["object"], "query_obj"),
        ):
            if qnode_id in subqgraph["nodes"]:
                discovered = _distinct_sorted(
                    getattr(edge_matches, side), graph.num_nodes
                )
                bound_idxes[qnode_id] = discovered
                discovered_counts[qnode_id] = len(discovered)
                scan_costs[qnode_id] = _scan_cost(graph, discovered)

        logger.debug("  Remaining edges: %s", len(subqgraph["edges"]))

        qedge_cm.__exit__(None, None, None)

    # Reconstruct complete paths from edge results
    deadline.check("path reconstruction")
    logger.debug("Reconstructing complete paths...")

    with prof.stage("reconstruct"):
        path_data = reconstruct_paths(
            graph,
            query_graph,
            edge_results,
            original_edges,
            edge_inverse_preds=edge_inverse_preds,
            dehydrated=dehydrated,
            bmt=bmt,
            logger=logger,
            attributes_as_json=attributes_as_json,
        )

    num_paths = len(path_data) if path_data is not None else 0
    prof.add_metric("num_paths", num_paths)

    logger.debug("Found %s complete paths", f"{num_paths:,}")

    t_post_start = time.perf_counter()

    response = {
        "message": {
            "query_graph": original_query_graph,
            "knowledge_graph": {
                "nodes": {},
                "edges": {},
            },
            "results": [],
            "auxiliary_graphs": {},
        }
    }

    num_results = 0
    if num_paths == 0:
        t_built = time.perf_counter()
        logger.debug("  Post-processing total: %.2fs", t_built - t_post_start)
    else:
        # Extract per-node set_interpretation from the original query graph
        # (not the rewritten one which may have synthetic superclass nodes).
        node_set_interp = {
            qn_id: qn.get("set_interpretation", "BATCH")
            for qn_id, qn in original_query_graph["nodes"].items()
        }

        with prof.stage("build_response"):
            num_results = _build_response(
                graph,
                response,
                path_data,
                query_graph,
                num_paths,
                t_post_start,
                gc_monitor,
                node_set_interp=node_set_interp,
                original_query_graph=original_query_graph,
                logger=logger,
                deadline=deadline,
                attributes_as_json=attributes_as_json,
                results_as_json=results_as_json,
                kg_edges_as_json=kg_edges_as_json,
            )

    if exclude_results:
        # The knowledge graph is filled while the results are built, so they
        # are built all the same and only left out of the response.
        response["message"]["results"] = []

    # GC summary is printed after GC is re-enabled in the caller's finally block.
    # The monitor is still accumulating events until stop() is called there.
    gc_summary = gc_monitor.summary()
    if gc_summary and gc_summary["total_time"] > 0.1:
        logger.debug(
            "  [GC Summary] %s collections, %.2fs total, %s objects collected",
            gc_summary["total_collections"],
            gc_summary["total_time"],
            gc_summary["total_collected"],
        )

    t_stop = time.perf_counter()
    prof.add_metric("total_ms", (t_stop - t_start) * 1000.0)
    if gc_summary:
        prof.add_metric("gc", gc_summary)
    logger.info(f"Returning {num_results} results in {t_stop - t_start} seconds.")
    return response


#: Build single-path results directly in _build_response (see there).  Only
#: tests turn it off, to compare against the general per-group loop.
_SINGLE_PATH_FAST = True

#: With ``results_as_json``, also write results built from several paths as
#: JSON where they need none of the per-result loop's special cases (see
#: ``_single_path_json``).  A switch for tests and A/B runs.
_MULTI_PATH_JSON = True

#: With ``results_as_json``, also write results that bind an inferred edge
#: -- a subclass match that is not an identity -- as JSON (see
#: ``_single_path_json``).  A switch for tests and A/B runs.
_INFERRED_JSON = True

#: With ``results_as_json``, the most consecutive single-path results that
#: share one ``bytes`` entry of the results list.
_RESULTS_BLOCK = 4096

#: How many results to build between wall-clock checks in _build_response.
_DEADLINE_CHECK_INTERVAL = 4096


def _append_edge_binding(binding: dict, bound: set, edge_kg_id: str) -> None:
    """Add ``edge_kg_id`` to a QEdge's EdgeBinding unless already present.

    A TRAPI 2.0 EdgeBinding lists every knowledge-graph edge bound to one
    QEdge in its ``ids`` array, and must never reference the same edge twice.
    Deduping on append keeps that invariant regardless of how the edge id was
    derived (real edge, composite inferred edge, or uuid fallback).

    Args:
        binding: The EdgeBinding for one QEdge (mutated in place).
        bound: The ids already in ``binding["ids"]``, kept alongside it so the
            membership test does not scan the list (mutated in place).
        edge_kg_id: The knowledge-graph edge id to bind.

    >>> binding, bound = {"ids": []}, set()
    >>> for edge_id in ["e1", "e2", "e1"]:
    ...     _append_edge_binding(binding, bound, edge_id)
    >>> binding
    {'ids': ['e1', 'e2']}
    """
    if edge_kg_id not in bound:
        bound.add(edge_kg_id)
        binding["ids"].append(edge_kg_id)


def _group_rows(keys: np.ndarray) -> list[np.ndarray]:
    """Group the row indices of *keys* by identical rows.

    Groups come in order of each group's first row, and each group's row
    indices ascend -- the order a dict keyed on the row, filled row by row,
    would give.  A key with no columns puts every row in one group.

    >>> keys = np.array([[5, 1], [2, 2], [5, 1], [2, 3], [2, 2]])
    >>> [g.tolist() for g in _group_rows(keys)]
    [[0, 2], [1, 4], [3]]
    >>> [g.tolist() for g in _group_rows(np.empty((3, 0), dtype=np.int32))]
    [[0, 1, 2]]
    """
    rows, starts, _sizes = _group_layout(keys)
    groups: list[np.ndarray] = np.split(rows, starts[1:])
    return groups


def _group_layout(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group the row indices of *keys* as :func:`_group_rows` does, without
    splitting them into an array per group.

    Returns ``(rows, starts, sizes)``: group *g*'s rows are
    ``rows[starts[g]:starts[g] + sizes[g]]``, ascending, and groups come in
    order of their first row.

    >>> keys = np.array([[5, 1], [2, 2], [5, 1], [2, 3], [2, 2]])
    >>> rows, starts, sizes = _group_layout(keys)
    >>> [rows[s : s + n].tolist() for s, n in zip(starts, sizes)]
    [[0, 2], [1, 4], [3]]
    """
    if keys.shape[1] == 0:
        return (
            np.arange(len(keys)),
            np.zeros(1, dtype=np.int64),
            np.array([len(keys)], dtype=np.int64),
        )
    _, first_rows, group_of_row = np.unique(
        _fold_keys([keys[:, j] for j in range(keys.shape[1])]),
        return_index=True,
        return_inverse=True,
    )
    group_of_row = group_of_row.reshape(-1)
    rank = np.empty(len(first_rows), dtype=np.int64)
    rank[np.argsort(first_rows)] = np.arange(len(first_rows))
    group_of_row = rank[group_of_row]
    rows = np.argsort(group_of_row, kind="stable")
    sizes = np.bincount(group_of_row, minlength=len(first_rows))
    starts = np.zeros(len(sizes), dtype=np.int64)
    starts[1:] = np.cumsum(sizes)[:-1]
    return rows, starts, sizes


#: Single-path results joined into one bytes object at a time by
#: ``_single_path_json`` (then sliced into results-list entries).
_JSON_CHUNK = 65_536


def _content_key_ids(graph, fwd_eidx: np.ndarray, lightweight: bool) -> np.ndarray:
    """Each edge's dedup content key (see ``_edge_content_key``) as a small
    integer, equal for equal keys.

    The key depends only on the edge's interned qualifier and source lists,
    so it is worked out once per distinct pair, and remembered on the graph
    across queries (the pools never change).  In a dehydrated response only
    the qualifiers count, as in the general loop.
    """
    cache = getattr(graph, "_content_key_ids", None)
    if cache is None:
        # pair -> (full key id, qualifiers-only key id), and key -> id
        cache = graph._content_key_ids = ({}, {})
    by_pair: dict[int, tuple[int, int]] = cache[0]
    key_ids: dict[tuple, int] = cache[1]
    quals, sources = graph.edge_properties.pool_index_arrays(fwd_eidx)
    pairs, first, inverse = np.unique(
        (quals << 32) | sources, return_index=True, return_inverse=True
    )
    which = 1 if lightweight else 0
    ids = np.empty(len(pairs), dtype=np.int64)
    for i, (pair, rep) in enumerate(zip(pairs.tolist(), fwd_eidx[first].tolist())):
        known = by_pair.get(pair)
        if known is None:
            key = _edge_content_key(graph, rep)
            known = by_pair[pair] = (
                key_ids.setdefault(key, len(key_ids)),
                key_ids.setdefault((key[0], ()), len(key_ids)),
            )
        ids[i] = known[which]
    content: np.ndarray = ids[inverse.reshape(-1)]
    return content


def _single_path_json(
    graph,
    layout: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    pa_nodes: np.ndarray,
    pa_preds: np.ndarray,
    pa_via_inv: np.ndarray,
    pa_fwd_eidx: np.ndarray,
    node_cols: list[tuple[int, str, int]],
    plain_edge_cols: list,
    subclass_col_ends: list,
    attached_cols: Optional[list],
    chain_depth: int = 1,
    edges_as_json: bool = False,
    node_id_cache,
    node_cache,
    idx_to_predicate,
    query_edges: np.ndarray,
    edge_detail_map: dict,
    edge_urls_map: dict,
    edge_templates: dict,
    minimal_edges: dict,
    lightweight: bool,
    block: int,
    deadline,
) -> Optional[dict]:
    """Write a query's results as JSON, all at once.

    The array counterpart of _build_response's per-result loop, for the
    results whose edges all have IDs.  Such a result binds each qnode to its
    node on the result's first path -- a subclass-expanded qnode to its
    superclass -- and each plain qedge to the distinct edges its paths go
    through: one for a single-path result; for a multi-path one,
    deduplicated as the loop does, on (stored subject, predicate, stored
    object, qualifiers, sources), first appearance by path then kept.

    Where an end of such an edge is a subclass of the node the query pinned
    (*attached_cols*; the subclass match on its path is not an identity),
    the result binds an inferred edge instead, exactly as the loop builds
    it: the edge restated between the superclasses, with a support graph of
    the edge and the ``subclass_of`` edges it was inferred through.  The
    inferred edge, its support graph and the ``subclass_of`` edges are
    built once per distinct combination, whatever number of results bind it.

    A result's JSON is a template fixed by the query graph with those IDs
    filled in, so the IDs are encoded once each, looked up a column at a
    time, and whole chunks of results are joined in one call, then sliced
    into entries of at most *block* results, cut wherever a result the loop
    builds comes in between.

    Edge IDs come from ``graph.edge_id_store`` already encoded as JSON.

    Args:
        node_cols: ``(column, qnode, bound column)`` per bound qnode: its
            own node column, and the column of the node it is bound to (its
            superclass's, or its own).
        attached_cols: Per plain edge column, its subject end then its
            object end: ``(subclass edge column, superclass node column)``
            where that qnode was subclass-expanded, else None.  None for
            the whole argument leaves results with an inferred edge to the
            loop.

    Returns None if the query's edges (*query_edges*) do not all have distinct
    IDs (an edge would then not own its KG entry, and which edge the entry
    holds would depend on the order results are built in), else a dict with:

        dict_groups: the groups left to the loop, by group index
        cuts: for each of those, how many fast results come before it
        entries: ``(end, bytes)`` per results-list entry, ``end`` being the
            fast-result index it runs to
        num_fast: how many results were written
        nodes, edges, aux: the KG nodes, KG edges and auxiliary graphs to
            file, each as ``(keys, values, group, position)``, one per key,
            at its first appearance within the fast results
    """
    store = graph.edge_id_store
    if store is not None and not store.unique:
        # The build found IDs shared between edges; see if this query has any.
        spans = [span for span in store.get_json_batch(query_edges) if span]
        if len(set(spans)) != len(spans):
            return None
    rows, starts, sizes = layout
    num_groups = len(sizes)
    first = rows[starts]
    edge_cols = [col for col, _q, _s, _o in plain_edge_cols]
    k, m = len(node_cols), len(edge_cols)
    inferred_json = _INFERRED_JSON and attached_cols is not None

    def without_inferred() -> Optional[dict]:
        """Write the plain results only: the loop builds the inferred ones."""
        return _single_path_json(
            graph,
            layout,
            pa_nodes=pa_nodes,
            pa_preds=pa_preds,
            pa_via_inv=pa_via_inv,
            pa_fwd_eidx=pa_fwd_eidx,
            node_cols=node_cols,
            plain_edge_cols=plain_edge_cols,
            subclass_col_ends=subclass_col_ends,
            attached_cols=None,
            chain_depth=chain_depth,
            edges_as_json=edges_as_json,
            node_id_cache=node_id_cache,
            node_cache=node_cache,
            idx_to_predicate=idx_to_predicate,
            query_edges=query_edges,
            edge_detail_map=edge_detail_map,
            edge_urls_map=edge_urls_map,
            edge_templates=edge_templates,
            minimal_edges=minimal_edges,
            lightweight=lightweight,
            block=block,
            deadline=deadline,
        )

    # The groups written here.  Without inferred edges, only those whose
    # every path's subclass matches are identities; and a multi-path group
    # only where its edges' dedup keys can be read.
    group_of_pos = np.repeat(np.arange(num_groups), sizes)
    fast = np.ones(num_groups, dtype=np.bool_)
    if not inferred_json and len(rows):
        row_ok = np.ones(len(rows), dtype=np.bool_)
        for subj_col, obj_col in subclass_col_ends:
            row_ok &= pa_nodes[rows, subj_col] == pa_nodes[rows, obj_col]
        fast = np.logical_and.reduceat(row_ok, starts)
    if not (_MULTI_PATH_JSON and hasattr(graph.edge_properties, "pool_index_arrays")):
        fast &= sizes == 1

    # The subclass edge columns an inferred edge reads.  A subclass match
    # is a real edge, wanting an ID, unless it is an identity (-1).
    attached_edge_cols: list = []
    if inferred_json:
        attached_edge_cols = sorted(
            {end[0] for ends in attached_cols or [] for end in ends if end}
        )

    # Every path of those groups, in group order then path order.
    sel = fast[group_of_pos]
    occ_rows = rows[sel]
    occ_group = group_of_pos[sel]
    id_cols = edge_cols + attached_edge_cols
    if id_cols and len(occ_rows):
        eidx = pa_fwd_eidx[np.ix_(occ_rows, id_cols)]
        u_all, inv_all = np.unique(eidx.reshape(-1), return_inverse=True)
        has_id = np.zeros(len(u_all), dtype=np.bool_)
        real = u_all >= 0
        if store is not None:
            has_id[real] = store.lengths(u_all[real]) > 0
        found = has_id[inv_all.reshape(-1)].reshape(-1, len(id_cols))
        # An identity match stands for no edge at all.
        found[:, m:] |= eidx[:, m:] < 0
        missing = ~found.all(axis=1)
        if missing.any():
            # An edge without an ID is left to the loop, for its stand-in id.
            fast[np.unique(occ_group[missing])] = False
            keep_rows = fast[occ_group]
            occ_rows = occ_rows[keep_rows]
            occ_group = occ_group[keep_rows]
    fast_groups = np.flatnonzero(fast)
    n = len(fast_groups)
    fast_rows = first[fast_groups]
    num_paths = len(occ_rows)
    deadline.check("response building")

    # One entry per (path, plain edge column): the edge, its result, column,
    # path, and its ends as stored.
    enc_edges = np.empty(0, dtype=object)
    len_edges = np.zeros(0, dtype=np.int64)
    edge_ids: list = []
    edge_values: list = []
    edge_keys_json: Optional[np.ndarray] = None
    u_edges = np.zeros(0, dtype=np.int64)
    first_pred_at = first_subj_at = first_obj_at = np.zeros(0, dtype=np.int64)
    aux_ids: list = []
    aux_values: list = []
    aux_groups = np.zeros(0, dtype=np.int64)
    aux_positions = np.zeros(0, dtype=np.int64)
    slot_bytes = np.empty((n, m), dtype=object)
    slot_lengths = np.zeros((n, m), dtype=np.int64)
    edge_groups = np.zeros(0, dtype=np.int64)
    edge_positions = np.zeros(0, dtype=np.int64)
    # The children an inferred edge was expanded from, to file as KG nodes:
    # (node, group, position among the result's edge entries)
    child_nodes: list = []
    if m and num_paths:
        sub = pa_fwd_eidx[np.ix_(occ_rows, edge_cols)].reshape(-1)
        ent_group = np.repeat(occ_group, m)
        ent_col = np.tile(np.arange(m), num_paths)
        ent_path = np.repeat(np.arange(num_paths), m)
        inverse = pa_via_inv[np.ix_(occ_rows, edge_cols)].astype(bool).reshape(-1)
        subj_cols = [s for _c, _q, s, _o in plain_edge_cols]
        obj_cols = [o for _c, _q, _s, o in plain_edge_cols]
        query_subj = pa_nodes[np.ix_(occ_rows, subj_cols)].reshape(-1)
        query_obj = pa_nodes[np.ix_(occ_rows, obj_cols)].reshape(-1)
        stored_subj = np.where(inverse, query_obj, query_subj)
        stored_obj = np.where(inverse, query_subj, query_obj)
        preds = pa_preds[np.ix_(occ_rows, edge_cols)].reshape(-1)

        # Ordered by result, then qedge, then path: each binding's edges in
        # the order the loop meets them.  Entries come by result, path, then
        # qedge, which is that order already when every result has one path.
        multi = sizes[ent_group] > 1
        if multi.any():
            # Paths come group by group, so each entry's place is counted
            # rather than sorted for: after the entries of earlier groups
            # and of its own group's earlier qedges.
            group_first = np.searchsorted(occ_group, occ_group, side="left")
            group_size = sizes[occ_group]
            place = (
                np.repeat(group_first * m, m)
                + ent_col * np.repeat(group_size, m)
                + np.repeat(np.arange(num_paths) - group_first, m)
            )
            order = np.empty(len(ent_group), dtype=np.int64)
            order[place] = np.arange(len(ent_group))
            multi = multi[order]
        else:
            order = np.arange(len(ent_group))
        if multi.any():
            # A multi-path result binds one edge per dedup key per qedge,
            # the first one met.
            cand = order[multi]
            content = _content_key_ids(graph, sub[cand], lightweight)
            first_at = _first_of_each_key(
                [
                    ent_group[cand] * m + ent_col[cand],
                    stored_subj[cand],
                    stored_obj[cand],
                    preds[cand],
                    content,
                ]
            )
            dropped = np.ones(len(cand), dtype=np.bool_)
            dropped[first_at] = False
            keep = np.ones(len(order), dtype=np.bool_)
            keep[np.flatnonzero(multi)[dropped]] = False
            order = order[keep]
        ent = order
        ent_g = ent_group[ent]
        num_entries = len(ent)

        # Where each entry comes among its result's entries (qedge, then
        # binding order, as the loop files them).
        group_start = np.searchsorted(ent_g, ent_g, side="left")
        ent_position = np.arange(num_entries) - group_start

        # Each entry's subclass edges at either end (subject, object): the
        # chain from the child on the entry's own path up to its superclass
        # (see _subclass_chains), a child having one subclass match per
        # superclass.  And the ends of the edge inferred from it: an end
        # that was expanded becomes its superclass, child or not.
        hops = max(chain_depth, 1)
        sc_chain = np.full((num_entries, 2, hops), -1, dtype=np.int64)
        sc_child = np.zeros((num_entries, 2), dtype=np.int64)
        sc_pred = np.zeros((num_entries, 2), dtype=np.int64)
        ent_subj = stored_subj[ent]
        ent_obj = stored_obj[ent]
        inferred_subj = ent_subj.copy()
        inferred_obj = ent_obj.copy()
        if inferred_json:
            ent_row = occ_rows[ent_path[ent]]
            ent_inverse = inverse[ent]
            ent_j = ent_col[ent]
            for j, ends in enumerate(attached_cols or []):
                at = np.flatnonzero(ent_j == j)
                if not len(at):
                    continue
                at_rows = ent_row[at]
                child_cols = (subj_cols[j], obj_cols[j])
                for end, attached in enumerate(ends):
                    if attached is None:
                        continue
                    sc_col, parent_col = attached
                    child = pa_nodes[at_rows, child_cols[end]]
                    parent = pa_nodes[at_rows, parent_col]
                    expanded = np.flatnonzero(child != parent)
                    sc_chain[at[expanded], end] = _subclass_chains(
                        graph,
                        child[expanded],
                        parent[expanded],
                        pa_fwd_eidx[at_rows[expanded], sc_col],
                        hops,
                    )
                    sc_child[at, end] = child
                    sc_pred[at, end] = pa_preds[at_rows, sc_col]
                    # The query's subject end is the stored subject unless
                    # the edge was matched through its inverse.
                    is_stored_subj = ent_inverse[at] == (end == 1)
                    inferred_subj[at[is_stored_subj]] = parent[is_stored_subj]
                    inferred_obj[at[~is_stored_subj]] = parent[~is_stored_subj]
        has_sc = sc_chain >= 0
        composite_at = np.flatnonzero(has_sc[:, :, 0].any(axis=1))
        further = sc_chain[:, :, 1:]
        further = further[further >= 0]
        if len(further) and (store is None or (store.lengths(further) == 0).any()):
            # A chain edge without an ID: the loop gives it its stand-in.
            return without_inferred()

        # Every real edge the results file, in filing order: each entry's
        # own edge, then its subclass edges (subject end, object end; each
        # chain from the child up), with the place it takes among its
        # result's KG edges.  The inferred edge comes after them.  A
        # subclass edge files the nodes at its ends too.
        places = 2 * hops + 2
        app_edge = [sub[ent]]
        app_group = [ent_g]
        app_position = [ent_position * places]
        app_pred = [preds[ent]]
        app_subj = [ent_subj]
        app_obj = [ent_obj]
        for end in range(2):
            for hop in range(hops):
                at = np.flatnonzero(has_sc[:, end, hop])
                if not len(at):
                    continue
                edge_at = sc_chain[at, end, hop]
                source = (
                    sc_child[at, end]
                    if hop == 0
                    else graph.fwd_targets[sc_chain[at, end, hop - 1]]
                )
                target = graph.fwd_targets[edge_at]
                place = end * hops + hop
                app_edge.append(edge_at)
                app_group.append(ent_g[at])
                app_position.append(ent_position[at] * places + 1 + place)
                app_pred.append(sc_pred[at, end])
                app_subj.append(np.asarray(source, dtype=np.int64))
                app_obj.append(np.asarray(target, dtype=np.int64))
                for which, node in enumerate((source, target)):
                    child_nodes.append(
                        (
                            np.asarray(node, dtype=np.int64),
                            ent_g[at],
                            (ent_position[at] * 2 * hops + place) * 2 + which,
                        )
                    )
        all_edge = np.concatenate(app_edge)
        all_group = np.concatenate(app_group)
        all_position = np.concatenate(app_position)
        if len(app_edge) > 1:
            filing = _merge_order(all_group, all_position)
        else:
            filing = np.arange(num_entries)

        # Each distinct edge's ID, and its KG entry built once, from its
        # first appearance.
        u_edges, e_first, e_inv = np.unique(
            all_edge[filing], return_index=True, return_inverse=True
        )
        edge_of = np.empty(len(filing), dtype=np.int64)
        edge_of[filing] = e_inv.reshape(-1)
        len_edges = store.lengths(u_edges) if store is not None else len_edges
        if store is not None and len(u_edges):
            spans = store.get_json_batch(u_edges)
            enc_edges = np.empty(len(spans), dtype=object)
            enc_edges[:] = spans
            if not edges_as_json:
                edge_ids = store.decode(spans)
            del spans
        at = filing[e_first]
        first_pred_at = np.concatenate(app_pred)[at]
        first_subj_at = np.concatenate(app_subj)[at]
        first_obj_at = np.concatenate(app_obj)[at]
        if not edges_as_json:
            edge_values = _kg_edge_dicts(
                graph,
                u_edges,
                first_pred_at.tolist(),
                first_subj_at.tolist(),
                first_obj_at.tolist(),
                idx_to_predicate=idx_to_predicate,
                node_id_cache=node_id_cache,
                edge_detail_map=edge_detail_map,
                edge_urls_map=edge_urls_map,
                cache=minimal_edges if lightweight else edge_templates,
                lightweight=lightweight,
            )
        edge_groups = all_group[at]
        edge_positions = all_position[at]
        deadline.check("response building")

        # What each entry binds: its edge, or the edge inferred from it.
        base_of = edge_of[:num_entries]
        ent_bytes = enc_edges[base_of]
        ent_lengths = len_edges[base_of]
        if len(composite_at):
            # An inferred edge is one per distinct (edge, subclass edges).
            sc_of = np.full((num_entries, 2 * hops), -1, dtype=np.int64)
            taken = num_entries
            for end in range(2):
                for hop in range(hops):
                    here = has_sc[:, end, hop]
                    count = int(here.sum())
                    sc_of[here, end * hops + hop] = edge_of[taken : taken + count]
                    taken += count
            # The support graph lists the subclass edges there are, in end
            # order then chain order, so that is what tells inferred edges
            # apart: the edges alone, whichever end each is at.
            sc_of = sc_of[composite_at]
            sc_of = np.take_along_axis(
                sc_of, np.argsort(sc_of < 0, axis=1, kind="stable"), axis=1
            )
            key = _fold_keys(
                [base_of[composite_at]] + [sc_of[:, i] for i in range(2 * hops)]
            )
            _, c_first, c_inv = np.unique(key, return_index=True, return_inverse=True)
            c_at = composite_at[c_first]
            parts = zip(
                base_of[c_at].tolist(),
                sc_of[c_first].tolist(),
                inferred_subj[c_at].tolist(),
                inferred_obj[c_at].tolist(),
            )
            composite_ids: list = []
            composite_json: list = []
            if edges_as_json:
                # The ids of the edges that support an inferred one, read
                # back from their JSON; and what an inferred edge restates
                # of the edge it is inferred from.
                id_text: dict = {}
                bases = base_of[c_at]
                base_qualifiers = graph.edge_properties.pool_values(
                    "qualifiers", u_edges[bases]
                )
                base_predicates = first_pred_at[bases].tolist()
            for at_c, (base, sc_edges, subj_idx, obj_idx) in enumerate(parts):
                members = [base] + [e for e in sc_edges if e >= 0]
                if edges_as_json:
                    member_ids = []
                    for e in members:
                        text = id_text.get(e)
                        if text is None:
                            text = id_text[e] = orjson.loads(enc_edges[e])
                        member_ids.append(text)
                else:
                    member_ids = [edge_ids[e] for e in members]
                composite_id = "_".join(member_ids)
                aux_graph_id = f"aux_{composite_id}"
                composite_ids.append(composite_id)
                # Each ID's JSON without its quotes is its escaped text,
                # and the escaped texts joined are the joined ID's.
                composite_json.append(
                    b'"' + b"_".join([enc_edges[e][1:-1] for e in members]) + b'"'
                )
                aux_ids.append(aux_graph_id)
                aux_values.append({"edges": member_ids})
                if edges_as_json:
                    restated: dict = {
                        "predicate": idx_to_predicate[base_predicates[at_c]]
                    }
                    if base_qualifiers[at_c]:
                        restated["qualifiers"] = base_qualifiers[at_c]
                else:
                    restated = edge_values[base]
                inferred = _inferred_edge(
                    restated,
                    node_id_cache[subj_idx],
                    node_id_cache[obj_idx],
                    aux_graph_id,
                )
                edge_values.append(_to_json(inferred) if edges_as_json else inferred)
            distinct = set(composite_json)
            if len(distinct) != len(composite_json) or not distinct.isdisjoint(
                enc_edges.tolist()
            ):
                # Two inferred edges, or one and a real edge, whose IDs
                # spell the same: which the entry holds depends on the order
                # results are built in, so the loop builds these results.
                return without_inferred()
            if not edges_as_json:
                edge_ids = edge_ids + composite_ids
            aux_groups = ent_g[c_at]
            aux_positions = ent_position[c_at]
            edge_groups = np.concatenate([edge_groups, aux_groups])
            edge_positions = np.concatenate(
                [edge_positions, aux_positions * places + places - 1]
            )
            enc_composite = np.empty(len(composite_json), dtype=object)
            enc_composite[:] = composite_json
            edge_keys_json = np.concatenate([enc_edges, enc_composite])
            c_inv = c_inv.reshape(-1)
            ent_bytes[composite_at] = enc_composite[c_inv]
            ent_lengths[composite_at] = np.fromiter(
                map(len, composite_json), dtype=np.int64, count=len(composite_json)
            )[c_inv]
            deadline.check("response building")

        # Each binding's IDs, as the JSON between its brackets.
        slot = np.searchsorted(fast_groups, ent_g) * m + ent_col[ent]
        run_starts = np.flatnonzero(np.r_[True, slot[1:] != slot[:-1]])
        run_sizes = np.diff(np.r_[run_starts, len(slot)])
        flat_bytes = slot_bytes.reshape(-1)
        flat_lengths = slot_lengths.reshape(-1)
        single = run_sizes == 1
        one = run_starts[single]
        flat_bytes[slot[one]] = ent_bytes[one]
        flat_lengths[slot[one]] = ent_lengths[one]
        several = run_starts[~single]
        if len(several):
            id_list = ent_bytes.tolist()
            runs_joined = [
                b",".join(id_list[start : start + size])
                for start, size in zip(several.tolist(), run_sizes[~single].tolist())
            ]
            joined_runs = np.empty(len(runs_joined), dtype=object)
            joined_runs[:] = runs_joined
            flat_bytes[slot[several]] = joined_runs
            flat_lengths[slot[several]] = np.fromiter(
                map(len, runs_joined), dtype=np.int64, count=len(runs_joined)
            )
            del id_list, runs_joined, joined_runs
        deadline.check("response building")

    # The KG nodes each result files, in filing order: per qnode its node on
    # the first path, then the node it is bound to if that is another (its
    # superclass); then, with its edges, the children they were expanded from.
    filed_cols: list = []
    for col, _q, bound_col in node_cols:
        filed_cols.append(col)
        if bound_col != col:
            filed_cols.append(bound_col)
    width = len(filed_cols)
    filed = pa_nodes[np.ix_(fast_rows, filed_cols)].reshape(-1)
    if child_nodes:
        all_nodes = np.concatenate([filed] + [c[0] for c in child_nodes])
        node_group = np.concatenate(
            [np.repeat(fast_groups, width)] + [c[1] for c in child_nodes]
        )
        node_position = np.concatenate(
            [np.tile(np.arange(width), n)] + [c[2] + width for c in child_nodes]
        )
        filing = _merge_order(node_group, node_position)
        u_nodes, n_first = np.unique(all_nodes[filing], return_index=True)
        n_first = filing[n_first]
        node_groups = node_group[n_first]
        node_positions = node_position[n_first]
    else:
        u_nodes, n_first = np.unique(filed, return_index=True)
        node_groups = (
            fast_groups[n_first // width] if width else np.zeros(0, dtype=np.int64)
        )
        node_positions = n_first % width if width else np.zeros(0, dtype=np.int64)
    node_ids = [node_id_cache[i] for i in u_nodes.tolist()]
    # The node each qnode is bound to, as an index into the distinct nodes
    bound = pa_nodes[np.ix_(fast_rows, [bound_col for _c, _q, bound_col in node_cols])]
    n_inv = np.searchsorted(u_nodes, bound.reshape(-1))

    def encoded(ids: list) -> tuple[np.ndarray, np.ndarray]:
        enc = np.empty(len(ids), dtype=object)
        enc[:] = [orjson.dumps(i) for i in ids]
        return enc, np.fromiter(map(len, enc), dtype=np.int64, count=len(enc))

    enc_nodes, len_nodes = encoded(node_ids)

    edges_json = None
    if edges_as_json:
        # Each real edge's Edge as JSON pieces, then each inferred edge's
        # (already whole), under their ids as JSON.
        real = _kg_edge_json(
            graph,
            u_edges,
            first_pred_at,
            np.searchsorted(u_nodes, first_subj_at),
            np.searchsorted(u_nodes, first_obj_at),
            idx_to_predicate=idx_to_predicate,
            node_json=enc_nodes,
            edge_detail_map=edge_detail_map,
            edge_urls_map=edge_urls_map,
            lightweight=lightweight,
        )
        edge_pieces = np.full(
            (len(u_edges) + len(edge_values), _EDGE_PIECES), b"", dtype=object
        )
        edge_pieces[: len(u_edges)] = real
        edge_pieces[len(u_edges) :, 0] = [b":" + value + b"," for value in edge_values]
        edges_json = (
            edge_keys_json if edge_keys_json is not None else enc_edges,
            edge_pieces,
            edge_groups,
            edge_positions,
        )
        del real
        deadline.check("response building")

    # The template's literal pieces, around k node IDs then m edge bindings'
    # IDs; a NUL never appears in orjson output, so it marks the gaps.  Each
    # result ends with a comma, dropped from the last one of each entry.
    def binding(key: str) -> bytes:
        encoded: bytes = orjson.dumps(key)
        return encoded + b':{"ids":[\x00]}'

    template = (
        b'{"node_bindings":{' + b",".join(binding(q) for _c, q, _b in node_cols) + b"}"
    )
    if m:
        template += (
            b',"analyses":[{"resource_id":'
            + orjson.dumps(settings.infores)
            + b',"edge_bindings":{'
            + b",".join(binding(q) for _c, q, _s, _o in plain_edge_cols)
            + b"}}]"
        )
    literals = (template + b"},").split(b"\x00")

    lengths = np.full(n, sum(map(len, literals)), dtype=np.int64)
    if k:
        lengths += len_nodes[n_inv].reshape(n, k).sum(axis=1)
    if m:
        lengths += slot_lengths.sum(axis=1)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])

    # Entries end at every block boundary and wherever a loop-built result
    # comes in between; chunks end on block boundaries too.
    dict_groups = np.setdiff1d(np.arange(num_groups), fast_groups, assume_unique=True)
    cuts = np.searchsorted(fast_groups, dict_groups)
    step = max(block, 1)
    bounds = np.union1d(cuts, np.append(np.arange(0, n, step), n)).tolist()
    chunk = max(_JSON_CHUNK // step, 1) * step

    entries: list[tuple[int, bytes]] = []
    bi = 0
    for c0 in range(0, n, chunk):
        c1 = min(c0 + chunk, n)
        pieces = np.empty((c1 - c0, len(literals) + k + m), dtype=object)
        for j, literal in enumerate(literals):
            pieces[:, 2 * j] = literal
        for j in range(k):
            pieces[:, 2 * j + 1] = enc_nodes[n_inv[c0 * k + j : c1 * k : k]]
        for j in range(m):
            pieces[:, 2 * (k + j) + 1] = slot_bytes[c0:c1, j]
        joined = b"".join(pieces.reshape(-1).tolist())
        base = offsets[c0]
        while bi + 1 < len(bounds) and bounds[bi + 1] <= c1:
            a, b = bounds[bi], bounds[bi + 1]
            if b > a:
                entries.append((b, joined[offsets[a] - base : offsets[b] - base - 1]))
            bi += 1
        del pieces, joined
        deadline.check("response building")

    return {
        "dict_groups": dict_groups,
        "cuts": cuts,
        "entries": entries,
        "num_fast": n,
        "nodes": (
            node_ids,
            [node_cache[i] for i in u_nodes.tolist()],
            node_groups,
            node_positions,
        ),
        "edges": (edge_ids, edge_values, edge_groups, edge_positions),
        # With edges_as_json, in place of "edges": ids as JSON, Edges as
        # rows of JSON pieces (see _kg_edges_blob).
        "edges_json": edges_json,
        "aux": (aux_ids, aux_values, aux_groups, aux_positions),
    }


def _inferred_edge(edge: dict, subject: str, obj: str, aux_graph_id: str) -> dict:
    """The Edge inferred from *edge* through subclass expansion.

    It restates the edge, its qualifiers included, between *subject* and
    *obj* -- the edge's own ends with each expanded child swapped for its
    superclass, the way the edge is stored -- and is supported by the
    auxiliary graph *aux_graph_id*.
    """
    inferred_edge = {
        "subject": subject,
        "predicate": edge["predicate"],
        "object": obj,
        # TRAPI 2.0 Edge properties, not attributes
        "knowledge_level": "logical_entailment",
        "agent_type": "automated_agent",
        "attributes": [
            {
                "attribute_type_id": "biolink:support_graphs",
                "value": [aux_graph_id],
            },
        ],
        "sources": [
            {
                "resource_id": settings.infores,
                "resource_role": "aggregator_knowledge_source",
                "upstream_resource_ids": [settings.subclass_inference_infores],
            },
            {
                "resource_id": settings.subclass_inference_infores,
                "resource_role": "primary_knowledge_source",
                # No upstream_resource_ids: a primary knowledge source has
                # nothing upstream, and 2.0 gives the property a minItems
                # of 1.
            },
        ],
    }
    if "qualifiers" in edge:
        inferred_edge["qualifiers"] = edge["qualifiers"]
    return inferred_edge


def _fold_keys(columns: list) -> np.ndarray:
    """One int64 per row of *columns* (integer arrays, read side by side as
    rows), equal exactly where the rows are.

    Sorting or grouping by it is a sort of integers, where
    ``np.unique(axis=0)`` compares rows as bytes.  The columns are folded in
    one at a time; the values so far are renumbered only when the next
    column would otherwise carry the product past int64.

    >>> _fold_keys([np.array([7, 7, 2]), np.array([1, 1, 5])]).tolist()
    [43, 43, 17]
    >>> big = np.array([2**40, 5, 2**40])
    >>> keys = _fold_keys([big, big, big]).tolist()
    >>> keys[0] == keys[2] != keys[1]
    True
    """
    key = np.zeros(len(columns[0]), dtype=np.int64)
    room = 1  # the key is within [0, room)
    for column in columns:
        column = column.astype(np.int64, copy=False)
        low = int(column.min(initial=0))
        span = int(column.max(initial=0)) - low + 1
        if room * span >= 2**62:
            distinct, key = np.unique(key, return_inverse=True)
            key = key.reshape(-1)
            room = max(len(distinct), 1)
        key = key * span + (column - low)
        room *= span
    return key


def _first_of_each_key(columns: list) -> np.ndarray:
    """Where each distinct row of *columns* (integer arrays, read side by
    side as rows) first appears, ascending.

    The columns are folded into one integer a column at a time, renumbering
    the distinct values so far so that the product never outgrows int64:
    sorts of integers, where ``np.unique(axis=0)`` compares rows as bytes.

    >>> _first_of_each_key(
    ...     [np.array([7, 7, 2, 7, 2]), np.array([1, 1, 5, 3, 5])]
    ... ).tolist()
    [0, 2, 3]
    """
    key = _fold_keys(columns)
    _, first_at = np.unique(key, return_index=True)
    first: np.ndarray = np.sort(first_at)
    return first


def _merge_order(major: np.ndarray, minor: np.ndarray) -> np.ndarray:
    """The order sorting by (*major*, *minor*), both non-negative.

    One stable sort of a combined key, which is a merge when the input is a
    few sorted runs laid end to end -- as filing entries are, a run per kind.

    >>> _merge_order(np.array([0, 2, 0, 1]), np.array([4, 0, 1, 9])).tolist()
    [2, 0, 3, 1]
    """
    span = int(minor.max(initial=0)) + 1
    order: np.ndarray = np.argsort(major.astype(np.int64) * span + minor, kind="stable")
    return order


def _file_in_first_seen_order(
    target: dict,
    fast: tuple,
    loop: dict,
    loop_groups: np.ndarray,
) -> None:
    """File KG entries in the order the result loop alone would have.

    *fast* holds the entries of the results written as JSON (keys, values,
    group, position within the result), *loop* the entries the loop filed in
    its own order, *loop_groups* the group each of those was first filed in.
    Each key goes in once, at its first appearance across both.
    """
    keys, values, groups, positions = fast
    if not loop and not target:
        # Nothing of the loop's to interleave, and each key is listed once.
        order = _merge_order(groups, positions).tolist()
        target.update(zip([keys[i] for i in order], [values[i] for i in order]))
        return
    loop_keys = list(loop)
    all_keys = list(keys) + loop_keys
    all_values = list(values) + list(loop.values())
    order = np.lexsort(
        (
            np.concatenate([positions, np.arange(len(loop_keys))]),
            np.concatenate([groups, loop_groups]),
        )
    )
    for i in order.tolist():
        key = all_keys[i]
        if key not in target:
            target[key] = all_values[i]


#: Rows converted to Python lists per block in ``_build_response``.
_ROWS_BLOCK = 65_536


def _iter_group_rows(arrays: list, groups: list, block: int = _ROWS_BLOCK):
    """Yield each group's rows of every array in *arrays*, as Python lists.

    Groups are converted a block of about *block* rows at a time: one
    fancy-index and ``tolist()`` per array per block rather than per group,
    which on a result set of millions of small groups is millions of NumPy
    calls saved, while the Python lists held at once stay bounded.

    Yields:
        One tuple per group, in group order, of that group's rows from each
        array (a list of row lists per array).

    >>> a = np.arange(10).reshape(5, 2)
    >>> b = a * 10
    >>> groups = [np.array([3]), np.array([0, 4]), np.array([1])]
    >>> for rows_a, rows_b in _iter_group_rows([a, b], groups, block=2):
    ...     print(rows_a, rows_b)
    [[6, 7]] [[60, 70]]
    [[0, 1], [8, 9]] [[0, 10], [80, 90]]
    [[2, 3]] [[20, 30]]
    """
    start = 0
    while start < len(groups):
        # Take whole groups up to the block size (always at least one).
        end, count = start, 0
        while end < len(groups) and (count == 0 or count + len(groups[end]) <= block):
            count += len(groups[end])
            end += 1
        rows = np.concatenate(groups[start:end])
        block_lists = [array[rows].tolist() for array in arrays]
        offset = 0
        for group in groups[start:end]:
            size = len(group)
            yield tuple(lists[offset : offset + size] for lists in block_lists)
            offset += size
        start = end


#: Detail to merge into an edge whose attributes are set separately.
_NO_DETAIL: dict = {}


def _full_edge(
    graph,
    fwd_eidx: int,
    predicate: str,
    subj_id: str,
    obj_id: str,
    detail: Union[dict, bytes],
    record_urls: Optional[bytes] = None,
) -> InFlightEdge:
    """A real edge's knowledge-graph Edge for a full response, pruned for 2.0.

    Args:
        fwd_eidx: The edge's forward-CSR position.
        predicate, subj_id, obj_id: The edge as stored (not query-aligned).
        detail: The edge's prefetched cold-path detail: ``{"attributes":
            [...]}``, its attributes' stored JSON (``attributes_as_json``),
            or ``{}`` if it has none.
        record_urls: The edge's prefetched ``source_record_urls`` as stored
            (JSON ``[[position, urls], ...]``), or None if it has none.
    """
    edge_props: InFlightEdge
    if type(detail) is bytes:
        edge_props = graph.get_edge_properties_by_index(
            fwd_eidx, attribute_detail=_NO_DETAIL
        )
        # Where merging the parsed detail would have put it, so the key
        # order of the served Edge is the same either way.
        edge_props["attributes"] = detail
    else:
        edge_props = graph.get_edge_properties_by_index(
            fwd_eidx, attribute_detail=detail
        )
    if record_urls is not None:
        edge_props["sources"] = with_source_record_urls(
            edge_props["sources"], orjson.loads(record_urls)
        )
    edge_props["predicate"] = predicate
    edge_props["subject"] = subj_id
    edge_props["object"] = obj_id
    # knowledge_level and agent_type are required on every TRAPI 2.0 Edge
    (
        edge_props["knowledge_level"],
        edge_props["agent_type"],
    ) = graph.edge_properties.get_kl_at(fwd_eidx)
    prune_edge(edge_props)
    return edge_props


def _minimal_edge(
    graph, fwd_eidx: int, predicate: str, subj_id: str, obj_id: str
) -> InFlightEdge:
    """A dehydrated edge, or the Edge for a synthetic edge (``fwd_eidx < 0``).

    knowledge_level and agent_type are required on every TRAPI 2.0 Edge and
    come from the in-memory dedup store, so even a dehydrated edge carries
    them.  So do its qualifiers, when it has any: they are part of what the
    edge says (``affects`` the activity of, increased), they come from the
    same store, and they tell apart parallel edges that rehydration would
    otherwise confuse.  A dehydrated edge otherwise carries the smallest
    useful shape: no cold-path attributes, and no sources either, even though
    TRAPI 2.0 requires them and they are cheap to read.  Sources are the
    largest thing left on an edge once attributes are gone (~200 bytes each),
    and that mode exists to keep the payload minimal -- so a dehydrated
    response is knowingly not schema-valid.  See InFlightEdge for the
    contract.

    Needs no pruning: none of its properties is one TRAPI 2.0 forbids empty,
    and an edge without qualifiers has none rather than an empty list.
    """
    if fwd_eidx >= 0:
        knowledge_level, agent_type = graph.edge_properties.get_kl_at(fwd_eidx)
    else:
        knowledge_level = agent_type = NOT_PROVIDED
    edge: InFlightEdge = {
        "predicate": predicate,
        "subject": subj_id,
        "object": obj_id,
        "knowledge_level": knowledge_level,
        "agent_type": agent_type,
    }
    if fwd_eidx >= 0:
        qualifiers = graph.edge_properties.get_qualifiers(fwd_eidx)
        if qualifiers:
            edge["qualifiers"] = qualifiers
    return edge


def _full_edges(
    graph,
    fwd_eidx: np.ndarray,
    predicates: list,
    subj_ids: list,
    obj_ids: list,
    detail_map: dict,
    urls_map: dict,
) -> list:
    """:func:`_full_edge` for many edges at once, reading their interned
    properties in one go rather than edge by edge.

    Args:
        fwd_eidx: The edges' forward-CSR positions.
        predicates, subj_ids, obj_ids: Each edge as stored, parallel to them.
        detail_map, urls_map: The prefetched cold-path detail and
            ``source_record_urls`` of those that have any, by position.
    """
    store = graph.edge_properties
    # prune_edge has nothing to do for an edge with qualifiers while they
    # are all it looks at.
    prune_all = EMPTY_FORBIDDEN_EDGE_PROPERTIES != ("qualifiers",)
    edges = []
    for (
        position,
        predicate,
        subj_id,
        obj_id,
        sources,
        qualifiers,
        (knowledge_level, agent_type),
    ) in zip(
        fwd_eidx.tolist(),
        predicates,
        subj_ids,
        obj_ids,
        store.pool_values("sources", fwd_eidx),
        store.pool_values("qualifiers", fwd_eidx),
        store.pool_values("kl_at", fwd_eidx),
    ):
        # Key order as get_edge_properties_by_index leaves it.
        edge: dict = {
            "sources": sources,
            "qualifiers": qualifiers,
            "knowledge_level": knowledge_level,
            "agent_type": agent_type,
            "predicate": predicate,
        }
        detail = detail_map.get(position)
        if detail is not None:
            if type(detail) is bytes:
                edge["attributes"] = detail
            else:
                edge.update(detail)
                edge["predicate"] = predicate
                edge["knowledge_level"] = knowledge_level
                edge["agent_type"] = agent_type
        record_urls = urls_map.get(position)
        if record_urls is not None:
            edge["sources"] = with_source_record_urls(
                edge["sources"], orjson.loads(record_urls)
            )
        edge["subject"] = subj_id
        edge["object"] = obj_id
        if prune_all or not qualifiers:
            prune_edge(cast(InFlightEdge, edge))
        edges.append(edge)
    return edges


def _kg_edge_dicts(
    graph,
    fwd_eidx: np.ndarray,
    preds: list,
    subj_idxes: list,
    obj_idxes: list,
    *,
    idx_to_predicate,
    node_id_cache,
    edge_detail_map: dict,
    edge_urls_map: dict,
    cache: dict,
    lightweight: bool,
) -> list:
    """The knowledge-graph Edge dict of each edge, as stored (*preds* the
    query's predicate indices, *subj_idxes* and *obj_idxes* node indices).

    *cache* is the response's edge dicts by position (``minimal_edges`` or
    ``edge_templates``): edges already in it are reused, the others added.
    """
    if not cache:
        # Nothing built yet to reuse: all the edges at once.
        stored = (
            [idx_to_predicate[p] for p in preds],
            [node_id_cache[n] for n in subj_idxes],
            [node_id_cache[n] for n in obj_idxes],
        )
        if lightweight:
            edge_values = _minimal_edges(graph, fwd_eidx, *stored)
        else:
            edge_values = _full_edges(
                graph, fwd_eidx, *stored, edge_detail_map, edge_urls_map
            )
        cache.update(zip(fwd_eidx.tolist(), edge_values))
        return edge_values
    edge_values = []
    for i, position in enumerate(fwd_eidx.tolist()):
        edge = cache.get(position)
        if edge is None:
            predicate = idx_to_predicate[preds[i]]
            subj_id = node_id_cache[subj_idxes[i]]
            obj_id = node_id_cache[obj_idxes[i]]
            if lightweight:
                edge = _minimal_edge(graph, position, predicate, subj_id, obj_id)
            else:
                edge = _full_edge(
                    graph,
                    position,
                    predicate,
                    subj_id,
                    obj_id,
                    edge_detail_map.get(position, {}),
                    edge_urls_map.get(position),
                )
            cache[position] = edge
        edge_values.append(edge)
    return edge_values


def _strip_markers(marked_edges: list) -> None:
    """Take the loop's internal markers off its Edge dicts, and forget them."""
    for edge in marked_edges:
        edge.pop("_edge_id", None)
        edge.pop("_query_subject", None)
        edge.pop("_query_object", None)
        edge.pop("_matched_inverse", None)
    marked_edges.clear()


def _json_default(obj: Any) -> Any:
    """``orjson.dumps`` fallback for what an Edge dict may carry: its
    attributes as stored JSON, and sets."""
    if type(obj) is bytes:
        return orjson.Fragment(obj)
    if isinstance(obj, (set, frozenset)):
        return list(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def _to_json(value: Any) -> bytes:
    """*value* as the server serializes it within a response."""
    encoded: bytes = orjson.dumps(
        value, default=_json_default, option=orjson.OPT_SERIALIZE_NUMPY
    )
    return encoded


#: The JSON pieces to an edge in ``_kg_edge_json``'s rows.
_EDGE_PIECES = 5


def _kg_edge_json(
    graph,
    fwd_eidx: np.ndarray,
    predicates: np.ndarray,
    subj_at: np.ndarray,
    obj_at: np.ndarray,
    *,
    idx_to_predicate,
    node_json: np.ndarray,
    edge_detail_map: dict,
    edge_urls_map: dict,
    lightweight: bool,
) -> np.ndarray:
    """Each edge's knowledge-graph Edge as JSON, in pieces.

    What :func:`_full_edges` (:func:`_minimal_edges` if *lightweight*) would
    build and orjson make of it, without building it.  An edge's sources,
    qualifiers and knowledge_level/agent_type are interned and predicates
    are few, so the JSON of all of those together is put together once per
    distinct combination and shared by every edge that has it; each end is
    encoded once per node; the attributes are the stored JSON as it is.

    Args:
        fwd_eidx: The edges' forward-CSR positions (none synthetic).
        predicates: Each edge's predicate, as an index into
            *idx_to_predicate*.
        subj_at, obj_at: Each edge's stored subject and object, as indices
            into *node_json*.
        node_json: Node IDs as JSON (an object array of ``bytes``).
        edge_detail_map: The attributes JSON (``bytes``) of the edges that
            have any, by position.
        edge_urls_map: ``source_record_urls`` as stored, likewise.

    Returns:
        An object array of ``bytes``, ``_EDGE_PIECES`` to a row: the row's
        pieces joined are ``:`` then the edge's JSON then ``,`` -- what
        follows the edge's id in the knowledge graph's edges.
    """
    store = graph.edge_properties
    n = len(fwd_eidx)
    pieces = np.empty((n, _EDGE_PIECES), dtype=object)
    if n == 0:
        return pieces

    def shared(parts: list, selectors: list) -> np.ndarray:
        """Per edge, the concatenation of one of each of *parts* (lists of
        ``bytes``), the one its *selectors* entry picks: joined once per
        distinct combination."""
        if len(parts) == 1:
            one = np.empty(len(parts[0]), dtype=object)
            one[:] = parts[0]
            single: np.ndarray = one[selectors[0]]
            return single
        keys = _fold_keys(selectors)
        if int(keys.max()) < 4 * n + 1024:
            # Few possible combinations: a table over them finds the ones
            # there are, and an edge that has each.
            sample = np.full(int(keys.max()) + 1, -1, dtype=np.int64)
            sample[keys] = np.arange(n)
            present = sample >= 0
            sample = sample[present]
            inverse = (np.cumsum(present) - 1)[keys]
        else:
            _, sample, inverse = np.unique(keys, return_index=True, return_inverse=True)
            inverse = inverse.reshape(-1)
        picked = [selector[sample].tolist() for selector in selectors]
        joined = np.empty(len(sample), dtype=object)
        joined[:] = [
            b"".join([part[i] for part, i in zip(parts, combination)])
            for combination in zip(*picked)
        ]
        column: np.ndarray = joined[inverse]
        return column

    quals, qual_of = store.pool_distinct("qualifiers", fwd_eidx)
    # An edge without qualifiers has no such property (see prune_edge).
    quals_json = [b',"qualifiers":' + _to_json(q) if q else b"" for q in quals]
    levels, level_of = store.pool_distinct("kl_at", fwd_eidx)
    levels_json = [
        b',"knowledge_level":' + _to_json(kl) + b',"agent_type":' + _to_json(at)
        for kl, at in levels
    ]
    predicates = np.asarray(predicates, dtype=np.int64)
    predicates_json = [orjson.dumps(predicate) for predicate in idx_to_predicate]
    subject_json = np.empty(len(node_json), dtype=object)
    subject_json[:] = [b',"subject":' + node for node in node_json.tolist()]
    object_json = np.empty(len(node_json), dtype=object)
    if lightweight:
        # As _minimal_edge orders them.
        object_json[:] = [b',"object":' + node for node in node_json.tolist()]
        pieces[:, 0] = shared(
            [[b':{"predicate":' + p for p in predicates_json]], [predicates]
        )
        pieces[:, 1] = subject_json[subj_at]
        pieces[:, 2] = object_json[obj_at]
        pieces[:, 3] = shared(
            [levels_json, [q + b"}," for q in quals_json]], [level_of, qual_of]
        )
        pieces[:, 4] = b""
        return pieces

    # As get_edge_properties_by_index and _full_edge order them.
    object_json[:] = [b',"object":' + node + b"}," for node in node_json.tolist()]
    has_attributes = np.zeros(n, dtype=np.int64)
    attributes = np.full(n, b"", dtype=object)
    positions = fwd_eidx.tolist()
    if edge_detail_map:
        get = edge_detail_map.get
        found = [get(position) for position in positions]
        has_attributes = np.fromiter(
            (detail is not None for detail in found), dtype=np.int64, count=n
        )
        attributes[:] = found
        attributes[has_attributes == 0] = b""
    sources, source_of = store.pool_distinct("sources", fwd_eidx)
    sources_json = [b':{"sources":' + _to_json(value) for value in sources]
    # An edge with record URLs has sources of its own: its place among the
    # shared ones is taken by an empty piece, and its sources put in after.
    with_urls = [i for i, position in enumerate(positions) if position in edge_urls_map]
    if with_urls:
        sources_json.append(b"")
        source_of = source_of.copy()
        source_of[with_urls] = len(sources_json) - 1
    pieces[:, 0] = shared([sources_json], [source_of])
    if with_urls:
        listed = store.pool_values("sources", fwd_eidx[with_urls])
        for i, interned in zip(with_urls, listed):
            own = with_source_record_urls(
                interned, orjson.loads(edge_urls_map[positions[i]])
            )
            pieces[i, 0] = b':{"sources":' + _to_json(own)
    pieces[:, 1] = shared(
        [
            quals_json,
            levels_json,
            [b',"predicate":' + p for p in predicates_json],
            [b"", b',"attributes":'],
        ],
        [qual_of, level_of, predicates, has_attributes],
    )
    pieces[:, 2] = attributes
    pieces[:, 3] = subject_json[subj_at]
    pieces[:, 4] = object_json[obj_at]
    return pieces


def _kg_edges_blob(fast: tuple, loop: dict, loop_groups: np.ndarray, deadline) -> bytes:
    """The knowledge graph's edges as one JSON object, in the order the
    result loop alone would have filed them.

    The JSON counterpart of :func:`_file_in_first_seen_order`: *fast* holds
    the edges of the results written as JSON -- their ids as JSON, their
    Edges as rows of JSON pieces (see :func:`_kg_edge_json`), and each one's
    group and position within its result -- *loop* the Edge dicts the loop
    filed, in its own order, *loop_groups* the group each of those was
    first filed in.  Each id goes in once, at its first appearance.
    """
    keys, pieces, groups, positions = fast
    if loop:
        loop_pieces = np.full((len(loop), pieces.shape[1]), b"", dtype=object)
        loop_pieces[:, 0] = [b":" + _to_json(edge) + b"," for edge in loop.values()]
        loop_keys = np.empty(len(loop), dtype=object)
        loop_keys[:] = [orjson.dumps(key) for key in loop]
        keys = np.concatenate([keys, loop_keys])
        pieces = np.concatenate([pieces, loop_pieces])
        first_seen = np.lexsort(
            (
                np.concatenate([positions, np.arange(len(loop))]),
                np.concatenate([groups, loop_groups]),
            )
        )
        seen: set = set()
        kept = []
        for i, key in zip(first_seen.tolist(), keys[first_seen].tolist()):
            if key not in seen:
                seen.add(key)
                kept.append(i)
        order = np.array(kept, dtype=np.int64)
    else:
        order = _merge_order(groups, positions)
    if len(order) == 0:
        return b"{}"
    # Each row is an id, then ":", its Edge and "," in the row's pieces.
    # All of it is joined at once: the list of pieces is a small fraction
    # of the JSON's size, where joining by parts would copy the JSON twice.
    flat = [b"{"]
    width = pieces.shape[1]
    for start in range(0, len(order), _JSON_CHUNK):
        rows = order[start : start + _JSON_CHUNK]
        block = np.empty((len(rows), width + 1), dtype=object)
        block[:, 0] = keys[rows]
        block[:, 1:] = pieces[rows]
        flat += block.reshape(-1).tolist()
        del block
        deadline.check("response building")
    # The last edge's comma closes the object instead.
    last = len(flat) - 1
    while not flat[last]:
        last -= 1
    flat[last] = flat[last][:-1] + b"}"
    return b"".join(flat)


def _minimal_edges(
    graph, fwd_eidx: np.ndarray, predicates: list, subj_ids: list, obj_ids: list
) -> list:
    """:func:`_minimal_edge` for many stored edges (none synthetic) at once,
    reading their interned properties in one go rather than edge by edge."""
    store = graph.edge_properties
    edges = []
    for predicate, subj_id, obj_id, (knowledge_level, agent_type), qualifiers in zip(
        predicates,
        subj_ids,
        obj_ids,
        store.pool_values("kl_at", fwd_eidx),
        store.pool_values("qualifiers", fwd_eidx),
    ):
        edge: InFlightEdge = {
            "predicate": predicate,
            "subject": subj_id,
            "object": obj_id,
            "knowledge_level": knowledge_level,
            "agent_type": agent_type,
        }
        if qualifiers:
            edge["qualifiers"] = qualifiers
        edges.append(edge)
    return edges


def _edge_content_key(graph, fwd_eidx: int) -> tuple:
    """The qualifiers-and-sources part of an edge's dedup key in a result."""
    quals = graph.edge_properties.get_qualifiers(fwd_eidx)
    sources = graph.edge_properties.get_sources(fwd_eidx)
    return (
        tuple(
            sorted(
                (q.get("qualifier_type_id", ""), q.get("qualifier_value", ""))
                for q in (quals or [])
            )
        ),
        tuple(
            sorted(
                (s.get("resource_id", ""), s.get("resource_role", ""))
                for s in (sources or [])
            )
        ),
    )


def _subclass_chains(
    graph, children: np.ndarray, roots: np.ndarray, first_edges: np.ndarray, depth: int
) -> np.ndarray:
    """The ``subclass_of`` edges leading from each child up to its superclass.

    A subclass match keeps only the edge out of the child.  Past depth 1
    that edge may end at a class in between, so the rest of the chain is
    read back from the same walk the match came from
    (:func:`~gandalf.search.query_edge.query_subclass_edge`), which reached
    that class from the superclass by one edge fewer.

    Args:
        children, roots: The node indices of each match's child and
            superclass.
        first_edges: The forward-CSR position of the edge out of each child.
        depth: The most ``subclass_of`` edges a match may span.

    Returns:
        An int64 array of ``len(children)`` rows and ``max(depth, 1)``
        columns: each row its chain's edges from the child up, padded with
        -1.
    """
    children = np.asarray(children, dtype=np.int64)
    roots = np.asarray(roots, dtype=np.int64)
    chains = np.full((len(children), max(depth, 1)), -1, dtype=np.int64)
    chains[:, 0] = first_edges
    at = np.asarray(graph.fwd_targets[chains[:, 0]], dtype=np.int64)
    unfinished = np.flatnonzero(at != roots)
    if len(unfinished) == 0:
        return chains
    num_nodes = int(graph.num_nodes)
    walk = query_subclass_edge(graph, None, np.unique(roots[unfinished]), depth - 1)
    keys = walk.obj.astype(np.int64) * num_nodes + walk.subj
    order = np.argsort(keys)
    keys = keys[order]
    edges = walk.fwd_edge_idx[order].astype(np.int64)
    for hop in range(1, depth):
        if len(unfinished) == 0:
            break
        wanted = roots[unfinished] * num_nodes + at[unfinished]
        found = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
        if len(keys) == 0 or (keys[found] != wanted).any():
            break
        chains[unfinished, hop] = edges[found]
        at[unfinished] = graph.fwd_targets[edges[found]]
        unfinished = unfinished[at[unfinished] != roots[unfinished]]
    if len(unfinished):
        raise RuntimeError("a subclass match does not lead to its superclass")
    return chains


def _deep_subclass_chains(
    graph, path_data, query_graph
) -> tuple[dict, np.ndarray, np.ndarray]:
    """The chains of the subclass matches on the paths that are more than
    one edge deep (see :func:`_subclass_chains`).

    Returns:
        ``(chains, further_edges)``: per subclass qedge column, ``(child,
        superclass) -> the chain's edges`` (forward-CSR positions, from the
        child up) for the matches whose own edge does not end at the
        superclass; the distinct edges of those chains past the first,
        ascending; and the distinct nodes those chains pass through, the
        superclass included.
    """
    pa_nodes = path_data.paths_nodes
    pa_fwd_eidx = path_data.paths_fwd_edge_idx
    qnode_to_col = path_data.qnode_to_col
    deep_chains: dict[int, dict[tuple[int, int], list[int]]] = {}
    chain_edges = np.zeros(0, dtype=np.int64)
    chain_nodes = np.zeros(0, dtype=np.int64)
    for col, qedge_id in path_data.col_to_qedge.items():
        qedge = query_graph["edges"][qedge_id]
        depth = qedge.get("_subclass_depth", 1) if qedge.get("_subclass") else 1
        if depth < 2 or not len(pa_fwd_eidx):
            continue
        first = pa_fwd_eidx[:, col].astype(np.int64)
        child = pa_nodes[:, qnode_to_col[qedge["subject"]]].astype(np.int64)
        root = pa_nodes[:, qnode_to_col[qedge["object"]]].astype(np.int64)
        deep = np.flatnonzero(first >= 0)
        deep = deep[graph.fwd_targets[first[deep]] != root[deep]]
        if len(deep) == 0:
            continue
        deep = deep[_first_of_each_key([child[deep], root[deep]])]
        chains = _subclass_chains(graph, child[deep], root[deep], first[deep], depth)
        deep_chains[col] = {
            (c, r): [e for e in chain if e >= 0]
            for c, r, chain in zip(
                child[deep].tolist(), root[deep].tolist(), chains.tolist()
            )
        }
        further = chains[:, 1:]
        chain_edges = np.union1d(chain_edges, further[further >= 0])
        chain_nodes = np.union1d(chain_nodes, graph.fwd_targets[chains[chains >= 0]])
    return deep_chains, chain_edges, chain_nodes


def _build_response(
    graph,
    response,
    path_data,
    query_graph,
    num_paths,
    t_post_start,
    gc_monitor,
    node_set_interp=None,
    original_query_graph=None,
    logger: Optional[logging.Logger] = None,
    deadline=None,
    attributes_as_json: bool = False,
    results_as_json: bool = False,
    kg_edges_as_json: bool = False,
):
    """Build the TRAPI response from path data.

    Args:
        attributes_as_json: Give each real edge its stored attributes JSON as
            ``bytes`` (see ``lookup``).
        results_as_json: Write results as JSON ``bytes`` where
            ``_single_path_json`` can (see ``lookup``).
        kg_edges_as_json: Write the knowledge-graph edges as JSON ``bytes``
            where it does (see ``lookup``).

    Returns:
        The number of results built (``bytes`` entries hold several).
        logger: Logger to emit this query's records to.  Defaults to the
            module logger.
        deadline: The query's :class:`~gandalf.trapi.Deadline`, checked every
            ``_DEADLINE_CHECK_INTERVAL`` results so that a huge result set
            cannot blow through the client's budget while being assembled.
    """
    logger = logger if logger is not None else logging.getLogger(__name__)
    if deadline is None:
        deadline = Deadline(None)
    # Extract arrays and metadata from PathArrays for efficient access
    pa_nodes = path_data.paths_nodes
    pa_preds = path_data.paths_preds
    pa_via_inv = path_data.paths_via_inverse
    pa_fwd_eidx = path_data.paths_fwd_edge_idx
    node_cache = path_data.node_cache
    node_id_cache = path_data.node_id_cache
    idx_to_predicate = path_data.idx_to_predicate
    qnode_to_col = path_data.qnode_to_col
    qedge_to_col = path_data.qedge_to_col
    col_to_qnode = path_data.col_to_qnode
    col_to_qedge = path_data.col_to_qedge
    pa_num_node_cols = path_data.num_node_cols
    pa_num_edges = path_data.num_edges
    lightweight = path_data.lightweight

    # Pre-compute subclass metadata for result building
    superclass_qnodes = {
        qnode_id
        for qnode_id, qnode in query_graph["nodes"].items()
        if qnode.get("_superclass")
    }
    subclass_qedges = {
        qedge_id
        for qedge_id, qedge in query_graph["edges"].items()
        if qedge.get("_subclass")
    }
    qnode_to_superclass = {}
    qedge_attached_subclass = defaultdict(list)
    for qedge_id, qedge in query_graph["edges"].items():
        if qedge.get("_subclass"):
            child_qnode = qedge["subject"]
            parent_qnode = qedge["object"]
            qnode_to_superclass[child_qnode] = parent_qnode
    for qedge_id, qedge in query_graph["edges"].items():
        if qedge.get("_subclass"):
            continue
        subj = qedge["subject"]
        obj = qedge["object"]
        if subj in qnode_to_superclass:
            qedge_attached_subclass[qedge_id].append(
                ("subject", f"{subj}_subclass_edge", qnode_to_superclass[subj])
            )
        if obj in qnode_to_superclass:
            qedge_attached_subclass[qedge_id].append(
                ("object", f"{obj}_subclass_edge", qnode_to_superclass[obj])
            )

    # Determine which nodes use non-BATCH set_interpretation.
    if node_set_interp is None:
        node_set_interp = {}
    all_mode_nodes = {
        qn_id for qn_id, interp in node_set_interp.items() if interp == "ALL"
    }
    collate_mode_nodes = {
        qn_id for qn_id, interp in node_set_interp.items() if interp == "COLLATE"
    }
    # For ALL-mode nodes, collect the required IDs from the original query.
    all_mode_requirements = {}
    if all_mode_nodes and original_query_graph:
        for qn_id in all_mode_nodes:
            required = original_query_graph["nodes"][qn_id].get("ids", [])
            all_mode_requirements[qn_id] = set(required)

    # Group paths into results by the nodes they bind.  A result is
    # identified by the node bound to each qnode, except that a
    # subclass-expanded qnode is identified by its superclass's binding (the
    # node the client asked about), and ALL/COLLATE qnodes are left out so
    # that paths differing only there merge into one result.  Node indices
    # map one-to-one onto node IDs, so grouping on indices is grouping on IDs.
    key_cols = []
    for col in range(pa_num_node_cols):
        qnode_id = col_to_qnode[col]
        if (
            qnode_id in superclass_qnodes
            or qnode_id in all_mode_nodes
            or qnode_id in collate_mode_nodes
        ):
            continue
        sc_qnode = qnode_to_superclass.get(qnode_id)
        key_cols.append(qnode_to_col[sc_qnode] if sc_qnode in qnode_to_col else col)
    # results_as_json: single-path results are written as JSON by
    # _single_path_json, all at once; only the rest go through the loop.
    # ALL/COLLATE bindings vary in shape, so those queries stay on dicts.
    vector_json = (
        results_as_json
        and _SINGLE_PATH_FAST
        and not all_mode_nodes
        and not collate_mode_nodes
    )
    layout = None
    if vector_json:
        layout = _group_layout(pa_nodes[:, key_cols])
        path_groups: list = []
    else:
        path_groups = _group_rows(pa_nodes[:, key_cols])

    # For ALL-mode nodes, filter groups to only those where all required
    # IDs appear across the group's paths.
    if all_mode_requirements:
        filtered_groups = []
        for path_indices in path_groups:
            all_satisfied = True
            for qn_id, required_ids in all_mode_requirements.items():
                if qn_id not in qnode_to_col:
                    all_satisfied = False
                    break
                col = qnode_to_col[qn_id]
                found_ids = {
                    node_id_cache[nidx] for nidx in pa_nodes[path_indices, col].tolist()
                }
                if not required_ids.issubset(found_ids):
                    all_satisfied = False
                    break
            if all_satisfied:
                filtered_groups.append(path_indices)
        path_groups = filtered_groups

    t_grouped = time.perf_counter()
    logger.debug(
        "  Grouped into %s unique node paths (%.2fs)",
        f"{len(layout[2]) if layout is not None else len(path_groups):,}",
        t_grouped - t_post_start,
    )

    # Prefetch cold-path edge data in bulk.  The per-group loop below builds
    # edge dicts only for unique edges, but previously read the attribute store once per edge
    # (a fresh transaction + msgpack unpack each).  Collect every forward edge
    # index up front and issue a single sorted batch read, then look the
    # detail up in-memory inside the loop.  Edge attributes are only needed
    # when not in lightweight mode.  Edge IDs are read later: as JSON by
    # _single_path_json, and as str only for the edges the loop builds with.
    edge_detail_map: dict = {}
    edge_urls_map: dict = {}
    query_edges = np.zeros(0, dtype=np.int64)

    # A subclass match more than one edge deep carries only the edge out of
    # the child; the rest of its chain is looked up here.  Those further
    # edges, and the classes in between, are on no path, so their data is
    # fetched too.
    deep_chains, chain_edges, chain_nodes = _deep_subclass_chains(
        graph, path_data, query_graph
    )
    if len(chain_nodes):
        known = [i in node_id_cache for i in chain_nodes.tolist()]
        between = chain_nodes[~np.array(known, dtype=np.bool_)]
        if len(between):
            path_data.cache_nodes(between)
    # The distinct edges are a sort of every path's edges, so they are only
    # listed where something reads them: the prefetch below (a full
    # response), and _single_path_json's check for shared edge IDs (a graph
    # whose build found some).  A dehydrated response over a graph with
    # unique IDs -- every very large one -- needs neither.
    id_store = graph.edge_id_store
    ids_may_repeat = vector_json and id_store is not None and not id_store.unique
    if pa_num_edges > 0 and pa_fwd_eidx.size and (not lightweight or ids_may_repeat):
        query_edges = np.unique(pa_fwd_eidx)
        query_edges = np.union1d(query_edges[query_edges >= 0], chain_edges)
        if len(query_edges) and not lightweight:
            unique_eidx = query_edges.tolist()
            if graph.attribute_store is not None:
                if attributes_as_json:
                    edge_detail_map = graph.attribute_store.get_json_batch(unique_eidx)
                else:
                    edge_detail_map = graph.attribute_store.get_batch(unique_eidx)
            urls_store = getattr(graph, "source_urls_store", None)
            if urls_store is not None:
                edge_urls_map = urls_store.get_json_batch(unique_eidx)

    kg_nodes = response["message"]["knowledge_graph"]["nodes"]
    kg_edges = response["message"]["knowledge_graph"]["edges"]
    aux_graphs = response["message"]["auxiliary_graphs"]

    # Every node bound on some path, by ID: subclass-edge endpoints are
    # always path nodes, so they resolve here rather than in the node store.
    node_idx_by_id = {node_id: idx for idx, node_id in node_id_cache.items()}

    # Each path column's qedge and the node columns of its query-direction
    # subject and object.
    # Also whether it is a synthetic subclass qedge, whose matches that bind
    # a node to itself (the depth-0 identity match) support nothing and are
    # skipped outright.
    edge_cols = []
    for col in range(pa_num_edges):
        qedge_id = col_to_qedge[col]
        edge_def = query_graph["edges"][qedge_id]
        edge_cols.append(
            (
                col,
                qedge_id,
                qnode_to_col[edge_def["subject"]],
                qnode_to_col[edge_def["object"]],
                qedge_id in subclass_qedges,
            )
        )

    # The (qualifiers, sources) part of each edge's dedup key, computed once
    # per pair of interned qualifier/source lists, and looked up once per
    # distinct edge rather than once per path through it.
    edge_content_keys: dict[int, tuple] = {}
    content_keys_by_pools: dict[tuple, tuple] = {}

    # Each real edge's Edge dict for a full response, built once.  The
    # general loop marks a copy of it (see edge_occurrences); the
    # single-path fast path uses it as is.
    edge_templates: dict[int, InFlightEdge] = {}

    # For the general loop: what a real edge contributes to every result it
    # appears in, per direction it was matched in (direct, inverse) -- its
    # dedup key, as a small integer standing for the key tuple, and its
    # marked Edge dict.  Both depend on the edge and the direction alone, so
    # they are worked out the first time the edge is met, not once per path
    # through it, and every result binding the edge shares the one dict
    # (it is one knowledge-graph entry either way).
    edge_occurrences: tuple[dict[int, tuple], dict[int, tuple]] = ({}, {})

    # For the general loop: each subclass_of edge a subclass match rests on,
    # as its marked Edge dict, built the first time a match needs it.
    subclass_edges: dict[int, InFlightEdge] = {}

    def subclass_edge(fwd_eidx: int, subj_idx: int, predicate: str) -> InFlightEdge:
        """The marked Edge of the subclass_of edge at *fwd_eidx*, as stored:
        from the node *subj_idx* to the edge's own target."""
        edge_props = subclass_edges.get(fwd_eidx)
        if edge_props is not None:
            return edge_props
        subj_id = node_id_cache[subj_idx]
        obj_id = node_id_cache[int(graph.fwd_targets[fwd_eidx])]
        if lightweight:
            edge_props = _minimal_edge(graph, fwd_eidx, predicate, subj_id, obj_id)
        else:
            template = edge_templates.get(fwd_eidx)
            if template is None:
                template = _full_edge(
                    graph,
                    fwd_eidx,
                    predicate,
                    subj_id,
                    obj_id,
                    edge_detail_map.get(fwd_eidx, {}),
                    edge_urls_map.get(fwd_eidx),
                )
                edge_templates[fwd_eidx] = template
            edge_props = template.copy()
        orig_id = edge_id_map.get(fwd_eidx)
        edge_props["_edge_id"] = (
            orig_id if orig_id is not None else _stand_in_id(fwd_eidx)
        )
        marked_edges.append(edge_props)
        subclass_edges[fwd_eidx] = edge_props
        return edge_props

    edge_key_ids: dict[tuple, int] = {}

    # For the single-path fast path below: the non-subclass edge columns, the
    # node columns at each end of every subclass edge column, and each real
    # edge's dehydrated Edge dict (built once, like edge_templates).
    single_path_fast = _SINGLE_PATH_FAST
    plain_edge_cols = [
        (col, qedge_id, subj_col_e, obj_col_e)
        for col, qedge_id, subj_col_e, obj_col_e, is_subclass in edge_cols
        if not is_subclass
    ]
    subclass_col_ends = [
        (subj_col_e, obj_col_e)
        for _col, _qedge_id, subj_col_e, obj_col_e, is_subclass in edge_cols
        if is_subclass
    ]
    minimal_edges: dict[int, InFlightEdge] = {}

    # For _single_path_json: per plain edge column, the subclass edge column
    # and superclass node column of its subject end and of its object end,
    # where that qnode was subclass-expanded.
    attached_ends: list = []
    for _col, qedge_id, _subj_col_e, _obj_col_e in plain_edge_cols:
        ends: dict = dict.fromkeys(("subject", "object"))
        for which_end, sc_edge_id, sc_qnode_id in qedge_attached_subclass.get(
            qedge_id, ()
        ):
            ends[which_end] = (
                qedge_to_col.get(sc_edge_id),
                qnode_to_col.get(sc_qnode_id),
            )
        attached_ends.append((ends["subject"], ends["object"]))
    # An expansion with no column of its own leaves these to the loop.
    attached_cols: Optional[list] = attached_ends
    if any(None in end for ends in attached_ends for end in ends if end):
        attached_cols = None

    # One ``{"ids": [x]}`` binding per bound ID, shared by every result that
    # binds x through a single-ID node binding or a fast-path edge binding:
    # on a multi-million-result query that is millions fewer dicts and lists
    # to build, garbage-collect and free.  A binding is therefore never
    # changed in place once it is in a result.
    shared_bindings: dict[str, dict] = {}

    # The Edge dicts the general loop builds: the only ones that carry the
    # internal markers stripped once all results are built.
    marked_edges: list[InFlightEdge] = []

    # results_as_json: write the single-path results as JSON first, then run
    # the loop below over the other groups only.  The loop files into KG
    # dicts and a results list of its own, merged with the JSON results'
    # afterwards; marks records how many KG entries it held before each
    # group, so each entry's first appearance can be placed.
    results_out = response["message"]["results"]
    num_results = 0
    fast_json = None
    marks: Optional[list] = None
    if layout is not None:
        fast_json = _single_path_json(
            graph,
            layout,
            pa_nodes=pa_nodes,
            pa_preds=pa_preds,
            pa_via_inv=pa_via_inv,
            pa_fwd_eidx=pa_fwd_eidx,
            node_cols=[
                (
                    col,
                    col_to_qnode[col],
                    qnode_to_col.get(qnode_to_superclass.get(col_to_qnode[col]), col),
                )
                for col in range(pa_num_node_cols)
                if col_to_qnode[col] not in superclass_qnodes
            ],
            plain_edge_cols=plain_edge_cols,
            subclass_col_ends=subclass_col_ends,
            attached_cols=attached_cols,
            edges_as_json=kg_edges_as_json and (lightweight or attributes_as_json),
            chain_depth=max(
                (
                    qedge.get("_subclass_depth", 1)
                    for qedge in query_graph["edges"].values()
                    if qedge.get("_subclass")
                ),
                default=1,
            ),
            node_id_cache=node_id_cache,
            node_cache=node_cache,
            idx_to_predicate=idx_to_predicate,
            query_edges=query_edges,
            edge_detail_map=edge_detail_map,
            edge_urls_map=edge_urls_map,
            edge_templates=edge_templates,
            minimal_edges=minimal_edges,
            lightweight=lightweight,
            block=_RESULTS_BLOCK,
            deadline=deadline,
        )
        g_rows, g_starts, g_sizes = layout
        if fast_json is None:
            # An edge ID shared between edges: every group goes to the loop.
            path_groups = np.split(g_rows, g_starts[1:])
        else:
            dict_groups = fast_json["dict_groups"]
            path_groups = [
                g_rows[start : start + size]
                for start, size in zip(
                    g_starts[dict_groups].tolist(), g_sizes[dict_groups].tolist()
                )
            ]
            final_nodes, final_edges, final_aux = kg_nodes, kg_edges, aux_graphs
            kg_nodes, kg_edges, aux_graphs = {}, {}, {}
            results_out = []
            marks = []

    # Edge IDs of the edges the loop below builds results with; those written
    # as JSON above took theirs from the store directly.
    edge_id_map: dict = {}
    if pa_num_edges > 0 and len(path_groups):
        loop_edges = pa_fwd_eidx[np.concatenate(path_groups)]
        edge_id_map = graph.get_edge_ids_batch(
            np.union1d(loop_edges[loop_edges >= 0], chain_edges)
        )

    # GC is already disabled for the entire query (see top of lookup()).
    # Build results -- one per unique node binding combination.
    # Edge dicts are created only for unique edges (not per-path).
    # Each group's rows arrive as Python lists, converted a block of groups
    # at a time rather than with a NumPy scalar lookup per cell.
    group_rows = _iter_group_rows(
        [pa_nodes, pa_preds, pa_via_inv, pa_fwd_eidx], path_groups
    )
    for group_number, (
        rows_nodes,
        rows_preds,
        rows_via_inv,
        rows_fwd_eidx,
    ) in enumerate(group_rows):
        # Checking the clock per result would cost a syscall per result on
        # multi-million-result queries, so sample it instead.
        if deadline and group_number % _DEADLINE_CHECK_INTERVAL == 0:
            deadline.check("response building")

        first_nodes = rows_nodes[0]
        if marks is not None:
            marks.append((len(kg_nodes), len(kg_edges), len(aux_graphs)))

        result: dict[str, Any] = {
            "node_bindings": {},
            "analyses": [
                {
                    "resource_id": settings.infores,
                    "edge_bindings": {},
                }
            ],
        }

        # Add node bindings -- skip superclass nodes, substitute IDs.
        # For ALL-mode nodes, emit all required IDs.
        # For COLLATE-mode nodes, emit all distinct bound entities.
        for col in range(pa_num_node_cols):
            qnode_id = col_to_qnode[col]
            if qnode_id in superclass_qnodes:
                continue

            if qnode_id in all_mode_nodes:
                # ALL: include all required IDs in this binding
                bound_ids = []
                for rid in sorted(all_mode_requirements[qnode_id]):
                    rid_idx = graph.get_node_idx(rid)
                    if rid_idx is not None and rid_idx in node_cache:
                        kg_nodes[rid] = node_cache[rid_idx]
                    bound_ids.append(rid)
                result["node_bindings"][qnode_id] = {"ids": bound_ids}
            elif qnode_id in collate_mode_nodes:
                # COLLATE: collect all distinct bound entities across paths
                seen_ids = {}
                for row in rows_nodes:
                    nidx = row[col]
                    nid = node_id_cache[nidx]
                    if nid not in seen_ids:
                        seen_ids[nid] = nidx
                for nid, nidx in seen_ids.items():
                    kg_nodes[nid] = node_cache[nidx]
                result["node_bindings"][qnode_id] = {"ids": list(seen_ids)}
            else:
                # BATCH (default): single binding from first path
                node_idx = first_nodes[col]
                node = node_cache[node_idx]
                node_id = node_id_cache[node_idx]
                kg_nodes[node_id] = node

                bound_id = node_id
                if qnode_id in qnode_to_superclass:
                    sc_qnode = qnode_to_superclass[qnode_id]
                    if sc_qnode in qnode_to_col:
                        sc_node_idx = first_nodes[qnode_to_col[sc_qnode]]
                        sc_node = node_cache[sc_node_idx]
                        sc_node_id = node_id_cache[sc_node_idx]
                        if sc_node_id != node_id:
                            bound_id = sc_node_id
                            kg_nodes[sc_node_id] = sc_node

                shared = shared_bindings.get(bound_id)
                if shared is None:
                    shared = shared_bindings[bound_id] = {"ids": [bound_id]}
                result["node_bindings"][qnode_id] = shared

        # Single-path fast path.  Nearly every result on a real graph comes
        # from one path whose subclass matches are all identities (child ==
        # parent).  Such a result needs no edge dedup (each qedge has one
        # column, so one edge) and no composite inferred edges, so each
        # non-subclass column binds its edge directly.  The output is exactly
        # what the general loop below would build, in the same order.
        #
        # The edge dict itself goes into kg_edges rather than a copy: it sits
        # under one KG ID only (its edge's), the general loop only ever
        # changes copies of it, and the cache holding it is dropped when this
        # function returns.  An edge with no ID goes under its stand-in id,
        # as in the general loop.
        if (
            single_path_fast
            and len(rows_nodes) == 1
            and all(first_nodes[s] == first_nodes[o] for s, o in subclass_col_ends)
        ):
            fwd_eidx_row = rows_fwd_eidx[0]
            edge_bindings = result["analyses"][0]["edge_bindings"]
            for col, qedge_id, subj_col_e, obj_col_e in plain_edge_cols:
                # Only subclass identity matches are synthetic (fwd_eidx <
                # 0), so every edge here is real.
                fwd_eidx = fwd_eidx_row[col]
                if lightweight:
                    edge = minimal_edges.get(fwd_eidx)
                else:
                    edge = edge_templates.get(fwd_eidx)
                if edge is None:
                    # Stored direction, as in the general loop.
                    if rows_via_inv[0][col]:
                        actual_subj_idx = first_nodes[obj_col_e]
                        actual_obj_idx = first_nodes[subj_col_e]
                    else:
                        actual_subj_idx = first_nodes[subj_col_e]
                        actual_obj_idx = first_nodes[obj_col_e]
                    predicate = idx_to_predicate[rows_preds[0][col]]
                    subj_id = node_id_cache[actual_subj_idx]
                    obj_id = node_id_cache[actual_obj_idx]
                    if lightweight:
                        edge = _minimal_edge(
                            graph, fwd_eidx, predicate, subj_id, obj_id
                        )
                        minimal_edges[fwd_eidx] = edge
                    else:
                        edge = _full_edge(
                            graph,
                            fwd_eidx,
                            predicate,
                            subj_id,
                            obj_id,
                            edge_detail_map.get(fwd_eidx, {}),
                            edge_urls_map.get(fwd_eidx),
                        )
                        edge_templates[fwd_eidx] = edge
                edge_kg_id = edge_id_map.get(fwd_eidx) or _stand_in_id(fwd_eidx)
                kg_edges[edge_kg_id] = edge
                shared = shared_bindings.get(edge_kg_id)
                if shared is None:
                    shared = shared_bindings[edge_kg_id] = {"ids": [edge_kg_id]}
                edge_bindings[qedge_id] = shared
            # As below: a result binding no edge carries no analysis.
            if not edge_bindings:
                del result["analyses"]
            results_out.append(result)
            num_results += 1
            continue

        # Aggregate edge bindings from all paths in group.
        # Edge dicts are created only for unique (subj, pred, obj,
        # qualifiers, sources) combinations -- not for every path.
        edge_bindings_by_qedge = defaultdict(list)
        edge_seen_keys: dict[str, set] = defaultdict(set)
        # This group's subclass matches: per subclass qedge, each child's
        # chain of subclass_of edges up to the superclass.
        subclass_edges_by_child: dict[str, dict[str, list]] = defaultdict(dict)

        for nodes_row, preds_row, via_inv_row, fwd_eidx_row in zip(
            rows_nodes, rows_preds, rows_via_inv, rows_fwd_eidx
        ):
            for col, qedge_id, subj_col_e, obj_col_e, is_subclass in edge_cols:
                query_subj_idx = nodes_row[subj_col_e]
                query_obj_idx = nodes_row[obj_col_e]
                if is_subclass:
                    if query_subj_idx == query_obj_idx:
                        # Identity match: never bound, never in the KG
                        continue
                    by_child = subclass_edges_by_child[qedge_id]
                    child_id = node_id_cache[query_subj_idx]
                    if child_id not in by_child:
                        # The edge out of the child, then any further ones
                        # up to the superclass, each as it is stored.
                        chain = deep_chains.get(col, {}).get(
                            (query_subj_idx, query_obj_idx)
                        ) or [fwd_eidx_row[col]]
                        predicate = idx_to_predicate[preds_row[col]]
                        sc_edges = []
                        from_idx = query_subj_idx
                        for sc_eidx in chain:
                            sc_edges.append(subclass_edge(sc_eidx, from_idx, predicate))
                            from_idx = int(graph.fwd_targets[sc_eidx])
                        by_child[child_id] = sc_edges
                    continue

                is_inverse = via_inv_row[col]
                fwd_eidx = fwd_eidx_row[col]

                # A real edge met before, in this direction: only whether
                # this result already binds an edge like it is left to check.
                occurrence = edge_occurrences[is_inverse].get(fwd_eidx)
                if occurrence is not None:
                    seen_keys = edge_seen_keys[qedge_id]
                    if occurrence[0] not in seen_keys:
                        seen_keys.add(occurrence[0])
                        edge_bindings_by_qedge[qedge_id].append(occurrence[1])
                    continue

                predicate = idx_to_predicate[preds_row[col]]

                # Determine actual (stored) edge direction

                if is_inverse:
                    actual_subj_idx, actual_obj_idx = query_obj_idx, query_subj_idx
                else:
                    actual_subj_idx, actual_obj_idx = query_subj_idx, query_obj_idx

                subj_id = node_id_cache[actual_subj_idx]
                obj_id = node_id_cache[actual_obj_idx]

                # Compute dedup key
                if fwd_eidx < 0:
                    edge_key: tuple = (subj_id, predicate, obj_id, (), ())
                else:
                    content_key = edge_content_keys.get(fwd_eidx)
                    if content_key is None:
                        pools = graph.edge_properties.pool_indices(fwd_eidx)
                        content_key = content_keys_by_pools.get(pools)
                        if content_key is None:
                            content_key = _edge_content_key(graph, fwd_eidx)
                            content_keys_by_pools[pools] = content_key
                        edge_content_keys[fwd_eidx] = content_key
                    if lightweight:
                        # A dehydrated edge carries its qualifiers but not its
                        # sources, so only qualifiers tell parallel ones apart.
                        content_key = (content_key[0], ())
                    edge_key = (subj_id, predicate, obj_id) + content_key
                edge_key_id = edge_key_ids.setdefault(edge_key, len(edge_key_ids))

                # Build the edge dict
                edge_props: InFlightEdge
                if not lightweight and fwd_eidx >= 0:
                    # A real edge's full dict depends only on the edge, so
                    # it is built once; the copy is what gets the markers.
                    template = edge_templates.get(fwd_eidx)
                    if template is None:
                        template = _full_edge(
                            graph,
                            fwd_eidx,
                            predicate,
                            subj_id,
                            obj_id,
                            edge_detail_map.get(fwd_eidx, {}),
                            edge_urls_map.get(fwd_eidx),
                        )
                        edge_templates[fwd_eidx] = template
                    edge_props = template.copy()
                else:
                    edge_props = _minimal_edge(
                        graph, fwd_eidx, predicate, subj_id, obj_id
                    )

                if fwd_eidx >= 0:
                    orig_id = edge_id_map.get(fwd_eidx)
                    edge_props["_edge_id"] = (
                        orig_id if orig_id is not None else _stand_in_id(fwd_eidx)
                    )

                # Store query-aligned subject/object for building
                # inferred composite edges.  edge["subject"]/["object"]
                # follow stored direction (swapped for inverse edges),
                # but superclass_node_overrides uses query direction.
                # Whether the edge was matched through its inverse says
                # which stored end each query end is; comparing IDs can't
                # tell for a self-loop.
                edge_props["_query_subject"] = node_id_cache[query_subj_idx]
                edge_props["_query_object"] = node_id_cache[query_obj_idx]
                edge_props["_matched_inverse"] = bool(is_inverse)
                marked_edges.append(edge_props)
                if fwd_eidx >= 0:
                    edge_occurrences[is_inverse][fwd_eidx] = (edge_key_id, edge_props)

                seen_keys = edge_seen_keys[qedge_id]
                if edge_key_id not in seen_keys:
                    seen_keys.add(edge_key_id)
                    edge_bindings_by_qedge[qedge_id].append(edge_props)

        # Add edges to knowledge graph and result bindings
        for edge_id, edges in edge_bindings_by_qedge.items():
            if edge_id in subclass_qedges:
                continue

            binding: dict = {"ids": []}
            bound_kg_ids: set = set()
            result["analyses"][0]["edge_bindings"][edge_id] = binding

            attached = qedge_attached_subclass.get(edge_id, [])

            # A direct edge between the originally-queried (superclass) nodes and
            # a subclass-expanded edge through a child node can both appear in the
            # same group.  Each edge is handled on its own merits below: an edge
            # whose endpoint is the superclass itself yields a plain binding,
            # while an edge through a child yields an inferred composite edge with
            # a subclass support graph.  Both are emitted (matching Tier 1),
            # rather than dropping the subclass inference when a direct edge is
            # present.
            for edge in edges:
                # Read, not popped: the dict is shared by every result that
                # binds this edge.  The markers come off once all are built.
                edge_kg_id = edge.get("_edge_id") or str(uuid.uuid4())[:8]
                kg_edges[edge_kg_id] = edge

                if attached:
                    subclass_edge_kg_ids = []
                    superclass_node_overrides = {}

                    for which_end, sc_edge_id, sc_qnode_id in attached:
                        # The endpoint of THIS base edge that carries the subclass
                        # expansion, in query direction (never stored direction,
                        # which is swapped for inverse edges).
                        # (An annotated assignment, not typing.cast: that is a
                        # function call per edge.)
                        base_child: str = edge[  # type: ignore[assignment]
                            (
                                "_query_subject"
                                if which_end == "subject"
                                else "_query_object"
                            )
                        ]

                        by_child = subclass_edges_by_child.get(sc_edge_id, {})

                        # Attach only the subclass edges belonging to this
                        # derivation: their child (the subclass qedge subject,
                        # in query direction) must be the base edge's expanded
                        # endpoint.  Otherwise every sibling subclass edge in
                        # the group would be attached to every base edge,
                        # cross-contaminating support graphs and collapsing
                        # distinct inferred edges into one.
                        for sc_edge in by_child.get(base_child, ()):
                            sc_kg_id = sc_edge.get("_edge_id") or str(uuid.uuid4())[:8]
                            kg_edges[sc_kg_id] = sc_edge
                            subclass_edge_kg_ids.append(sc_kg_id)

                            # Ensure subclass edge endpoint nodes are in KG nodes.
                            # Child nodes from subclass expansion may not have been
                            # added above (only first_idx path nodes are added).
                            for ep_id in (sc_edge["subject"], sc_edge["object"]):
                                if ep_id not in kg_nodes:
                                    ep_idx = node_idx_by_id.get(ep_id)
                                    if ep_idx is not None:
                                        kg_nodes[ep_id] = node_cache[ep_idx]

                        # Get superclass node ID for endpoint override
                        if sc_qnode_id in qnode_to_col:
                            sc_node_idx = first_nodes[qnode_to_col[sc_qnode_id]]
                            superclass_node_overrides[which_end] = node_id_cache[
                                sc_node_idx
                            ]

                    if subclass_edge_kg_ids:
                        composite_edge_ids = [edge_kg_id] + subclass_edge_kg_ids
                        composite_edge_id = "_".join(composite_edge_ids)
                        aux_graph_id = f"aux_{composite_edge_id}"

                        if aux_graph_id not in aux_graphs:
                            aux_graphs[aux_graph_id] = {
                                "edges": composite_edge_ids,
                            }

                        if composite_edge_id not in kg_edges:
                            # The inferred edge restates the base edge, its
                            # qualifiers included, with the expanded child
                            # swapped for its superclass, so it runs the way
                            # the base edge is stored.  The overrides are keyed
                            # by query end, and an edge matched through its
                            # inverse is stored the other way round.
                            subject_end, object_end = "subject", "object"
                            if edge.get("_matched_inverse"):
                                subject_end, object_end = "object", "subject"
                            kg_edges[composite_edge_id] = _inferred_edge(
                                edge,
                                superclass_node_overrides.get(
                                    subject_end, edge["subject"]
                                ),
                                superclass_node_overrides.get(
                                    object_end, edge["object"]
                                ),
                                aux_graph_id,
                            )

                        _append_edge_binding(binding, bound_kg_ids, composite_edge_id)
                    else:
                        _append_edge_binding(binding, bound_kg_ids, edge_kg_id)
                else:
                    _append_edge_binding(binding, bound_kg_ids, edge_kg_id)

        # A TRAPI 2.0 Analysis must bind at least one QEdge, and a Result's
        # analyses list must not be empty.  A result whose every qedge was a
        # synthetic subclass edge binds nothing, so it carries no analysis
        # rather than an empty one (2.0 makes Result.analyses optional).
        if not result["analyses"][0]["edge_bindings"]:
            del result["analyses"]

        results_out.append(result)
        num_results += 1

    if fast_json is not None and marks is not None:
        # The JSON results and the loop's, together in group order; KG
        # entries filed in first-appearance order across both.
        marks.append((len(kg_nodes), len(kg_edges), len(aux_graphs)))
        results = response["message"]["results"]
        entries = fast_json["entries"]
        ei = 0
        for cut, result in zip(fast_json["cuts"].tolist(), results_out):
            while ei < len(entries) and entries[ei][0] <= cut:
                results.append(entries[ei][1])
                ei += 1
            results.append(result)
        results.extend(entry for _end, entry in entries[ei:])
        num_results += fast_json["num_fast"]
        filed = np.array(marks, dtype=np.int64).reshape(-1, 3)
        for target, fast, loop, column in (
            (final_nodes, fast_json["nodes"], kg_nodes, 0),
            (final_edges, fast_json["edges"], kg_edges, 1),
            (final_aux, fast_json["aux"], aux_graphs, 2),
        ):
            loop_groups = np.repeat(dict_groups, np.diff(filed[:, column]))
            if column == 1 and fast_json["edges_json"] is not None:
                # The edges as JSON, the loop's included: their markers
                # come off first (see below).
                _strip_markers(marked_edges)
                response["message"]["knowledge_graph"]["edges"] = _kg_edges_blob(
                    fast_json["edges_json"], loop, loop_groups, deadline
                )
                continue
            _file_in_first_seen_order(target, fast, loop, loop_groups)

    # Free path arrays now that results are built
    del path_data

    # Strip internal markers from KG edges so they don't leak into the TRAPI
    # response.  Only the general loop's edges carry them, so only those are
    # visited, not every edge in the knowledge graph.
    _strip_markers(marked_edges)

    t_built = time.perf_counter()
    logger.debug(
        "  Built %s results (%.2fs)",
        f"{num_results:,}",
        t_built - t_grouped,
    )
    logger.debug("  Post-processing total: %.2fs", t_built - t_post_start)
    return num_results


#: Predicate and qualifier expanders per BMT instance.  Each caches the BMT
#: lookups it makes, so sharing them across queries means the Biolink
#: hierarchy is walked once per process rather than once per query.  Keyed
#: weakly so a discarded toolkit takes its expanders with it.
_EXPANDERS: (
    "weakref.WeakKeyDictionary[Any, tuple[PredicateExpander, QualifierExpander]]"
) = weakref.WeakKeyDictionary()


def _expanders_for(bmt) -> tuple[PredicateExpander, QualifierExpander]:
    """The shared ``(PredicateExpander, QualifierExpander)`` for *bmt*.

    Concurrent queries may both build a pair for a new toolkit; the loser's
    is simply discarded.  The expanders' caches only ever gain entries that
    are pure functions of the toolkit, so sharing them across threads is
    safe under the GIL.
    """
    expanders = _EXPANDERS.get(bmt)
    if expanders is None:
        expanders = (PredicateExpander(bmt), QualifierExpander(bmt))
        _EXPANDERS[bmt] = expanders
    return expanders


def _stand_in_id(fwd_eidx: int) -> str:
    """The KG id of a graph edge the build gave no ID.

    One per physical edge, so the edge has one KG entry however many results
    and derivations bind it.  A fresh id per binding filed a subclass_of edge
    once for every edge inferred through it -- with each inferred edge and
    support graph, keyed by it, distinct as well -- multiplying a response
    on a pinned node with many subclass children.  Rehydration locates edges
    by their endpoints and content, not by id.
    """
    return f"gandalf:edge:{fwd_eidx}"


#: Distinct nodes are found with a lookup table over the graph's nodes
#: rather than a sort once there is a match for every this many graph nodes.
_TABLE_NODES_PER_MATCH = 128


def _distinct_sorted(node_idxes: np.ndarray, num_nodes: int) -> np.ndarray:
    """The distinct nodes of *node_idxes*, ascending.

    What ``np.unique`` gives, but a traversal's matches are mostly marked
    off in a table over the graph's nodes instead of sorted: a hub's
    neighbourhood is millions of matches, in no order.

    >>> _distinct_sorted(np.array([4, 1, 4, 2], dtype=np.int32), 6).tolist()
    [1, 2, 4]
    >>> _distinct_sorted(np.array([4, 1, 4, 2], dtype=np.int32), 10_000).tolist()
    [1, 2, 4]
    """
    if len(node_idxes) * _TABLE_NODES_PER_MATCH < num_nodes:
        distinct: np.ndarray = np.unique(node_idxes)
        return distinct
    seen = np.zeros(num_nodes, dtype=np.bool_)
    seen[node_idxes] = True
    return np.flatnonzero(seen)


def _scan_cost(graph, node_idxes) -> int:
    """How many edges a traversal from *node_idxes* reads: their summed
    degree, incoming and outgoing, from the CSR offsets alone."""
    nodes = np.asarray(node_idxes, dtype=np.int64)
    fwd, rev = graph.fwd_offsets, graph.rev_offsets
    return int(
        (fwd[nodes + 1] - fwd[nodes]).sum() + (rev[nodes + 1] - rev[nodes]).sum()
    )


def _resolve_node_idxes(graph, node_ids) -> list[int]:
    """Map node IDs to graph indices, dropping IDs the graph does not contain."""
    idxes = (graph.get_node_idx(node_id) for node_id in node_ids)
    return [idx for idx in idxes if idx is not None]


def _resolve_pairs(graph, pairs) -> dict[int, set[int]]:
    """Map ``[subject_id, object_id]`` pairs to each subject's allowed
    objects by graph index, dropping pairs with an ID the graph lacks."""
    targets: dict[int, set[int]] = defaultdict(set)
    for subject_id, object_id in pairs:
        subject_idx = graph.get_node_idx(subject_id)
        object_idx = graph.get_node_idx(object_id)
        if subject_idx is not None and object_idx is not None:
            targets[subject_idx].add(object_idx)
    return dict(targets)


def _rewrite_for_subclass(query_graph, subclass_depth=1, qnodes=None):
    """Rewrite query graph to add subclass expansion for pinned nodes.

    For each pinned node (one with ``ids``), creates a synthetic superclass
    node that holds the original IDs and a variable-depth ``subclass_of``
    edge connecting the original node to the superclass.  This allows the
    search to match both the exact node and any of its subclass descendants.

    Mirrors the reasoner-transpiler ``match_query`` rewriting logic.

    Args:
        query_graph: The query graph dict (mutated in-place).
        subclass_depth: Maximum number of ``subclass_of`` hops to traverse.
        qnodes: The pinned qnodes to expand, or None for every one.
    """
    nodes = query_graph["nodes"]
    edges = query_graph["edges"]

    # Nodes already involved in explicit subclass_of / superclass_of edges
    # should not be rewritten (user specified them intentionally).
    excluded: set[str] = set()
    for edge in edges.values():
        preds = edge.get("predicates", [])
        if "biolink:subclass_of" in preds or "biolink:superclass_of" in preds:
            excluded.add(edge["subject"])
            excluded.add(edge["object"])

    pinned_qnodes = [
        qnode_id
        for qnode_id, qnode in list(nodes.items())
        if qnode.get("ids")
        and qnode_id not in excluded
        and (qnodes is None or qnode_id in qnodes)
    ]

    for qnode_id in pinned_qnodes:
        original = nodes[qnode_id]

        superclass_id = f"{qnode_id}_superclass"
        nodes[superclass_id] = {
            "ids": original.pop("ids"),
            "_superclass": True,
        }
        # Move categories to superclass node if present
        if "categories" in original:
            nodes[superclass_id]["categories"] = original.pop("categories")

        subclass_edge_id = f"{qnode_id}_subclass_edge"
        edges[subclass_edge_id] = {
            "subject": qnode_id,
            "object": superclass_id,
            "predicates": ["biolink:subclass_of"],
            "_subclass": True,
            "_subclass_depth": subclass_depth,
        }
