""""""

import math
from collections import defaultdict

N = 1_000_000  # total number of nodes
R = 25  # number of edges per node


def get_next_qedge(qgraph, bound_counts=None, scan_costs=None):
    """Get next qedge to solve.

    Without ``scan_costs`` the choice rests on estimates alone: how pinned
    each end of an edge is expected to be, from constants standing for the
    graph's size and mean degree (``N``, ``R``).

    With ``scan_costs`` the edges that can be traversed now -- those with a
    bound end -- are ranked by what traversing them reads, which the graph
    knows exactly, and the cheapest is taken; the estimate only breaks ties.
    Traversing an edge binds both its ends to the nodes it found, so the
    edges left for later only get cheaper: a hub's neighbourhood is never
    read while a smaller way into the same qnode remains, and when its turn
    comes it is read from whichever end is by then the smaller.

    Args:
        qgraph: The (remaining) query graph.
        bound_counts: Optional ``{qnode_id: n}`` giving the number of graph
            nodes already bound to a qnode, for callers that track bindings
            outside the qgraph.  Overrides the count derived from that
            qnode's ``ids``.
        scan_costs: Optional ``{qnode_id: edges}`` for every bound qnode:
            how many graph edges a traversal from its bound nodes reads
            (their summed degree).  A qnode absent from it is unbound.

    Returns:
        ``(qedge_id, qedge)``

    Two pinned ends tie on the estimate, so the first edge listed is taken,
    whichever end is the hub; the scan costs tell them apart:

    >>> qgraph = {
    ...     "nodes": {"hub": {"ids": ["X:1"]}, "mid": {}, "leaf": {"ids": ["X:2"]}},
    ...     "edges": {
    ...         "e0": {"subject": "hub", "object": "mid"},
    ...         "e1": {"subject": "mid", "object": "leaf"},
    ...     },
    ... }
    >>> get_next_qedge(qgraph)[0]
    'e0'
    >>> get_next_qedge(qgraph, scan_costs={"hub": 1_000_000, "leaf": 12})[0]
    'e1'
    """
    num_ids = get_num_ids(qgraph)
    if bound_counts:
        num_ids.update(
            (qnode_id, n) for qnode_id, n in bound_counts.items() if qnode_id in num_ids
        )
    adjacency_mat = get_adjacency_matrix(qgraph)
    pinnednesses = {
        qnode_id: -compute_log_expected_n(adjacency_mat, num_ids, qnode_id)
        for qnode_id in qgraph["nodes"]
    }
    efforts = {
        qedge_id: math.log(num_ids[qedge["subject"]])
        + math.log(num_ids[qedge["object"]])
        for qedge_id, qedge in qgraph["edges"].items()
    }
    edge_priorities = {
        qedge_id: pinnednesses[qedge["subject"]]
        + pinnednesses[qedge["object"]]
        - efforts[qedge_id]
        for qedge_id, qedge in qgraph["edges"].items()
    }
    candidates = edge_priorities
    if scan_costs:
        edge_costs = {
            qedge_id: min(
                scan_costs.get(qedge["subject"], math.inf),
                scan_costs.get(qedge["object"], math.inf),
            )
            for qedge_id, qedge in qgraph["edges"].items()
        }
        cheapest = min(edge_costs.values())
        # With no end bound anywhere, the estimate chooses as it always has.
        if cheapest < math.inf:
            candidates = {
                qedge_id: priority
                for qedge_id, priority in edge_priorities.items()
                if edge_costs[qedge_id] == cheapest
            }
    qedge_id = max(candidates, key=candidates.__getitem__)
    return qedge_id, qgraph["edges"][qedge_id]


def get_pinnedness(qgraph, qnode_id):
    """Get pinnedness of each node."""
    adjacency_mat = get_adjacency_matrix(qgraph)
    num_ids = get_num_ids(qgraph)
    return -compute_log_expected_n(
        adjacency_mat,
        num_ids,
        qnode_id,
    )


def compute_log_expected_n(adjacency_mat, num_ids, qnode_id, last=None, level=0):
    """Compute the log of the expected number of unique knodes bound to the specified qnode in the final results."""
    log_expected_n = math.log(num_ids[qnode_id])
    if level < 10:
        for neighbor, num_edges in adjacency_mat[qnode_id].items():
            if neighbor == last:
                continue
            # ignore contributions >0 - edges should only _further_ constrain n
            log_expected_n += num_edges * min(
                max(
                    compute_log_expected_n(
                        adjacency_mat,
                        num_ids,
                        neighbor,
                        qnode_id,
                        level + 1,
                    ),
                    0,
                )
                + math.log(R / N),
                0,
            )
    return log_expected_n


def get_adjacency_matrix(qgraph):
    """Get adjacency matrix."""
    A = defaultdict(lambda: defaultdict(int))
    for qedge in qgraph["edges"].values():
        A[qedge["subject"]][qedge["object"]] += 1
        A[qedge["object"]][qedge["subject"]] += 1
    return A


def get_num_ids(qgraph):
    """Get the number of ids bound to each node (``N`` for an unpinned node).

    Reads the counts without copying the id lists, which after a traversal
    step can hold every node the step discovered.

    >>> get_num_ids({"nodes": {
    ...     "a": {"ids": ["X:1", "X:2"]},
    ...     "b": {},
    ...     "c": {"set_interpretation": "MANY", "member_ids": ["X:3"]},
    ... }})
    {'a': 2, 'b': 1000000, 'c': 1}
    """
    return {qnode_id: _num_ids(qnode) for qnode_id, qnode in qgraph["nodes"].items()}


def _num_ids(qnode):
    """Count the ids bound to one qnode, treating a multi-curie qnode by its members."""
    if (
        qnode.get("set_interpretation") == "MANY"
        and len(qnode.get("member_ids") or []) > 0
    ):
        return len(qnode["member_ids"])
    if qnode.get("ids") is not None:
        return len(qnode["ids"])
    return N


def connected_edges(qgraph, node_id):
    """Find edges connected to node."""
    outgoing = []
    incoming = []
    for edge_id, edge in qgraph["edges"].items():
        if node_id == edge["subject"]:
            outgoing.append(edge_id)
        if node_id == edge["object"]:
            incoming.append(edge_id)
    return outgoing, incoming


def remove_orphaned(qgraph):
    """Remove nodes with degree 0."""
    qgraph["nodes"] = {
        node_id: node
        for node_id, node in qgraph["nodes"].items()
        if any(connected_edges(qgraph, node_id))
    }
