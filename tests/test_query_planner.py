"""The query planner's choice of the next edge to traverse."""

import itertools

import pytest

from gandalf.query_planner import get_next_qedge
from gandalf.search import lookup
from gandalf.trapi import response_results
from tests.search_fixtures import graph  # noqa: F401


def _qgraph(nodes, edges):
    return {
        "nodes": {qnode_id: dict(qnode) for qnode_id, qnode in nodes.items()},
        "edges": {
            qedge_id: {"subject": subj, "object": obj}
            for qedge_id, (subj, obj) in edges.items()
        },
    }


PINNED = {"ids": ["X:1"]}
CHAIN = _qgraph(
    {"a": PINNED, "b": {}, "c": {}, "d": PINNED},
    {"ab": ("a", "b"), "bc": ("b", "c"), "cd": ("c", "d")},
)


@pytest.mark.parametrize(
    "scan_costs, expected",
    [
        # The smaller neighbourhood is read first, whichever end it is at
        ({"a": 10, "d": 1_000_000}, "ab"),
        ({"a": 1_000_000, "d": 10}, "cd"),
        # An edge with both ends bound costs what its cheaper end does: the
        # edges of the cheapest qnode tie, and the estimate picks among them
        ({"a": 500, "b": 20, "c": 300, "d": 400}, "ab"),
        ({"a": 500, "b": 200, "c": 30, "d": 400}, "cd"),
        # A pinned qnode the graph has no node for ends the query at once
        ({"a": 0, "d": 7}, "ab"),
    ],
)
def test_cheapest_traversal_first(scan_costs, expected):
    assert get_next_qedge(CHAIN, scan_costs=scan_costs)[0] == expected


def test_an_edge_with_no_bound_end_is_never_chosen():
    """Only bound qnodes have a scan cost, and only their edges can be
    traversed: the middle edge waits however the estimate ranks it."""
    for cost_a, cost_d in itertools.product([1, 10**9], repeat=2):
        qedge_id, _ = get_next_qedge(CHAIN, scan_costs={"a": cost_a, "d": cost_d})
        assert qedge_id in {"ab", "cd"}


def test_equal_costs_fall_back_to_the_estimate():
    """With nothing to tell two traversals apart, the estimate's choice
    stands: here the edge between the two bound qnodes."""
    qgraph = _qgraph(
        {"a": PINNED, "b": PINNED, "c": {}}, {"bc": ("b", "c"), "ab": ("a", "b")}
    )
    assert get_next_qedge(qgraph)[0] == "ab"
    assert get_next_qedge(qgraph, scan_costs={"a": 5, "b": 5})[0] == "ab"


def test_without_scan_costs_the_estimate_decides():
    assert get_next_qedge(CHAIN)[0] == get_next_qedge(CHAIN, scan_costs={})[0] == "ab"


def _result_keys(response):
    return sorted(
        tuple(
            (qnode_id, tuple(binding["ids"]))
            for qnode_id, binding in sorted(result["node_bindings"].items())
        )
        for result in response_results(response)
    )


@pytest.mark.parametrize("subclass", [True, False])
def test_results_do_not_depend_on_the_order_edges_are_listed(graph, bmt, subclass):
    """The plan follows the graph, not the query's spelling: a two-ended
    query answers the same whichever edge is listed first and whichever way
    round its edges are written."""
    nodes = {
        "chem": {"ids": ["CHEBI:6801"]},
        "gene": {"categories": ["biolink:Gene"]},
        "disease": {"ids": ["MONDO:0005148"]},
    }
    edge_sets = [
        {
            "e0": {"subject": "chem", "object": "gene"},
            "e1": {"subject": "gene", "object": "disease"},
        },
        {
            "e1": {"subject": "disease", "object": "gene"},
            "e0": {"subject": "gene", "object": "chem"},
        },
    ]
    answers = []
    for edges in edge_sets:
        for qedge in edges.values():
            qedge["predicates"] = ["biolink:related_to"]
        query = {"message": {"query_graph": {"nodes": nodes, "edges": edges}}}
        response = lookup(graph, query, bmt=bmt, subclass=subclass)
        answers.append(_result_keys(response))
        assert len(answers[-1]) > 0
    assert answers[0] == answers[1]
