"""Tests: a subclass match more than one ``subclass_of`` edge deep.

With ``subclass_depth`` above 1, an edge to a class several levels below the
pinned one supports an inferred edge through the whole chain of
``subclass_of`` edges between them.  Each edge of the chain goes in the
knowledge graph as it is stored, with the classes in between, and the
support graph lists all of them.

Test graph relationships used:
- CHEBI:6801 (Metformin) --treats--> MONDO:0005148 (Type 2 Diabetes)
- CHEBI:6801 (Metformin) --treats--> MONDO:0005015 (Diabetes Mellitus)
- MONDO:0005148 --subclass_of--> MONDO:0005015
- MONDO:0005015 --subclass_of--> MONDO:0004995
"""

import pytest

from gandalf.search import lookup
from gandalf.trapi import response_results
from tests.search_fixtures import graph  # noqa: F401

T2D_TREATS = "CHEBI:6801-biolink:treats-MONDO:0005148-drugcentral"
DIABETES_TREATS = "CHEBI:6801-biolink:treats-MONDO:0005015-drugcentral"
T2D_IS_DIABETES = "MONDO:0005148-biolink:subclass_of-MONDO:0005015-mondo"
DIABETES_IS_TOP = "MONDO:0005015-biolink:subclass_of-MONDO:0004995-mondo"

AS_JSON = pytest.mark.parametrize("results_as_json", [False, True])


def _lookup(graph, bmt, disease_ids, results_as_json, **kwargs):  # noqa: F811
    query = {
        "message": {
            "query_graph": {
                "nodes": {
                    "n0": {"ids": ["CHEBI:6801"]},
                    "n1": {"ids": disease_ids},
                },
                "edges": {
                    "e0": {
                        "subject": "n0",
                        "object": "n1",
                        "predicates": ["biolink:treats"],
                    },
                },
            },
        },
    }
    response = lookup(
        graph,
        query,
        bmt=bmt,
        subclass=True,
        subclass_depth=2,
        results_as_json=results_as_json,
        **kwargs,
    )
    return response["message"], response_results(response)


def _bound(results, superclass):
    """The edge ids of the result that binds n1 to *superclass*."""
    (result,) = [r for r in results if r["node_bindings"]["n1"]["ids"] == [superclass]]
    return result["analyses"][0]["edge_bindings"]["e0"]["ids"]


@AS_JSON
def test_support_graph_lists_the_whole_chain(graph, bmt, results_as_json):  # noqa: F811
    message, results = _lookup(graph, bmt, ["MONDO:0004995"], results_as_json)
    inferred = "_".join([T2D_TREATS, T2D_IS_DIABETES, DIABETES_IS_TOP])

    assert inferred in _bound(results, "MONDO:0004995")
    assert message["auxiliary_graphs"][f"aux_{inferred}"] == {
        "edges": [T2D_TREATS, T2D_IS_DIABETES, DIABETES_IS_TOP]
    }
    edge = message["knowledge_graph"]["edges"][inferred]
    assert (edge["subject"], edge["object"]) == ("CHEBI:6801", "MONDO:0004995")


@AS_JSON
def test_a_match_one_edge_deep_keeps_its_one_edge(
    graph, bmt, results_as_json
):  # noqa: F811
    message, results = _lookup(graph, bmt, ["MONDO:0004995"], results_as_json)
    inferred = "_".join([DIABETES_TREATS, DIABETES_IS_TOP])

    assert inferred in _bound(results, "MONDO:0004995")
    assert message["auxiliary_graphs"][f"aux_{inferred}"] == {
        "edges": [DIABETES_TREATS, DIABETES_IS_TOP]
    }


@AS_JSON
@pytest.mark.parametrize("dehydrated", [False, True])
@pytest.mark.parametrize(
    "disease_ids",
    [["MONDO:0004995"], ["MONDO:0004995", "MONDO:0005015"]],
    ids=["top_pinned", "top_and_middle_pinned"],
)
def test_chain_edges_are_filed_as_stored(
    graph, bmt, results_as_json, dehydrated, disease_ids
):  # noqa: F811
    """Each subclass_of edge keeps its own ends -- also the edge out of the
    child, which a match two deep and a match one deep can share."""
    message, _results = _lookup(
        graph, bmt, disease_ids, results_as_json, dehydrated=dehydrated
    )
    kg = message["knowledge_graph"]

    for edge_id, subject, obj in [
        (T2D_IS_DIABETES, "MONDO:0005148", "MONDO:0005015"),
        (DIABETES_IS_TOP, "MONDO:0005015", "MONDO:0004995"),
    ]:
        edge = kg["edges"][edge_id]
        assert (edge["subject"], edge["predicate"], edge["object"]) == (
            subject,
            "biolink:subclass_of",
            obj,
        )
    assert {"MONDO:0005148", "MONDO:0005015", "MONDO:0004995"} <= set(kg["nodes"])


@AS_JSON
def test_the_class_in_between_is_in_the_knowledge_graph(
    graph, bmt, results_as_json
):  # noqa: F811
    """Even when no path goes through it: only its subclass is treated."""
    query = {
        "message": {
            "query_graph": {
                "nodes": {
                    "n0": {"ids": ["CHEBI:6801"]},
                    "n1": {"ids": ["MONDO:0004995"]},
                },
                "edges": {
                    "e0": {
                        "subject": "n0",
                        "object": "n1",
                        "predicates": ["biolink:ameliorates_condition"],
                    },
                },
            },
        },
    }
    response = lookup(
        graph,
        query,
        bmt=bmt,
        subclass=True,
        subclass_depth=2,
        results_as_json=results_as_json,
    )
    kg = response["message"]["knowledge_graph"]
    assert response_results(response)
    middle = kg["nodes"]["MONDO:0005015"]
    assert middle["categories"]
    assert kg["edges"][DIABETES_IS_TOP]["sources"]


@AS_JSON
def test_every_edge_and_node_referenced_exists(
    graph, bmt, results_as_json
):  # noqa: F811
    message, results = _lookup(
        graph, bmt, ["MONDO:0004995", "MONDO:0005015"], results_as_json
    )
    kg = message["knowledge_graph"]
    for result in results:
        for edge_id in result["analyses"][0]["edge_bindings"]["e0"]["ids"]:
            assert edge_id in kg["edges"]
    for aux in message["auxiliary_graphs"].values():
        for edge_id in aux["edges"]:
            edge = kg["edges"][edge_id]
            assert edge["subject"] in kg["nodes"]
            assert edge["object"] in kg["nodes"]
