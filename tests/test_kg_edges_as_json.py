"""Knowledge-graph edges written straight to JSON (``kg_edges_as_json``).

With results written as JSON, the edges can be too: the whole
``knowledge_graph.edges`` object as ``bytes``, each Edge put together from
its stored parts -- interned sources and qualifiers encoded once each, the
attributes as stored -- without a dict per edge.  What is served must not
change by a byte; ``tests/test_results_as_json.py`` checks that across the
query shapes, and this file the rest of the contract.
"""

import orjson
import pytest

from gandalf.search import lookup
from gandalf.trapi import (
    add_knowledge_graph_edges,
    edge_attributes,
    knowledge_graph_edges,
    to_fragments,
)
from tests.search_fixtures import graph  # noqa: F401
from tests.test_source_record_urls import QUERY as URLS_QUERY
from tests.test_source_record_urls import graph as urls_graph  # noqa: F401
from tests.test_source_record_urls import kgx  # noqa: F401

# Metformin treats diabetes mellitus directly, and type 2 diabetes, a
# subclass of it: real edges and edges inferred from them.
QUERY = {
    "message": {
        "query_graph": {
            "nodes": {
                "n0": {"ids": ["CHEBI:6801"]},
                "n1": {"ids": ["MONDO:0005015"]},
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

AS_JSON = {
    "attributes_as_json": True,
    "results_as_json": True,
    "kg_edges_as_json": True,
}


def _served(response: dict) -> bytes:
    to_fragments(response)
    return orjson.dumps(response["message"])


@pytest.mark.parametrize("dehydrated", [False, True])
def test_edges_are_one_json_object(graph, bmt, dehydrated):  # noqa: F811
    response = lookup(graph, QUERY, bmt=bmt, dehydrated=dehydrated, **AS_JSON)
    edges = response["message"]["knowledge_graph"]["edges"]
    assert type(edges) is bytes

    reference = lookup(graph, QUERY, bmt=bmt, dehydrated=dehydrated)
    expected = reference["message"]["knowledge_graph"]["edges"]
    assert expected
    assert orjson.loads(edges) == expected
    assert list(orjson.loads(edges)) == list(expected), "in the same order"
    assert _served(response) == orjson.dumps(reference["message"])


def test_edges_stay_a_dict_unless_results_are_written_too(graph, bmt):  # noqa: F811
    response = lookup(graph, QUERY, bmt=bmt, kg_edges_as_json=True)
    assert type(response["message"]["knowledge_graph"]["edges"]) is dict


def test_a_full_response_needs_attributes_as_json(graph, bmt):  # noqa: F811
    """The edges are put together from the attributes' stored JSON."""
    response = lookup(
        graph, QUERY, bmt=bmt, results_as_json=True, kg_edges_as_json=True
    )
    assert type(response["message"]["knowledge_graph"]["edges"]) is dict


def test_no_results_no_edges(graph, bmt):  # noqa: F811
    query = {
        "message": {
            "query_graph": {
                "nodes": {
                    "n0": {"ids": ["CHEBI:6801"]},
                    "n1": {"ids": ["HP:0001943"]},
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
    response = lookup(graph, query, bmt=bmt, **AS_JSON)
    assert not response["message"]["results"]
    assert knowledge_graph_edges(response) == {}


def test_edges_are_read_and_changed_through_the_accessor(graph, bmt):  # noqa: F811
    response = lookup(graph, QUERY, bmt=bmt, **AS_JSON)
    reference = lookup(graph, QUERY, bmt=bmt)
    added = {"attribute_type_id": "biolink:has_count", "value": 7}

    edges = knowledge_graph_edges(response)
    assert type(edges) is dict
    assert response["message"]["knowledge_graph"]["edges"] is edges
    for message_edges in (edges, reference["message"]["knowledge_graph"]["edges"]):
        for edge in message_edges.values():
            edge_attributes(edge).append(added)
    assert _served(response) == orjson.dumps(reference["message"])


def test_edges_are_added_without_reading_the_rest(graph, bmt):  # noqa: F811
    response = lookup(graph, QUERY, bmt=bmt, **AS_JSON)
    reference = lookup(graph, QUERY, bmt=bmt)
    more = {
        "extra:1": {
            "subject": "CHEBI:6801",
            "predicate": "biolink:related_to",
            "object": "MONDO:0005015",
        }
    }

    add_knowledge_graph_edges(response, more)
    assert type(response["message"]["knowledge_graph"]["edges"]) is bytes
    reference["message"]["knowledge_graph"]["edges"].update(more)
    assert _served(response) == orjson.dumps(reference["message"])


def test_record_urls_go_back_into_each_edges_sources(urls_graph, bmt):  # noqa: F811
    response = lookup(urls_graph, URLS_QUERY, bmt=bmt, **AS_JSON)
    reference = lookup(urls_graph, URLS_QUERY, bmt=bmt)
    edges = response["message"]["knowledge_graph"]["edges"]
    assert type(edges) is bytes and b"source_record_urls" in edges
    assert _served(response) == orjson.dumps(reference["message"])
