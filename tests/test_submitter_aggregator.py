"""An allowed submitter is named as an aggregator on every edge it is sent.

A query whose top-level TRAPI ``submitter`` starts with a prefix in
``settings.submitter_aggregators`` (Retriever's ``retriever_for_<its
submitter>``, credited to ``infores:retriever``, by default) gets,
on every knowledge-graph edge, an ``aggregator_knowledge_source`` for that
submitter upstream of Gandalf's own, so the submitter can pass the edges on
without rewriting their sources.
"""

import copy

import orjson
import pytest

from gandalf.config import settings
from gandalf.execute import run_query
from tests.search_fixtures import graph  # noqa: F401
from tests.test_trapi_conformance import assert_valid_trapi, one_hop

RETRIEVER = "infores:retriever"
SUBMITTER = "retriever_for_infores:ars"


def query(submitter=None, **parameters) -> dict:
    raw = one_hop()
    if submitter is not None:
        raw["submitter"] = submitter
    if parameters:
        raw["parameters"] = parameters
    return raw


def edges(response) -> dict:
    return response["message"]["knowledge_graph"]["edges"]


def run(graph, bmt, raw):  # noqa: F811
    return run_query(graph, bmt, raw, as_json=False)


def test_retriever_is_the_first_source_of_every_edge(graph, bmt):  # noqa: F811
    response = run(graph, bmt, query(SUBMITTER))
    assert edges(response)
    for edge in edges(response).values():
        first, *rest = edge["sources"]
        assert first == {
            "resource_id": RETRIEVER,
            "resource_role": "aggregator_knowledge_source",
            "upstream_resource_ids": [settings.infores],
        }
        # Gandalf's own stays the top of the rest of the chain.
        assert rest[0]["resource_id"] == settings.infores
    assert_valid_trapi(orjson.loads(orjson.dumps(response)))


def test_other_and_missing_submitters_change_nothing(graph, bmt):  # noqa: F811
    plain = run(graph, bmt, query())
    for submitter in (
        "infores:ars",
        "infores:retriever",
        "retriever",
        "my_retriever_for_x",
        "",
    ):
        response = run(graph, bmt, query(submitter))
        assert edges(response) == edges(plain), submitter


def test_the_graph_is_not_changed_for_the_next_query(graph, bmt):  # noqa: F811
    """Source lists are shared with the graph's pools: they are copied."""
    before = copy.deepcopy(edges(run(graph, bmt, query())))
    run(graph, bmt, query(SUBMITTER))
    assert edges(run(graph, bmt, query())) == before


def test_disabled_when_the_setting_is_empty(graph, bmt, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "submitter_aggregators", "")
    for edge in edges(run(graph, bmt, query(SUBMITTER))).values():
        assert all(s["resource_id"] != RETRIEVER for s in edge["sources"])


def test_subclass_inferred_edges_get_it_too(graph, bmt):  # noqa: F811
    raw = one_hop(predicate="biolink:treats", object_node="MONDO:0005015")
    raw["submitter"] = SUBMITTER
    response = run(graph, bmt, raw)
    inferred = [
        e
        for e in edges(response).values()
        if e.get("knowledge_level") == "logical_entailment"
    ]
    assert inferred, "the fixture should infer an edge through subclass"
    for edge in inferred:
        assert edge["sources"][0]["resource_id"] == RETRIEVER
        assert edge["sources"][0]["upstream_resource_ids"] == [settings.infores]


@pytest.mark.parametrize("submitter", [SUBMITTER, None])
def test_dehydrated_edges_carry_no_sources(graph, bmt, submitter):  # noqa: F811
    response = run(graph, bmt, query(submitter, dehydrated=True))
    assert edges(response)
    assert all("sources" not in e for e in edges(response).values())


def test_rehydration_adds_it(graph, bmt):  # noqa: F811
    dehydrated = run(graph, bmt, query(dehydrated=True))
    raw = {
        "submitter": SUBMITTER,
        "message": dehydrated["message"],
        "parameters": {"rehydrate": True},
    }
    response = run(graph, bmt, raw)
    assert edges(response)
    for edge in edges(response).values():
        assert edge["sources"][0]["resource_id"] == RETRIEVER


def test_an_edge_already_naming_retriever_is_left_alone(graph, bmt):  # noqa: F811
    response = run(graph, bmt, query(SUBMITTER))
    raw = {
        "submitter": SUBMITTER,
        "message": response["message"],
        "parameters": {"rehydrate": True},
    }
    again = run(graph, bmt, raw)
    for edge in edges(again).values():
        assert [s["resource_id"] for s in edge["sources"]].count(RETRIEVER) == 1
