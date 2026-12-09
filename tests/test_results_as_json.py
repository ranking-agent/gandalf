"""Single-path results written straight to JSON serialize to the same bytes.

``lookup(results_as_json=True)`` writes each single-path result from a
template instead of building it as dicts.  Every query below must serialize
to exactly the bytes the dict path gives -- results, their order, and the
knowledge graph's key order -- whatever the block size.
"""

import importlib

import asyncio

import orjson
import pytest

import gandalf.execute as gandalf_execute

from gandalf.execute import orjson_default

from tests.search_fixtures import bare_request, graph  # noqa: F401
from tests.test_single_path_fast_path import (  # noqa: F401
    DIABETES,
    HYPOGLYCEMIA,
    INSR,
    METFORMIN,
    PPARG,
    T2D,
    TARGET,
    TWO_HOP_MIXED,
    UMBRELLA,
    _edge,
    _query,
    multi_child_graph,
)

from gandalf.edge_id_store import EdgeIdStore
from gandalf.search import lookup
from gandalf.trapi import response_results, to_fragments

lookup_module = importlib.import_module("gandalf.search.lookup")

QUERIES = {
    "two_hop_mixed": TWO_HOP_MIXED,
    "direct_and_inferred": _query(
        {"n0": {"ids": [METFORMIN]}, "n1": {"ids": [DIABETES]}},
        {"e0": _edge("n0", "n1", "biolink:treats")},
    ),
    "inferred_only": _query(
        {"n0": {"ids": [DIABETES]}, "n1": {"ids": [HYPOGLYCEMIA]}},
        {"e0": _edge("n0", "n1", "biolink:has_phenotype")},
    ),
    "batch": _query(
        {"n0": {"ids": [METFORMIN]}, "n1": {"categories": ["biolink:Gene"]}},
        {"e0": _edge("n0", "n1", "biolink:affects")},
    ),
    "all": _query(
        {
            "n0": {"ids": [METFORMIN]},
            "n1": {"ids": [PPARG, INSR], "set_interpretation": "ALL"},
        },
        {"e0": _edge("n0", "n1", "biolink:affects")},
    ),
    "collate": _query(
        {
            "n0": {"ids": [METFORMIN]},
            "n1": {"categories": ["biolink:Gene"], "set_interpretation": "COLLATE"},
        },
        {"e0": _edge("n0", "n1", "biolink:affects")},
    ),
    "symmetric": _query(
        {"n0": {"ids": [INSR]}, "n1": {"categories": ["biolink:Gene"]}},
        {"e0": _edge("n0", "n1", "biolink:interacts_with")},
    ),
    "inverse": _query(
        {"n0": {"ids": [T2D]}, "n1": {"ids": [METFORMIN]}},
        {"e0": _edge("n0", "n1", "biolink:treated_by")},
    ),
    "related_to": _query(
        {"n0": {"ids": [METFORMIN]}, "n1": {"ids": [T2D]}},
        {"e0": _edge("n0", "n1", "biolink:related_to")},
    ),
    "two_hop_related_to": _query(
        {"n0": {"ids": [METFORMIN]}, "n1": {}, "n2": {"ids": [T2D]}},
        {
            "e0": _edge("n0", "n1", "biolink:related_to"),
            "e1": _edge("n1", "n2", "biolink:related_to"),
        },
    ),
}

SIBLING_QUERIES = {
    "sibling_one_hop": _query(
        {"n0": {"ids": [UMBRELLA]}, "n1": {"ids": [TARGET]}},
        {"e0": _edge("n0", "n1", "biolink:has_phenotype")},
    ),
    "sibling_two_hop": _query(
        {
            "n0": {"ids": ["CHEBI:9999"]},
            "n1": {"ids": [TARGET]},
            "n2": {"ids": [UMBRELLA]},
        },
        {
            "e0": _edge("n0", "n1", "biolink:treats"),
            "e1": _edge("n2", "n1", "biolink:has_phenotype"),
        },
    ),
}


def _served(response: dict) -> tuple:
    """The message as the server serializes it, plus the KG key order."""
    to_fragments(response)
    message = response["message"]
    data = orjson.dumps(message)
    return (
        data,
        list(message["knowledge_graph"]["nodes"]),
        # As served: the edges may be one Fragment by now.
        list(orjson.loads(data)["knowledge_graph"]["edges"]),
        list(message.get("auxiliary_graphs", {})),
    )


def _check(monkeypatch, graph, query, bmt, block, **kwargs):  # noqa: F811
    kwargs["attributes_as_json"] = True
    reference = lookup(graph, query, bmt=bmt, **kwargs)
    monkeypatch.setattr(lookup_module, "_RESULTS_BLOCK", block)
    # Small chunks, so results are joined and sliced across chunk boundaries.
    monkeypatch.setattr(lookup_module, "_JSON_CHUNK", 3)
    response = lookup(graph, query, bmt=bmt, results_as_json=True, **kwargs)
    written = [r for r in response["message"]["results"] if type(r) is bytes]
    assert _served(response) == _served(reference)
    # ...and with the knowledge-graph edges written as JSON too.
    with_edges = lookup(
        graph, query, bmt=bmt, results_as_json=True, kg_edges_as_json=True, **kwargs
    )
    edges = with_edges["message"]["knowledge_graph"]["edges"]
    if written:
        assert type(edges) is bytes
    assert _served(with_edges) == _served(reference)
    return written


@pytest.mark.parametrize("block", [1, 2, 4096])
@pytest.mark.parametrize("dehydrated", [False, True])
@pytest.mark.parametrize("subclass", [False, True])
@pytest.mark.parametrize("name", list(QUERIES))
def test_same_bytes_as_dicts(
    monkeypatch, graph, bmt, name, subclass, dehydrated, block  # noqa: F811
):
    written = _check(
        monkeypatch,
        graph,
        QUERIES[name],
        bmt,
        block,
        subclass=subclass,
        dehydrated=dehydrated,
    )
    if name in ("all", "collate"):
        assert not written, "ALL/COLLATE queries stay on dicts"


@pytest.mark.parametrize("block", [1, 4096])
@pytest.mark.parametrize("dehydrated", [False, True])
@pytest.mark.parametrize("name", list(SIBLING_QUERIES))
def test_same_bytes_with_sibling_subclasses(
    monkeypatch, multi_child_graph, bmt, name, dehydrated, block  # noqa: F811
):
    _check(
        monkeypatch,
        multi_child_graph,
        SIBLING_QUERIES[name],
        bmt,
        block,
        subclass=True,
        subclass_depth=1,
        dehydrated=dehydrated,
    )


def test_mixed_results_keep_their_order(monkeypatch, graph, bmt):  # noqa: F811
    """Written results and dict results interleave in the list, in order."""
    monkeypatch.setattr(lookup_module, "_RESULTS_BLOCK", 4096)
    # Multi-path results to the loop, so this query mixes the two kinds.
    monkeypatch.setattr(lookup_module, "_MULTI_PATH_JSON", False)
    response = lookup(graph, TWO_HOP_MIXED, bmt=bmt, results_as_json=True)
    kinds = [type(r) for r in response["message"]["results"]]
    assert bytes in kinds and dict in kinds


@pytest.mark.parametrize("multi_path_json", [False, True])
@pytest.mark.parametrize("block", [1, 4096])
@pytest.mark.parametrize("dehydrated", [False, True])
@pytest.mark.parametrize("subclass", [False, True])
@pytest.mark.parametrize("name", list(QUERIES))
def test_same_bytes_with_and_without_multi_path_json(
    monkeypatch, graph, bmt, name, subclass, dehydrated, block, multi_path_json
):  # noqa: F811
    """Writing multi-path results as JSON changes nothing, either way."""
    monkeypatch.setattr(lookup_module, "_MULTI_PATH_JSON", multi_path_json)
    _check(
        monkeypatch,
        graph,
        QUERIES[name],
        bmt,
        block,
        subclass=subclass,
        dehydrated=dehydrated,
    )


def test_multi_path_results_are_written_as_json(monkeypatch, graph, bmt):  # noqa: F811
    """A multi-path result needing no inferred edge is written, not built."""
    written = _check(monkeypatch, graph, TWO_HOP_MIXED, bmt, 4096)
    response = lookup(
        graph, TWO_HOP_MIXED, bmt=bmt, results_as_json=True, attributes_as_json=True
    )
    assert all(type(r) is bytes for r in response["message"]["results"])
    bindings = [
        len(binding["ids"])
        for result in response_results(response)
        for binding in result["analyses"][0]["edge_bindings"].values()
    ]
    assert written and max(bindings) > 1, "the query should have a multi-path result"


# ---------------------------------------------------------------------------
# Edges without IDs, and IDs shared between edges: left to the loop
# ---------------------------------------------------------------------------


@pytest.fixture
def counting_uuids(monkeypatch):
    """Deterministic uuid4s, so both modes name ID-less edges alike."""
    import uuid

    def reset():
        counter = iter(range(10**6))
        monkeypatch.setattr(
            lookup_module.uuid, "uuid4", lambda: uuid.UUID(int=next(counter))
        )

    return reset


def _with_ids(monkeypatch, graph, change) -> None:  # noqa: F811
    """Give *graph* an edge-ID store holding ``change(edge_index, id)`` for
    every edge."""
    store = graph.edge_id_store
    ids = [change(i, store.get(i)) for i in range(len(store))]
    monkeypatch.setattr(graph, "edge_id_store", EdgeIdStore.from_ids(ids))


def _query_edge_ids(response: dict) -> set:
    """The original IDs of the edges a response's knowledge graph holds."""
    return set(response["message"]["knowledge_graph"]["edges"])


def test_edges_without_ids(monkeypatch, graph, bmt, counting_uuids):  # noqa: F811
    """An edge without an ID gets a fresh one per result, so its results go
    to the loop; the others are still written as JSON."""
    _with_ids(monkeypatch, graph, lambda i, eid: eid if i % 2 else None)
    query = QUERIES["batch"]
    counting_uuids()
    reference = lookup(graph, query, bmt=bmt, attributes_as_json=True)
    counting_uuids()
    response = lookup(
        graph, query, bmt=bmt, attributes_as_json=True, results_as_json=True
    )
    kinds = {type(r) for r in response["message"]["results"]}
    assert kinds == {bytes, dict}
    assert _served(response) == _served(reference)


def test_shared_edge_ids_fall_back_to_dicts(monkeypatch, graph, bmt):  # noqa: F811
    """Two edges under one ID would share a KG entry: every result is then
    built by the loop, as without results_as_json.  The two need not both be
    in results that could be written as JSON."""
    query = QUERIES["batch"]
    used = sorted(_query_edge_ids(lookup(graph, query, bmt=bmt)))
    _with_ids(monkeypatch, graph, lambda i, eid: used[0] if eid == used[1] else eid)
    assert not graph.edge_id_store.unique
    reference = lookup(graph, query, bmt=bmt, attributes_as_json=True)
    response = lookup(
        graph, query, bmt=bmt, attributes_as_json=True, results_as_json=True
    )
    assert all(type(r) is dict for r in response["message"]["results"])
    assert _served(response) == _served(reference)


def test_ids_shared_outside_the_query_keep_json(monkeypatch, graph, bmt):  # noqa: F811
    """A graph whose IDs are not all unique still writes JSON for a query
    whose own edges' IDs are."""
    query = QUERIES["batch"]

    def kinds() -> list:
        response = lookup(
            graph, query, bmt=bmt, attributes_as_json=True, results_as_json=True
        )
        return [type(r) for r in response["message"]["results"]]

    unique_kinds = kinds()
    assert bytes in unique_kinds
    used = _query_edge_ids(lookup(graph, query, bmt=bmt))
    every_id = {graph.get_edge_id(i) for i in range(len(graph.fwd_targets))}
    others = sorted(every_id - used)
    _with_ids(monkeypatch, graph, lambda i, eid: others[0] if eid == others[1] else eid)
    assert not graph.edge_id_store.unique
    assert kinds() == unique_kinds
    reference = lookup(graph, query, bmt=bmt, attributes_as_json=True)
    response = lookup(
        graph, query, bmt=bmt, attributes_as_json=True, results_as_json=True
    )
    assert _served(response) == _served(reference)


def test_response_results_decodes_in_place(graph, bmt):  # noqa: F811
    query = TWO_HOP_MIXED
    reference = lookup(graph, query, bmt=bmt, attributes_as_json=True)
    response = lookup(
        graph, query, bmt=bmt, attributes_as_json=True, results_as_json=True
    )
    results = response_results(response)
    assert all(type(r) is dict for r in results)
    assert response["message"]["results"] is results
    assert results == reference["message"]["results"]

    # Changes to the decoded results are served.
    results[0]["node_bindings"]["n0"] = {"ids": ["CHEBI:changed"]}
    served = orjson.loads(_served(response)[0])
    assert served["results"][0]["node_bindings"]["n0"] == {"ids": ["CHEBI:changed"]}


@pytest.fixture
def server(graph, bmt, monkeypatch):  # noqa: F811
    monkeypatch.setenv("GANDALF_SKIP_PRELOAD", "true")
    monkeypatch.setenv("GANDALF_OTEL_ENABLED", "false")
    from gandalf import server as gandalf_server

    monkeypatch.setattr(gandalf_server, "GRAPH", graph)
    monkeypatch.setattr(gandalf_server, "BMT", bmt)
    return gandalf_server


def test_server_serves_the_same_bytes(server, graph, bmt):  # noqa: F811
    rendered = asyncio.run(
        server.sync_lookup(bare_request(), body=dict(TWO_HOP_MIXED), profile=None)
    )
    served = orjson.dumps(orjson.loads(rendered.body)["message"])
    reference = lookup(graph, TWO_HOP_MIXED, bmt=bmt)
    assert served == orjson.dumps(reference["message"])


def test_server_annotators_read_results(server, monkeypatch):
    seen = []

    def annotate(response, graph, config):
        for result in response_results(response):
            seen.append(type(result))
            result["analyses"][0]["score"] = 0.5

    monkeypatch.setattr(gandalf_execute, "annotate_response", annotate)
    query = dict(TWO_HOP_MIXED, parameters={"annotator_config": {"any": {}}})
    rendered = asyncio.run(server.sync_lookup(bare_request(), body=query, profile=None))
    assert seen and set(seen) == {dict}
    results = orjson.loads(rendered.body)["message"]["results"]
    assert len(results) == len(seen)
    assert all(r["analyses"][0]["score"] == 0.5 for r in results)


def test_validating_server_gets_result_dicts(server, monkeypatch):
    monkeypatch.setattr(server, "_validate", True)
    response = asyncio.run(
        server.sync_lookup(bare_request(), body=dict(TWO_HOP_MIXED), profile=None)
    )
    assert all(type(r) is dict for r in response["message"]["results"])


def test_server_default_serializes_a_stray_block(server):
    block = b'{"node_bindings":{}},{"node_bindings":{}}'
    data = orjson.dumps({"results": [block]}, default=orjson_default)
    assert data == b'{"results":[{"node_bindings":{}},{"node_bindings":{}}]}'


# ---------------------------------------------------------------------------
# Results that bind an inferred edge
# ---------------------------------------------------------------------------


def _jsonl(path, records):
    path.write_text("".join(orjson.dumps(record).decode() + "\n" for record in records))
    return str(path)


@pytest.fixture
def two_hierarchies_graph(tmp_path):
    """Chemicals under one superclass and diseases under another, joined by
    edges between children, between a child and a superclass, between the
    superclasses themselves, and one stored disease-to-chemical."""
    from gandalf.loader import build_graph_from_jsonl

    chemicals = ["CHEBI:1", "CHEBI:11", "CHEBI:12"]
    diseases = ["MONDO:1", "MONDO:11", "MONDO:12"]
    nodes = [
        {"id": node, "name": node, "category": [category]}
        for ids, category in (
            (chemicals, "biolink:ChemicalEntity"),
            (diseases, "biolink:Disease"),
        )
        for node in ids
    ]
    triples = [
        ("CHEBI:11", "biolink:subclass_of", "CHEBI:1"),
        ("CHEBI:12", "biolink:subclass_of", "CHEBI:1"),
        ("MONDO:11", "biolink:subclass_of", "MONDO:1"),
        ("MONDO:12", "biolink:subclass_of", "MONDO:1"),
        ("CHEBI:11", "biolink:treats", "MONDO:11"),
        ("CHEBI:12", "biolink:treats", "MONDO:11"),
        ("CHEBI:11", "biolink:treats", "MONDO:1"),
        ("CHEBI:1", "biolink:treats", "MONDO:12"),
        ("CHEBI:1", "biolink:treats", "MONDO:1"),
        ("CHEBI:1", "biolink:affects", "MONDO:1"),
        ("MONDO:12", "biolink:related_to", "CHEBI:12"),
    ]
    edges = [
        {
            "id": f"edge_{i}",
            "subject": subj,
            "predicate": predicate,
            "object": obj,
            "sources": [
                {
                    "resource_id": "infores:ctd",
                    "resource_role": "primary_knowledge_source",
                }
            ],
            "knowledge_level": "knowledge_assertion",
            "agent_type": "manual_agent",
        }
        for i, (subj, predicate, obj) in enumerate(triples)
    ]
    return build_graph_from_jsonl(
        _jsonl(tmp_path / "edges.jsonl", edges), _jsonl(tmp_path / "nodes.jsonl", nodes)
    )


HIERARCHY_QUERIES = {
    # One result from many paths, expanded at both ends, with direct and
    # inverse matches: inferred edges through one subclass edge and two.
    "both_ends": _query(
        {"n0": {"ids": ["CHEBI:1"]}, "n1": {"ids": ["MONDO:1"]}},
        {"e0": _edge("n0", "n1", "biolink:related_to")},
    ),
    "both_ends_backwards": _query(
        {"n0": {"ids": ["CHEBI:1"]}, "n1": {"ids": ["MONDO:1"]}},
        {"e0": _edge("n1", "n0", "biolink:related_to")},
    ),
    # Children and superclass pinned together: a child is a result of its
    # own and an expansion of its superclass's.
    "children_pinned_too": _query(
        {
            "n0": {"ids": ["CHEBI:1", "CHEBI:11"]},
            "n1": {"ids": ["MONDO:11", "MONDO:1", "MONDO:12"]},
        },
        {"e0": _edge("n0", "n1", "biolink:treats")},
    ),
    "one_end": _query(
        {"n0": {"categories": ["biolink:ChemicalEntity"]}, "n1": {"ids": ["MONDO:1"]}},
        {"e0": _edge("n0", "n1", "biolink:treats")},
    ),
    # Two qedges, each expanded: a result binds two inferred edges.
    "two_edges": _query(
        {"n0": {"ids": ["CHEBI:1"]}, "n1": {"ids": ["MONDO:1"]}},
        {
            "e0": _edge("n0", "n1", "biolink:treats"),
            "e1": _edge("n1", "n0", "biolink:related_to"),
        },
    ),
}


@pytest.mark.parametrize("inferred_json", [False, True])
@pytest.mark.parametrize("multi_path_json", [False, True])
@pytest.mark.parametrize("block", [1, 4096])
@pytest.mark.parametrize("dehydrated", [False, True])
@pytest.mark.parametrize("name", list(HIERARCHY_QUERIES))
def test_same_bytes_with_inferred_edges(
    monkeypatch,
    two_hierarchies_graph,
    bmt,
    name,
    dehydrated,
    block,
    multi_path_json,
    inferred_json,
):
    """Results binding inferred edges serialize the same written or built."""
    monkeypatch.setattr(lookup_module, "_INFERRED_JSON", inferred_json)
    monkeypatch.setattr(lookup_module, "_MULTI_PATH_JSON", multi_path_json)
    written = _check(
        monkeypatch,
        two_hierarchies_graph,
        HIERARCHY_QUERIES[name],
        bmt,
        block,
        dehydrated=dehydrated,
    )
    assert bool(written) or not (inferred_json and multi_path_json)


@pytest.mark.parametrize("name", list(HIERARCHY_QUERIES))
def test_inferred_results_are_written_as_json(two_hierarchies_graph, bmt, name):
    """No result binding an inferred edge is left to the per-result loop."""
    response = lookup(
        two_hierarchies_graph, HIERARCHY_QUERIES[name], bmt=bmt, results_as_json=True
    )
    message = response["message"]
    assert all(type(r) is bytes for r in message["results"])
    inferred = {
        edge_id
        for edge_id, edge in message["knowledge_graph"]["edges"].items()
        if edge["knowledge_level"] == "logical_entailment"
    }
    assert inferred and len(inferred) == len(message["auxiliary_graphs"])
    bound = {
        edge_id
        for result in response_results(response)
        for binding in result["analyses"][0]["edge_bindings"].values()
        for edge_id in binding["ids"]
    }
    assert inferred <= bound


@pytest.mark.parametrize("dehydrated", [False, True])
@pytest.mark.parametrize("name", list(SIBLING_QUERIES) + ["direct_and_inferred"])
def test_same_bytes_without_inferred_json(
    monkeypatch, request, bmt, name, dehydrated
):  # noqa: F811
    """With inferred results left to the loop, nothing changes either."""
    monkeypatch.setattr(lookup_module, "_INFERRED_JSON", False)
    if name in SIBLING_QUERIES:
        graph, query = request.getfixturevalue("multi_child_graph"), SIBLING_QUERIES
    else:
        graph, query = request.getfixturevalue("graph"), QUERIES
    _check(monkeypatch, graph, query[name], bmt, 4096, dehydrated=dehydrated)


DEEP_QUERIES = {
    # T2D is a subclass of diabetes mellitus, itself a subclass of
    # MONDO:0004995: an edge to T2D is two subclass_of edges below it.
    "two_deep": ["MONDO:0004995"],
    # ...and one below diabetes mellitus, pinned too, by the first of them.
    "two_deep_and_one_deep": ["MONDO:0004995", "MONDO:0005015"],
}


@pytest.mark.parametrize("dehydrated", [False, True])
@pytest.mark.parametrize("name", list(DEEP_QUERIES))
def test_deeper_subclass_matches_are_written_as_json(
    monkeypatch, graph, bmt, name, dehydrated
):  # noqa: F811
    """A subclass match two edges deep is written as JSON too, with its
    whole chain of subclass_of edges."""
    query = _query(
        {"n0": {"ids": [METFORMIN]}, "n1": {"ids": DEEP_QUERIES[name]}},
        {"e0": _edge("n0", "n1", "biolink:treats")},
    )
    _check(
        monkeypatch, graph, query, bmt, 4096, subclass_depth=2, dehydrated=dehydrated
    )
    response = lookup(
        graph,
        query,
        bmt=bmt,
        results_as_json=True,
        subclass_depth=2,
        dehydrated=dehydrated,
    )
    results = response["message"]["results"]
    assert results and all(type(r) is bytes for r in results)


@pytest.mark.parametrize("name", list(DEEP_QUERIES))
def test_same_bytes_with_deeper_matches_left_to_the_loop(
    monkeypatch, graph, bmt, name
):  # noqa: F811
    monkeypatch.setattr(lookup_module, "_INFERRED_JSON", False)
    query = _query(
        {"n0": {"ids": [METFORMIN]}, "n1": {"ids": DEEP_QUERIES[name]}},
        {"e0": _edge("n0", "n1", "biolink:treats")},
    )
    _check(monkeypatch, graph, query, bmt, 4096, subclass_depth=2)


def test_inferred_edge_ids_that_collide_are_left_to_the_loop(
    monkeypatch, two_hierarchies_graph, bmt
):
    """Two inferred edges whose joined IDs spell the same are one KG entry,
    holding whichever was built first: the loop decides, as it always has."""
    # CHEBI:11 treats MONDO:11 (edge_4) is inferred through CHEBI:11's
    # subclass edge (edge_0), and CHEBI:12 treats MONDO:11 (edge_5) through
    # CHEBI:12's (edge_1): renamed, both inferred edges are "a_b_c".
    renamed = {"edge_4": "a_b", "edge_0": "c", "edge_5": "a", "edge_1": "b_c"}
    _with_ids(
        monkeypatch,
        two_hierarchies_graph,
        lambda i, edge_id: renamed.get(edge_id, edge_id),
    )
    query = _query(
        {"n0": {"ids": ["CHEBI:1"]}, "n1": {"ids": ["MONDO:11"]}},
        {"e0": _edge("n0", "n1", "biolink:treats")},
    )
    written = _check(monkeypatch, two_hierarchies_graph, query, bmt, 4096)
    assert not written
    response = lookup(two_hierarchies_graph, query, bmt=bmt)
    assert "a_b_c" in response["message"]["knowledge_graph"]["edges"]
