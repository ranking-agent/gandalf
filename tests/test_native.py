"""The optional ``gandalf_native`` kernels change nothing in a response.

``_single_path_json`` builds knowledge-graph edges with
``gandalf_native.build_edges`` and writes results with
``gandalf_native.write_results`` when the module is installed (see
``native/``).  Every query here must serialize to the same bytes, with the
knowledge graph in the same key order, with the kernels on and off -- and
the same as the per-result dict path.  The writer needs a saved graph's
memory-mapped node IDs, so these run on saved graphs.
"""

import importlib
import json

import orjson
import pytest

from gandalf.graph import CSRGraph
from gandalf.loader import build_graph_from_jsonl
from gandalf.search import lookup
from gandalf.trapi import to_fragments
from tests import test_source_record_urls as urls_tests
from tests.search_fixtures import EDGES_FILE, NODES_FILE
from tests.test_results_as_json import QUERIES, SIBLING_QUERIES
from tests.test_single_path_fast_path import _FIXTURES_DIR

pytest.importorskip("gandalf_native")

lookup_module = importlib.import_module("gandalf.search.lookup")


def _served(response: dict) -> tuple:
    to_fragments(response)
    message = response["message"]
    return (
        orjson.dumps(message),
        list(message["knowledge_graph"]["nodes"]),
        list(message["knowledge_graph"]["edges"]),
        list(message.get("auxiliary_graphs", {})),
    )


def _saved(tmp_path_factory, edges, nodes):
    out = tmp_path_factory.mktemp("graph") / "graph"
    build_graph_from_jsonl(str(edges), str(nodes)).save_mmap(out)
    graph = CSRGraph.load_mmap(out, serve_metadata=False)
    assert graph.node_id_store is not None
    return graph


@pytest.fixture(scope="module")
def saved_graph(tmp_path_factory):
    return _saved(tmp_path_factory, EDGES_FILE, NODES_FILE)


@pytest.fixture(scope="module")
def saved_multi_child_graph(tmp_path_factory):
    return _saved(
        tmp_path_factory,
        f"{_FIXTURES_DIR}/subclass_multi_edges.jsonl",
        f"{_FIXTURES_DIR}/subclass_multi_nodes.jsonl",
    )


def _three_ways(monkeypatch, graph, query, bmt, block, **kwargs) -> tuple:
    """The served response from the dict path, the Python JSON path and the
    native JSON path, which must all be equal."""
    kwargs.update(bmt=bmt, attributes_as_json=True)
    reference = _served(lookup(graph, query, **kwargs))
    monkeypatch.setattr(lookup_module, "_RESULTS_BLOCK", block)
    monkeypatch.setattr(lookup_module, "_NATIVE", False)
    python = _served(lookup(graph, query, results_as_json=True, **kwargs))
    monkeypatch.setattr(lookup_module, "_NATIVE", True)
    native = _served(lookup(graph, query, results_as_json=True, **kwargs))
    assert python == reference
    assert native == reference
    return native


@pytest.mark.parametrize("block", [1, 2, 4096])
@pytest.mark.parametrize("dehydrated", [False, True])
@pytest.mark.parametrize("subclass", [False, True])
@pytest.mark.parametrize("name", list(QUERIES))
def test_native_kernels_change_nothing(
    monkeypatch, saved_graph, bmt, name, subclass, dehydrated, block
):
    _three_ways(
        monkeypatch,
        saved_graph,
        QUERIES[name],
        bmt,
        block,
        subclass=subclass,
        dehydrated=dehydrated,
    )


@pytest.mark.parametrize("dehydrated", [False, True])
@pytest.mark.parametrize("name", list(SIBLING_QUERIES))
def test_native_kernels_with_sibling_subclasses(
    monkeypatch, saved_multi_child_graph, bmt, name, dehydrated
):
    _three_ways(
        monkeypatch,
        saved_multi_child_graph,
        SIBLING_QUERIES[name],
        bmt,
        4096,
        dehydrated=dehydrated,
    )


def test_edges_with_record_urls(monkeypatch, tmp_path_factory, tmp_path, bmt):
    """An edge with source_record_urls is built by the Python fallback."""
    nodes, edges = tmp_path / "nodes.jsonl", tmp_path / "edges.jsonl"
    nodes.write_text("\n".join(json.dumps(n) for n in urls_tests.NODES) + "\n")
    edges.write_text("\n".join(json.dumps(e) for e in urls_tests.EDGES) + "\n")
    graph = _saved(tmp_path_factory, edges, nodes)
    served = _three_ways(monkeypatch, graph, urls_tests.QUERY, bmt, 4096)
    assert b"https://ctd.example/" in served[0]


def test_writer_rejects_bad_offsets():
    import numpy as np

    import gandalf_native

    with pytest.raises(ValueError):
        gandalf_native.write_results(
            [b'{"x":[', b"]},"],
            np.frombuffer(b'"a"', dtype=np.uint8),
            np.array([0, 99], dtype=np.int64),  # beyond the blob
            np.zeros((1, 1), dtype=np.int64),
            np.frombuffer(b"", dtype=np.uint8),
            np.array([0], dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            [0, 1],
        )
