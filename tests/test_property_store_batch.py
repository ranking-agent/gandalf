"""Parity tests for batched node/edge property retrieval.

These cover the sorted batch reads added to speed up
attribute retrieval for large result sets.  The contract is simple: a batch
read must return exactly what N individual reads would, for any (including
scattered or partially-missing) set of indices.
"""

import os

import pytest

from gandalf.attribute_store import EdgeAttributeStore
from gandalf.edge_id_store import NodeIdStore
from gandalf.loader import build_graph_from_jsonl
from gandalf.node_store import NodeStore

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")
NODES_FILE = os.path.join(FIXTURES_DIR, "nodes.jsonl")
EDGES_FILE = os.path.join(FIXTURES_DIR, "edges.jsonl")


# ---------------------------------------------------------------------------
# Standalone store-level parity
# ---------------------------------------------------------------------------


def test_node_store_get_batch_matches_individual(tmp_path):
    ids = NodeIdStore.from_ids([f"CURIE:{i}" for i in range(10)])
    props = {i: {"name": f"node-{i}", "categories": [f"cat-{i}"]} for i in range(10)}
    store = NodeStore.build(tmp_path, ids, props)

    # Scattered order, with a duplicate and an out-of-range (missing) index.
    query = [7, 1, 7, 4, 99, 0]
    batch = store.get_batch(query)

    for idx in query:
        if idx in props:
            assert batch[idx] == store.get_properties(idx)
        else:
            assert idx not in batch  # missing indices are simply absent


def test_node_store_get_node_ids_batch_matches_individual(tmp_path):
    # Shuffled, so the IDs are not in index order and lookups go through
    # the stored sort order.
    node_ids = [f"CURIE:{(i * 7) % 10}" for i in range(10)]
    ids = NodeIdStore.from_ids(node_ids)
    assert ids.order is not None
    props = {i: {"name": f"node-{i}"} for i in range(10)}
    store = NodeStore.build(tmp_path, ids, props)

    query = [5, 2, 9, 200, 0]
    batch = store.get_node_ids_batch(query)

    for idx in query:
        assert batch.get(idx) == store.get_node_id(idx)
    for idx, node_id in enumerate(node_ids):
        assert store.get_node_idx(node_id) == idx
    assert store.get_node_idx("CURIE:10") is None
    assert dict(store.iter_id_to_idx()) == {n: i for i, n in enumerate(node_ids)}


def test_attribute_store_get_batch_matches_individual(tmp_path):
    edges = {
        i: {"attributes": [{"attribute_type_id": "x", "value": i}]} for i in range(10)
    }
    store = EdgeAttributeStore.from_attributes(
        tmp_path, [edges[i]["attributes"] for i in range(10)]
    )

    query = [8, 3, 8, 0, 123]
    batch = store.get_batch(query)

    for idx in query:
        if idx in edges:
            assert batch[idx] == store.get(idx)
        else:
            assert idx not in batch


# ---------------------------------------------------------------------------
# Graph-level parity (memory-mapped stores via save_mmap/load_mmap)
# ---------------------------------------------------------------------------


@pytest.fixture
def mapped_graph(tmp_path):
    """A graph reloaded from mmap: mapped node/edge stores and edge IDs."""
    from gandalf.graph import CSRGraph

    graph = build_graph_from_jsonl(EDGES_FILE, NODES_FILE)
    mmap_dir = tmp_path / "graph"
    graph.save_mmap(mmap_dir)
    return CSRGraph.load_mmap(mmap_dir)


def test_graph_node_property_and_id_batch_parity(mapped_graph):
    assert mapped_graph.node_store is not None  # confirm the mapped path
    node_indices = list(range(mapped_graph.num_nodes))

    props_batch = mapped_graph.get_all_node_properties_batch(node_indices)
    id_batch = mapped_graph.get_node_ids_batch(node_indices)

    for idx in node_indices:
        assert props_batch.get(idx, {}) == mapped_graph.get_all_node_properties(idx)
        assert id_batch.get(idx) == mapped_graph.get_node_id(idx)


def test_graph_edge_id_batch_parity(mapped_graph):
    edge_indices = list(range(len(mapped_graph.fwd_predicates)))
    id_batch = mapped_graph.get_edge_ids_batch(edge_indices)

    for idx in edge_indices:
        assert id_batch.get(idx) == mapped_graph.get_edge_id(idx)


def test_graph_edge_properties_with_prefetched_detail_parity(mapped_graph):
    edge_indices = list(range(len(mapped_graph.fwd_predicates)))
    detail_map = mapped_graph.attribute_store.get_batch(edge_indices)

    for idx in edge_indices:
        from_individual = mapped_graph.get_edge_properties_by_index(idx)
        from_prefetched = mapped_graph.get_edge_properties_by_index(
            idx, attribute_detail=detail_map.get(idx, {})
        )
        assert from_individual == from_prefetched
