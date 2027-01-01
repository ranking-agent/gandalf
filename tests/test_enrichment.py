"""Unit tests for gandalf.enrichment module."""

import os

import numpy as np
import pytest

from gandalf.enrichment import _find_fwd_edge_idx, enrich_knowledge_graph
from gandalf.graph import CSRGraph
from gandalf.loader import build_graph_from_jsonl
from gandalf.search import lookup

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")
NODES_FILE = os.path.join(FIXTURES_DIR, "nodes.jsonl")
EDGES_FILE = os.path.join(FIXTURES_DIR, "edges.jsonl")


@pytest.fixture
def graph():
    """Build a graph from test fixtures."""
    return build_graph_from_jsonl(EDGES_FILE, NODES_FILE)


def _one_hop_query():
    return {
        "message": {
            "query_graph": {
                "nodes": {
                    "n0": {"ids": ["CHEBI:6801"]},
                    "n1": {"ids": ["MONDO:0005148"]},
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


class TestEnrichNodes:
    """Tests for node property enrichment."""

    def test_nodes_get_name(self, graph, bmt):
        """Nodes should have their 'name' property populated."""
        response = lookup(graph, _one_hop_query(), bmt=bmt)
        msg = response["message"]

        enrich_knowledge_graph(msg, graph)

        node = msg["knowledge_graph"]["nodes"]["CHEBI:6801"]
        assert node["name"] == "Metformin"

        node2 = msg["knowledge_graph"]["nodes"]["MONDO:0005148"]
        assert node2["name"] == "Type 2 Diabetes"

    def test_nodes_get_categories(self, graph, bmt):
        """Nodes should have their 'categories' property populated."""
        response = lookup(graph, _one_hop_query(), bmt=bmt)
        msg = response["message"]

        enrich_knowledge_graph(msg, graph)

        node = msg["knowledge_graph"]["nodes"]["CHEBI:6801"]
        assert "biolink:SmallMolecule" in node["categories"]

    def test_nodes_attributes_contain_equivalent_identifiers(self, graph, bmt):
        """Node attributes should include 'equivalent_identifiers' as a TRAPI attribute."""
        response = lookup(graph, _one_hop_query(), bmt=bmt)
        msg = response["message"]

        enrich_knowledge_graph(msg, graph)

        node = msg["knowledge_graph"]["nodes"]["CHEBI:6801"]
        print(node)
        eq_attrs = [
            a
            for a in node["attributes"]
            if a["attribute_type_id"] == "biolink:equivalent_identifiers"
        ]
        assert len(eq_attrs) == 1
        assert "DRUGBANK:DB00331" in eq_attrs[0]["value"]

    def test_nodes_attributes_contain_information_content(self, graph, bmt):
        """Node attributes should include 'information_content' as a TRAPI attribute."""
        response = lookup(graph, _one_hop_query(), bmt=bmt)
        msg = response["message"]

        enrich_knowledge_graph(msg, graph)

        node = msg["knowledge_graph"]["nodes"]["CHEBI:6801"]
        ic_attrs = [
            a
            for a in node["attributes"]
            if a["attribute_type_id"] == "biolink:information_content"
        ]
        assert len(ic_attrs) == 1
        assert ic_attrs[0]["value"] == 85.5

    def test_nodes_have_attributes_list(self, graph, bmt):
        """Every node should have an 'attributes' list (possibly empty)."""
        response = lookup(graph, _one_hop_query(), bmt=bmt)
        msg = response["message"]

        enrich_knowledge_graph(msg, graph)

        for node_id, node in msg["knowledge_graph"]["nodes"].items():
            assert "attributes" in node, f"Node {node_id} missing 'attributes'"
            assert isinstance(node["attributes"], list)

    def test_does_not_overwrite_existing_node_properties(self, graph, bmt):
        """Enrichment should not overwrite properties already present."""
        response = lookup(graph, _one_hop_query(), bmt=bmt)
        msg = response["message"]

        # Pre-set a custom name
        node = msg["knowledge_graph"]["nodes"]["CHEBI:6801"]
        node["name"] = "CustomName"

        enrich_knowledge_graph(msg, graph)

        assert node["name"] == "CustomName"


class TestEnrichEdges:
    """Tests for edge property enrichment."""

    def test_edges_have_sources(self, graph, bmt):
        """Edges should have a 'sources' list after enrichment."""
        response = lookup(graph, _one_hop_query(), bmt=bmt)
        msg = response["message"]

        enrich_knowledge_graph(msg, graph)

        for edge_id, edge in msg["knowledge_graph"]["edges"].items():
            assert "sources" in edge, f"Edge {edge_id} missing 'sources'"
            assert isinstance(edge["sources"], list)

    def test_unqualified_edges_carry_no_qualifiers_property(self, graph, bmt):
        """Edge.qualifiers has a minItems of 1, so an empty list is invalid.

        The one-hop treats edges carry no qualifiers, so they must come back
        with no ``qualifiers`` property at all rather than an empty one.
        """
        response = lookup(graph, _one_hop_query(), bmt=bmt)

        enrich_knowledge_graph(response, graph)

        edges = response["message"]["knowledge_graph"]["edges"]
        assert edges
        for edge_id, edge in edges.items():
            assert "qualifiers" not in edge, f"Edge {edge_id} has empty 'qualifiers'"

    def test_edges_have_knowledge_level_and_agent_type(self, graph, bmt):
        """Rehydrating a dehydrated edge restores both required 2.0 properties.

        Note ``enrich_knowledge_graph`` takes the whole response (it reads
        ``message.knowledge_graph``), which is how the server calls it.
        """
        response = lookup(graph, _one_hop_query(), bmt=bmt, dehydrated=True)
        edges = response["message"]["knowledge_graph"]["edges"]

        # Drop them, as a client stripping a response down would.
        for edge in edges.values():
            edge.pop("knowledge_level", None)
            edge.pop("agent_type", None)

        enrich_knowledge_graph(response, graph)

        assert edges
        for edge_id, edge in edges.items():
            assert edge["knowledge_level"] == "knowledge_assertion", edge_id
            assert edge["agent_type"] == "manual_agent", edge_id

    def test_unresolvable_edge_still_gets_knowledge_level_and_agent_type(
        self, graph, bmt
    ):
        """An edge the graph cannot resolve still reports valid 2.0 values."""
        msg = {
            "message": {
                "knowledge_graph": {
                    "nodes": {},
                    "edges": {
                        "unknown": {
                            "subject": "NOPE:1",
                            "object": "NOPE:2",
                            "predicate": "biolink:related_to",
                        }
                    },
                }
            }
        }
        enrich_knowledge_graph(msg, graph)
        edge = msg["message"]["knowledge_graph"]["edges"]["unknown"]
        assert edge["knowledge_level"] == "not_provided"
        assert edge["agent_type"] == "not_provided"

    def test_edges_have_publications_in_attributes(self, graph, bmt):
        """Edge publications should appear as TRAPI attributes after enrichment."""
        response = lookup(graph, _one_hop_query(), bmt=bmt)
        msg = response["message"]

        enrich_knowledge_graph(msg, graph)

        # At least one edge should carry a publications attribute
        found_pubs = False
        for edge_id, edge in msg["knowledge_graph"]["edges"].items():
            assert "attributes" in edge, f"Edge {edge_id} missing 'attributes'"
            pub_attrs = [
                a
                for a in edge["attributes"]
                if a["attribute_type_id"] == "biolink:publications"
            ]
            if pub_attrs:
                assert isinstance(pub_attrs[0]["value"], list)
                found_pubs = True
        assert found_pubs, "No edge had a publications attribute"

    def test_edges_have_attributes(self, graph, bmt):
        """Edges should have an 'attributes' list after enrichment."""
        response = lookup(graph, _one_hop_query(), bmt=bmt)
        msg = response["message"]

        enrich_knowledge_graph(msg, graph)

        for edge_id, edge in msg["knowledge_graph"]["edges"].items():
            assert "attributes" in edge, f"Edge {edge_id} missing 'attributes'"
            assert isinstance(edge["attributes"], list)

    def test_does_not_overwrite_existing_edge_properties(self, graph, bmt):
        """Enrichment should not overwrite properties already present."""
        response = lookup(graph, _one_hop_query(), bmt=bmt)
        msg = response["message"]

        # Pick the first edge and pre-set sources
        first_edge_id = next(iter(msg["knowledge_graph"]["edges"]))
        edge = msg["knowledge_graph"]["edges"][first_edge_id]
        edge["sources"] = [
            {
                "resource_id": "infores:custom",
                "resource_role": "primary_knowledge_source",
            }
        ]

        enrich_knowledge_graph(msg, graph)

        assert edge["sources"] == [
            {
                "resource_id": "infores:custom",
                "resource_role": "primary_knowledge_source",
            }
        ]


class TestEnrichEdgesWithQualifiers:
    """Test enrichment with edges that have qualifiers (parallel edges)."""

    def test_qualified_edge_enrichment(self, graph, bmt):
        """Edges with qualifiers should be enriched correctly."""
        query = {
            "message": {
                "query_graph": {
                    "nodes": {
                        "n0": {"ids": ["CHEBI:6801"]},
                        "n1": {"categories": ["biolink:Gene"]},
                    },
                    "edges": {
                        "e0": {
                            "subject": "n0",
                            "object": "n1",
                            "predicates": ["biolink:affects"],
                            "constraints": {
                                "qualifiers": [
                                    {"biolink:object_aspect_qualifier": "activity"}
                                ]
                            },
                        },
                    },
                },
            },
        }

        response = lookup(graph, query, bmt=bmt)

        enrich_knowledge_graph(response, graph)

        edges = response["message"]["knowledge_graph"]["edges"]
        assert edges
        for edge_id, edge in edges.items():
            assert "sources" in edge
            assert "attributes" in edge
            # These edges are qualified, so the property is present and
            # non-empty (TRAPI 2.0 gives Edge.qualifiers a minItems of 1).
            assert edge["qualifiers"], edge_id

    def test_rehydrated_parallel_edges_are_each_their_own(self, graph, bmt):
        """INSR's two `affects` edges from metformin differ in their
        qualifiers and sources.  Dehydrated, each keeps its qualifiers, so
        rehydrating gives each its own sources and attributes, as the full
        response has them."""
        query = {
            "message": {
                "query_graph": {
                    "nodes": {
                        "n0": {"ids": ["CHEBI:6801"]},
                        "n1": {"ids": ["NCBIGene:3643"]},
                    },
                    "edges": {
                        "e0": {
                            "subject": "n0",
                            "object": "n1",
                            "predicates": ["biolink:affects"],
                        },
                    },
                },
            },
        }

        rehydrated = lookup(graph, query, bmt=bmt, dehydrated=True)
        enrich_knowledge_graph(rehydrated, graph)
        full = lookup(graph, query, bmt=bmt, dehydrated=False)

        edges = rehydrated["message"]["knowledge_graph"]["edges"]
        expected = full["message"]["knowledge_graph"]["edges"]
        assert len(expected) == 2
        assert edges.keys() == expected.keys()
        for edge_id, edge in expected.items():
            for key in ("qualifiers", "sources", "attributes"):
                assert edges[edge_id][key] == edge[key], (edge_id, key)


class TestFindFwdEdgeIdx:
    """Edges are located by binary search within the subject's sorted edges."""

    @staticmethod
    def _candidates(graph, subj, obj, pred):
        """Every matching position, by walking the subject's edges."""
        return [
            pos
            for pos in range(
                int(graph.fwd_offsets[subj]), int(graph.fwd_offsets[subj + 1])
            )
            if graph.fwd_targets[pos] == obj and graph.fwd_predicates[pos] == pred
        ]

    def _assert_matches_scan(self, graph):
        for subj in range(graph.num_nodes):
            for obj in range(graph.num_nodes):
                for predicate, pred in graph.predicate_to_idx.items():
                    candidates = self._candidates(graph, subj, obj, pred)
                    # With nothing to tell parallel edges apart: the first.
                    expected = candidates[0] if candidates else None
                    found = _find_fwd_edge_idx(graph, subj, obj, predicate, {})
                    assert found == expected, (subj, obj, predicate)
                    # Each edge's own properties pick the first that has them.
                    props = graph.edge_properties
                    for pos in candidates:
                        edge = {
                            "qualifiers": props.get_qualifiers(pos),
                            "sources": props.get_sources(pos),
                        }
                        expected = next(
                            p
                            for p in candidates
                            if props.get_qualifiers(p) == edge["qualifiers"]
                            and props.get_sources(p) == edge["sources"]
                        )
                        found = _find_fwd_edge_idx(graph, subj, obj, predicate, edge)
                        assert found == expected, (subj, obj, predicate, pos)

    def test_matches_scan(self, graph):
        self._assert_matches_scan(graph)

    def test_matches_scan_on_a_saved_graph(self, graph, tmp_path):
        graph.save_mmap(tmp_path / "graph")
        self._assert_matches_scan(CSRGraph.load_mmap(tmp_path / "graph"))

    def test_adjacency_is_sorted_by_object_then_predicate(self, graph):
        """What the binary search relies on."""
        for node in range(graph.num_nodes):
            span = slice(int(graph.fwd_offsets[node]), int(graph.fwd_offsets[node + 1]))
            targets, predicates = graph.fwd_targets[span], graph.fwd_predicates[span]
            order = np.lexsort((predicates, targets))
            np.testing.assert_array_equal(order, np.arange(len(targets)))

    def test_unknown_predicate(self, graph):
        assert _find_fwd_edge_idx(graph, 0, 1, "biolink:no_such", {}) is None


class TestEnrichEmptyMessage:
    """Test enrichment handles edge cases gracefully."""

    def test_empty_knowledge_graph(self, graph):
        """Empty knowledge graph should not error."""
        msg = {"knowledge_graph": {"nodes": {}, "edges": {}}}
        result = enrich_knowledge_graph(msg, graph)
        assert result is msg
        assert msg["knowledge_graph"]["nodes"] == {}
        assert msg["knowledge_graph"]["edges"] == {}

    def test_missing_knowledge_graph(self, graph):
        """Message with no knowledge_graph key should not error."""
        msg = {}
        result = enrich_knowledge_graph(msg, graph)
        assert result is msg

    def test_returns_same_message(self, graph, bmt):
        """enrich_knowledge_graph should return the same dict it was passed."""
        response = lookup(graph, _one_hop_query(), bmt=bmt)
        msg = response["message"]

        result = enrich_knowledge_graph(msg, graph)
        assert result is msg
