"""Tests for the guided explorer (Mithrandir v2).

Run from the repository root with ``pytest mithrandir`` (they are not part of
the gandalf library's own suite).

The fixture graph is a hand-built "disease → gene → drug" shape with a hub,
so each score can be checked against a number worked out by hand.
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from guided import GuidedExplorer, search_local  # noqa: E402

from gandalf.graph import CSRGraph  # noqa: E402
from gandalf.loader import build_graph_from_jsonl  # noqa: E402

# Nodes: one disease, three genes (one a hub), four drugs, one phenotype.
NODES = [
    ("MONDO:1", "Target disease", ["biolink:Disease"]),
    ("NCBIGene:1", "GOOD", ["biolink:Gene"]),
    ("NCBIGene:2", "HUB", ["biolink:Gene"]),
    ("NCBIGene:3", "LONELY", ["biolink:Gene"]),
    ("CHEBI:1", "Known drug", ["biolink:Drug"]),
    ("CHEBI:2", "Drug via good gene", ["biolink:Drug"]),
    ("CHEBI:3", "Drug via hub", ["biolink:Drug"]),
    ("CHEBI:4", "Small molecule", ["biolink:SmallMolecule"]),
    ("HP:1", "A phenotype", ["biolink:PhenotypicFeature"]),
]

EDGES = [
    # The disease's neighbours.
    (
        "NCBIGene:1",
        "biolink:gene_associated_with_condition",
        "MONDO:1",
        "knowledge_assertion",
        "manual_agent",
    ),
    (
        "NCBIGene:2",
        "biolink:gene_associated_with_condition",
        "MONDO:1",
        "knowledge_assertion",
        "manual_agent",
    ),
    (
        "NCBIGene:3",
        "biolink:gene_associated_with_condition",
        "MONDO:1",
        "knowledge_assertion",
        "manual_agent",
    ),
    # A weak, text-mined link to the same disease.
    ("CHEBI:4", "biolink:related_to", "MONDO:1", "prediction", "text_mining_agent"),
    ("CHEBI:1", "biolink:treats", "MONDO:1", "knowledge_assertion", "manual_agent"),
    ("MONDO:1", "biolink:has_phenotype", "HP:1", "knowledge_assertion", "manual_agent"),
    # One hop on: GOOD leads to a drug, HUB to a drug plus filler.
    ("CHEBI:2", "biolink:affects", "NCBIGene:1", "knowledge_assertion", "manual_agent"),
    ("CHEBI:3", "biolink:affects", "NCBIGene:2", "knowledge_assertion", "manual_agent"),
    ("CHEBI:1", "biolink:affects", "NCBIGene:1", "knowledge_assertion", "manual_agent"),
]
# Filler edges give HUB a high degree without extra drugs.
EDGES += [
    (
        "NCBIGene:2",
        "biolink:interacts_with",
        f"NCBIGene:{i}",
        "observation",
        "automated_agent",
    )
    for i in (1, 3)
] + [
    ("NCBIGene:2", "biolink:related_to", "HP:1", "not_provided", "not_provided"),
]


@pytest.fixture(scope="module")
def explorer(tmp_path_factory):
    directory = tmp_path_factory.mktemp("guided")
    nodes_path = directory / "nodes.jsonl"
    edges_path = directory / "edges.jsonl"
    with open(nodes_path, "w") as f:
        for nid, name, cats in NODES:
            f.write(json.dumps({"id": nid, "name": name, "category": cats}) + "\n")
    with open(edges_path, "w") as f:
        for i, (s, p, o, kl, at) in enumerate(EDGES):
            f.write(
                json.dumps(
                    {
                        "id": f"e{i}",
                        "subject": s,
                        "predicate": p,
                        "object": o,
                        "knowledge_level": kl,
                        "agent_type": at,
                        "sources": [
                            {
                                "resource_role": "primary_knowledge_source",
                                "resource_id": "infores:test",
                            }
                        ],
                        "publications": ["PMID:1"],
                    }
                )
                + "\n"
            )
    graph_dir = directory / "graph"
    build_graph_from_jsonl(str(edges_path), str(nodes_path)).save_mmap(graph_dir)
    return GuidedExplorer(CSRGraph.load_mmap(graph_dir))


def by_name(result):
    return {n["name"]: n for n in result["neighbors"]}


def test_target_category_and_counts(explorer):
    result = explorer.expand("MONDO:1", "biolink:Drug")
    assert result["name"] == "Target disease"
    assert result["target_total"] == 3  # three biolink:Drug nodes
    # 3 genes, 1 drug, 1 small molecule, 1 phenotype
    assert result["total_neighbors"] == 6
    assert result["direct_targets"] == 1  # only the known drug is a Drug itself
    assert not result["is_target"]


def test_reach_counts_targets_one_hop_on(explorer):
    nodes = by_name(explorer.expand("MONDO:1", "biolink:Drug"))
    # GOOD is joined to two drugs, HUB to one, LONELY to none.
    assert nodes["GOOD"]["reach"] == 2
    assert nodes["HUB"]["reach"] == 1
    assert nodes["LONELY"]["reach"] == 0
    # A node in the target category is marked, and is not a stepping stone.
    assert nodes["Known drug"]["is_target"]


def test_novelty_excludes_targets_already_linked_to_the_origin(explorer):
    nodes = by_name(explorer.expand("MONDO:1", "biolink:Drug"))
    # "Known drug" already treats the disease, so GOOD adds only one new drug.
    assert nodes["GOOD"]["reach"] == 2
    assert nodes["GOOD"]["reach_novel"] == 1
    assert nodes["HUB"]["reach_novel"] == 1


def test_hub_penalty_ranks_the_specific_gene_first(explorer):
    nodes = by_name(explorer.expand("MONDO:1", "biolink:Drug"))
    # HUB has the higher degree; GOOD leads to more drugs through fewer links,
    # so the degree-weighted score must prefer it.
    assert nodes["HUB"]["degree"] > nodes["GOOD"]["degree"]
    assert nodes["GOOD"]["guided"] > nodes["HUB"]["guided"]
    assert nodes["GOOD"]["focus"] > nodes["HUB"]["focus"]


def test_weak_predicates_and_agents_lower_strength(explorer):
    nodes = by_name(explorer.expand("MONDO:1", "biolink:Drug"))
    # related_to from a text-mining prediction vs. a curated association.
    assert nodes["Small molecule"]["strength"] < 0.3
    assert nodes["GOOD"]["strength"] > 0.7


def test_clusters_put_the_target_first_and_break_down_predicates(explorer):
    result = explorer.expand("MONDO:1", "biolink:Drug")
    clusters = result["clusters"]
    assert clusters[0]["is_target"] and clusters[0]["category"] == "biolink:Drug"
    genes = next(c for c in clusters if c["category"] == "biolink:Gene")
    assert genes["count"] == 3
    assert genes["reach"] == 3  # 2 + 1 + 0
    assert genes["leads"] == 2  # only two genes lead anywhere
    assert genes["predicates"] == [
        {
            "predicate": "biolink:gene_associated_with_condition",
            "direction": "in",
            "count": 3,
        }
    ]


def test_sort_picks_which_neighbours_come_back(explorer):
    low = explorer.expand("MONDO:1", "biolink:Drug", top=1, sort="degree_asc")
    high = explorer.expand("MONDO:1", "biolink:Drug", top=1, sort="degree_desc")
    gene_of = lambda r: next(  # noqa: E731
        n for n in r["neighbors"] if n["category"] == "biolink:Gene"
    )
    assert gene_of(low)["name"] == "LONELY"
    assert gene_of(high)["name"] == "HUB"
    with pytest.raises(ValueError):
        explorer.expand("MONDO:1", "biolink:Drug", sort="nonsense")


def test_include_keeps_a_node_whatever_its_rank(explorer):
    result = explorer.expand("MONDO:1", "biolink:Drug", top=1, include=["NCBIGene:3"])
    assert "LONELY" in by_name(result)


def test_edges_describe_direction_and_provenance(explorer):
    nodes = by_name(explorer.expand("MONDO:1", "biolink:Drug"))
    edge = nodes["GOOD"]["edges"][0]
    assert edge["predicate"] == "biolink:gene_associated_with_condition"
    assert edge["direction"] == "in"  # the gene points at the disease
    assert edge["sources"] == ["infores:test"]
    assert edge["publications"] == 1
    assert nodes["GOOD"]["n_edges"] == 1


def test_sampling_falls_back_for_hubs(explorer):
    explorer.edge_budget, before = 1, explorer.edge_budget
    try:
        nodes = by_name(explorer.expand("MONDO:1", "biolink:Drug"))
    finally:
        explorer.edge_budget = before
    # Every neighbour but the smallest is estimated, and the estimate of a
    # fully sampled node is still exact.
    assert nodes["GOOD"]["estimated"]
    assert nodes["GOOD"]["reach"] == 2


def test_unknown_node_raises(explorer):
    with pytest.raises(KeyError):
        explorer.expand("MONDO:nope", "biolink:Drug")


def test_category_counts_and_local_search(explorer):
    counts = dict((c["category"], c["count"]) for c in explorer.category_counts())
    assert counts["biolink:Drug"] == 3
    assert counts["biolink:Gene"] == 3
    hits = search_local(explorer.graph, "hub")
    assert hits and hits[0]["curie"] == "NCBIGene:2"
