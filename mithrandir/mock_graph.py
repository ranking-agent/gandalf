"""A synthetic knowledge graph for trying Mithrandir with no real graph.

``build_mock_graph`` writes a few thousand made-up nodes and edges as KGX
JSONL, builds them with gandalf's own loader, saves the result as an mmap
graph and loads it back, so mock mode runs the same code a real graph does.
Every name is invented; none of the relationships mean anything.
"""

from __future__ import annotations

import json
import os
import random
import tempfile

_SYLLABLES = [
    "ve",
    "lo",
    "mi",
    "ra",
    "zan",
    "tor",
    "qui",
    "bel",
    "dra",
    "nox",
    "sa",
    "ti",
    "pel",
    "cor",
    "ul",
    "fen",
    "ga",
    "dro",
    "mex",
    "ri",
]

# (category list, how many, name style)
_KINDS = {
    "disease": (["biolink:Disease", "biolink:DiseaseOrPhenotypicFeature"], 220),
    "drug": (["biolink:Drug", "biolink:ChemicalEntity"], 260),
    "molecule": (["biolink:SmallMolecule", "biolink:ChemicalEntity"], 240),
    "gene": (["biolink:Gene", "biolink:GeneOrGeneProduct"], 900),
    "protein": (["biolink:Protein", "biolink:GeneOrGeneProduct"], 300),
    "pathway": (["biolink:Pathway", "biolink:BiologicalProcessOrActivity"], 120),
    "process": (
        ["biolink:BiologicalProcess", "biolink:BiologicalProcessOrActivity"],
        150,
    ),
    "phenotype": (
        ["biolink:PhenotypicFeature", "biolink:DiseaseOrPhenotypicFeature"],
        260,
    ),
    "anatomy": (["biolink:AnatomicalEntity"], 80),
}
_PREFIX = {
    "disease": "MONDO",
    "drug": "CHEBI",
    "molecule": "CHEBI",
    "gene": "NCBIGene",
    "protein": "UniProtKB",
    "pathway": "REACT",
    "process": "GO",
    "phenotype": "HP",
    "anatomy": "UBERON",
}


def _word(rng, n):
    return "".join(rng.choice(_SYLLABLES) for _ in range(n))


def _name(rng, kind):
    w = _word(rng, rng.randint(2, 3))
    if kind == "disease":
        return f"{w.capitalize()} {rng.choice(['syndrome', 'disease', 'dystrophy', 'fever', 'carcinoma'])}"
    if kind == "drug":
        return w.capitalize() + rng.choice(
            ["mab", "tinib", "azine", "pril", "olol", "statin"]
        )
    if kind == "molecule":
        return w + rng.choice(["ic acid", "ol", "ine", "ate"])
    if kind == "gene":
        return (w[:3] + str(rng.randint(1, 19))).upper()
    if kind == "protein":
        return f"{w.capitalize()} kinase {rng.randint(1, 9)}"
    if kind == "pathway":
        return f"{w.capitalize()} signaling"
    if kind == "process":
        return f"regulation of {w}genesis"
    if kind == "phenotype":
        return f"{rng.choice(['Abnormal', 'Increased', 'Reduced'])} {w} {rng.choice(['tone', 'levels', 'density'])}"
    return f"{w.capitalize()} {rng.choice(['lobe', 'tissue', 'duct'])}"


def _write_jsonl(directory, seed=7):
    rng = random.Random(seed)
    nodes = {}
    ids = {}
    for kind, (cats, count) in _KINDS.items():
        ids[kind] = []
        for k in range(count):
            nid = f"{_PREFIX[kind]}:MOCK{kind[:2].upper()}{k:04d}"
            nodes[nid] = {
                "id": nid,
                "name": _name(rng, kind) + " (mock)",
                "category": cats,
            }
            ids[kind].append(nid)
    # Two easy-to-find starting points.
    nodes[ids["disease"][0]]["name"] = "Varrow syndrome (mock)"
    nodes[ids["drug"][0]]["name"] = "Velmitazine (mock)"

    # Zipf-ish weights so a few genes / processes become hubs.
    def weighted(kind, s=1.1):
        pool = ids[kind]
        weights = [1.0 / (i + 1) ** s for i in range(len(pool))]
        return lambda: rng.choices(pool, weights)[0]

    pick = {k: weighted(k) for k in ids}
    flat = {k: (lambda p=ids[k]: rng.choice(p)) for k in ids}

    edges = []
    seen = set()

    def add(
        s,
        p,
        o,
        kl="knowledge_assertion",
        at="manual_agent",
        src="infores:mock",
        pubs=None,
    ):
        if s == o or (s, p, o) in seen:
            return
        seen.add((s, p, o))
        edges.append(
            {
                "id": f"e{len(edges)}",
                "subject": s,
                "predicate": p,
                "object": o,
                "sources": [
                    {"resource_role": "primary_knowledge_source", "resource_id": src}
                ],
                "knowledge_level": kl,
                "agent_type": at,
                "publications": [
                    f"PMID:{rng.randint(10**7, 10**8)}"
                    for _ in range(
                        pubs if pubs is not None else rng.choice([0, 0, 1, 1, 2, 4, 9])
                    )
                ],
            }
        )

    for d in ids["disease"]:
        for _ in range(rng.randint(3, 25)):
            add(
                pick["gene"](),
                "biolink:gene_associated_with_condition",
                d,
                kl=rng.choice(["knowledge_assertion", "statistical_association"]),
                at="manual_agent",
                src=rng.choice(["infores:disgenet", "infores:omim"]),
            )
        for _ in range(rng.randint(2, 12)):
            add(d, "biolink:has_phenotype", pick["phenotype"](), src="infores:hpo")
        if rng.random() < 0.5:
            add(d, "biolink:subclass_of", flat["disease"](), src="infores:mondo")
        for _ in range(rng.randint(0, 3)):
            add(
                flat["drug"](),
                "biolink:treats",
                d,
                src="infores:drugcentral",
                pubs=rng.randint(1, 30),
            )
        for _ in range(rng.randint(0, 6)):
            add(
                flat["drug"](),
                "biolink:treats",
                d,
                kl="prediction",
                at="computational_model",
                src="infores:mock-predictor",
                pubs=0,
            )
        for _ in range(rng.randint(2, 15)):
            add(
                rng.choice(ids["drug"] + ids["molecule"]),
                "biolink:occurs_together_in_literature_with",
                d,
                kl="statistical_association",
                at="text_mining_agent",
                src="infores:text-mining",
                pubs=rng.randint(1, 6),
            )
    for dr in ids["drug"] + ids["molecule"]:
        for _ in range(rng.randint(1, 10)):
            add(dr, "biolink:affects", pick["gene"](), src="infores:ctd")
        for _ in range(rng.randint(0, 4)):
            add(dr, "biolink:interacts_with", flat["protein"](), src="infores:chembl")
        if rng.random() < 0.3:
            add(
                dr,
                "biolink:related_to",
                pick["process"](),
                kl="not_provided",
                at="not_provided",
                src="infores:semmeddb",
            )
    for gene in ids["gene"]:
        for _ in range(rng.randint(0, 4)):
            add(
                gene,
                "biolink:participates_in",
                pick["pathway"](),
                src="infores:reactome",
            )
        for _ in range(rng.randint(0, 3)):
            add(
                gene,
                "biolink:interacts_with",
                pick["gene"](),
                src="infores:string",
                at="automated_agent",
            )
        if rng.random() < 0.4:
            add(
                gene,
                "biolink:expressed_in",
                flat["anatomy"](),
                src="infores:gtex",
                kl="observation",
                at="automated_agent",
            )
        if rng.random() < 0.3:
            add(
                gene,
                "biolink:related_to",
                pick["process"](),
                kl="not_provided",
                at="not_provided",
                src="infores:semmeddb",
            )
    for prot in ids["protein"]:
        add(prot, "biolink:gene_product_of", flat["gene"](), src="infores:uniprot")
        add(prot, "biolink:participates_in", pick["pathway"](), src="infores:reactome")
    for ph in ids["phenotype"]:
        if rng.random() < 0.3:
            add(
                flat["drug"](),
                "biolink:treats",
                ph,
                src="infores:drugcentral",
                pubs=rng.randint(1, 8),
            )

    os.makedirs(directory, exist_ok=True)
    nodes_path = os.path.join(directory, "nodes.jsonl")
    edges_path = os.path.join(directory, "edges.jsonl")
    with open(nodes_path, "w") as f:
        for node in nodes.values():
            f.write(json.dumps(node) + "\n")
    with open(edges_path, "w") as f:
        for edge in edges:
            f.write(json.dumps(edge) + "\n")
    return nodes_path, edges_path


def build_mock_graph(directory=None):
    """Build, save and load the synthetic graph; return the loaded CSRGraph."""
    from gandalf.graph import CSRGraph
    from gandalf.loader import build_graph_from_jsonl

    directory = directory or tempfile.mkdtemp(prefix="mithrandir-mock-")
    nodes_path, edges_path = _write_jsonl(directory)
    graph_dir = os.path.join(directory, "graph")
    build_graph_from_jsonl(edges_path, nodes_path).save_mmap(graph_dir)
    return CSRGraph.load_mmap(graph_dir)
