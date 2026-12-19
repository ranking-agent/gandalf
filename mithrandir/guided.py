"""Guided one-hop exploration toward a target category.

The engine behind Mithrandir v2 (``/v2``). The user names a start node and a
target category ("which drugs might treat this disease?") and walks the graph
one hop at a time. At every hop, each neighbour of the current node is scored
by how well it **leads toward the target**, not just by how many edges it has.

Every score comes straight from the CSR arrays of a loaded ``CSRGraph``; there
is no TRAPI round trip. The signals, for a current node ``u`` and a neighbour
``v``:

``strength``
    How trustworthy the ``u``–``v`` link is: a noisy-or over every edge
    between them, each edge weighted by how specific its predicate is
    (``treats`` beats ``related_to``) and by its knowledge level and agent
    type (a curated assertion beats a text-mined prediction). 0..1.

``reach``
    How many distinct target-category nodes sit one hop beyond ``v``
    (``u`` itself excluded). ``reach_novel`` counts only those *not* already
    joined directly to the path's origin: the answers the walk would add.

``lead``
    A degree-weighted path count (DWPC, as in Hetionet/Rephetio) over the
    two-hop paths ``u – v – t`` with ``t`` in the target category:
    ``strength · deg(v)^-½ · Σ_t deg(t)^-½``. Paths through hubs, which link
    to everything, count for little; paths through specific nodes count
    for a lot.

``focus``
    ``reach / deg(v)``: the share of ``v``'s own links that land in the
    target category. Unlike ``lead`` it does not grow with ``v``'s degree,
    so it surfaces small neighbours devoted to the target over hubs that
    touch it in passing.

``link``
    ``strength · deg(v)^-½``: a strong *and* specific direct link. This is
    how target-category neighbours themselves are ranked, since they are
    candidate answers rather than stepping stones.

``guided`` is ``link`` for target nodes and ``lead`` for the rest; each
category cluster is ranked by it.

Hubs make reach expensive (a neighbour with a million edges). Neighbours are
visited from the smallest degree up until ``edge_budget`` edges have been
read; the rest are estimated from a random sample of their edges and flagged
``estimated``.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

# Predicates that say little about how two things are related. Anything not
# listed is scored from its place in the Biolink hierarchy (see
# ``_predicate_weight``).
GENERIC_PREDICATE_WEIGHT = {
    "biolink:related_to": 0.2,
    "biolink:related_to_at_instance_level": 0.25,
    "biolink:related_to_at_concept_level": 0.25,
    "biolink:associated_with": 0.4,
    "biolink:correlated_with": 0.35,
    "biolink:coexists_with": 0.4,
    "biolink:occurs_together_in_literature_with": 0.3,
    "biolink:close_match": 0.3,
    "biolink:subclass_of": 0.6,
    "biolink:superclass_of": 0.6,
}
# Ancestors that cap a predicate's weight: a child of ``correlated_with`` is
# still a correlation.
_WEAK_ANCESTOR_WEIGHT = {
    "biolink:occurs_together_in_literature_with": 0.3,
    "biolink:correlated_with": 0.4,
    "biolink:associated_with": 0.7,
}

KNOWLEDGE_LEVEL_WEIGHT = {
    "knowledge_assertion": 1.0,
    "logical_entailment": 0.9,
    "statistical_association": 0.7,
    "observation": 0.7,
    "prediction": 0.5,
    "not_provided": 0.6,
}
AGENT_TYPE_WEIGHT = {
    "manual_agent": 1.0,
    "manual_validation_of_automated_agent": 0.95,
    "automated_agent": 0.8,
    "data_analysis_pipeline": 0.8,
    "computational_model": 0.6,
    "image_processing_agent": 0.6,
    "text_mining_agent": 0.55,
    "not_provided": 0.7,
}

# Categories too broad to name a cluster after.
_ROOT_CATEGORIES = {"biolink:NamedThing", "biolink:Entity"}


SORT_KEYS = (
    "guided",
    "lead",
    "focus",
    "reach",
    "reach_novel",
    "link",
    "strength",
    "degree_desc",
    "degree_asc",
)


class GuidedExplorer:
    """Scores one-hop neighbourhoods of a loaded graph against a target category.

    Args:
        graph: A ``CSRGraph`` loaded with ``load_mmap`` (it needs the node
            category index that ``save_mmap`` writes).
        bmt: Optional Biolink toolkit. With it, a target category also matches
            its descendants, predicates are weighted by their place in the
            hierarchy, and clusters are named after each node's most specific
            category. Without it, categories match literally.
        edge_budget: Edges read exactly when counting reach, per expansion;
            neighbours beyond it are sampled.
        hub_sample: Edges sampled from each neighbour beyond the budget.
    """

    def __init__(
        self,
        graph,
        bmt=None,
        edge_budget: int = 20_000_000,
        hub_sample: int = 2_000,
        seed: int = 0,
    ):
        if graph.node_categories is None:
            raise ValueError(
                "guided exploration needs the node category index; load the "
                "graph with CSRGraph.load_mmap"
            )
        self.graph = graph
        self.bmt = bmt
        self.edge_budget = edge_budget
        self.hub_sample = hub_sample
        self._rng = np.random.default_rng(seed)
        self._categories = graph.node_categories
        self._target_masks: dict = {}
        self._origin_masks: dict = {}

        # Total degree (in + out) of every node.
        self.degree = (
            np.diff(np.asarray(graph.fwd_offsets))
            + np.diff(np.asarray(graph.rev_offsets))
        ).astype(np.int64)

        size = max(graph.id_to_predicate, default=-1) + 1
        self._pred_weight = np.full(size, 0.5)
        for pred_id, predicate in graph.id_to_predicate.items():
            self._pred_weight[pred_id] = self._predicate_weight(predicate)

        kl_idx, kl_pool = graph.edge_properties._pool_of("kl_at")
        self._kl_at_idx = kl_idx
        self._kl_at_pool = kl_pool
        self._kl_at_weight = np.array(
            [
                KNOWLEDGE_LEVEL_WEIGHT.get(kl, 0.6) * AGENT_TYPE_WEIGHT.get(at, 0.7)
                for kl, at in kl_pool
            ]
            or [0.5]
        )

        self._primary = [
            self._primary_category(cats) for cats in self._categories.category_sets
        ]

    # ------------------------------------------------------------------
    # Biolink helpers
    # ------------------------------------------------------------------
    def _ancestors(self, element: str) -> list:
        if self.bmt is None:
            return [element]
        try:
            return self.bmt.get_ancestors(
                element, reflexive=True, formatted=True, mixin=False
            ) or [element]
        except Exception:  # noqa: BLE001 — unknown to this Biolink version
            return [element]

    def _predicate_weight(self, predicate: str) -> float:
        if predicate in GENERIC_PREDICATE_WEIGHT:
            return GENERIC_PREDICATE_WEIGHT[predicate]
        if self.bmt is None:
            return 0.8
        ancestors = self._ancestors(predicate)
        weight = 1.0 if len(ancestors) >= 3 else 0.8
        for ancestor in ancestors[1:]:
            if ancestor in _WEAK_ANCESTOR_WEIGHT:
                weight = min(weight, _WEAK_ANCESTOR_WEIGHT[ancestor])
        return weight

    def _primary_category(self, categories) -> str:
        """The most specific category in a node's category list."""
        cats = [str(c) for c in categories if c not in _ROOT_CATEGORIES]
        if not cats:
            return str(categories[0]) if categories else "biolink:NamedThing"
        if self.bmt is None:
            return cats[0]
        return max(cats, key=lambda c: (len(self._ancestors(c)), -cats.index(c)))

    def target_categories(self, target: str) -> set:
        """*target* and, with a toolkit, every category beneath it."""
        wanted = {target}
        if self.bmt is not None:
            try:
                wanted.update(
                    self.bmt.get_descendants(target, formatted=True, mixin=False) or []
                )
            except Exception:  # noqa: BLE001
                pass
        return wanted

    def target_mask(self, target: str) -> np.ndarray:
        """Boolean per node: whether it is in the target category."""
        mask = self._target_masks.get(target)
        if mask is None:
            wanted = self.target_categories(target)
            passes = np.array(
                [not wanted.isdisjoint(s) for s in self._categories.category_sets],
                dtype=np.bool_,
            )
            mask = passes[np.asarray(self._categories.set_of_node)]
            self._target_masks[target] = mask
        return mask

    def category_counts(self) -> list:
        """Every category in the graph with how many nodes carry it."""
        per_set = np.bincount(
            np.asarray(self._categories.set_of_node),
            minlength=len(self._categories.category_sets),
        )
        totals: dict = {}
        for cats, count in zip(self._categories.category_sets, per_set.tolist()):
            for cat in cats:
                totals[cat] = totals.get(cat, 0) + count
        return sorted(
            ({"category": c, "count": n} for c, n in totals.items() if n),
            key=lambda item: -item["count"],
        )

    # ------------------------------------------------------------------
    # Graph reads
    # ------------------------------------------------------------------
    def _incident(self, node_idx: int):
        """Every edge touching *node_idx*: (other, pred_id, fwd_idx, incoming)."""
        node = np.array([node_idx], dtype=np.int64)
        _, out_other, out_pred, out_edge = self.graph.edges_of(node, incoming=False)
        _, in_other, in_pred, in_edge = self.graph.edges_of(node, incoming=True)
        other = np.concatenate([out_other, in_other]).astype(np.int64)
        pred = np.concatenate([out_pred, in_pred]).astype(np.int64)
        edge = np.concatenate([out_edge, in_edge]).astype(np.int64)
        incoming = np.concatenate(
            [np.zeros(len(out_other), np.bool_), np.ones(len(in_other), np.bool_)]
        )
        keep = other != node_idx
        return other[keep], pred[keep], edge[keep], incoming[keep]

    def _origin_mask(self, origin_idx: int) -> np.ndarray:
        """Boolean per node: joined directly to the path's origin."""
        mask = self._origin_masks.get(origin_idx)
        if mask is None:
            other, _, _, _ = self._incident(origin_idx)
            mask = np.zeros(self.graph.num_nodes, dtype=np.bool_)
            mask[other] = True
            mask[origin_idx] = True
            if len(self._origin_masks) > 8:
                self._origin_masks.clear()
            self._origin_masks[origin_idx] = mask
        return mask

    def _reach(self, nodes, tmask, exclude, known):
        """For each of *nodes*: target neighbours, novel ones, Σ deg(t)^-½.

        Returns ``(reach, reach_novel, inv_sqrt_sum, estimated)`` arrays
        parallel to *nodes*.
        """
        n = len(nodes)
        reach = np.zeros(n)
        novel = np.zeros(n)
        dw = np.zeros(n)
        estimated = np.zeros(n, dtype=np.bool_)
        if n == 0:
            return reach, novel, dw, estimated

        g = self.graph
        deg = self.degree[nodes]
        order = np.argsort(deg, kind="stable")
        cum = np.cumsum(deg[order])
        exact = order[cum <= self.edge_budget]
        hubs = order[cum > self.edge_budget]
        inv_sqrt_deg = 1.0 / np.sqrt(np.maximum(self.degree, 1))
        num_nodes = np.int64(g.num_nodes)

        # Exact counts, in chunks of about 2M edges each.
        chunk_edges = 2_000_000
        start = 0
        while start < len(exact):
            stop = start
            seen = 0
            while stop < len(exact) and (stop == start or seen < chunk_edges):
                seen += int(deg[exact[stop]])
                stop += 1
            chunk = exact[start:stop]
            chunk_nodes = nodes[chunk].astype(np.int64)
            owners, others = [], []
            for incoming in (False, True):
                owner, other, _, _ = g.edges_of(chunk_nodes, incoming=incoming)
                owners.append(owner)
                others.append(other)
            owner = np.concatenate(owners).astype(np.int64)
            other = np.concatenate(others).astype(np.int64)
            hit = tmask[other] & (other != exclude)
            keys = np.unique(owner[hit] * num_nodes + other[hit])
            owner_u = keys // num_nodes
            target_u = keys % num_nodes
            m = len(chunk)
            reach[chunk] = np.bincount(owner_u, minlength=m)
            novel[chunk] = np.bincount(
                owner_u, weights=(~known[target_u]).astype(float), minlength=m
            )
            dw[chunk] = np.bincount(
                owner_u, weights=inv_sqrt_deg[target_u], minlength=m
            )
            start = stop

        # Hubs: estimate from a random sample of each one's edges.
        for i in hubs.tolist():
            v = int(nodes[i])
            fwd = (int(g.fwd_offsets[v]), int(g.fwd_offsets[v + 1]))
            rev = (int(g.rev_offsets[v]), int(g.rev_offsets[v + 1]))
            total = (fwd[1] - fwd[0]) + (rev[1] - rev[0])
            k = min(total, self.hub_sample)
            if k == 0:
                continue
            picks = self._rng.choice(total, size=k, replace=False)
            n_fwd = fwd[1] - fwd[0]
            fwd_pos = fwd[0] + picks[picks < n_fwd]
            rev_pos = rev[0] + (picks[picks >= n_fwd] - n_fwd)
            other = np.concatenate(
                [np.asarray(g.fwd_targets[fwd_pos]), np.asarray(g.rev_sources[rev_pos])]
            ).astype(np.int64)
            hit = tmask[other] & (other != exclude)
            scale = total / k
            reach[i] = hit.sum() * scale
            novel[i] = (hit & ~known[other]).sum() * scale
            dw[i] = inv_sqrt_deg[other[hit]].sum() * scale
            estimated[i] = True
        return reach, novel, dw, estimated

    # ------------------------------------------------------------------
    # The expansion
    # ------------------------------------------------------------------
    def expand(
        self,
        curie: str,
        target: str,
        origin: Optional[str] = None,
        top: int = 60,
        include: Iterable[str] = (),
        sort: str = "guided",
    ) -> dict:
        """Score every neighbour of *curie* against the *target* category.

        Args:
            curie: The current node.
            target: The target category, e.g. ``biolink:Drug``.
            origin: The path's first node; targets already joined directly to
                it are "known" and left out of ``reach_novel``. Defaults to
                *curie*.
            top: Neighbours returned per category cluster, best first. Every
                count and summary still covers all neighbours.
            include: Neighbours to return whatever their rank (the nodes on
                the user's path, so the way back stays drawn).
            sort: Which score picks each cluster's ``top`` neighbours: one of
                ``SORT_KEYS``.

        Returns:
            A JSON-ready dict: the node, the target, overall counts, one
            entry per category cluster (with its predicate breakdown) and
            the returned neighbours with their scores and edges.
        """
        g = self.graph
        u = g.get_node_idx(curie)
        if u is None:
            raise KeyError(f"{curie} is not in the graph")
        u = int(u)
        tmask = self.target_mask(target)
        origin_idx = g.get_node_idx(origin) if origin else None
        origin_idx = u if origin_idx is None else int(origin_idx)
        known = self._origin_mask(origin_idx)

        other, pred, edge, incoming = self._incident(u)
        nbrs, inv = np.unique(other, return_inverse=True)
        n = len(nbrs)

        w = (
            self._pred_weight[pred]
            * self._kl_at_weight[np.asarray(self._kl_at_idx[edge], dtype=np.int64)]
        )
        log_miss = np.bincount(
            inv, weights=np.log1p(-np.minimum(w, 0.999)), minlength=n
        )
        strength = 1.0 - np.exp(log_miss)
        n_edges = np.bincount(inv, minlength=n)
        # (predicate, direction) as one code; distinct codes per neighbour.
        rel_span = 2 * len(self._pred_weight)
        rel_key = pred * 2 + incoming
        n_rel = np.bincount(
            np.unique(inv * rel_span + rel_key) // rel_span, minlength=n
        )

        deg = self.degree[nbrs]
        is_target = tmask[nbrs]
        reach, novel, dw, estimated = self._reach(nbrs, tmask, u, known)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1))
        link = strength * inv_sqrt
        lead = link * dw
        guided = np.where(is_target, link, lead)
        focus = reach / np.maximum(deg - 1, 1)
        rank_by = {
            "guided": guided,
            "lead": lead,
            "focus": focus,
            "reach": reach,
            "reach_novel": novel,
            "link": link,
            "strength": strength,
            "degree_desc": deg.astype(float),
            "degree_asc": -deg.astype(float),
        }
        if sort not in rank_by:
            raise ValueError(f"sort must be one of {sorted(rank_by)}")
        rank = rank_by[sort]

        set_codes = np.asarray(self._categories.set_of_node)[nbrs]
        primary = [self._primary[c] for c in set_codes.tolist()]

        # Clusters: one per (most specific category, is target).
        clusters: dict = {}
        for i in range(n):
            key = (primary[i], bool(is_target[i]))
            clusters.setdefault(key, []).append(i)

        include_idx = {
            int(x) for x in (g.get_node_idx(c) for c in include if c) if x is not None
        }
        returned: list = []
        cluster_out = []
        for (category, tgt), members in clusters.items():
            members = np.array(members)
            ranked = members[np.argsort(-rank[members], kind="stable")]
            chosen = list(ranked[:top].tolist())
            chosen += [
                int(i)
                for i in members.tolist()
                if int(nbrs[i]) in include_idx and i not in chosen
            ]
            returned.extend(chosen)
            # Predicate breakdown: neighbours per (predicate, direction).
            in_cluster = np.isin(inv, members)
            rel = np.unique(inv[in_cluster] * rel_span + rel_key[in_cluster])
            rel_counts = np.bincount(rel % rel_span)
            predicates = [
                {
                    "predicate": g.id_to_predicate[int(code) // 2],
                    "direction": "in" if code % 2 else "out",
                    "count": int(count),
                }
                for code, count in enumerate(rel_counts.tolist())
                if count
            ]
            predicates.sort(key=lambda p: -p["count"])
            cluster_out.append(
                {
                    "key": f"{category}|{'target' if tgt else 'other'}",
                    "category": category,
                    "is_target": tgt,
                    "count": int(len(members)),
                    "reach": float(reach[members].sum()),
                    "reach_novel": float(novel[members].sum()),
                    "leads": int((reach[members] > 0).sum()),
                    "best": float(guided[members].max()),
                    "predicates": predicates,
                    "returned": len(chosen),
                }
            )
        cluster_out.sort(key=lambda c: (not c["is_target"], -c["reach"], -c["count"]))

        returned_nodes = nbrs[returned]
        props = g.get_all_node_properties_batch(returned_nodes.tolist())
        ids = g.get_node_ids_batch(returned_nodes)
        edges_by_nbr = self._edge_details(returned, inv, pred, edge, incoming)

        max_lead = float(lead.max()) if n else 0.0
        max_link = float(link.max()) if n else 0.0
        neighbors = []
        for i in returned:
            v = int(nbrs[i])
            p = props.get(v) or {}
            edges = edges_by_nbr.get(i, [])
            neighbors.append(
                {
                    "id": ids.get(v) or g.get_node_id(v),
                    "name": p.get("name") or ids.get(v),
                    "categories": list(p.get("categories") or []),
                    "category": primary[i],
                    "cluster": f"{primary[i]}|{'target' if is_target[i] else 'other'}",
                    "is_target": bool(is_target[i]),
                    "known": bool(is_target[i] and known[v] and origin_idx != u),
                    "degree": int(deg[i]),
                    "n_edges": int(n_edges[i]),
                    "n_relations": int(n_rel[i]),
                    "strength": round(float(strength[i]), 4),
                    "reach": round(float(reach[i]), 1),
                    "reach_novel": round(float(novel[i]), 1),
                    "estimated": bool(estimated[i]),
                    "focus": round(float(focus[i]), 4),
                    "lead": float(lead[i]),
                    "link": float(link[i]),
                    "guided": float(guided[i]),
                    "lead_rel": float(lead[i] / max_lead) if max_lead else 0.0,
                    "link_rel": float(link[i] / max_link) if max_link else 0.0,
                    "publications": sum(e["publications"] for e in edges),
                    "sources": sorted({s for e in edges for s in e["sources"]}),
                    "edges": edges,
                }
            )

        root_props = g.get_all_node_properties(u) or {}
        return {
            "curie": curie,
            "name": root_props.get("name") or curie,
            "categories": list(root_props.get("categories") or []),
            "is_target": bool(tmask[u]),
            "degree": int(self.degree[u]),
            "target": target,
            "sort": sort,
            "target_total": int(tmask.sum()),
            "origin": g.get_node_id(origin_idx),
            "total_neighbors": int(n),
            "total_edges": int(len(other)),
            "direct_targets": int(is_target.sum()),
            "reach_total": float(reach.sum()),
            "clusters": cluster_out,
            "neighbors": neighbors,
        }

    def _edge_details(self, returned, inv, pred, edge, incoming) -> dict:
        """Per returned neighbour: its edges to the current node, described."""
        g = self.graph
        wanted = np.zeros(int(inv.max()) + 1 if len(inv) else 0, dtype=np.bool_)
        wanted[returned] = True
        rows = np.flatnonzero(wanted[inv]) if len(inv) else np.array([], int)
        edge_rows = edge[rows]
        pubs: dict = {}
        store = getattr(g, "attribute_store", None)
        if store is not None and len(edge_rows):
            try:
                for idx, rec in store.get_batch(edge_rows.tolist()).items():
                    for attr in rec.get("attributes") or []:
                        if attr.get("attribute_type_id") == "biolink:publications":
                            value = attr.get("value") or []
                            pubs[int(idx)] = (
                                len(value) if isinstance(value, list) else 1
                            )
            except Exception:  # noqa: BLE001 — publications are a nicety
                pass
        sources = g.edge_properties.pool_values("sources", edge_rows)
        out: dict = {}
        for row, src in zip(rows.tolist(), sources):
            e = int(edge[row])
            kl, at = self._kl_at_pool[int(self._kl_at_idx[e])]
            out.setdefault(int(inv[row]), []).append(
                {
                    "predicate": g.id_to_predicate[int(pred[row])],
                    "direction": "in" if incoming[row] else "out",
                    "knowledge_level": kl,
                    "agent_type": at,
                    "weight": round(
                        float(
                            self._pred_weight[int(pred[row])]
                            * self._kl_at_weight[int(self._kl_at_idx[e])]
                        ),
                        3,
                    ),
                    "sources": [
                        s.get("resource_id")
                        for s in (src or [])
                        if s.get("resource_role") == "primary_knowledge_source"
                    ],
                    "publications": pubs.get(e, 0),
                }
            )
        for edges in out.values():
            edges.sort(key=lambda x: -x["weight"])
        return out


def search_local(graph, query: str, limit: int = 10) -> list:
    """Substring search over node names. Only for small (mock) graphs."""
    q = (query or "").strip().lower()
    if len(q) < 2:
        return []
    props = graph.get_all_node_properties_batch(range(graph.num_nodes))
    hits = []
    for idx, p in props.items():
        name = p.get("name") or ""
        pos = name.lower().find(q)
        if pos >= 0:
            hits.append((pos, len(name), idx, name, p.get("categories") or []))
    hits.sort()
    return [
        {"curie": graph.get_node_id(idx), "label": name, "types": cats}
        for _, _, idx, name, cats in hits[:limit]
    ]
