# Mithrandir

A prototype GUI for walking the NIH Translator knowledge graph one triple at a
time, against a **local GANDALF graph** — the backend calls the gandalf library
directly, in-process, so no TRAPI server is needed. (Node-name search still uses
the SRI Name Resolver and the info cards still pull from Wikipedia.)

There are two front ends on the same server: **`/`**, the open-ended triple
walker described below, and **`/v2`**, *guided* exploration — you name a target
category up front and every hop is ranked and drawn by how well it leads there
(see [Mithrandir v2](#mithrandir-v2--guided-exploration-v2) at the end).

Search for a starting node → see its neighbours grouped by relationship
(predicate + direction) as connectors fanning out to the right → open a
relationship to list the connected nodes, **grouped by node type** and ranked by
degree → click a node to step into it. The chosen node becomes the root of the
next triple; the path you build shows in the filmstrip up top with a frame
around the triple you're viewing. **‹ Back / Forward ›**, the arrow keys, or a
click on any node in the filmstrip swipes you along the path.

## Run it

The backend imports `gandalf`, so install it and point it at an mmap graph.

```bash
# 1. install gandalf (from the repo root)
pip install -e .

# 2. build (or obtain) a graph — see the root README "Build a graph from JSONL"
#    or the gandalf-build CLI; it produces an mmap directory.

# 3. run mithrandir against that graph
cd mithrandir
GANDALF_GRAPH_PATH=/path/to/graph_mmap python3 server.py   # open http://localhost:8000
```

`GANDALF_GRAPH_PATH` defaults to `/data/graph` (the same default the gandalf
server uses), so a graph built for the server works here unchanged.

### No graph handy? Try mock mode first

To confirm the app itself works without a graph (or any network), run against
built-in synthetic data:

```bash
GANDALF_MOCK=1 python3 server.py
```

Search "metformin" / "diabetes" / "TP53", pick a result, and explore — no graph
is loaded and no network calls are made.

## Configuration (environment variables)

| Variable | Default | Purpose |
| --- | --- | --- |
| `GANDALF_PORT` | `8000` | local port |
| `GANDALF_GRAPH_PATH` | `/data/graph` | local gandalf mmap graph directory |
| `GANDALF_NAME_RESOLVER` | `https://name-resolution-sri.renci.org` | name→CURIE search |
| `GANDALF_SUBCLASS` | `false` | biolink subclass inference on lookups |
| `GANDALF_IPV4` | `true` | force IPv4 for name resolver / Wikipedia (IPv6 handshake hangs) |
| `GANDALF_TIMEOUT` | `60` | per-request timeout for name resolver / Wikipedia (seconds) |
| `GANDALF_DEGREE_WORKERS` | `8` | concurrent node-degree lookups |
| `GANDALF_MOCK` | `false` | serve synthetic data, no graph or network |

## How it works

- **Start search** → `/api/search` proxies the SRI Name Resolver autocomplete;
  pick a result, or paste a CURIE and press Enter.
- **Neighbours** → for node `X` the backend calls gandalf's `lookup()`
  in-process with two predicate-agnostic one-hop query graphs (`X --?--> n1` and
  `n1 --?--> X`, since edges are directed), reads `message.knowledge_graph`, and
  groups edges by `(predicate, direction)`. Predicate groups are sorted by
  neighbour count.
- **Connected nodes** → partitioned by primary node type into expandable groups
  (sorted by group size); inside each, nodes are ranked by node degree (read
  straight from the graph's CSR offsets, cached). The largest group (or the
  group holding your previously chosen node) opens by default.
- **Chosen node** → clicking a node records it on the source step; that node
  stays highlighted and the relationship connector links to it whenever you
  swipe back to that triple.

## Known limitations (it's a prototype)

- **Degree ranking is sampled.** A relationship can have thousands of
  neighbours; the client ranks the first `DEGREE_CAP` (300) per relationship and
  labels the list accordingly. (Degrees are now cheap in-process lookups, so this
  cap is mostly about keeping the UI list manageable.)
- **Primary type only.** Nodes are grouped by their first biolink category.
- `subclass` inference is off by default so each step shows that node's literal
  edges; set `GANDALF_IPV4`/`GANDALF_SUBCLASS` as needed.

## Files

- `server.py` — static server + in-process gandalf graph backend (with mock mode)
- `index.html`, `style.css`, `app.js` — the frontend
- `test_harness.mjs` — optional headless logic test (`npm install jsdom` first, then `node test_harness.mjs`)

---

## Mithrandir v2 — guided exploration (`/v2`)

The same server also serves a second, goal-directed front end at
**`http://localhost:8000/v2`**. v1 lets you wander; v2 asks what you are
looking for first, and then ranks every hop by how well it leads there.

Name a **start node** and a **target category** ("from this disease, find
`biolink:Drug`"). At each hop every neighbour of the current node is scored
against that target, drawn as a map, and listed. You choose the next node, for
as many hops as you like — the path is yours to build, and the walk ends when
you say so. Target-category nodes you like go in the **answers** basket, which
exports as JSON.

### Run it

```bash
cd mithrandir
GANDALF_GRAPH_PATH=/path/to/graph_mmap python3 server.py   # http://localhost:8000/v2
GANDALF_MOCK=1 python3 server.py                            # synthetic graph, no network
```

Mock mode builds a small synthetic graph (`mock_graph.py`) with gandalf's own
loader and serves it through the same code a real graph uses, so the scoring is
real even though the names are invented. Start at "Varrow syndrome" → `Drug`.

**The graph must be one `CSRGraph.load_mmap` loads** (v2 needs the node
category index that `save_mmap` writes).

### How a neighbour is scored

For the current node `u`, a neighbour `v`, and target category `T`
(`T` matches its Biolink descendants too, so `Drug` counts under
`ChemicalEntity`):

| Signal | Meaning |
| --- | --- |
| **strength** | How trustworthy the `u`–`v` link is: a noisy-or over every edge between them, each weighted by predicate specificity (`treats` ≫ `related_to`, from the Biolink hierarchy) and by knowledge level / agent type (curated ≫ text-mined). |
| **reach** | How many distinct `T` nodes sit one hop beyond `v`. |
| **reach_novel** | Those not already joined directly to the path's origin — the answers this route would actually add. |
| **focus** | `reach / degree(v)`: the share of `v`'s links that land in `T`. Finds small, dedicated neighbours. |
| **lead** | Degree-weighted path count (DWPC, as in Hetionet/Rephetio): `strength · deg(v)^-½ · Σ_t deg(t)^-½` over paths `u – v – t`. Routes through hubs count for little. |
| **link** | `strength · deg(v)^-½` — a strong *and* specific direct link; how `T` nodes themselves are ranked. |
| **guided** | The default: `link` for target nodes, `lead` for stepping stones. |

Plain degree is still available in the "Rank by" menu; the ranking is applied
server-side, so switching it re-picks which neighbours come back, not just the
order of the ones already on screen.

Why not degree alone? A hub like a much-studied gene touches everything and
floats to the top of any degree ranking while saying very little. The
degree-weighted scores above penalise exactly that, which is what makes the
second hop worth looking at.

### Reading the map

- The **current node** is in the middle; the **gold dashed goal** on the right is
  the target category.
- Neighbours are grouped into **clusters by their most specific category**, sized
  by how many they hold. Target-category clusters sit toward the goal.
- The **teal line** into a cluster is how strongly it is joined to the current
  node; the **gold flow** out to the goal is how many onward paths to the target
  it carries. A cluster with no gold flow is a dead end for this question.
- Click a cluster to open it and see its top nodes (ranked by the current
  metric); click a node for its evidence card, double-click — or press
  **Step into** — to make it the next hop. **← / →** walk the path, **Esc**
  clears the selection, and the URL hash carries the whole path, so a walk can
  be shared or reloaded.

### Endpoints

| Route | Purpose |
| --- | --- |
| `GET /api/v2/expand?curie=&target=&origin=&sort=&top=&include=` | The scored neighbourhood: summary, clusters (with predicate breakdowns) and the ranked neighbours with their edges. |
| `GET /api/v2/categories` | Every category in the graph with its node count — what the target menu is built from. |
| `GET /api/v2/search?q=` | Name search; in mock mode local, otherwise the SRI Name Resolver with each hit marked `in_graph`. |

### Known limitations (still a prototype)

- **Reach is one hop beyond the neighbour.** It is not a full search to the
  target, so a two-hop-away target is invisible until you step closer.
- **Hubs are sampled.** A neighbourhood is counted exactly up to `edge_budget`
  (20M edges, smallest neighbours first); past that, reach is estimated from a
  random sample of 2000 edges per node and marked `~` / "est." in the UI.
- **No path auto-complete yet.** Finishing a path with gandalf's own path
  finder would fit here, and the scores are already the hard part.
- Expansions are cached per (node, target, sort) for the life of the process.

### Files

- `guided.py` — the scoring engine (no HTTP, no TRAPI; reads the CSR arrays)
- `mock_graph.py` — the synthetic graph for `GANDALF_MOCK=1`
- `test_guided.py` — tests for the scores (`pytest mithrandir`)
- `v2/index.html`, `v2/app.js`, `v2/style.css` — the front end
