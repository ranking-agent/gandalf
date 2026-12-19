// Mithrandir v2 — guided exploration toward a target category.
//
// The user picks a start node and a target category. Each hop calls
// /api/v2/expand, which scores every neighbour of the current node by how
// well it leads to the target (see guided.py). This file draws the result:
//   * an SVG map: current node in the middle, neighbours clustered by type
//     around it, clusters that reach many targets placed nearer the gold
//     target "goal" on the right with a flow toward it;
//   * a side panel: summary, cluster and predicate filters, the ranked list,
//     and a detail card for the selected node;
//   * a path bar (the hops so far) and an answers basket.
"use strict";

const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";

const state = {
  categories: [],
  target: null,
  path: [],          // [{curie, name, categories, is_target, via}]
  cursor: -1,        // index of the current step in path
  data: null,        // the current /api/v2/expand response
  sort: "guided",
  hideKnown: false,
  selCluster: null,  // cluster key, or null for the overview
  selPred: null,     // "predicate|direction", or null
  selNode: null,     // neighbour curie
  answers: [],       // [{curie, name, category, target, steps:[...]}]
  pending: 0,
};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const short = (cat) => String(cat || "").replace(/^biolink:/, "");
const pshort = (p) => short(p).replace(/_/g, " ");
const fmt = (n) => {
  if (n == null) return "–";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (n >= 1e4) return Math.round(n / 1e3) + "k";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
  return Number.isInteger(n) ? String(n) : n.toFixed(n < 10 ? 1 : 0);
};
const pct = (x) => (x * 100 >= 10 ? Math.round(x * 100) : (x * 100).toFixed(1)) + "%";

const PALETTE = ["#6aa6ff", "#3ad6b5", "#c58cff", "#ff8d6b", "#7fd36b", "#ff6fa8", "#5fd0f0", "#d9a6ff", "#a0b4ff", "#e2e27a", "#73e0c0", "#ffa86b"];
const TARGET = "#f5c04a";
function catColor(cat) {
  let h = 0;
  for (const ch of String(cat)) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return PALETTE[h % PALETTE.length];
}
const nodeColor = (n) => (n.is_target ? TARGET : catColor(n.category));

async function api(path) {
  const res = await fetch(path);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
  return body;
}

function el(tag, attrs = {}, parent) {
  const isSvg = ["svg", "g", "circle", "path", "text", "line", "rect", "title"].includes(tag);
  const node = isSvg ? document.createElementNS(SVGNS, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null) continue;
    if (k === "text") node.textContent = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  if (parent) parent.appendChild(node);
  return node;
}

const SORT_FIELD = {
  guided: (n) => n.guided, focus: (n) => n.focus, reach_novel: (n) => n.reach_novel,
  reach: (n) => n.reach, link: (n) => n.link, strength: (n) => n.strength,
  degree_asc: (n) => -n.degree, degree_desc: (n) => n.degree,
};
const current = () => state.path[state.cursor];

// ---------------------------------------------------------------------------
// data
// ---------------------------------------------------------------------------
async function expandCurrent() {
  const step = current();
  if (!step || !state.target) return;
  const include = [state.path[state.cursor - 1], state.path[state.cursor + 1]]
    .filter(Boolean).map((s) => s.curie);
  const q = new URLSearchParams({
    curie: step.curie, target: state.target, origin: state.path[0].curie,
    sort: state.sort, include: include.join(","),
  });
  const ticket = ++state.pending;
  $("loading").hidden = false;
  try {
    const data = await api(`/api/v2/expand?${q}`);
    if (ticket !== state.pending) return;
    state.data = data;
    Object.assign(step, { name: data.name, categories: data.categories, is_target: data.is_target });
    // Keep the cluster that holds the next node on the path open, if any.
    const next = state.path[state.cursor + 1];
    const nextNode = next && data.neighbors.find((n) => n.id === next.curie);
    if (nextNode) { state.selCluster = nextNode.cluster; state.selNode = nextNode.id; }
    else if (state.selCluster && !data.clusters.some((c) => c.key === state.selCluster)) state.selCluster = null;
    if (state.selNode && !data.neighbors.some((n) => n.id === state.selNode)) state.selNode = null;
    render();
  } catch (e) {
    if (ticket !== state.pending) return;
    state.data = null;
    render();
    $("summary").innerHTML = `<div class="err">Could not expand ${esc(step.curie)}: ${esc(e.message)}</div>`;
  } finally {
    if (ticket === state.pending) $("loading").hidden = true;
  }
}

function stepInto(node) {
  const via = node.edges[0] ? { predicate: node.edges[0].predicate, direction: node.edges[0].direction } : null;
  state.path = state.path.slice(0, state.cursor + 1);
  state.path.push({ curie: node.id, name: node.name, categories: node.categories, is_target: node.is_target, via, n_edges: node.n_edges });
  state.cursor += 1;
  state.selCluster = null; state.selPred = null; state.selNode = null;
  expandCurrent();
}

function goTo(i) {
  if (i < 0 || i >= state.path.length || i === state.cursor) return;
  state.cursor = i;
  state.selCluster = null; state.selPred = null; state.selNode = null;
  expandCurrent();
}

function startAt(curie, name) {
  state.path = [{ curie, name: name || curie, categories: [], via: null }];
  state.cursor = 0;
  state.selCluster = null; state.selPred = null; state.selNode = null;
  $("overlay").hidden = true;
  expandCurrent();
}

// ---------------------------------------------------------------------------
// answers basket
// ---------------------------------------------------------------------------
const isAnswer = (curie) => state.answers.some((a) => a.curie === curie);
function toggleAnswer(node) {
  if (isAnswer(node.id)) {
    state.answers = state.answers.filter((a) => a.curie !== node.id);
  } else {
    const steps = state.path.slice(0, state.cursor + 1).map((s) => ({ curie: s.curie, name: s.name, via: s.via }));
    const e = node.edges[0];
    steps.push({ curie: node.id, name: node.name, via: e ? { predicate: e.predicate, direction: e.direction } : null });
    state.answers.push({ curie: node.id, name: node.name, category: node.category, target: state.target, steps });
  }
  saveAnswers();
  render();
}
function saveAnswers() {
  try { localStorage.setItem("mithrandir.v2.answers", JSON.stringify(state.answers)); } catch (_) { /* private mode */ }
  $("answerCount").textContent = state.answers.length;
}
function renderAnswers() {
  const ol = $("answers");
  ol.innerHTML = "";
  if (!state.answers.length) {
    ol.innerHTML = `<div class="empty">No answers yet. Select a gold (target) node and press <b>★ Add to answers</b>.</div>`;
    return;
  }
  state.answers.forEach((a) => {
    const li = el("li", {}, ol);
    el("button", { class: "rm", text: "✕", title: "Remove", onclick: () => { state.answers = state.answers.filter((x) => x !== a); saveAnswers(); renderAnswers(); render(); } }, li);
    el("div", { class: "nm", html: `<span class="lit">★</span> ${esc(a.name)}` }, li);
    el("div", { class: "via", text: `${a.curie} · ${short(a.category)}` }, li);
    el("div", { class: "via", html: a.steps.map((s, i) => (i ? hopText(s.via) + " " : "") + esc(s.name)).join(" ") }, li);
  });
}
function hopText(via) {
  if (!via) return "→";
  return via.direction === "out" ? `─${esc(pshort(via.predicate))}→` : `←${esc(pshort(via.predicate))}─`;
}

// ---------------------------------------------------------------------------
// render
// ---------------------------------------------------------------------------
function visibleNeighbors() {
  const d = state.data;
  if (!d) return [];
  let list = d.neighbors;
  if (state.hideKnown) list = list.filter((n) => !n.known);
  if (state.selCluster) list = list.filter((n) => n.cluster === state.selCluster);
  if (state.selPred) {
    const [p, dir] = state.selPred.split("|");
    list = list.filter((n) => n.edges.some((e) => e.predicate === p && e.direction === dir));
  }
  const key = SORT_FIELD[state.sort];
  return [...list].sort((a, b) => key(b) - key(a));
}

function render() {
  renderPath();
  renderSummary();
  renderClusters();
  renderPreds();
  renderDetail();
  renderList();
  renderGraph();
  renderLegend();
  updateHash();
}

function renderPath() {
  const bar = $("pathbar");
  bar.innerHTML = "";
  state.path.forEach((s, i) => {
    if (i > 0) {
      const v = s.via;
      el("span", {
        class: "hop" + (i > state.cursor ? " ahead" : ""),
        html: v ? `<span class="${v.direction}">${hopText(v)}</span>` : "→",
      }, bar);
    }
    const cat = s.categories && s.categories[0];
    el("button", {
      class: "step" + (i === state.cursor ? " current" : "") + (i > state.cursor ? " ahead" : "") + (s.is_target ? " is-target" : ""),
      html: `${s.is_target ? '<span class="lit">★</span>' : ""}${esc(s.name)} ${cat ? `<span class="cat">${esc(short(cat))}</span>` : ""}`,
      title: s.curie, onclick: () => goTo(i),
    }, bar);
  });
  if (state.path.length) el("span", { class: "hop-count", text: `${state.cursor} hop${state.cursor === 1 ? "" : "s"}` }, bar);
  const s0 = state.path[0];
  $("startChip").textContent = s0 ? s0.name : "choose a start node";
}

function renderSummary() {
  const d = state.data;
  const box = $("summary");
  if (!d) { box.innerHTML = ""; return; }
  const tname = short(d.target);
  box.innerHTML = `
    <h2>${d.is_target ? '<span class="lit">★</span> ' : ""}${esc(d.name)}</h2>
    <div class="cats">${esc(d.curie)} · ${esc(d.categories.map(short).slice(0, 3).join(", "))}</div>
    <div class="stats">
      <div class="stat"><div class="v">${fmt(d.total_neighbors)}</div><div class="k">neighbours</div></div>
      <div class="stat"><div class="v">${fmt(d.total_edges)}</div><div class="k">edges</div></div>
      <div class="stat t"><div class="v">${fmt(d.direct_targets)}</div><div class="k">${esc(tname)} here</div></div>
      <div class="stat t"><div class="v">${fmt(d.reach_total)}</div><div class="k">paths to ${esc(tname)} +1 hop</div></div>
    </div>`;
}

function renderClusters() {
  const box = $("clusters");
  box.innerHTML = "";
  const d = state.data;
  if (!d) return;
  el("button", { class: "chip" + (state.selCluster ? "" : " on"), text: "All types", onclick: () => { state.selCluster = null; state.selPred = null; render(); } }, box);
  d.clusters.forEach((c) => {
    el("button", {
      class: "chip" + (c.is_target ? " t" : "") + (state.selCluster === c.key ? " on" : ""),
      title: c.is_target ? `${short(c.category)}: in the target category` : `${fmt(c.reach)} paths onward to ${short(d.target)}`,
      html: `<i style="background:${c.is_target ? TARGET : catColor(c.category)}"></i>${esc(short(c.category))}<span class="n">${fmt(c.count)}</span>`,
      onclick: () => selectCluster(c.key),
    }, box);
  });
}

function selectCluster(key) {
  state.selCluster = state.selCluster === key ? null : key;
  state.selPred = null;
  render();
}

function renderPreds() {
  const box = $("preds");
  box.innerHTML = "";
  const c = state.data && state.data.clusters.find((x) => x.key === state.selCluster);
  if (!c) return;
  c.predicates.slice(0, 14).forEach((p) => {
    const code = `${p.predicate}|${p.direction}`;
    el("button", {
      class: `chip pred ${p.direction}` + (state.selPred === code ? " on" : ""),
      title: p.direction === "out" ? `${current().name} → ${pshort(p.predicate)} → neighbour` : `neighbour → ${pshort(p.predicate)} → ${current().name}`,
      html: `${p.direction === "out" ? "→" : "←"} ${esc(pshort(p.predicate))} <span class="n">${fmt(p.count)}</span>`,
      onclick: () => { state.selPred = state.selPred === code ? null : code; render(); },
    }, box);
  });
}

function renderList() {
  const ol = $("nodelist");
  ol.innerHTML = "";
  const d = state.data;
  if (!d) { $("listHead").textContent = ""; return; }
  const list = visibleNeighbors();
  const key = SORT_FIELD[state.sort];
  const max = Math.max(...list.map((n) => Math.abs(key(n))), 1e-12);
  const min = Math.min(...list.map(key), 0);
  const c = d.clusters.find((x) => x.key === state.selCluster);
  const total = c ? c.count : d.total_neighbors;
  const shown = c ? c.returned : d.neighbors.length;
  $("listHead").textContent = `${list.length} shown` +
    (shown < total ? ` · top ${fmt(shown)} of ${fmt(total)} ${c ? short(c.category) : "neighbours"} by this ranking` : "");
  list.slice(0, 300).forEach((n) => {
    const v = key(n);
    const rel = state.sort === "degree_asc" ? (v - min) / ((0 - min) || 1) : v / max;
    const li = el("li", {
      class: "row" + (n.id === state.selNode ? " sel" : "") + (n.is_target ? " tg" : ""),
      onclick: () => { state.selNode = n.id; render(); },
      ondblclick: () => stepInto(n),
      title: "Click for details, double-click to step into",
    }, ol);
    el("div", { class: "nm", html: `${isAnswer(n.id) ? '<span class="star">★</span> ' : ""}${esc(n.name)}` }, li);
    el("div", { class: "bar", html: `<span style="width:${Math.max(2, Math.round(rel * 100))}%"></span>` }, li);
    const meta = [
      `<span style="color:${nodeColor(n)}">${esc(short(n.category))}</span>`,
      n.is_target ? `<span class="t">target</span>` : `<span class="t">→ ${fmt(n.reach)}${n.estimated ? "~" : ""} ${esc(short(d.target))}</span>`,
      n.is_target ? "" : `focus ${pct(n.focus)}`,
      `deg ${fmt(n.degree)}`,
      `str ${n.strength.toFixed(2)}`,
      n.publications ? `${fmt(n.publications)} pubs` : "",
      n.known ? `<span class="known">known</span>` : "",
    ].filter(Boolean);
    // Each item is its own element so the row's flex gap separates them.
    el("div", { class: "meta", html: meta.map((m) => `<span>${m}</span>`).join("") }, li);
  });
  if (!list.length) ol.innerHTML = `<div class="empty">No neighbours match these filters.</div>`;
}

function renderDetail() {
  const box = $("detail");
  const d = state.data;
  const n = d && d.neighbors.find((x) => x.id === state.selNode);
  if (!n) { box.hidden = true; return; }
  box.hidden = false;
  const cur = current().name;
  const tname = short(d.target);
  const why = n.is_target
    ? `<b>Candidate ${esc(tname)}.</b> Joined to ${esc(cur)} by ${n.n_edges} edge${n.n_edges === 1 ? "" : "s"} ` +
      `(${n.n_relations} relation${n.n_relations === 1 ? "" : "s"}), link strength <b>${n.strength.toFixed(2)}</b>, degree ${fmt(n.degree)}.` +
      (n.known ? ` Already joined directly to the start node.` : "")
    : `Leads to <b>${fmt(n.reach)}${n.estimated ? " (est.)" : ""} ${esc(tname)}</b> one hop on, ` +
      `<b>${fmt(n.reach_novel)}</b> not already linked to the start; <b>${pct(n.focus)}</b> of its ${fmt(n.degree)} links go to ${esc(tname)}. ` +
      `Link strength to ${esc(cur)}: <b>${n.strength.toFixed(2)}</b>.`;
  box.innerHTML = `
    <h3>${n.is_target ? '<span class="lit">★</span> ' : ""}${esc(n.name)}</h3>
    <div class="id">${esc(n.id)} · ${esc(n.categories.map(short).slice(0, 3).join(", "))}</div>
    <div class="why">${why}</div>
    <ul class="edges">${n.edges.map((e) => `
      <li><span class="p ${e.direction}">${e.direction === "out" ? `${esc(cur)} ─${esc(pshort(e.predicate))}→ this` : `this ─${esc(pshort(e.predicate))}→ ${esc(cur)}`}</span>
          <span class="w">w ${e.weight.toFixed(2)}</span>
          <span class="s">${esc(e.knowledge_level)} · ${esc(e.agent_type)} · ${esc(e.sources.join(", ") || "no primary source")}${e.publications ? ` · ${e.publications} pubs` : ""}</span></li>`).join("")}
    </ul>
    <div class="actions"></div>`;
  const actions = box.querySelector(".actions");
  el("button", { class: "btn-primary", text: "Step into →", onclick: () => stepInto(n) }, actions);
  if (n.is_target) {
    el("button", { class: "btn-ghost", text: isAnswer(n.id) ? "★ Remove answer" : "★ Add to answers", onclick: () => toggleAnswer(n) }, actions);
  }
}

function renderLegend() {
  const d = state.data;
  $("legend").innerHTML = d
    ? `<span><i style="background:${TARGET}"></i>${esc(short(d.target))} (target)</span>
       <span>Clusters nearer the goal reach more targets; the gold flow is paths onward</span>
       <span>Click a cluster to open it · double-click a node to step in</span>`
    : "";
}

// ---------------------------------------------------------------------------
// the graph
// ---------------------------------------------------------------------------
function renderGraph() {
  const svg = $("graph");
  svg.innerHTML = "";
  const d = state.data;
  if (!d) return;
  const W = svg.clientWidth || 800;
  const H = svg.clientHeight || 600;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const cx = W * 0.44, cy = H * 0.5;
  const goal = { x: W - 70, y: cy };
  const R = Math.max(120, Math.min(W * 0.27, H * 0.34));

  const layerFlow = el("g", {}, svg);
  const layerLinks = el("g", {}, svg);
  const layerNodes = el("g", {}, svg);

  // goal
  const gGoal = el("g", { class: "g-goal" }, layerNodes);
  el("circle", { cx: goal.x, cy: goal.y, r: 30 }, gGoal);
  el("text", { x: goal.x, y: goal.y + 4, "text-anchor": "middle", class: "g-tsub", text: "GOAL" }, gGoal);
  el("text", { x: goal.x, y: goal.y + 48, "text-anchor": "middle", class: "g-label", text: short(d.target) }, gGoal);
  el("text", { x: goal.x, y: goal.y + 62, "text-anchor": "middle", class: "g-sub", text: `${fmt(d.target_total)} in graph` }, gGoal);

  // back to the previous step
  const prev = state.path[state.cursor - 1];
  if (prev) {
    const bx = 64, by = cy;
    el("path", { d: `M${bx + 22},${by} L${cx - 34},${cy}`, stroke: "#61708a", "stroke-dasharray": "4 4", fill: "none" }, layerLinks);
    const gb = el("g", { class: "g-back", onclick: () => goTo(state.cursor - 1) }, layerNodes);
    el("circle", { cx: bx, cy: by, r: 22 }, gb);
    el("text", { x: bx, y: by + 4, "text-anchor": "middle", class: "g-sub", text: "back" }, gb);
    el("text", { x: bx, y: by + 40, "text-anchor": "middle", class: "g-label", text: trunc(prev.name, 18) }, gb);
  }

  // place clusters: targets toward the goal (angle 0), the rest by reach,
  // alternating above and below, the best nearest the goal side.
  const clusters = d.clusters;
  const targets = clusters.filter((c) => c.is_target);
  const others = clusters.filter((c) => !c.is_target).sort((a, b) => b.reach - a.reach || b.count - a.count);
  const pos = new Map();
  targets.forEach((c, i) => pos.set(c.key, (i - (targets.length - 1) / 2) * 0.42));
  const startA = targets.length ? 0.32 + 0.21 * targets.length : 0.25;
  const endA = prev ? Math.PI - 0.42 : Math.PI;
  const slots = Math.ceil(others.length / 2);
  others.forEach((c, i) => {
    const k = Math.floor(i / 2);
    const a = startA + (slots > 1 ? (k / (slots - 1)) * (endA - startA) : (endA - startA) * 0.35);
    pos.set(c.key, i % 2 === 0 ? -a : a);
  });
  const spacing = (2 * Math.PI * R) / Math.max(clusters.length, 1);
  const maxReach = Math.max(...clusters.map((c) => c.reach), 1);
  const maxCount = Math.max(...clusters.map((c) => c.count), 1);

  const vis = new Set(visibleNeighbors().map((n) => n.id));

  clusters.forEach((c) => {
    const a = pos.get(c.key);
    const x = cx + R * Math.cos(a), y = cy + R * Math.sin(a);
    const r = Math.max(12, Math.min(44, spacing * 0.36, 10 + 30 * Math.sqrt(c.count / maxCount)));
    const color = c.is_target ? TARGET : catColor(c.category);
    const sel = state.selCluster === c.key;
    const dim = state.selCluster && !sel;

    // center → cluster
    el("path", {
      d: `M${cx},${cy} L${x},${y}`, fill: "none",
      stroke: c.is_target ? TARGET : c.reach > 0 ? "#3ad6b5" : "#2c3848",
      "stroke-opacity": dim ? 0.15 : c.is_target ? 0.8 : 0.25 + 0.6 * (c.reach / maxReach),
      "stroke-width": 1 + Math.log2(c.count + 1),
    }, layerLinks);
    // cluster → goal flow
    if (c.reach > 0 || c.is_target) {
      const mx = (x + goal.x) / 2, my = Math.min(y, goal.y) - 0 + (y - goal.y) * 0.15;
      el("path", {
        d: `M${x},${y} Q${mx},${my} ${goal.x - 30},${goal.y}`, fill: "none", stroke: TARGET,
        "stroke-opacity": dim ? 0.06 : c.is_target ? 0.5 : 0.18 + 0.3 * (c.reach / maxReach),
        "stroke-width": c.is_target ? 2 : 1 + 9 * Math.sqrt(c.reach / maxReach),
        "stroke-dasharray": c.is_target ? "3 5" : null,
      }, layerFlow);
    }

    const g = el("g", { class: "g-cluster" + (sel ? " sel" : "") + (dim ? " dim" : ""), onclick: () => selectCluster(c.key) }, layerNodes);
    g.addEventListener("mousemove", (ev) => tip(ev, `<b>${esc(short(c.category))}${c.is_target ? " · target" : ""}</b>
      <div class="kv">${fmt(c.count)} neighbours · ${c.predicates.length} relation types</div>
      ${c.is_target ? "" : `<div class="kv">${fmt(c.reach)} paths onward to ${esc(short(d.target))} (${fmt(c.reach_novel)} new) · ${fmt(c.leads)} lead there</div>`}
      <div class="kv">top: ${esc(c.predicates.slice(0, 3).map((p) => (p.direction === "out" ? "→" : "←") + pshort(p.predicate)).join(", "))}</div>`));
    g.addEventListener("mouseleave", untip);
    el("circle", { class: "body", cx: x, cy: y, r, fill: color, "fill-opacity": 0.16, stroke: color }, g);
    el("text", { x, y: y + 4, "text-anchor": "middle", class: "g-label", text: fmt(c.count) }, g);
    const below = Math.sin(a) >= -0.2;
    const ly = below ? y + r + 14 : y - r - 18;
    el("text", { x, y: ly, "text-anchor": "middle", class: "g-label", text: short(c.category) }, g);
    if (!c.is_target) el("text", { x, y: ly + 12, "text-anchor": "middle", class: c.reach > 0 ? "g-tsub" : "g-sub", text: c.reach > 0 ? `→ ${fmt(c.reach)}` : "no onward paths" }, g);

    // satellites: the cluster's nodes, fanned out away from the centre
    const members = d.neighbors.filter((n) => n.cluster === c.key && vis.has(n.id));
    const key = SORT_FIELD[state.sort];
    members.sort((p, q) => key(q) - key(p));
    const onPath = new Set([state.path[state.cursor - 1], state.path[state.cursor + 1]].filter(Boolean).map((s) => s.curie));
    let shown = members.slice(0, sel ? 24 : state.selCluster ? 0 : 4);
    // Nodes on the path are always drawn when their cluster is open.
    if (sel) shown = shown.concat(members.filter((m) => onPath.has(m.id) && !shown.includes(m)));
    const k = shown.length;
    // Satellites sit on arc rows outside the cluster, fanned away from the
    // centre. Spacing is worked out from each row's radius so they never
    // overlap, and the fan is kept clear of the goal.
    const rowSize = sel ? 8 : k;
    const limit = goal.x - 54;
    for (let i = 0; i < k; i++) {
      const n = shown[i];
      const rowIdx = Math.floor(i / rowSize);
      const inRow = Math.min(rowSize, k - rowIdx * rowSize);
      const j = i % rowSize;
      const rr = (sel ? r + 30 : r + 16) + rowIdx * 32;
      const step = Math.min(0.5, (sel ? 26 : 22) / rr);
      const t = (j - (inRow - 1) / 2) * step;
      const nx = Math.max(12, Math.min(limit, x + rr * Math.cos(a + t)));
      const ny = Math.max(14, Math.min(H - 14, y + rr * Math.sin(a + t)));
      const score = n.is_target ? n.link_rel : n.lead_rel;
      const nr = sel ? 4 + 7 * Math.sqrt(score) : 3 + 3 * Math.sqrt(score);
      el("line", { x1: x, y1: y, x2: nx, y2: ny, stroke: nodeColor(n), "stroke-opacity": 0.22 }, layerLinks);
      const gn = el("g", {
        class: "g-node" + (n.id === state.selNode ? " sel" : "") + (onPath.has(n.id) ? " onpath" : ""),
        onclick: (ev) => { ev.stopPropagation(); state.selCluster = c.key; state.selNode = n.id; render(); },
        ondblclick: (ev) => { ev.stopPropagation(); stepInto(n); },
      }, layerNodes);
      gn.addEventListener("mousemove", (ev) => tip(ev, nodeTip(n, d)));
      gn.addEventListener("mouseleave", untip);
      el("circle", { cx: nx, cy: ny, r: nr, fill: nodeColor(n) }, gn);
      if (isAnswer(n.id)) el("text", { x: nx + nr + 1, y: ny - nr, class: "star", text: "★" }, gn);
      // Label the outermost row only, plus whatever is selected or on the path.
      const outer = rowIdx === Math.floor((k - 1) / rowSize);
      if (sel && (outer || n.id === state.selNode || onPath.has(n.id))) {
        const right = Math.cos(a + t) >= 0;
        el("text", {
          x: nx + (right ? nr + 5 : -nr - 5), y: ny + 3.5,
          "text-anchor": right ? "start" : "end", class: "g-sub", text: trunc(n.name, 20),
        }, gn);
      }
    }
  });

  // current node
  const gc = el("g", { class: "g-center" }, layerNodes);
  el("circle", { cx, cy, r: 30 }, gc);
  el("text", { x: cx, y: cy + 4, "text-anchor": "middle", class: "g-sub", text: `hop ${state.cursor}` }, gc);
  el("text", { x: cx, y: cy + 48, "text-anchor": "middle", class: "g-label", text: trunc(d.name, 30) }, gc);
}

function trunc(s, n) { s = String(s || ""); return s.length > n ? s.slice(0, n - 1) + "…" : s; }

function nodeTip(n, d) {
  return `<b>${n.is_target ? "★ " : ""}${esc(n.name)}</b>
    <div class="kv">${esc(short(n.category))} · degree ${fmt(n.degree)} · strength ${n.strength.toFixed(2)}</div>
    ${n.is_target ? `<div class="kv">candidate ${esc(short(d.target))}${n.known ? " · known" : ""}</div>`
      : `<div class="kv">→ ${fmt(n.reach)}${n.estimated ? "~" : ""} ${esc(short(d.target))} (${fmt(n.reach_novel)} new) · focus ${pct(n.focus)}</div>`}
    <div class="kv">${esc(n.edges.slice(0, 2).map((e) => (e.direction === "out" ? "→" : "←") + pshort(e.predicate)).join(", "))}</div>`;
}
function tip(ev, html) {
  const t = $("tooltip");
  const box = $("canvasWrap").getBoundingClientRect();
  t.innerHTML = html;
  t.hidden = false;
  const x = ev.clientX - box.left + 14, y = ev.clientY - box.top + 14;
  t.style.left = Math.min(x, box.width - t.offsetWidth - 8) + "px";
  t.style.top = Math.min(y, box.height - t.offsetHeight - 8) + "px";
}
function untip() { $("tooltip").hidden = true; }

// ---------------------------------------------------------------------------
// URL state: #t=<target>&p=<curie>,<curie>,...&c=<cursor>
// ---------------------------------------------------------------------------
function updateHash() {
  if (!state.path.length) return;
  const h = new URLSearchParams({ t: state.target, p: state.path.map((s) => s.curie).join(","), c: state.cursor });
  history.replaceState(null, "", "#" + h.toString());
}
function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  const p = (h.get("p") || "").split(",").filter(Boolean);
  if (!p.length) return false;
  if (h.get("t")) state.target = h.get("t");
  state.path = p.map((curie) => ({ curie, name: curie, categories: [], via: null }));
  state.cursor = Math.max(0, Math.min(p.length - 1, parseInt(h.get("c") || String(p.length - 1), 10) || 0));
  return true;
}

// ---------------------------------------------------------------------------
// start overlay
// ---------------------------------------------------------------------------
let picked = null;
function openOverlay() {
  $("overlay").hidden = false;
  $("startCancel").hidden = !state.path.length;
  $("overlayTarget").value = state.target;
  $("searchInput").focus();
}
function setupOverlay() {
  const input = $("searchInput"), list = $("acList");
  let timer = null, items = [], active = -1;
  const choose = (it) => {
    picked = { curie: it.curie, name: it.label };
    input.value = `${it.label}  (${it.curie})`;
    list.hidden = true;
    $("startGo").disabled = false;
    $("startErr").textContent = it.in_graph === false ? "That node is not in this graph." : "";
    $("startGo").disabled = it.in_graph === false;
  };
  const draw = () => {
    list.innerHTML = "";
    items.forEach((it, i) => {
      el("div", {
        class: "ac-item" + (i === active ? " on" : "") + (it.in_graph === false ? " missing" : ""),
        html: `<span>${esc(it.label)}</span><span class="c">${esc(it.curie)} · ${esc(short((it.types || [])[0]))}${it.in_graph === false ? " · not in graph" : ""}</span>`,
        onmousedown: (ev) => { ev.preventDefault(); choose(it); },
      }, list);
    });
    list.hidden = !items.length;
  };
  input.addEventListener("input", () => {
    picked = null;
    $("startGo").disabled = true;
    const q = input.value.trim();
    clearTimeout(timer);
    if (/^[A-Za-z][\w.-]*:\S+$/.test(q)) {
      picked = { curie: q, name: q };
      $("startGo").disabled = false;
    }
    if (q.length < 2) { items = []; draw(); return; }
    timer = setTimeout(async () => {
      try { items = (await api(`/api/v2/search?q=${encodeURIComponent(q)}`)).results || []; }
      catch (e) { items = []; $("startErr").textContent = e.message; }
      active = -1; draw();
    }, 200);
  });
  input.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowDown") { active = Math.min(items.length - 1, active + 1); draw(); ev.preventDefault(); }
    else if (ev.key === "ArrowUp") { active = Math.max(0, active - 1); draw(); ev.preventDefault(); }
    else if (ev.key === "Enter") {
      if (active >= 0 && items[active]) choose(items[active]);
      else if (picked) go();
    }
  });
  input.addEventListener("blur", () => setTimeout(() => (list.hidden = true), 100));
  const go = () => {
    if (!picked) return;
    state.target = $("overlayTarget").value;
    $("targetSelect").value = state.target;
    startAt(picked.curie, picked.name);
  };
  $("startGo").addEventListener("click", go);
  $("startCancel").addEventListener("click", () => ($("overlay").hidden = true));
}

function fillTargets() {
  const common = ["biolink:Drug", "biolink:ChemicalEntity", "biolink:SmallMolecule", "biolink:Disease", "biolink:Gene", "biolink:Protein", "biolink:PhenotypicFeature", "biolink:Pathway", "biolink:BiologicalProcess"];
  const byName = new Map(state.categories.map((c) => [c.category, c]));
  const first = common.filter((c) => byName.has(c)).map((c) => byName.get(c));
  const rest = state.categories.filter((c) => !common.includes(c.category));
  for (const sel of [$("targetSelect"), $("overlayTarget")]) {
    sel.innerHTML = "";
    const g1 = el("optgroup", { label: "Common" }, sel);
    first.forEach((c) => el("option", { value: c.category, text: `${short(c.category)}  (${fmt(c.count)})` }, g1));
    const g2 = el("optgroup", { label: "All categories" }, sel);
    rest.forEach((c) => el("option", { value: c.category, text: `${short(c.category)}  (${fmt(c.count)})` }, g2));
  }
  if (!state.target) state.target = (first[0] || state.categories[0] || {}).category;
  $("targetSelect").value = state.target;
  $("overlayTarget").value = state.target;
}

// ---------------------------------------------------------------------------
// boot
// ---------------------------------------------------------------------------
async function boot() {
  try { state.answers = JSON.parse(localStorage.getItem("mithrandir.v2.answers") || "[]"); } catch (_) { state.answers = []; }
  saveAnswers();
  setupOverlay();
  $("startChip").addEventListener("click", openOverlay);
  $("targetSelect").addEventListener("change", (e) => { state.target = e.target.value; state.selCluster = null; state.selPred = null; expandCurrent(); });
  $("sortSelect").addEventListener("change", (e) => { state.sort = e.target.value; expandCurrent(); });
  $("hideKnown").addEventListener("change", (e) => { state.hideKnown = e.target.checked; render(); });
  $("answersBtn").addEventListener("click", () => { renderAnswers(); $("drawer").hidden = false; });
  $("drawerClose").addEventListener("click", () => ($("drawer").hidden = true));
  $("exportBtn").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(state.answers, null, 2)], { type: "application/json" });
    const a = el("a", { href: URL.createObjectURL(blob), download: "mithrandir-answers.json" });
    a.click();
  });
  window.addEventListener("resize", () => renderGraph());
  document.addEventListener("keydown", (ev) => {
    if (ev.target.closest("input, select")) return;
    if (ev.key === "ArrowLeft") goTo(state.cursor - 1);
    if (ev.key === "ArrowRight") goTo(state.cursor + 1);
    if (ev.key === "Escape") { state.selCluster = null; state.selNode = null; render(); }
  });

  const restored = readHash();
  try {
    const res = await api("/api/v2/categories");
    state.categories = res.categories;
    $("mockBadge").hidden = !res.mock;
    $("startNote").textContent = res.mock
      ? "Mock mode: a small synthetic graph with invented names. Try “Varrow syndrome” → Drug."
      : "Names come from the SRI Name Resolver; only nodes in the local graph can be expanded.";
  } catch (e) {
    $("startErr").textContent = `Could not load categories: ${e.message}`;
  }
  fillTargets();
  if (restored) { $("overlay").hidden = true; expandCurrent(); }
  else openOverlay();
}

boot();
