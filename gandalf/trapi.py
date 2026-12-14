"""TRAPI 2.0 protocol constants, query parameters, and Response assembly.

TRAPI 2.0 moved the query-time knobs that do not change a query's meaning
(``log_level``, ``bypass_cache`` and the new ``timeout``) out of the request
body's top level and into a ``parameters`` object, which the server MUST
repeat back in its Response.  ``QueryParameters`` below is that object's
``additionalProperties: true`` nature put to use: it carries the standard TRAPI
knobs alongside gandalf's own (``subclass``, ``dehydrated``, ...).

This module owns the pieces of the protocol that are not about graph search:
reading those parameters, enforcing a client's time budget, stamping the
Response envelope, and the serialization rules below.

Nulls and empty containers
--------------------------
TRAPI 2.0 is an ``openapi: 3.1.2`` document and dropped every ``nullable:
true`` that 1.x carried.  Under OpenAPI 3.1 / JSON Schema 2020-12 a property
declared ``type: string`` does not admit null (that would need
``type: ["string", "null"]``, which the spec never uses), so **an absent value
must be an absent property, never null**.  The only exceptions are
``Attribute.value`` and ``AttributeConstraint.value``, which declare no
``type`` at all ("May be any data type"), and anything under an
``additionalProperties: true``.

Empty containers are *not* forbidden across the board -- the rule is
per-property, and there are three cases:

1. ``minItems: 1`` / ``minProperties: 1`` on an **optional** property: an
   empty value is invalid, so the property is omitted instead.  These are the
   ones worth naming in code, because they are the ones a server can get wrong
   quietly: ``Message.auxiliary_graphs``, ``Edge.qualifiers``,
   ``RetrievalSource.upstream_resource_ids``, ``Response.logs``,
   ``Response.data_release_versions``, ``Result.analyses``,
   ``Analysis.edge_bindings``, ``Analysis.support_graphs``, ``MetaEdge``'s
   list properties, and the QNode / QEdge / QPath constraint lists that come
   back in the echoed ``query_graph``.
2. ``minItems: 1`` on a **required** property (``Node.categories``,
   ``Edge.sources``, ``NodeBinding.ids``, ``EdgeBinding.ids``,
   ``AuxiliaryGraph.edges``, ``Result.node_bindings``): omitting it does not
   help, so an empty value is a data problem to fix at its source.
3. No minimum at all, where an empty container is perfectly valid:
   ``KnowledgeGraph.nodes`` / ``.edges`` (and ``nodes`` is required, so it must
   stay), ``Node.attributes``, ``Edge.attributes``, ``Analysis.attributes``.
   ``Message.results`` belongs here and goes further -- 2.0 says that when
   results are expected and none were found the property "SHOULD be an array
   with 0 Results in it", so emptying it out would be the violation.

Because of case 3 there is no blanket "strip falsy values" pass here, and
because a response can carry millions of results there is no recursive walk of
one either: each value is kept valid where it is produced.
"""

import logging
import time
from typing import Any, Optional, Union, cast

import orjson
from translator_tom import CURIE
from translator_tom.model_dicts import (
    AttributeDict,
    EdgeDict,
    KnowledgeGraphDict,
    LogEntryDict,
    MessageDict,
    NodeDict,
    QualifierDict,
    QueryDict,
    QueryParametersDict,
    ResponseDict,
    RetrievalSourceDict,
)
from typing_extensions import NotRequired, TypedDict

from gandalf.biolink import NAMED_THING
from gandalf.config import settings
from gandalf.logging_config import log_timestamp
from gandalf.memory import rss_anon_kb

logger = logging.getLogger(__name__)

#: Version of the TRAPI schema this server implements.
SCHEMA_VERSION = "2.0.0"


class QueryTimeout(Exception):
    """Raised when a query exceeds the client's ``parameters.timeout`` budget."""


class QueryTooLarge(Exception):
    """Raised when a query outgrows ``max_path_limit`` or ``query_memory_limit_mb``.

    The query is refused rather than answered with a truncated result set:
    a client cannot tell which results a truncation dropped.
    """


class TimeoutNotSatisfiable(ValueError):
    """Raised when the client's requested timeout is below what this server offers.

    TRAPI 2.0: "If the service knows it cannot respond in the given time, it
    MAY respond with an HTTP 409 and a response explaining its time
    capabilities."
    """


def resolve_timeout(parameters: Optional[QueryParametersDict]) -> Optional[float]:
    """Return the wall-clock budget in seconds for a query, or None for unlimited.

    Reads TRAPI 2.0's ``parameters.timeout``:

    - absent: the server's own default (``settings.query_timeout``), if any
    - negative: "disable any default timeout the server implements"
    - positive: the client's budget

    Args:
        parameters: The request's ``parameters`` object, if any.

    Returns:
        The budget in seconds, or None when no timeout applies.

    Raises:
        TimeoutNotSatisfiable: if the client asks for a budget this server
            knows it cannot meet.

    Examples:
        >>> resolve_timeout({"timeout": 30})
        30.0
        >>> resolve_timeout({"timeout": -1}) is None
        True
        >>> resolve_timeout({"timeout": 0}) is None
        True
    """
    if not parameters or "timeout" not in parameters:
        default = settings.query_timeout
        return float(default) if default > 0 else None

    requested = parameters["timeout"]
    if not isinstance(requested, (int, float)) or isinstance(requested, bool):
        raise TimeoutNotSatisfiable(
            f"parameters.timeout must be a number of seconds, got {requested!r}"
        )

    requested = float(requested)
    if requested <= 0:
        # Negative disables the server default; zero is treated the same way
        # rather than as a budget no query could ever meet.
        return None

    if requested < settings.min_query_timeout:
        raise TimeoutNotSatisfiable(
            f"requested timeout of {requested}s is below the {settings.min_query_timeout}s "
            f"this server can answer within; omit parameters.timeout to accept "
            f"the server default, or send a negative value to disable it"
        )

    return requested


#: Seconds between two readings of the process's memory by one Deadline.
_MEMORY_CHECK_SECONDS = 0.25


class Deadline:
    """One query's limits: a wall-clock budget and the server's memory ceiling.

    Checked at stage boundaries, on every step of an edge traversal and
    every few thousand results.  An instance with neither limit is falsy and
    :meth:`check` is a no-op, so the unlimited path costs nothing.

    The memory ceiling is ``settings.query_memory_limit_mb``, read when the
    instance is made, against the process's anonymous RSS: a query that
    takes the process past it is refused with :class:`QueryTooLarge`.

    Examples:
        >>> bool(Deadline(None))
        False
        >>> Deadline(None).check("qedge")
        >>> expired = Deadline(0.0000001)
        >>> import time; time.sleep(0.001)
        >>> expired.check("qedge")
        Traceback (most recent call last):
        gandalf.trapi.QueryTimeout: query exceeded the 1e-07s timeout during qedge
    """

    __slots__ = ("budget", "memory_limit_kb", "_start", "_memory_checked")

    def __init__(self, budget: Optional[float]):
        self.budget = budget
        self.memory_limit_kb = max(settings.query_memory_limit_mb, 0) * 1024
        self._start = time.monotonic()
        self._memory_checked = self._start

    @classmethod
    def started_ago(cls, budget: Optional[float], elapsed: float) -> "Deadline":
        """A deadline whose clock started *elapsed* seconds ago.

        A queued query's budget runs from the moment the server accepted it,
        not from when a worker picks it up, so the worker rebuilds the
        deadline with the time already spent waiting.

        Examples:
            >>> d = Deadline.started_ago(30.0, 10.0)
            >>> d.budget
            30.0
            >>> 9.9 < d.elapsed < 10.5
            True
            >>> Deadline.started_ago(1.0, 2.0).expired
            True
            >>> bool(Deadline.started_ago(None, 100.0))
            False
        """
        deadline = cls(budget)
        deadline._start -= elapsed
        return deadline

    def __bool__(self) -> bool:
        return self.budget is not None or self.memory_limit_kb > 0

    @property
    def elapsed(self) -> float:
        """Seconds since this deadline started."""
        return time.monotonic() - self._start

    @property
    def expired(self) -> bool:
        """Whether the budget has been spent."""
        return self.budget is not None and self.elapsed > self.budget

    def check(self, stage: str) -> None:
        """Raise if the query has run out of time or taken too much memory.

        Memory is read at most every ``_MEMORY_CHECK_SECONDS``, so checking
        often stays cheap.

        Args:
            stage: What the query was doing, named in the error and the log.

        Raises:
            QueryTimeout: The time budget has been spent.
            QueryTooLarge: The process is over ``query_memory_limit_mb``.
        """
        if self.expired:
            raise QueryTimeout(
                f"query exceeded the {self.budget}s timeout during {stage}"
            )
        if self.memory_limit_kb <= 0:
            return
        now = time.monotonic()
        if now - self._memory_checked < _MEMORY_CHECK_SECONDS:
            return
        self._memory_checked = now
        used_kb = rss_anon_kb()
        if used_kb > self.memory_limit_kb:
            raise QueryTooLarge(
                f"Query too large: it took this server to {used_kb // 1024:,} MB "
                f"of memory during {stage}, over its limit of "
                f"{self.memory_limit_kb // 1024:,} MB. Narrow it with more "
                "specific ids, categories or predicates."
            )


def data_release_versions(graph: Any = None) -> dict:
    """Return the graph's source-data version for ``Response.data_release_versions``.

    Read from ``graph.graph_metadata["version"]`` (the graph directory's
    ``graph-metadata.json``) and keyed by this server's infores.  Returns an
    empty dict when there is no graph, no metadata or no version, in which
    case the Response omits the property (TRAPI 2.0 requires at least one
    entry when it is present).

    Examples:
        >>> data_release_versions(None)
        {}
    """
    metadata = getattr(graph, "graph_metadata", None)
    if not isinstance(metadata, dict):
        return {}
    version = metadata.get("version")
    if version is None or version == "":
        return {}
    return {settings.infores: str(version)}


class GandalfParametersDict(QueryParametersDict):
    """TRAPI ``parameters`` plus gandalf's own, as a TypedDict.

    The TypedDict counterpart of :class:`gandalf.models.QueryParameters`, for
    the fast request path where the body stays a plain dict.  TRAPI 2.0 gives
    the ``parameters`` object ``additionalProperties: true`` so a server can
    carry its own settings there; typing them means a misspelled key or a
    wrong value type is a type error rather than a silently ignored setting.
    """

    subclass: NotRequired[bool]
    subclass_depth: NotRequired[int]
    subclass_qnodes: NotRequired[list[str]]
    dehydrated: NotRequired[bool]
    pairs: NotRequired[list[list[str]]]
    exclude_results: NotRequired[bool]
    rehydrate: NotRequired[bool]
    filter_config: NotRequired[dict[str, Any]]
    annotator_config: NotRequired[dict[str, Any]]


def query_parameters(query: QueryDict) -> GandalfParametersDict:
    """Return a request's ``parameters``, or an empty object when absent.

    Args:
        query: A ``/query`` or ``/asyncquery`` body.

    Returns:
        The parameters, typed so gandalf's own settings are checked too.

    Examples:
        >>> query_parameters({"message": {}})
        {}
        >>> query_parameters({"message": {}, "parameters": {"subclass": False}})
        {'subclass': False}
    """
    return cast("GandalfParametersDict", query.get("parameters") or {})


def edge_attributes(edge: Any) -> list:
    """An edge's attributes as a list, decoding them in place if they are
    still the JSON stored in the graph, so the caller may change the list.

    A full response built for the server (``lookup(attributes_as_json=True)``)
    carries each real edge's attributes as the ``bytes`` of the JSON array
    stored in the graph rather than as a list: the server hands them to orjson
    as :class:`orjson.Fragment` just before serializing (:func:`to_fragments`),
    so they go from the graph into the response without ever being decoded.
    ``bytes`` is never a valid TRAPI attribute list, so it cannot be mistaken
    for one.  Code that reads or changes an edge's attributes before that -- a
    response annotator plugin -- calls this, which decodes them in place.

    >>> edge = {"attributes": b'[{"attribute_type_id": "biolink:x"}]'}
    >>> edge_attributes(edge)
    [{'attribute_type_id': 'biolink:x'}]
    >>> edge["attributes"]
    [{'attribute_type_id': 'biolink:x'}]
    >>> edge_attributes({})  # no attributes: an empty list, not attached
    []
    """
    attributes = edge.get("attributes")
    if type(attributes) is bytes:
        attributes = edge["attributes"] = orjson.loads(attributes)
    return attributes if attributes is not None else []


def node_attributes(node: Any) -> list:
    """A node's attributes as a list, decoding them in place if they are
    still the JSON stored in the graph, so the caller may change the list.

    The node counterpart of :func:`edge_attributes`: a full response built
    for the server carries each node's attributes as the ``bytes`` of the
    JSON array in the node store.  A response annotator that reads or adds
    node attributes calls this first.

    >>> node = {"attributes": b'[{"attribute_type_id": "biolink:x"}]'}
    >>> node_attributes(node).append({"attribute_type_id": "biolink:y"})
    >>> node["attributes"]
    [{'attribute_type_id': 'biolink:x'}, {'attribute_type_id': 'biolink:y'}]
    >>> node = {}
    >>> node_attributes(node).append(1)  # none yet: attached, so it sticks
    >>> node
    {'attributes': [1]}
    """
    attributes = node.get("attributes")
    if type(attributes) is bytes:
        attributes = node["attributes"] = orjson.loads(attributes)
    elif attributes is None:
        attributes = node["attributes"] = []
    return cast(list, attributes)


def response_results(response: Any) -> list:
    """A response's results as a list of Result dicts, decoding in place any
    still written as JSON, so the caller may read and change them.

    A response built for the server (``lookup(results_as_json=True)``) writes
    most results straight to JSON: runs of consecutive results are each one
    ``bytes`` entry of the results list (their JSON objects joined with
    commas), among the results still built as dicts.  The server hands those
    entries to orjson as :class:`orjson.Fragment` just before serializing
    (:func:`to_fragments`).  Code that reads or changes results before that
    -- a response annotator plugin -- calls this.

    >>> response = {"message": {"results": [
    ...     b'{"node_bindings":{"n0":{"ids":["A"]}}},{"node_bindings":{"n0":{"ids":["B"]}}}',
    ...     {"node_bindings": {"n0": {"ids": ["C"]}}},
    ... ]}}
    >>> [r["node_bindings"]["n0"]["ids"] for r in response_results(response)]
    [['A'], ['B'], ['C']]
    >>> response["message"]["results"] is response_results(response)
    True
    """
    message = response.get("message") or {}
    results = message.get("results")
    if results is None:
        return []
    if any(type(entry) is bytes for entry in results):
        decoded: list = []
        for entry in results:
            if type(entry) is bytes:
                decoded.extend(orjson.loads(b"[" + entry + b"]"))
            else:
                decoded.append(entry)
        results[:] = decoded
    return cast(list, results)


def to_fragments(response: Any) -> None:
    """Hand everything still stored as JSON in a response to orjson as
    :class:`orjson.Fragment`, in place: results written as JSON (see
    :func:`response_results`) and edge and node attributes (see
    :func:`edge_attributes`, :func:`node_attributes`).

    The last step before serializing: orjson copies a Fragment's bytes into
    its output as they are, where going through a ``default`` hook per entry
    would cost about as much as encoding the decoded objects.  A Fragment
    cannot be read back, so nothing may need those results or attributes
    afterwards.
    """
    message = response.get("message") or {}
    fragment = orjson.Fragment
    results = message.get("results") or []
    for i, entry in enumerate(results):
        if type(entry) is bytes:
            results[i] = fragment(entry)
    knowledge_graph = message.get("knowledge_graph") or {}
    for elements in (knowledge_graph.get("edges"), knowledge_graph.get("nodes")):
        for element in (elements or {}).values():
            attributes = element.get("attributes")
            if type(attributes) is bytes:
                element["attributes"] = fragment(attributes)


class InFlightEdge(TypedDict):
    """An Edge as gandalf assembles it, which is not always a full TRAPI Edge.

    Deliberately looser than :class:`~translator_tom.model_dicts.EdgeDict` in
    one way, and wider in another:

    * ``sources`` is optional here.  TRAPI 2.0 requires it on every Edge, but
      a **dehydrated** response omits it -- along with the cold-path
      ``attributes`` -- because that mode exists to make the payload as small
      as possible, and ``sources`` is the largest thing left on an edge once
      attributes are gone (~200 bytes each).  A dehydrated response is
      therefore knowingly not schema-valid; see ``dehydrated`` in
      :func:`gandalf.search.lookup.lookup`, and the note in
      ``tests/test_trapi_conformance.py`` on why those responses are excluded
      from conformance checks.
    * ``attributes`` may be ``bytes`` -- the stored JSON, not yet decoded --
      in a response built for the server; read it through
      :func:`edge_attributes`.
    * Four bookkeeping properties hang off an edge while a response is built
      -- the knowledge-graph id it should be filed under, the subject/object
      in *query* direction rather than the stored direction, and whether it
      was matched through its inverse -- and are popped again before
      serialization.

    Keeping the difference in a named type means the dehydrated contract is
    written down in one place, and a typo in either branch that builds an edge
    is still a type error.
    """

    # TOM annotates this ``Biolink.Predicate``, which is an alias of CURIE
    # assigned as a class attribute -- mypy will not take that as a type.
    predicate: CURIE
    subject: CURIE
    object: CURIE
    knowledge_level: str
    agent_type: str
    sources: NotRequired[list[RetrievalSourceDict]]
    attributes: NotRequired[Union[list[AttributeDict], bytes]]
    qualifiers: NotRequired[list[QualifierDict]]
    _edge_id: NotRequired[str]
    _query_subject: NotRequired[str]
    _query_object: NotRequired[str]
    _matched_inverse: NotRequired[bool]


#: Served-``Edge`` properties that TRAPI 2.0 gives a ``minItems`` of 1 while
#: leaving optional, so an empty value has to be omitted.  ``sources`` is
#: excluded deliberately: it is required, so an empty one is a data problem
#: (see the module docstring, case 2).  ``attributes`` is excluded because 2.0
#: sets no minimum on it.
EMPTY_FORBIDDEN_EDGE_PROPERTIES = ("qualifiers",)


def prune_edge(edge: EdgeDict | InFlightEdge) -> EdgeDict | InFlightEdge:
    """Drop the properties of a served Edge that TRAPI 2.0 forbids empty.

    Called once per distinct knowledge-graph Edge rather than per result, and
    only for the handful of properties in
    :data:`EMPTY_FORBIDDEN_EDGE_PROPERTIES`, so it costs nothing measurable on
    the hot path.

    Args:
        edge: A TRAPI Edge dict (mutated in place).

    Returns:
        The same dict.

    Examples:
        >>> prune_edge({"predicate": "biolink:treats", "qualifiers": []})
        {'predicate': 'biolink:treats'}
        >>> prune_edge({"qualifiers": [{"qualifier_type_id": "biolink:x",
        ...                             "qualifier_value": "y"}]})
        {'qualifiers': [{'qualifier_type_id': 'biolink:x', 'qualifier_value': 'y'}]}
        >>> prune_edge({"attributes": []})
        {'attributes': []}
    """
    # A TypedDict cannot be subscripted with a non-literal key, so the loop
    # works through a plain-dict view of the same object.
    properties = cast("dict[str, Any]", edge)
    for prop in EMPTY_FORBIDDEN_EDGE_PROPERTIES:
        if prop in properties and not properties[prop]:
            del properties[prop]
    return edge


def drop_null_properties(obj: NodeDict | EdgeDict) -> NodeDict | EdgeDict:
    """Drop every null-valued property from a node or edge, in place.

    For objects assembled from client input -- the ``rehydrate`` path hands
    back a knowledge graph the client supplied -- where a property may arrive
    present-but-null.  TRAPI 2.0 admits no nulls, and a null also has to read
    as "absent" so that enrichment fills it from the graph instead of passing
    it through.

    Not used on the search path, which builds its own nodes and edges and
    never puts a null in one.

    Args:
        obj: A TRAPI Node or Edge dict (mutated in place).

    Returns:
        The same dict.

    Examples:
        >>> drop_null_properties({"name": None, "categories": ["biolink:Gene"]})
        {'categories': ['biolink:Gene']}
        >>> drop_null_properties({"attributes": []})
        {'attributes': []}
    """
    properties = cast("dict[str, Any]", obj)
    for key in [k for k, v in properties.items() if v is None]:
        del properties[key]
    return obj


def ensure_node_category(node: NodeDict) -> NodeDict:
    """Give a Node the Biolink root class when nothing more specific is known.

    ``Node.categories`` is required with a ``minItems`` of 1, so neither an
    empty list nor an absent property is valid and the gap has to be filled
    rather than dropped.

    Args:
        node: A TRAPI Node dict (mutated in place).

    Returns:
        The same dict.

    Examples:
        >>> ensure_node_category({"categories": []})
        {'categories': ['biolink:NamedThing']}
        >>> ensure_node_category({"categories": ["biolink:Gene"]})
        {'categories': ['biolink:Gene']}
    """
    if not node.get("categories"):
        node["categories"] = [NAMED_THING]
    return node


def split_source_record_urls(
    sources: list[RetrievalSourceDict],
) -> tuple[list[RetrievalSourceDict], list[tuple[int, list[str]]]]:
    """Separate an edge's ``source_record_urls`` from the rest of its sources.

    Resource ids, roles and upstream lists repeat across millions of edges
    and are interned once each; a record URL names one edge's row at its
    source, so it is unique per edge and would make every interned source
    list unique too (2.8 GB of private memory on the Translator graph).  The
    loader keeps the URLs in the cold store and :func:`with_source_record_urls`
    puts them back when a full response is built.

    Returns:
        The sources without their URLs (new dicts where a key was dropped,
        the same dicts otherwise), and ``(position, urls)`` pairs for the
        sources that had any.

    Examples:
        >>> hot, urls = split_source_record_urls([
        ...     {"resource_id": "infores:a", "resource_role": "primary_knowledge_source",
        ...      "source_record_urls": ["https://a/1"]},
        ...     {"resource_id": "infores:b", "resource_role": "aggregator_knowledge_source"},
        ... ])
        >>> hot
        [{'resource_id': 'infores:a', 'resource_role': 'primary_knowledge_source'}, {'resource_id': 'infores:b', 'resource_role': 'aggregator_knowledge_source'}]
        >>> urls
        [(0, ['https://a/1'])]
        >>> split_source_record_urls(hot)[1]
        []
    """
    hot: list[RetrievalSourceDict] = []
    urls: list[tuple[int, list[str]]] = []
    for position, source in enumerate(sources):
        record_urls = source.get("source_record_urls")
        if record_urls:
            urls.append((position, list(record_urls)))
            stripped = cast(
                RetrievalSourceDict,
                {k: v for k, v in source.items() if k != "source_record_urls"},
            )
            hot.append(stripped)
        else:
            hot.append(source)
    return hot, urls


def with_source_record_urls(
    sources: list[RetrievalSourceDict], urls: list
) -> list[RetrievalSourceDict]:
    """The interned sources with an edge's record URLs put back.

    A new list: the interned dicts are shared by every edge with the same
    sources and must never be changed in place.  The key goes last, where
    the loader had it, so a response is byte-identical to one served from a
    graph that kept the URLs in the pool.

    Examples:
        >>> with_source_record_urls(
        ...     [{"resource_id": "infores:a", "resource_role": "primary_knowledge_source"}],
        ...     [[0, ["https://a/1"]]])
        [{'resource_id': 'infores:a', 'resource_role': 'primary_knowledge_source', 'source_record_urls': ['https://a/1']}]
    """
    merged = list(sources)
    for position, record_urls in urls:
        source = dict(merged[position])
        source["source_record_urls"] = record_urls
        merged[position] = cast(RetrievalSourceDict, source)
    return merged


def submitter_aggregator(request: Optional[QueryDict]) -> Optional[str]:
    """The infores edges are to name as an aggregator, from the ``submitter``.

    ``settings.submitter_aggregators`` maps submitter prefixes to infores
    (``prefix=infores``, comma-separated): Retriever submits as
    ``retriever_for_<whoever submitted to it>``.  Any other submitter, or
    none, gets None.

    Examples:
        >>> saved = settings.submitter_aggregators
        >>> settings.submitter_aggregators = "retriever_for_=infores:retriever, x_=infores:x"
        >>> submitter_aggregator({"submitter": "retriever_for_infores:ars"})
        'infores:retriever'
        >>> submitter_aggregator({"submitter": " x_test"})
        'infores:x'
        >>> submitter_aggregator({"submitter": "infores:ars"}) is None
        True
        >>> submitter_aggregator({"submitter": "Retriever_for_ars"}) is None
        True
        >>> submitter_aggregator({}) is None
        True
        >>> settings.submitter_aggregators = saved
    """
    submitter = request.get("submitter") if request else None
    if not isinstance(submitter, str):
        return None
    submitter = submitter.strip()
    for entry in settings.submitter_aggregators.split(","):
        prefix, _, infores = entry.partition("=")
        prefix, infores = prefix.strip(), infores.strip()
        if prefix and infores and submitter.startswith(prefix):
            return infores
    return None


def add_submitter_aggregator(
    response: ResponseDict, request: Optional[QueryDict]
) -> None:
    """Name an allowed submitter as an aggregator on every edge, in place.

    Each knowledge-graph edge's sources get, first, an
    ``aggregator_knowledge_source`` for the submitter (see
    :func:`submitter_aggregator`) whose upstream is the top of the edge's
    existing chain -- the sources no other source names upstream, which is
    Gandalf itself on a stored edge -- so the submitter can pass the edges on
    without rewriting them.  An edge with no sources (a dehydrated response)
    or that already names the submitter is left alone.

    Source lists are interned and shared between edges, so each distinct
    list is copied once and the copy shared in turn; none is changed in
    place.

    Examples:
        >>> saved = settings.submitter_aggregators
        >>> settings.submitter_aggregators = "retriever_for_=infores:retriever"
        >>> chain = [
        ...     {"resource_id": "infores:gandalf", "resource_role": "aggregator_knowledge_source",
        ...      "upstream_resource_ids": ["infores:a"]},
        ...     {"resource_id": "infores:a", "resource_role": "primary_knowledge_source"}]
        >>> response = {"message": {"knowledge_graph": {"nodes": {}, "edges": {
        ...     "e0": {"sources": chain}, "e1": {"sources": chain}, "e2": {}}}}}
        >>> add_submitter_aggregator(response, {"submitter": "retriever_for_infores:ars"})
        >>> edges = response["message"]["knowledge_graph"]["edges"]
        >>> edges["e0"]["sources"][0]
        {'resource_id': 'infores:retriever', 'resource_role': 'aggregator_knowledge_source', 'upstream_resource_ids': ['infores:gandalf']}
        >>> edges["e0"]["sources"][1:] == chain, edges["e0"]["sources"] is edges["e1"]["sources"], len(chain)
        (True, True, 2)
        >>> edges["e2"]
        {}
        >>> settings.submitter_aggregators = saved
    """
    submitter = submitter_aggregator(request)
    if submitter is None:
        return
    message: dict[str, Any] = cast(dict, response.get("message") or {})
    knowledge_graph: dict[str, Any] = message.get("knowledge_graph") or {}
    edges: dict[str, Any] = knowledge_graph.get("edges") or {}
    # By the identity of each list seen, the list and what replaces it.  The
    # list is kept so its id cannot be reused by another while this runs.
    copies: dict[int, tuple[list, list]] = {}
    for edge in edges.values():
        sources = edge.get("sources")
        if not sources:
            continue
        seen = copies.get(id(sources))
        if seen is not None:
            new = seen[1]
        else:
            if any(s.get("resource_id") == submitter for s in sources):
                new = sources
            else:
                upstream = {
                    u for s in sources for u in (s.get("upstream_resource_ids") or [])
                }
                top = [
                    s["resource_id"]
                    for s in sources
                    if s["resource_id"] not in upstream
                ]
                aggregator: dict = {
                    "resource_id": submitter,
                    "resource_role": "aggregator_knowledge_source",
                }
                if top:
                    aggregator["upstream_resource_ids"] = top
                new = [aggregator, *sources]
            copies[id(sources)] = (sources, new)
        edge["sources"] = new


def prune_retrieval_sources(
    sources: list[RetrievalSourceDict],
) -> list[RetrievalSourceDict]:
    """Drop the properties of an Edge's RetrievalSources that 2.0 forbids empty.

    ``upstream_resource_ids`` has a ``minItems`` of 1, so a primary knowledge
    source -- which by definition has nothing upstream of it -- carries no
    such property rather than an empty list.  Applied at build time, before
    the source lists are interned, so serving them costs nothing.

    Args:
        sources: RetrievalSource dicts (mutated in place).

    Returns:
        The same list.

    Examples:
        >>> prune_retrieval_sources([
        ...     {"resource_id": "infores:a", "resource_role": "primary_knowledge_source",
        ...      "upstream_resource_ids": []},
        ...     {"resource_id": "infores:b", "resource_role": "aggregator_knowledge_source",
        ...      "upstream_resource_ids": ["infores:a"]},
        ... ]) == [
        ...     {"resource_id": "infores:a", "resource_role": "primary_knowledge_source"},
        ...     {"resource_id": "infores:b", "resource_role": "aggregator_knowledge_source",
        ...      "upstream_resource_ids": ["infores:a"]},
        ... ]
        True
    """
    for source in sources:
        properties = cast("dict[str, Any]", source)
        for prop in ("upstream_resource_ids", "source_record_urls"):
            if prop in properties and not properties[prop]:
                del properties[prop]
    return sources


def finalize_response(
    response: ResponseDict,
    request: Optional[QueryDict] = None,
    status: str = "Success",
    description: Optional[str] = None,
    graph: Any = None,
) -> ResponseDict:
    """Stamp the TRAPI 2.0 Response envelope onto a response dict, in place.

    Adds the version metadata every TRAPI Response should carry and echoes the
    request's ``parameters`` back, which TRAPI 2.0 requires of the server.
    Empty ``logs`` are dropped rather than sent as ``[]``, since 2.0 gives the
    property a ``minItems`` of 1.

    Args:
        response: The response dict, already carrying its ``message``.
        request: The originating request, read for its ``parameters``.
        status: A short status code for the outcome.
        description: A brief human-readable description of the outcome.
        graph: The loaded graph, read for its metadata's data version.

    Returns:
        The same dict, now complete.

    Examples:
        >>> finalize_response({"message": {}})["schema_version"]
        '2.0.0'
        >>> finalize_response({"message": {}, "logs": []}).get("logs") is None
        True
        >>> finalize_response({"message": {}}, {"parameters": {"timeout": 30}})["parameters"]
        {'timeout': 30}
    """
    response["status"] = status
    if description is not None:
        response["description"] = description

    response["schema_version"] = SCHEMA_VERSION
    response["biolink_version"] = settings.biolink_version

    releases = data_release_versions(graph)
    if releases:
        response["data_release_versions"] = releases

    # TRAPI 2.0: "The server MUST repeat the parameters it is given in its
    # Response."
    parameters = request.get("parameters") if request else None
    if parameters:
        response["parameters"] = parameters

    if not response.get("logs"):
        response.pop("logs", None)

    # Message.auxiliary_graphs has a minProperties of 1, so a response that
    # inferred nothing carries no auxiliary_graphs rather than an empty map.
    message = response.get("message")
    if isinstance(message, dict) and not message.get("auxiliary_graphs", True):
        del message["auxiliary_graphs"]

    return response


def timeout_response(
    query: QueryDict,
    deadline: Deadline,
    logs: list[LogEntryDict],
    graph: Any = None,
) -> ResponseDict:
    """Build the Response for a query that ran out of time.

    TRAPI 2.0 lets a service that overruns ``parameters.timeout`` "consider the
    query failed and respond with logs indicating as such".  The response keeps
    the query graph and reports no results, so a client can tell a timeout from
    a genuine empty answer by its status and logs.

    Args:
        query: The original request dict.
        deadline: The exhausted deadline, read for its budget and elapsed time.
        logs: TRAPI LogEntry dicts collected before the timeout.
        graph: The loaded graph, read for its metadata's data version.

    Returns:
        A complete TRAPI Response with ``status`` of ``Timeout``.
    """
    description = (
        f"Query exceeded the requested timeout of {deadline.budget}s "
        f"after {deadline.elapsed:.1f}s."
    )
    response: ResponseDict = {
        "message": _empty_message(query),
        "logs": logs,
        "schema_version": SCHEMA_VERSION,
    }
    return finalize_response(
        response, query, status="Timeout", description=description, graph=graph
    )


def too_large_response(
    query: QueryDict,
    description: str,
    logs: list[LogEntryDict],
    graph: Any = None,
) -> ResponseDict:
    """Build the Response for a query refused for building too many paths.

    The shape of :func:`timeout_response`, with a ``status`` of
    ``QueryTooLarge``: the query graph echoed back, no results (never a
    truncated set), and the logs collected so far.

    Args:
        query: The original request dict.
        description: Why it was refused, from the :class:`QueryTooLarge`.
        logs: TRAPI LogEntry dicts collected before the refusal.
        graph: The loaded graph, read for its metadata's data version.

    Returns:
        A complete TRAPI Response with ``status`` of ``QueryTooLarge``.
    """
    response: ResponseDict = {
        "message": _empty_message(query),
        "logs": logs,
        "schema_version": SCHEMA_VERSION,
    }
    return finalize_response(
        response, query, status="QueryTooLarge", description=description, graph=graph
    )


def error_response(
    query: QueryDict, description: str, graph: Any = None
) -> ResponseDict:
    """Build the Response for a query that failed outright.

    The shape of :func:`timeout_response` with a ``status`` of ``Error``: the
    query graph echoed back, no results, and one ERROR log entry carrying
    *description*, so a client that only reads TRAPI (an async callback
    receiver, say) learns what happened without an HTTP status to go on.

    Args:
        query: The original request dict.
        description: What went wrong, in one sentence.
        graph: The loaded graph, read for its metadata's data version.

    Returns:
        A complete TRAPI Response with ``status`` of ``Error``.

    Examples:
        >>> r = error_response({"message": {}}, "worker ran out of memory")
        >>> r["status"], r["message"]["results"], r["logs"][0]["level"]
        ('Error', [], 'ERROR')
    """
    log: LogEntryDict = {
        "timestamp": log_timestamp(),
        "level": "ERROR",
        "message": description,
    }
    response: ResponseDict = {
        "message": _empty_message(query),
        "logs": [log],
        "schema_version": SCHEMA_VERSION,
    }
    return finalize_response(
        response, query, status="Error", description=description, graph=graph
    )


def _empty_message(query: QueryDict) -> MessageDict:
    """A Message with no results that echoes the request's query graph."""
    message: MessageDict = {
        "knowledge_graph": KnowledgeGraphDict(nodes={}, edges={}),
        "results": [],
    }
    # Echo the query graph back when there is one.  Message.query_graph is a
    # typed property, so a request without one must leave it absent rather
    # than set it to null.
    incoming = query.get("message")
    query_graph = incoming.get("query_graph") if incoming else None
    if query_graph is not None:
        message["query_graph"] = query_graph
    return message
