"""OpenTelemetry spans and metrics for ingest, enrichment, retrieval, MCP calls and
requests to the HTTP API: off unless a config switches them on, and then reported to the
host's own providers.

**Off by default, and free when off.** Nothing here is on until `enable` is called, which
`kb_core.engine.Engine.open` does for a config that says `[telemetry] enabled = true`. No
variable switches it on, so an install with no `kb.toml` never is. Off, the instrumented
code makes one call into this module per unit of work (a sync, a note, a search, a tool
call, a request), which checks one module global and returns: no attribute is built, no
clock is read and no OpenTelemetry module is imported. This module imports only the
standard library and `kb_core.extras`; the one module that imports OpenTelemetry is
`kb_core.telemetry_otel`, and only `enable` imports it.

**On, the host decides where it goes.** The engine takes its tracer and meter from the
process's global providers (`opentelemetry.trace.get_tracer_provider()` and
`opentelemetry.metrics.get_meter_provider()`), or from the two providers passed to
`enable`. It never sets a global provider and never creates an exporter: a host that set
up no SDK gets OpenTelemetry's no-op behaviour, and the shipped commands configure no
export. The API is all the `telemetry` extra installs.

**The names are a contract.** Every span name, metric name, unit and attribute key is a
constant below, each attribute key with the values it may take, and `KB_SDK/README.md`
lists the same, held equal by a test. A key outside `ATTRIBUTES` is dropped, and a value
outside its key's set is replaced by `other`, each said once at WARNING on this module's
logger. So no attribute ever holds note text, a query, a prompt, a reply, a secret, a
database address, a path, a source name, a tenant, a pass name an operator wrote or an
exception's message: none of those is in any value set. A span that ends in an exception
records its class name (`error.type`) and the status ERROR with no description, and no
exception event.

**Telemetry never changes the call it observes.** Every call into OpenTelemetry is
guarded: a failure there is said once per process at WARNING and the instrumented code
goes on as if telemetry were off. Nothing here logs at INFO, and nothing writes to stdout.
"""
from __future__ import annotations

import functools
import logging
import threading
import time
from typing import Any, Callable, TypeVar

from kb_core import extras

_log = logging.getLogger(__name__)

# The extra that brings the API, and the setting that asks for it.
EXTRA = "telemetry"
FEATURE = "telemetry"
CONFIG_FIELD = "telemetry.enabled"

# The name the engine's tracer and meter are asked for under.
INSTRUMENTATION_SCOPE = "kb_core"

# ---- spans --------------------------------------------------------------------------------

SPAN_INGEST_SYNC = "kb.ingest.sync"
SPAN_ENRICHMENT_BATCH = "kb.enrichment.batch"
SPAN_ENRICHMENT_NOTE = "kb.enrichment.note"
SPAN_RETRIEVAL_SEARCH = "kb.retrieval.search"
SPAN_MCP_CALL = "kb.mcp.call"
SPAN_HTTP_REQUEST = "kb.http.request"

# ---- attribute keys -----------------------------------------------------------------------

ATTR_INGEST_MODE = "kb.ingest.mode"
ATTR_INGEST_RESULT = "kb.ingest.result"
ATTR_OUTCOME = "kb.outcome"
ATTR_RETRIEVAL_STRATEGY = "kb.retrieval.strategy"
ATTR_RESULT_COUNT = "kb.retrieval.result_count"
ATTR_MCP_TOOL = "kb.mcp.tool"
ATTR_HTTP_ROUTE = "kb.http.route"
ATTR_PROVIDER = "kb.provider"
ATTR_TASK = "kb.task"
ATTR_TOKEN_TYPE = "kb.token.type"
ATTR_USAGE = "kb.usage"
ATTR_ERROR_TYPE = "error.type"

# What every span carries, besides `error.type` when it ends in an exception.
SPANS: dict[str, tuple[str, ...]] = {
    SPAN_INGEST_SYNC: (ATTR_INGEST_MODE,),
    SPAN_ENRICHMENT_BATCH: (),
    SPAN_ENRICHMENT_NOTE: (ATTR_OUTCOME,),
    SPAN_RETRIEVAL_SEARCH: (ATTR_RETRIEVAL_STRATEGY, ATTR_RESULT_COUNT),
    SPAN_MCP_CALL: (ATTR_MCP_TOOL, ATTR_OUTCOME),
    SPAN_HTTP_REQUEST: (ATTR_HTTP_ROUTE, ATTR_OUTCOME),
}

# ---- metrics ------------------------------------------------------------------------------

COUNTER = "counter"
HISTOGRAM = "histogram"

METRIC_INGEST_RECORDS = "kb.ingest.records"
METRIC_INGEST_DURATION = "kb.ingest.duration"
METRIC_ENRICHMENT_NOTES = "kb.enrichment.notes"
METRIC_ENRICHMENT_DURATION = "kb.enrichment.duration"
METRIC_RETRIEVAL_DURATION = "kb.retrieval.duration"
METRIC_MCP_DURATION = "kb.mcp.call.duration"
METRIC_LLM_TOKENS = "kb.llm.tokens"
METRIC_LLM_CALLS = "kb.llm.calls"

# Each metric: its instrument, its unit (UCUM, as OpenTelemetry writes units) and the
# attributes every point of it carries.
METRICS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    METRIC_INGEST_RECORDS: (COUNTER, "{record}", (ATTR_INGEST_MODE, ATTR_INGEST_RESULT)),
    METRIC_INGEST_DURATION: (HISTOGRAM, "s", (ATTR_INGEST_MODE, ATTR_OUTCOME)),
    METRIC_ENRICHMENT_NOTES: (COUNTER, "{note}", (ATTR_OUTCOME,)),
    METRIC_ENRICHMENT_DURATION: (HISTOGRAM, "s", (ATTR_OUTCOME,)),
    METRIC_RETRIEVAL_DURATION: (HISTOGRAM, "s", (ATTR_RETRIEVAL_STRATEGY, ATTR_OUTCOME)),
    METRIC_MCP_DURATION: (HISTOGRAM, "s", (ATTR_MCP_TOOL, ATTR_OUTCOME)),
    METRIC_LLM_TOKENS: (COUNTER, "{token}", (ATTR_PROVIDER, ATTR_TASK, ATTR_TOKEN_TYPE)),
    METRIC_LLM_CALLS: (COUNTER, "{call}", (ATTR_PROVIDER, ATTR_TASK, ATTR_USAGE)),
}

# ---- attribute values ---------------------------------------------------------------------

OK = "ok"
ERROR = "error"
REFUSED = "refused"
DONE = "done"
FAILED = "failed"
DEFERRED = "deferred"
HANDED_BACK = "handed_back"
BAD_REPLY = "bad_reply"

# What replaces a value outside its key's set.
OTHER = "other"

# The values of a key that is not a closed set of words.
INTEGER = "an integer, zero or more"
TOOL_NAME = "the name of a tool the MCP server registered"
EXCEPTION_NAME = "the class name of an exception"

# `kb.retrieval.strategy`: `engine` for KnowledgeBase.search, otherwise the name the
# strategy is registered under in kb_retrieval.registry (a test holds the two equal).
STRATEGIES = ("engine", "hybrid", "cluster-crawl")
# `kb.provider`: the providers of kb_core.inference_routing after
# kb_core.inference_limits.budget_key, so claude-p is claude-cli (a test holds them equal).
PROVIDERS = ("agent", "anthropic", "claude-cli", "local", "openai-compatible")
# `kb.task`: the routing tasks of kb_core.inference_routing.TASKS, and `other` for a
# completion made under a name that is not one (kb_core.llm_usage.task_of).
TASKS = ("classify_memory", "concept_label", "curate_parse", "describe_entity",
         "discover_classes", "doc_kind", "embed", "entity_gate", "extract_entities",
         "meaning_gate", "merge_judge", OTHER)

# `kb.http.route`: the routes of the HTTP API as their templates (a test holds them equal
# to the application's), and `other` for a path that is none of them. Never a path a
# request sent: a memory's id is not in any value.
HTTP_ROUTES = ("/v1/search", "/v1/memories/{id}", "/v1/memories", "/v1/openapi.json",
               "/healthz", OTHER)

# Every attribute key and the values it may take: a tuple is a closed set, a string says
# what the value is.
ATTRIBUTES: dict[str, tuple[str, ...] | str] = {
    ATTR_INGEST_MODE: ("pull", "push"),
    ATTR_INGEST_RESULT: ("upserted", "changed", "failed", "deleted"),
    ATTR_OUTCOME: (OK, ERROR, REFUSED, DONE, FAILED, DEFERRED, HANDED_BACK, BAD_REPLY),
    ATTR_RETRIEVAL_STRATEGY: STRATEGIES,
    ATTR_RESULT_COUNT: INTEGER,
    ATTR_MCP_TOOL: TOOL_NAME,
    ATTR_HTTP_ROUTE: HTTP_ROUTES,
    ATTR_PROVIDER: (*PROVIDERS, OTHER),
    ATTR_TASK: TASKS,
    ATTR_TOKEN_TYPE: ("input", "output", "cache_read", "cache_write"),
    ATTR_USAGE: ("reported", "unknown"),
    ATTR_ERROR_TYPE: EXCEPTION_NAME,
}

# ---- state --------------------------------------------------------------------------------

# The backend of kb_core.telemetry_otel while telemetry is on; None while it is off. The
# one global every instrumented call reads.
_STATE: Any = None
_LOCK = threading.Lock()
# The tools the MCP server registered: the values `kb.mcp.tool` may take.
_TOOLS: set[str] = set()
# What has been said once already, so each warning is one line per process.
_SAID: set[str] = set()

_F = TypeVar("_F", bound=Callable[..., Any])


def enabled() -> bool:
    """Whether telemetry is on in this process."""
    return _STATE is not None


def unavailable() -> str | None:
    """The one line `kb_core.extras` gives for a missing extra, when the OpenTelemetry API
    cannot be imported here; None when it can. Imports nothing but the namespace package
    `opentelemetry`, and that only when the top-level name is found."""
    if extras.missing(EXTRA):
        return extras.message(EXTRA, FEATURE)
    from importlib.util import find_spec

    # `opentelemetry` is a namespace package, so finding it says only that some
    # distribution put files under that name. The API is the two modules imported.
    try:
        found = all(find_spec(name) is not None
                    for name in ("opentelemetry.trace", "opentelemetry.metrics"))
    except (ImportError, ValueError):
        found = False
    return None if found else extras.message(EXTRA, FEATURE)


def enable(*, tracer_provider: Any = None, meter_provider: Any = None) -> None:
    """Switch telemetry on for this process.

    Spans and metrics go to `tracer_provider` and `meter_provider` when given (a test's
    in-memory providers), and otherwise to the process's global providers, looked up
    through the OpenTelemetry API as each is used. No provider is set and no exporter is
    made. Called again with no provider while on, it changes nothing, so an engine
    opened with a config that switches telemetry on never replaces providers a host
    passed.

    Raises `kb_core.extras.MissingExtra` with the one line when the API is not
    installed."""
    global _STATE
    with _LOCK:
        if _STATE is not None and tracer_provider is None and meter_provider is None:
            return
        problem = unavailable()
        if problem is not None:
            raise extras.MissingExtra(problem)
        from kb_core import telemetry_otel

        _STATE = telemetry_otel.Backend(tracer_provider=tracer_provider,
                                        meter_provider=meter_provider)


def disable() -> None:
    """Switch telemetry off again, and forget what was said once. For tests: a process
    that switched it on keeps it on."""
    global _STATE
    with _LOCK:
        _STATE = None
        _SAID.clear()


def declare_tool(name: str) -> None:
    """Admit `name` as a value of `kb.mcp.tool`: called by the MCP server for each tool
    it registers, whether telemetry is on or not."""
    _TOOLS.add(name)


# ---- what an attribute may hold -----------------------------------------------------------

def _say_once(key: str, message: str, *args: object) -> None:
    if key in _SAID:
        return
    _SAID.add(key)
    _log.warning(message, *args)


def _failed(exc: BaseException) -> None:
    """A call into OpenTelemetry raised. Said once, by the exception's class only: its
    text may hold anything the failing call was given."""
    _say_once("failed", "telemetry: a call into OpenTelemetry failed (%s); the call it "
              "observed is unaffected, and further failures are not reported",
              type(exc).__name__)


def _clean(key: str, value: object) -> object | None:
    """`value` as attribute `key` may hold it: itself when it is in the key's set,
    `other` when it is not, and None (the attribute is dropped) for a key outside
    `ATTRIBUTES` or a count that is not one."""
    allowed = ATTRIBUTES.get(key)
    if allowed is None:
        _say_once(f"key:{key}", "telemetry: an attribute outside the documented set was "
                  "dropped (%s)", key if isinstance(key, str) else type(key).__name__)
        return None
    if allowed == INTEGER:
        if type(value) is int and value >= 0:
            return value
        _say_once(f"value:{key}", "telemetry: a value of %s that is not a count was dropped",
                  key)
        return None
    if allowed == TOOL_NAME:
        ok = isinstance(value, str) and value in _TOOLS
    elif allowed == EXCEPTION_NAME:
        ok = isinstance(value, str) and value.isidentifier()
    else:
        ok = isinstance(value, str) and value in allowed
    if ok:
        return value
    _say_once(f"value:{key}", "telemetry: a value of %s outside its documented set was "
              "replaced by %r", key, OTHER)
    return OTHER


def clean_attributes(attributes: dict[str, object]) -> dict[str, object]:
    """`attributes` with every key and value held to `ATTRIBUTES` (see `_clean`)."""
    cleaned = {}
    for key, value in attributes.items():
        value = _clean(key, value)
        if value is not None:
            cleaned[key] = value
    return cleaned


# ---- spans and metrics --------------------------------------------------------------------

class _NoSpan:
    """What `span` gives while telemetry is off: one object, which does nothing."""

    __slots__ = ()

    def __enter__(self) -> _NoSpan:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def set(self, key: str, value: object) -> None:
        """Nothing: telemetry is off."""


_NO_SPAN = _NoSpan()


class _Span:
    """A span of the backend, current for the length of its `with` block."""

    __slots__ = ("_state", "_name", "_handle")

    def __init__(self, state: Any, name: str) -> None:
        self._state = state
        self._name = name
        self._handle = None

    def __enter__(self) -> _Span:
        try:
            self._handle = self._state.start(self._name)
        except Exception as exc:
            _failed(exc)
        return self

    def set(self, key: str, value: object) -> None:
        """Set attribute `key`, held to `ATTRIBUTES`."""
        if self._handle is None:
            return
        try:
            value = _clean(key, value)
            if value is not None:
                self._handle.set(key, value)
        except Exception as exc:
            _failed(exc)

    def __exit__(self, exc_type: type[BaseException] | None, exc: object,
                 tb: object) -> bool:
        if self._handle is not None:
            try:
                self._handle.end(exc_type)
            except Exception as error:
                _failed(error)
        return False


def span(name: str) -> _NoSpan | _Span:
    """A context manager for the span `name`, current for its block, whose object has
    `set(key, value)`. While telemetry is off it is one shared object that does nothing."""
    state = _STATE
    if state is None:
        return _NO_SPAN
    return _Span(state, name)


def add(name: str, value: int, attributes: dict[str, object]) -> None:
    """Add `value` to the counter `name`. Nothing while telemetry is off."""
    state = _STATE
    if state is None:
        return
    try:
        state.add(name, value, clean_attributes(attributes))
    except Exception as exc:
        _failed(exc)


def record(name: str, value: float, attributes: dict[str, object]) -> None:
    """Record `value` in the histogram `name`. Nothing while telemetry is off."""
    state = _STATE
    if state is None:
        return
    try:
        state.record(name, value, clean_attributes(attributes))
    except Exception as exc:
        _failed(exc)


# ---- what the instrumented code calls -----------------------------------------------------

def _counts(result: Any) -> dict[str, int]:
    """The record counts of a `SyncResult`, by the value of `kb.ingest.result`."""
    return {"upserted": int(result.upserted), "changed": int(result.changed),
            "failed": len(result.errors), "deleted": int(result.deleted)}


def ingest(mode: str) -> Callable[[_F], _F]:
    """Decorate a method that runs one sync and returns its `SyncResult`
    (`SyncService.sync` with `pull`, `InboxDrainService.drain` with `push`): a span
    `kb.ingest.sync`, the duration, and the result's counts. A dry run adds no counts."""
    def decorate(fn: _F) -> _F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if _STATE is None:
                return fn(*args, **kwargs)
            outcome = ERROR
            started = time.perf_counter()
            try:
                with span(SPAN_INGEST_SYNC) as current:
                    current.set(ATTR_INGEST_MODE, mode)
                    result = fn(*args, **kwargs)
                outcome = OK
            finally:
                record(METRIC_INGEST_DURATION, time.perf_counter() - started,
                       {ATTR_INGEST_MODE: mode, ATTR_OUTCOME: outcome})
            if not kwargs.get("dry_run"):
                try:
                    counts = _counts(result)
                except Exception as exc:
                    _failed(exc)
                    counts = {}
                for kind, count in counts.items():
                    add(METRIC_INGEST_RECORDS, count,
                        {ATTR_INGEST_MODE: mode, ATTR_INGEST_RESULT: kind})
            return result
        return wrapper  # type: ignore[return-value]
    return decorate


def enrichment_batch(fn: _F) -> _F:
    """Decorate `EnrichmentWorker.run`: a span `kb.enrichment.batch` around the batch,
    whose notes' spans are its children."""
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if _STATE is None:
            return fn(*args, **kwargs)
        with span(SPAN_ENRICHMENT_BATCH):
            return fn(*args, **kwargs)
    return wrapper  # type: ignore[return-value]


def enrichment_note(fn: _F) -> _F:
    """Decorate the method that takes one note through every enricher and returns its
    outcome (`done`, `failed`, `deferred`, `handed_back`, `bad_reply`): a span
    `kb.enrichment.note`, the note counted and its duration, by outcome. A note whose
    method raised is `error`."""
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if _STATE is None:
            return fn(*args, **kwargs)
        outcome = ERROR
        started = time.perf_counter()
        try:
            with span(SPAN_ENRICHMENT_NOTE) as current:
                try:
                    outcome = fn(*args, **kwargs)
                finally:
                    current.set(ATTR_OUTCOME, outcome)
            return outcome
        finally:
            attributes = {ATTR_OUTCOME: outcome}
            add(METRIC_ENRICHMENT_NOTES, 1, attributes)
            record(METRIC_ENRICHMENT_DURATION, time.perf_counter() - started, attributes)
    return wrapper  # type: ignore[return-value]


def _result_count(result: Any) -> int:
    rows = getattr(result, "rows", result)
    return len(rows)


def retrieval(strategy: str) -> Callable[[_F], _F]:
    """Decorate a search (`KnowledgeBase.search` with `engine`, a strategy's `search`
    with the name it is registered under): a span `kb.retrieval.search` with the strategy
    and the number of results, and the duration."""
    def decorate(fn: _F) -> _F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if _STATE is None:
                return fn(*args, **kwargs)
            outcome = ERROR
            started = time.perf_counter()
            try:
                with span(SPAN_RETRIEVAL_SEARCH) as current:
                    current.set(ATTR_RETRIEVAL_STRATEGY, strategy)
                    result = fn(*args, **kwargs)
                    try:
                        count = _result_count(result)
                    except Exception as exc:
                        _failed(exc)
                    else:
                        current.set(ATTR_RESULT_COUNT, count)
                outcome = OK
                return result
            finally:
                record(METRIC_RETRIEVAL_DURATION, time.perf_counter() - started,
                       {ATTR_RETRIEVAL_STRATEGY: strategy, ATTR_OUTCOME: outcome})
        return wrapper  # type: ignore[return-value]
    return decorate


def llm_call(provider: str, task: str, usage: Any) -> None:
    """Count one reply a model client received (`kb_core.llm_usage.report`): one call,
    and when the provider reported its tokens, each of the four kinds, from the same
    `Usage` that `llm_usage` records. Nothing while telemetry is off, and never raises,
    so the record that follows it is written whatever happens here."""
    if _STATE is None:
        return
    try:
        counts = ({} if usage is None else
                  {kind: int(getattr(usage, kind))
                   for kind in ("input", "output", "cache_read", "cache_write")})
    except Exception as exc:
        _failed(exc)
        return
    add(METRIC_LLM_CALLS, 1, {ATTR_PROVIDER: provider, ATTR_TASK: task,
                              ATTR_USAGE: "unknown" if usage is None else "reported"})
    for kind, count in counts.items():
        add(METRIC_LLM_TOKENS, count,
            {ATTR_PROVIDER: provider, ATTR_TASK: task, ATTR_TOKEN_TYPE: kind})
