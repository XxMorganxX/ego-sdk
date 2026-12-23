"""OpenTelemetry spans and metrics (`kb_core.telemetry`): off by default and free when off,
and on, exactly the documented names, with nothing in an attribute but the documented
values.

Every span and metric point is recorded by an in-memory exporter and reader of the
OpenTelemetry SDK made in this process. Each test that switches telemetry on passes its
own pair of providers to `enable`: OpenTelemetry lets a process set its global providers
once, so the one test that needs them global sets them in a process of its own.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from kb_core import extras, llm_usage, telemetry
from kb_core.config import ConfigError, EngineConfig, load_config, require_supported
from kb_core.config.cli import main as config_main
from kb_core.connectors import RecordDecoder
from kb_core.domain import NodePatch, NodeRecord
from kb_core.engine import Engine
from kb_core.ingest.anthropic_client import AnthropicInferenceClient
from kb_core.ingest.drain import InboxDrainService
from kb_core.ingest.enrichment import EnrichmentWorker
from kb_core.ingest.inbox import Inbox
from kb_core.ingest.llm import LLMEnricher, LLMPass
from kb_core.sync import SyncService
from tests.conftest import TEST_DATABASE_URL
from tests.test_anthropic_client import FakeAnthropic

CORE = Path(__file__).resolve().parents[1]

# Text that must never reach an attribute, a span event or a status description.
NOTE_BODY = "Harbour master Quill keeps the tide ledger behind the north quay office"
QUERY = "where does Quill keep the tide ledger"
PROMPT = "You are the tide-ledger summariser for the Quayside crew"
PASS_NAME = "Quayside tide digest"
DATABASE_ADDRESS = "postgresql://quill:hunter2@db.example.com:5432/harbour"
SECRETS = (NOTE_BODY, QUERY, PROMPT, PASS_NAME, DATABASE_ADDRESS, "hunter2", "Quill")


@pytest.fixture(autouse=True)
def _telemetry_off():
    """Every test starts and ends with telemetry off in this process."""
    telemetry.disable()
    yield
    telemetry.disable()


class Recorded(SimpleNamespace):
    """What one pair of in-memory providers recorded."""

    def spans(self) -> list:
        return list(self.exporter.get_finished_spans())

    def names(self) -> list[str]:
        return [span.name for span in self.spans()]

    def points(self) -> list[tuple[str, str, dict, object]]:
        """`(metric, unit, attributes, point)` for every point the reader holds."""
        data = self.reader.get_metrics_data()
        if data is None:
            return []
        return [(metric.name, metric.unit, dict(point.attributes), point)
                for resource in data.resource_metrics for scope in resource.scope_metrics
                for metric in scope.metrics for point in metric.data.data_points]

    def total(self, metric: str, **attributes: str) -> int:
        """The sum of a counter's points whose attributes include `attributes`."""
        return sum(point.value for name, _, attrs, point in self.points()
                   if name == metric and attributes.items() <= attrs.items())


def _providers() -> Recorded:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    return Recorded(exporter=exporter, reader=reader, tracer_provider=tracer_provider,
                    meter_provider=meter_provider)


@pytest.fixture
def otel() -> Recorded:
    """Telemetry on, reporting to a pair of in-memory providers of this test's own."""
    recorded = _providers()
    telemetry.enable(tracer_provider=recorded.tracer_provider,
                     meter_provider=recorded.meter_provider)
    return recorded


# ---- stand-ins ------------------------------------------------------------------------------

class _Adapter:
    """A pull source of the test's own: two notes, or an error when asked to fail."""

    source = "harbour"

    def __init__(self, fail: str | None = None) -> None:
        self._fail = fail

    def fetch(self):
        if self._fail is not None:
            raise RuntimeError(self._fail)
        yield NodeRecord(source="harbour", external_id="ledger", type="note",
                         title="Tide ledger", content=NOTE_BODY, slug="tide_ledger")
        yield NodeRecord(source="harbour", external_id="moorings", type="note",
                         title="Moorings", content="the moorings list of the north quay",
                         slug="moorings")


class _Summary:
    name = "summary"

    def enrich(self, node, kb):
        kb.update(node.id, NodePatch(summary=f"summary of {node.title}"))


class _Boom:
    name = "boom"

    def enrich(self, node, kb):
        raise RuntimeError(f"could not reach {DATABASE_ADDRESS}: {NOTE_BODY}")


class _Usage:
    def __init__(self, **counts) -> None:
        self.__dict__.update(counts)


class _MessagesApi(FakeAnthropic):
    """The Messages API stand-in, with a `usage` on every reply."""

    def __init__(self) -> None:
        super().__init__(reply='{"kind": "ticket"}')
        outer = self

        class Messages:
            def create(self, **kwargs):
                outer.calls.append(kwargs)
                response = FakeAnthropic(reply='{"kind": "ticket"}').messages.create(**kwargs)
                response.stop_reason = "end_turn"
                response.usage = _Usage(input_tokens=40, output_tokens=9,
                                        cache_read_input_tokens=100,
                                        cache_creation_input_tokens=None)
                return response

        self.messages = Messages()


def _llm_enricher(kb) -> tuple[LLMEnricher, AnthropicInferenceClient]:
    """Two passes over the Messages API stand-in: one named after a routing task, and one
    with a name an operator wrote in free text, which is no routing task."""
    client = AnthropicInferenceClient(model="claude-example", client=_MessagesApi())
    client.usage_sink = kb
    passes = [LLMPass("doc_kind", PROMPT, "KIND {content}"),
              LLMPass(PASS_NAME, PROMPT, "DIGEST {content}")]
    return LLMEnricher(client, passes), client


def _pending(kb, count: int, prefix: str = "n") -> None:
    for i in range(count):
        kb.upsert(NodeRecord(source="agent", external_id=f"{prefix}{i}", type="note",
                             title=f"Note {i}", content=f"{NOTE_BODY} {i}",
                             slug=f"{prefix}{i}", parent_path=""))
    kb.flag_stale_enrichment()


def _work(kb, pool) -> dict:
    """One pull (two notes), one push (one note), one enrichment pass over those three and
    two notes an agent wrote, with a model call per pass, and one search: what each
    returned, in a form two runs can be compared by."""
    pulled = SyncService(kb, pool).sync(_Adapter())
    Inbox(pool).append("webhook", external_id="a", event_type="upsert",
                       payload={"external_id": "a", "title": "Quay note", "content": "body"})
    pushed = InboxDrainService(kb, pool).drain("webhook", RecordDecoder())
    enricher, _ = _llm_enricher(kb)
    _pending(kb, 2)
    enriched = EnrichmentWorker(kb, [enricher, _Summary()]).run()
    found = kb.search("tide ledger")
    return {"pulled": (pulled.upserted, pulled.changed, pulled.deleted, pulled.errors),
            "pushed": (pushed.upserted, pushed.changed, pushed.deleted, pushed.errors),
            "enriched": enriched, "found": [(r.node.path, r.snippet) for r in found]}


# ---- off --------------------------------------------------------------------------------------

def test_telemetry_is_off_until_something_switches_it_on():
    assert telemetry.enabled() is False
    first, second = telemetry.span(telemetry.SPAN_MCP_CALL), telemetry.span("any")
    # One shared object that does nothing, whatever it is asked.
    assert first is second
    with first as span:
        span.set(telemetry.ATTR_OUTCOME, "ok")
    telemetry.add(telemetry.METRIC_LLM_CALLS, 1, {})
    telemetry.record(telemetry.METRIC_MCP_DURATION, 1.0, {})
    telemetry.llm_call("anthropic", "doc_kind", None)


def test_off_an_instrumented_call_builds_no_attribute_and_touches_no_backend(
        kb, pool, monkeypatch):
    """Off, the work runs without reaching anything past the one check: every function a
    site would call when on raises here, and nothing raises."""
    def never(*args, **kwargs):
        raise AssertionError("telemetry was reached while off")

    for name in ("span", "add", "record", "llm_call", "clean_attributes", "_clean"):
        monkeypatch.setattr(telemetry, name, never)
    result = _work(kb, pool)
    assert result["pulled"][0] == 2 and result["enriched"] == 5


def test_a_fresh_interpreter_imports_no_opentelemetry_module_when_off():
    """The extra is installed in this environment. An engine opened with a config that has
    no [telemetry] table, and the work done through it (a sync, an enrichment pass with a
    model reply counted, a search), import no OpenTelemetry module. An MCP tool call
    is not run here (`kb_mcp` is another package); its results with telemetry off are held
    by `KB_MCP/tests/test_telemetry_mcp.py`, which does not check imports."""
    code = textwrap.dedent(f"""
        import json, sys, types
        import kb_core.engine, kb_core.sync, kb_core.ingest.enrichment
        from kb_core.domain import NodeRecord
        from kb_core.ingest.anthropic_client import AnthropicInferenceClient
        from kb_core.ingest.enrichment import EnrichmentWorker
        from kb_core.sync import SyncService
        import kb_core.knowledge_base, kb_core.llm_usage, kb_core.telemetry
        from kb_core.config import EngineConfig
        from kb_core.engine import Engine
        engine = Engine.open(EngineConfig(database={{"schema": "public"}}),
                             dsn={TEST_DATABASE_URL!r})
        class Adapter:
            source = "harbour"
            def fetch(self):
                yield NodeRecord(source="harbour", external_id="ledger", type="note",
                                 title="Tide ledger", content="the tide ledger of the quay",
                                 slug="tide_ledger")

        class Usage:
            input_tokens, output_tokens = 4, 2
            cache_read_input_tokens = cache_creation_input_tokens = None

        class Messages:
            def create(self, **kwargs):
                reply = types.SimpleNamespace(
                    content=[types.SimpleNamespace(type="text", text="{{}}")],
                    stop_reason="end_turn", usage=Usage())
                return reply

        tried = []

        class Enricher:
            name = "summary"
            def enrich(self, node, kb):
                tried.append(node.id)
                client = AnthropicInferenceClient(
                    model="claude-example", client=types.SimpleNamespace(messages=Messages()))
                client.usage_sink = kb
                client.complete("system", "user")

        try:
            with engine.pool.connection() as conn:
                before = conn.execute("SELECT coalesce(sum(calls), 0) AS calls, "
                                      "coalesce(sum(input_tokens), 0) AS tokens "
                                      "FROM llm_usage").fetchone()
            SyncService(engine.kb, engine.pool).sync(Adapter())
            engine.kb.flag_stale_enrichment()
            EnrichmentWorker(engine.kb, [Enricher()]).run()
            engine.kb.search("tide ledger")
            with engine.pool.connection() as conn:
                after = conn.execute("SELECT coalesce(sum(calls), 0) AS calls, "
                                     "coalesce(sum(input_tokens), 0) AS tokens "
                                     "FROM llm_usage").fetchone()
        finally:
            engine.close()
        print(json.dumps({{
            "tried": len(tried),
            "usage": [int(after["calls"] - before["calls"]),
                      int(after["tokens"] - before["tokens"])],
            "enabled": kb_core.telemetry.enabled(),
            "loaded": sorted(m for m in sys.modules
                             if m.split(".")[0] == "opentelemetry"
                             or m == "kb_core.telemetry_otel")}}))
    """)
    done = subprocess.run([sys.executable, "-c", code], cwd=CORE, capture_output=True,
                          text=True, timeout=120,
                          env={k: v for k, v in os.environ.items() if k != "KB_CONFIG"})
    assert done.returncode == 0, done.stderr
    # The pass reached the model and its reply was counted: a worker that claimed nothing,
    # or swallowed an error, would leave the "model reply counted" path unexercised.
    assert json.loads(done.stdout.splitlines()[-1]) == {
        "tried": 1, "usage": [1, 4], "enabled": False, "loaded": []}


def test_with_global_providers_set_and_telemetry_off_nothing_is_emitted():
    """A host that set up the SDK as its global providers, and an engine whose config does
    not switch telemetry on: no span and no metric point. Then switched on with no
    provider passed, the engine reports to those same global providers. In a process of
    its own, because a process sets its global providers once."""
    code = textwrap.dedent(f"""
        import json
        from opentelemetry import metrics, trace
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from kb_core import telemetry
        from kb_core.db import open_pool
        from kb_core.knowledge_base import KnowledgeBase
        from kb_core.registry import default_registry
        from kb_core.domain import NodeRecord
        from kb_core.sync import SyncService
        class _Adapter:
            source = "harbour"
            def fetch(self):
                yield NodeRecord(source="harbour", external_id="ledger", type="note",
                                 title="Tide ledger", content="the tide ledger",
                                 slug="tide_ledger")
        exporter, reader = InMemorySpanExporter(), InMemoryMetricReader()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        metrics.set_meter_provider(MeterProvider(metric_readers=[reader]))
        pool = open_pool({TEST_DATABASE_URL!r})
        kb = KnowledgeBase(pool, default_registry())
        def work():
            SyncService(kb, pool).sync(_Adapter())
            kb.search("tide ledger")
        work()
        off = {{"spans": len(exporter.get_finished_spans()),
               "metrics": reader.get_metrics_data() is not None
                          and any(rm.scope_metrics
                                  for rm in reader.get_metrics_data().resource_metrics)}}
        telemetry.enable()
        work()
        on = sorted({{s.name for s in exporter.get_finished_spans()}})
        pool.close()
        print(json.dumps({{"off": off, "on": on}}))
    """)
    done = subprocess.run([sys.executable, "-c", code], cwd=CORE, capture_output=True,
                          text=True, timeout=120,
                          env={k: v for k, v in os.environ.items() if k != "KB_CONFIG"})
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[-1]) == {
        "off": {"spans": 0, "metrics": False},
        "on": [telemetry.SPAN_INGEST_SYNC, telemetry.SPAN_RETRIEVAL_SEARCH]}


def test_an_engine_with_no_config_never_resolves_one_for_telemetry(pool, monkeypatch):
    """The shape of an install with no kb.toml: nothing is resolved to decide, and
    telemetry stays off."""
    import kb_core.engine as engine_module

    def refuse(*args, **kwargs):
        raise AssertionError("a config was resolved")

    monkeypatch.setattr(engine_module, "load_config", refuse)
    engine = Engine.open(None, pool=pool, env={})
    try:
        assert engine._config is None
        assert telemetry.enabled() is False
    finally:
        engine.close()


def test_an_engine_whose_config_says_so_switches_telemetry_on(pool):
    engine = Engine.open(EngineConfig(database={"schema": "public"},
                                      telemetry={"enabled": True}), pool=pool)
    try:
        assert telemetry.enabled() is True
    finally:
        engine.close()


def test_switching_on_again_keeps_the_providers_a_host_passed(otel, kb, pool):
    telemetry.enable()          # what Engine.open calls for a config that switches it on
    SyncService(kb, pool).sync(_Adapter())
    assert otel.names() == [telemetry.SPAN_INGEST_SYNC]


# ---- on: the contract -------------------------------------------------------------------------

def test_one_of_each_unit_of_work_gives_exactly_the_documented_spans_and_metrics(
        otel, kb, pool):
    _work(kb, pool)
    names = otel.names()
    assert sorted(set(names)) == sorted({
        telemetry.SPAN_INGEST_SYNC, telemetry.SPAN_ENRICHMENT_BATCH,
        telemetry.SPAN_ENRICHMENT_NOTE, telemetry.SPAN_RETRIEVAL_SEARCH})
    assert names.count(telemetry.SPAN_INGEST_SYNC) == 2
    # The two pulled notes, the pushed one and the two an agent wrote.
    assert names.count(telemetry.SPAN_ENRICHMENT_NOTE) == 5
    for span in otel.spans():
        assert set(span.attributes) == set(telemetry.SPANS[span.name]), span.name
        assert span.events == ()
    modes = sorted(s.attributes[telemetry.ATTR_INGEST_MODE] for s in otel.spans()
                   if s.name == telemetry.SPAN_INGEST_SYNC)
    assert modes == ["pull", "push"]
    (search,) = [s for s in otel.spans() if s.name == telemetry.SPAN_RETRIEVAL_SEARCH]
    assert search.attributes[telemetry.ATTR_RETRIEVAL_STRATEGY] == "engine"
    assert search.attributes[telemetry.ATTR_RESULT_COUNT] >= 1

    points = otel.points()
    assert {name for name, *_ in points} == set(telemetry.METRICS) - {
        telemetry.METRIC_MCP_DURATION}
    for name, unit, attributes, _ in points:
        _, expected_unit, keys = telemetry.METRICS[name]
        assert unit == expected_unit, name
        assert set(attributes) == set(keys), name
    _assert_in_contract(otel)

    assert otel.total(telemetry.METRIC_INGEST_RECORDS, **{
        telemetry.ATTR_INGEST_MODE: "pull", telemetry.ATTR_INGEST_RESULT: "upserted"}) == 2
    assert otel.total(telemetry.METRIC_INGEST_RECORDS, **{
        telemetry.ATTR_INGEST_MODE: "push", telemetry.ATTR_INGEST_RESULT: "upserted"}) == 1
    assert otel.total(telemetry.METRIC_ENRICHMENT_NOTES,
                      **{telemetry.ATTR_OUTCOME: "done"}) == 5


def _assert_in_contract(otel) -> None:
    """Every attribute key of every span and point is documented, and every value is in
    its key's set; no span carries an event or a status description."""
    def check(attributes: dict) -> None:
        for key, value in attributes.items():
            allowed = telemetry.ATTRIBUTES[key]
            if allowed == telemetry.INTEGER:
                assert type(value) is int and value >= 0, (key, value)
            elif allowed == telemetry.TOOL_NAME:
                assert value in telemetry._TOOLS, (key, value)
            elif allowed == telemetry.EXCEPTION_NAME:
                assert isinstance(value, str) and value.isidentifier(), (key, value)
            else:
                assert value in allowed, (key, value)

    for span in otel.spans():
        check(dict(span.attributes))
        assert span.events == () and span.status.description is None, span.name
    for _, _, attributes, _ in otel.points():
        check(attributes)


def test_the_token_metrics_are_the_numbers_llm_usage_records(otel, kb, pool):
    """`kb.llm.*` come from the one report every client makes, so the table and the
    metrics agree: same calls, same tokens, same provider and task. A pass named in free
    text is recorded and counted as `other`, and its name is in no attribute."""
    enricher, _ = _llm_enricher(kb)
    _pending(kb, 1)
    assert EnrichmentWorker(kb, [enricher]).run() == 1
    with pool.connection() as conn:
        rows = conn.execute("SELECT provider, task, calls, input_tokens, output_tokens, "
                            "cache_read_tokens, cache_write_tokens FROM llm_usage "
                            "ORDER BY task").fetchall()
    assert [(r["provider"], r["task"], r["calls"]) for r in rows] == [
        ("anthropic", "doc_kind", 1), ("anthropic", "other", 1)]
    for row in rows:
        labels = {telemetry.ATTR_PROVIDER: row["provider"], telemetry.ATTR_TASK: row["task"]}
        assert otel.total(telemetry.METRIC_LLM_CALLS, **labels,
                          **{telemetry.ATTR_USAGE: "reported"}) == row["calls"]
        for kind, column in (("input", "input_tokens"), ("output", "output_tokens"),
                             ("cache_read", "cache_read_tokens"),
                             ("cache_write", "cache_write_tokens")):
            assert otel.total(telemetry.METRIC_LLM_TOKENS, **labels,
                              **{telemetry.ATTR_TOKEN_TYPE: kind}) == row[column], kind
    assert PASS_NAME not in json.dumps([attrs for _, _, attrs, _ in otel.points()])


def test_an_unknown_usage_is_one_unknown_call_and_no_tokens(otel):
    class Client:
        provider = "claude-p"
        model = "claude-example"
        usage_sink = None

    llm_usage.report(Client(), kind=llm_usage.COMPLETION, usage=None)
    assert otel.total(telemetry.METRIC_LLM_CALLS, **{
        telemetry.ATTR_PROVIDER: "claude-cli", telemetry.ATTR_TASK: "other",
        telemetry.ATTR_USAGE: "unknown"}) == 1
    assert otel.total(telemetry.METRIC_LLM_TOKENS) == 0


def test_note_spans_are_children_of_the_batch_on_the_thread_pool(otel, kb, pool):
    _pending(kb, 3)
    assert EnrichmentWorker(kb, [_Summary()], concurrency=2).run() == 3
    (batch,) = [s for s in otel.spans() if s.name == telemetry.SPAN_ENRICHMENT_BATCH]
    notes = [s for s in otel.spans() if s.name == telemetry.SPAN_ENRICHMENT_NOTE]
    assert len(notes) == 3
    assert {n.parent.span_id for n in notes} == {batch.context.span_id}
    assert {n.context.trace_id for n in notes} == {batch.context.trace_id}


def test_a_request_to_the_http_api_is_one_span_and_its_search_a_child(otel, kb, pool):
    """Each request to the HTTP API is one `kb.http.request` span that carries the route
    as its template (never the path, which holds a memory's id) and the outcome. The
    search a request runs is a child of it, across the hop to the worker thread that
    runs the verb. A denied request has a span too, and nothing private is in any."""
    from kb_core.memories import Memories
    from tests.httpapi_support import BEARER, build, client, with_secret
    from tests.legacy_policy import LEGACY_POLICY

    memories = Memories(Engine.open(pool=pool, policy=LEGACY_POLICY,
                                    env={"KB_EMBED_ENABLED": "0"}))
    added = memories.add(NOTE_BODY, key="harbour:ledger", under="harbour")
    http, env = with_secret()
    api = client(build(memories, http, env))
    answers = [
        api.post("/v1/search", json={"query": QUERY}, headers=BEARER),
        api.get(f"/v1/memories/{added.id}", headers=BEARER),
        api.get(f"/v1/memories?under=harbour&cursor={QUERY}", headers=BEARER),
        api.get(f"/v1/memories/{added.id}"),
        api.get("/v1/tides/of/the/quay", headers=BEARER),
        api.get("/healthz"),
    ]
    assert [answer.status_code for answer in answers] == [200, 200, 422, 401, 404, 200]
    requests = [s for s in otel.spans() if s.name == telemetry.SPAN_HTTP_REQUEST]
    assert [(s.attributes[telemetry.ATTR_HTTP_ROUTE], s.attributes[telemetry.ATTR_OUTCOME])
            for s in sorted(requests, key=lambda s: s.start_time)] == [
        ("/v1/search", "ok"), ("/v1/memories/{id}", "ok"), ("/v1/memories", "refused"),
        ("/v1/memories/{id}", "refused"), ("other", "refused"), ("/healthz", "ok")]
    for span in requests:
        assert set(span.attributes) == set(telemetry.SPANS[span.name])
        assert span.parent is None and span.status.status_code is StatusCode.UNSET
    (search,) = [s for s in otel.spans() if s.name == telemetry.SPAN_RETRIEVAL_SEARCH]
    first = min(requests, key=lambda s: s.start_time)
    assert search.parent.span_id == first.context.span_id
    assert search.context.trace_id == first.context.trace_id
    _assert_in_contract(otel)
    written = json.dumps([[s.name, dict(s.attributes), s.status.description,
                           [e.name for e in s.events]] for s in otel.spans()])
    for private in (*SECRETS, str(added.id), "harbour", BEARER["Authorization"]):
        assert private not in written
    # The outcome follows the status: a refusal is the caller's, an error the server's.
    from kb_core.httpapi.app import _outcome
    assert [_outcome(status) for status in (200, 401, 404, 429, 500, 503)] == [
        "ok", "refused", "refused", "refused", "error", "error"]


def test_each_outcome_of_a_note_is_its_own_value(otel, kb, pool):
    from tests.test_enrichment import _ProviderDown

    _pending(kb, 1, prefix="boom")
    EnrichmentWorker(kb, [_Boom()]).run()
    _pending(kb, 2, prefix="down")
    EnrichmentWorker(kb, [_ProviderDown()]).run()
    outcomes = [s.attributes[telemetry.ATTR_OUTCOME] for s in otel.spans()
                if s.name == telemetry.SPAN_ENRICHMENT_NOTE]
    assert sorted(outcomes) == ["deferred", "failed", "handed_back"]


def test_a_failing_sync_records_the_exception_class_only(otel, kb, pool):
    with pytest.raises(RuntimeError):
        SyncService(kb, pool).sync(_Adapter(fail=f"{DATABASE_ADDRESS} refused {NOTE_BODY}"))
    (span,) = otel.spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None
    assert span.attributes[telemetry.ATTR_ERROR_TYPE] == "RuntimeError"
    assert span.events == ()
    assert otel.total(telemetry.METRIC_INGEST_RECORDS) == 0
    durations = [attrs for name, _, attrs, _ in otel.points()
                 if name == telemetry.METRIC_INGEST_DURATION]
    assert durations == [{telemetry.ATTR_INGEST_MODE: "pull", telemetry.ATTR_OUTCOME: "error"}]


def test_nothing_private_reaches_an_attribute_an_event_or_a_status(otel, kb, pool):
    """The leak guard: a note body, a query, a prompt, a pass name an operator wrote and a
    database address with its password go through every instrumented path, failures
    included, and none of them is in anything recorded."""
    _work(kb, pool)
    _pending(kb, 1, prefix="leak")
    EnrichmentWorker(kb, [_Boom()]).run()
    kb.search(QUERY)
    with pytest.raises(RuntimeError):
        SyncService(kb, pool).sync(_Adapter(fail=f"{DATABASE_ADDRESS} {PROMPT}"))
    _assert_in_contract(otel)
    recorded = json.dumps([[dict(s.attributes), [e.name for e in s.events],
                            s.status.description, s.name] for s in otel.spans()]
                          + [[n, u, a] for n, u, a, _ in otel.points()])
    for secret in SECRETS:
        assert secret not in recorded, secret


def test_results_are_the_same_with_telemetry_on_and_off(kb, pool):
    off = _work(kb, pool)
    recorded = _providers()
    telemetry.enable(tracer_provider=recorded.tracer_provider,
                     meter_provider=recorded.meter_provider)
    with pool.connection() as conn:
        conn.execute("TRUNCATE nodes CASCADE")
        conn.execute("TRUNCATE ingest_inbox, ingest_log, sync_state, llm_usage")
    on = _work(kb, pool)
    assert on == off
    assert recorded.names()


# ---- on: held to the contract -----------------------------------------------------------------

def test_a_key_outside_the_contract_is_dropped_and_a_value_outside_its_set_is_other(
        otel, caplog):
    caplog.set_level(logging.DEBUG, logger="kb_core.telemetry")
    for _ in range(2):
        with telemetry.span(telemetry.SPAN_MCP_CALL) as span:
            span.set("kb.note.text", NOTE_BODY)
            span.set(telemetry.ATTR_TASK, PASS_NAME)
            span.set(telemetry.ATTR_MCP_TOOL, "not_a_registered_tool")
            span.set(telemetry.ATTR_RESULT_COUNT, "12")
    for span in otel.spans():
        assert dict(span.attributes) == {telemetry.ATTR_TASK: "other",
                                         telemetry.ATTR_MCP_TOOL: "other"}
    warnings = [r for r in caplog.records if r.name == "kb_core.telemetry"]
    # Each said once, at WARNING, and never with the value.
    assert len(warnings) == 4 and {r.levelno for r in warnings} == {logging.WARNING}
    assert not any(NOTE_BODY in r.getMessage() or PASS_NAME in r.getMessage()
                   for r in warnings)


class _RaisingTracerProvider:
    def get_tracer(self, *args, **kwargs):
        return self

    def start_span(self, *args, **kwargs):
        raise RuntimeError("tracer down")


class _RaisingMeterProvider:
    def get_meter(self, *args, **kwargs):
        return self

    def create_counter(self, *args, **kwargs):
        return self

    create_histogram = create_counter

    def add(self, *args, **kwargs):
        raise RuntimeError("meter down")

    record = add


def test_a_failing_tracer_or_meter_never_breaks_or_changes_a_call(kb, pool, caplog):
    off = _work(kb, pool)
    with pool.connection() as conn:
        conn.execute("TRUNCATE nodes CASCADE")
        conn.execute("TRUNCATE ingest_inbox, ingest_log, sync_state, llm_usage")
    caplog.set_level(logging.DEBUG, logger="kb_core.telemetry")
    telemetry.enable(tracer_provider=_RaisingTracerProvider(),
                     meter_provider=_RaisingMeterProvider())
    assert _work(kb, pool) == off
    said = [r for r in caplog.records if r.name == "kb_core.telemetry"]
    assert [r.levelno for r in said] == [logging.WARNING]
    assert "RuntimeError" in said[0].getMessage()


def test_nothing_is_logged_at_info_on_any_path(otel, kb, pool, caplog):
    caplog.set_level(logging.DEBUG)
    _work(kb, pool)
    telemetry.disable()
    _work_after_reset(kb, pool)
    assert not [r for r in caplog.records
                if r.name.startswith("kb_core.telemetry") and r.levelno < logging.WARNING]


def _work_after_reset(kb, pool) -> None:
    with pool.connection() as conn:
        conn.execute("TRUNCATE nodes CASCADE")
        conn.execute("TRUNCATE ingest_inbox, ingest_log, sync_state, llm_usage")
    _work(kb, pool)


def test_the_provider_and_task_sets_are_the_routing_tables():
    from kb_core.inference_limits import budget_key
    from kb_core.inference_routing import _PROVIDERS, TASKS

    assert set(telemetry.PROVIDERS) == {budget_key(p) for p in _PROVIDERS}
    assert set(telemetry.TASKS) == set(TASKS) | {llm_usage.OTHER_TASK}
    assert llm_usage.EMBED_TASK in telemetry.TASKS


def test_every_span_and_metric_uses_only_documented_keys():
    for keys in [*telemetry.SPANS.values(), *(keys for *_, keys in telemetry.METRICS.values())]:
        assert set(keys) <= set(telemetry.ATTRIBUTES)
    for name in [*telemetry.SPANS, *telemetry.METRICS]:
        assert name.startswith("kb.")


# ---- the switch -------------------------------------------------------------------------------

def test_config_show_prints_the_switch_only_when_it_is_on(tmp_path, capsys):
    p = tmp_path / "kb.toml"
    base = '[database]\nschema = "public"\n'
    p.write_text(base)
    assert config_main(["show", str(p)]) == 0
    before = capsys.readouterr().out
    assert "telemetry" not in before
    p.write_text(base + "[telemetry]\nenabled = false\n")
    assert config_main(["show", str(p)]) == 0
    assert capsys.readouterr().out == before
    assert config_main(["show", str(p), "--json"]) == 0
    assert "telemetry.enabled" not in json.loads(capsys.readouterr().out)["values"]
    p.write_text(base + "[telemetry]\nenabled = true\n")
    assert config_main(["show", str(p)]) == 0
    lines = capsys.readouterr().out.splitlines()
    shown = f"telemetry.enabled = true  [file:{p.resolve()}]"
    assert shown in lines
    assert [line for line in lines if line != shown] == before.splitlines()


def test_the_module_form_of_config_show_prints_no_telemetry_line_by_default(tmp_path):
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\n')
    done = subprocess.run([sys.executable, "-m", "kb_core.config", "show", str(p)],
                          capture_output=True, text=True, timeout=60, cwd=tmp_path,
                          env={k: v for k, v in os.environ.items() if k != "KB_CONFIG"})
    assert done.returncode == 0, done.stderr
    assert "telemetry" not in done.stdout


def test_the_switch_is_strict_and_no_variable_sets_it(tmp_path):
    p = tmp_path / "kb.toml"
    p.write_text('[telemetry]\nenabled = "true"\n')
    with pytest.raises(ConfigError) as caught:
        load_config(p, env={})
    assert caught.value.field == "telemetry.enabled"
    assert load_config(env={"KB_TELEMETRY": "1", "OTEL_SDK_DISABLED": "false"}
                       ).config.telemetry.enabled is False


def test_switched_on_without_the_extra_is_refused_in_one_line(monkeypatch):
    monkeypatch.setattr(extras, "find_spec", lambda name: None)
    config = EngineConfig(telemetry={"enabled": True})
    with pytest.raises(ConfigError) as caught:
        require_supported(config)
    assert caught.value.field == "telemetry.enabled"
    assert caught.value.message == extras.message("telemetry", "telemetry")
    assert "\n" not in str(caught.value)
    require_supported(EngineConfig())        # off: nothing is looked up
    with pytest.raises(extras.MissingExtra):
        telemetry.enable()
    assert telemetry.enabled() is False


def test_a_namespace_package_without_the_api_is_a_missing_extra(tmp_path):
    """`opentelemetry` is a namespace package: another distribution under it makes the
    name findable without the API. That is still the missing extra, in the same line,
    from the config check, from `enable` and from the backend itself. In an interpreter
    that sees only that other distribution and the engine's source."""
    (tmp_path / "opentelemetry" / "other_tool").mkdir(parents=True)
    (tmp_path / "opentelemetry" / "other_tool" / "__init__.py").write_text("")
    code = textwrap.dedent(f"""
        import json, sys
        sys.path[:0] = [{str(tmp_path)!r}, {str(CORE / "src")!r}]
        from kb_core import extras, telemetry
        line = extras.message("telemetry", "telemetry")
        out = {{"found": extras.missing("telemetry") == [],
               "unavailable": telemetry.unavailable() == line}}
        try:
            telemetry.enable()
        except extras.MissingExtra as error:
            out["enable"] = str(error) == line
        from kb_core import telemetry_otel
        out["stand_in"] = isinstance(telemetry_otel.trace, extras.Absent)
        try:
            telemetry_otel.Backend()
        except extras.MissingExtra as error:
            out["backend"] = str(error) == line
        out["enabled"] = telemetry.enabled()
        print(json.dumps(out))
    """)
    done = subprocess.run([sys.executable, "-S", "-c", code], cwd=tmp_path,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[-1]) == {
        "found": True, "unavailable": True, "enable": True, "stand_in": True,
        "backend": True, "enabled": False}


def test_a_daemon_ends_in_one_line_for_telemetry_without_the_extra(monkeypatch, capsys):
    """The daemons open their engine through `open_or_exit`: the refusal is one line on
    stderr under the daemon's label and exit status 1, never a traceback."""
    from kb_core.engine import open_or_exit

    monkeypatch.setattr(extras, "find_spec", lambda name: None)
    with pytest.raises(SystemExit) as caught:
        open_or_exit("ingestd", EngineConfig(telemetry={"enabled": True}))
    line = str(caught.value.code)
    assert line == ("[ingestd] config: " + str(ConfigError(
        "telemetry.enabled", extras.message("telemetry", "telemetry"))))
    assert "\n" not in line and "Traceback" not in line


def test_every_entry_point_opens_its_engine_through_open_or_exit():
    """A daemon, command or server `main` that went back to `Engine.open` would end a
    config refusal with a traceback. Outside the engine itself and the library's tenant
    pools (which raise to their caller), no module of the engine or the MCP server
    calls `Engine.open` directly. The memory API's `Memories.open` is the one other
    caller: it is a library entry, not a `main`, and raises every start-up fault to its
    host as `StartupError`."""
    import re

    roots = [CORE / "src" / "kb_core", CORE.parent / "KB_MCP" / "src" / "kb_mcp"]
    # cli.py: the sync command catches ConfigError itself. facade.py: kb_core/memories,
    # where `Memories.open` turns a config refusal into StartupError for the host.
    allowed = {"engine.py", "tenancy.py", "cli.py", "facade.py"}
    direct = [str(p.relative_to(CORE.parent)) for root in roots for p in root.rglob("*.py")
              if p.name not in allowed
              and re.search(r"^[^#\n]*\bEngine\.open\(", p.read_text(encoding="utf-8"),
                            re.MULTILINE)]
    assert direct == []
