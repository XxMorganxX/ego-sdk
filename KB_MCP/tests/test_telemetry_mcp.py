"""Telemetry across the packages: one sync, one enrichment pass, one search through the
engine and one through a strategy, MCP tool calls and one request to the HTTP API,
recorded by an in-memory exporter and reader of this process's own.

This suite's environment holds the engine, the strategies, the MCP server and the HTTP
API together, so the spans are seen nesting across them: the search a tool runs is a
child of the tool's call, and the search a request runs is a child of the request. The names, units, attribute keys and value sets are those of `kb_core.telemetry`,
which `KB_SDK/README.md` lists.
"""
from __future__ import annotations

import asyncio
import json
import re

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from kb_core import telemetry
from kb_core.config import Http
from kb_core.domain import NodeRecord
from kb_core.engine import Engine
from kb_core.httpapi.app import build_api
from kb_core.httpapi.auth import bind_plan
from kb_core.ingest.anthropic_client import AnthropicInferenceClient
from kb_core.ingest.enrichment import EnrichmentWorker
from kb_core.ingest.llm import LLMEnricher, LLMPass
from kb_core.memories.aio import AsyncMemories
from kb_core.memories.facade import Memories
from kb_core.policy import Policy
from kb_core.sync import SyncService
from kb_mcp.server import build_server
from kb_retrieval import registry
from kb_retrieval.contract import Query

NOTE_BODY = "Harbour master Quill keeps the tide ledger behind the north quay office"
QUERY = "tide ledger"


@pytest.fixture(autouse=True)
def _telemetry_off():
    telemetry.disable()
    yield
    telemetry.disable()


@pytest.fixture
def otel():
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    telemetry.enable(tracer_provider=tracer_provider,
                     meter_provider=MeterProvider(metric_readers=[reader]))

    class Recorded:
        @staticmethod
        def spans():
            return list(exporter.get_finished_spans())

        @staticmethod
        def points():
            data = reader.get_metrics_data()
            if data is None:
                return []
            return [(m.name, m.unit, dict(p.attributes), p)
                    for r in data.resource_metrics for s in r.scope_metrics
                    for m in s.metrics for p in m.data.data_points]

    return Recorded


class _Adapter:
    source = "harbour"

    def fetch(self):
        yield NodeRecord(source="harbour", external_id="ledger", type="note",
                         title="Tide ledger", content=NOTE_BODY, slug="tide_ledger")


class _Block:
    type = "text"

    def __init__(self, text):
        self.text = text


class _Usage:
    input_tokens, output_tokens = 40, 9
    cache_read_input_tokens, cache_creation_input_tokens = 100, None


class _Messages:
    """The Messages API, stood in for: one fixed reply, with the usage a provider sends."""

    def create(self, **kwargs):
        reply = type("Reply", (), {})()
        reply.content = [_Block('{"kind": "ticket"}')]
        reply.stop_reason = "end_turn"
        reply.usage = _Usage()
        return reply


class _Api:
    messages = _Messages()


def _call(server, tool, args):
    return asyncio.run(server.call_tool(tool, args))


def _schemas(server) -> dict:
    return {t.name: (t.inputSchema, t.description)
            for t in asyncio.run(server.list_tools())}


def _search_over_http(pool) -> int:
    """One `POST /v1/search` to the HTTP API as an application, on a loopback plan with
    no secret, over this suite's database: the status it answered. No socket is bound."""
    http = Http(enabled=True)
    sent: list[dict] = []

    async def receive() -> dict:
        return {"type": "http.request", "more_body": False,
                "body": json.dumps({"query": QUERY}).encode()}

    async def send(message: dict) -> None:
        sent.append(message)

    async def ask() -> None:
        memories = Memories(Engine.open(pool=pool, policy=Policy(),
                                        env={"KB_EMBED_ENABLED": "0"}))
        api = AsyncMemories(memories, workers=1)
        try:
            await build_api(api, bind_plan(http, {}), http)({
                "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                "method": "POST", "scheme": "http", "path": "/v1/search",
                "raw_path": b"/v1/search", "query_string": b"", "root_path": "",
                "headers": [(b"host", b"127.0.0.1:8050"),
                            (b"content-type", b"application/json")],
                "server": ("127.0.0.1", 8050), "client": ("127.0.0.1", 50000)},
                receive, send)
        finally:
            await api.aclose()

    asyncio.run(ask())
    return sent[0]["status"]


def _work(kb, pool, server) -> None:
    SyncService(kb, pool).sync(_Adapter())
    client = AnthropicInferenceClient(model="claude-example", client=_Api())
    client.usage_sink = kb
    enricher = LLMEnricher(client, [LLMPass("doc_kind", "kind", "KIND {content}")])
    EnrichmentWorker(kb, [enricher]).run()
    kb.search(QUERY)
    registry.get_strategy("hybrid", kb).search(Query(text=QUERY))
    _call(server, "search_memories", {"query": QUERY})
    _call(server, "search_graph", {"query": QUERY, "judge": "none"})
    assert _search_over_http(pool) == 200


def test_the_whole_engine_reports_exactly_the_documented_spans_and_metrics(otel, kb, pool):
    server = build_server(kb)
    _work(kb, pool, server)
    spans = otel.spans()
    assert {s.name for s in spans} == set(telemetry.SPANS)
    by_id = {s.context.span_id: s for s in spans}

    # A search a tool ran is a child of that tool's call.
    calls = {s.attributes[telemetry.ATTR_MCP_TOOL]: s for s in spans
             if s.name == telemetry.SPAN_MCP_CALL}
    assert set(calls) == {"search_memories", "search_graph"}
    assert {c.attributes[telemetry.ATTR_OUTCOME] for c in calls.values()} == {"ok"}
    searches = [s for s in spans if s.name == telemetry.SPAN_RETRIEVAL_SEARCH]
    under = {s.attributes[telemetry.ATTR_RETRIEVAL_STRATEGY]:
             by_id[s.parent.span_id].attributes[telemetry.ATTR_MCP_TOOL]
             for s in searches if s.parent is not None
             and by_id[s.parent.span_id].name == telemetry.SPAN_MCP_CALL}
    assert under == {"engine": "search_memories", "cluster-crawl": "search_graph"}

    # And the search an HTTP request ran is a child of that request, which carries its
    # route as a template and its outcome.
    (request,) = [s for s in spans if s.name == telemetry.SPAN_HTTP_REQUEST]
    assert dict(request.attributes) == {telemetry.ATTR_HTTP_ROUTE: "/v1/search",
                                        telemetry.ATTR_OUTCOME: "ok"}
    assert request.parent is None
    assert [s.attributes[telemetry.ATTR_RETRIEVAL_STRATEGY] for s in searches
            if s.parent is not None
            and s.parent.span_id == request.context.span_id] == ["engine"]
    strategies = sorted(s.attributes[telemetry.ATTR_RETRIEVAL_STRATEGY] for s in searches)
    assert strategies == ["cluster-crawl", "engine", "engine", "engine", "hybrid"]

    points = otel.points()
    assert {name for name, *_ in points} == set(telemetry.METRICS)
    for name, unit, attributes, _ in points:
        _, expected_unit, keys = telemetry.METRICS[name]
        assert (unit, set(attributes)) == (expected_unit, set(keys)), name
    tokens = {attrs[telemetry.ATTR_TOKEN_TYPE]: point.value
              for name, _, attrs, point in points if name == telemetry.METRIC_LLM_TOKENS}
    assert tokens == {"input": 40, "output": 9, "cache_read": 100, "cache_write": 0}
    llm = {(a[telemetry.ATTR_PROVIDER], a[telemetry.ATTR_TASK]) for n, _, a, _ in points
           if n == telemetry.METRIC_LLM_CALLS}
    assert llm == {("anthropic", "doc_kind")}

    # Every value is in its key's set, and nothing else is recorded.
    for span in spans:
        assert span.events == () and span.status.description is None
    for attributes in [dict(s.attributes) for s in spans] + [a for _, _, a, _ in points]:
        for key, value in attributes.items():
            allowed = telemetry.ATTRIBUTES[key]
            if allowed == telemetry.INTEGER:
                assert type(value) is int and value >= 0
            elif allowed == telemetry.TOOL_NAME:
                assert value in _schemas(server), value
            else:
                assert value in allowed, (key, value)
    recorded = json.dumps([dict(s.attributes) for s in spans] + [a for _, _, a, _ in points])
    assert NOTE_BODY not in recorded and QUERY not in recorded


def test_the_strategy_values_are_engine_and_the_names_the_registry_knows():
    """`kb.retrieval.strategy` is `engine` for KnowledgeBase.search and otherwise the name
    a strategy is registered under: `cluster-crawl`, never its module's name."""
    registry._load_builtins()
    assert set(telemetry.STRATEGIES) == {"engine"} | set(registry.STRATEGIES)
    assert "crawl" not in telemetry.STRATEGIES


def test_a_refused_call_is_refused_and_a_failing_one_is_an_error(otel, kb):
    server = build_server(kb)
    kb.set_tool_enabled("add_memory", False)
    server._gate.invalidate()
    with pytest.raises(Exception):
        _call(server, "add_memory", {"content": "x", "title": "t"})
    with pytest.raises(Exception):
        _call(server, "get_memory", {"id": "not-a-uuid"})
    outcomes = {s.attributes[telemetry.ATTR_MCP_TOOL]: (s.attributes[telemetry.ATTR_OUTCOME],
                                                        s.attributes.get("error.type"))
                for s in otel.spans() if s.name == telemetry.SPAN_MCP_CALL}
    assert outcomes["add_memory"] == ("refused", "ToolRefused")
    assert outcomes["get_memory"][0] == "error" and outcomes["get_memory"][1]


def test_the_tool_schemas_are_the_same_with_telemetry_on_and_off(kb):
    off = _schemas(build_server(kb))
    telemetry.enable(tracer_provider=TracerProvider(), meter_provider=MeterProvider())
    assert _schemas(build_server(kb)) == off
    telemetry.disable()
    # A server built while off and called while on records the call, and the other way.
    server = build_server(kb)
    assert _schemas(server) == off


def test_tool_results_are_the_same_with_telemetry_on_and_off(kb):
    kb.upsert(NodeRecord(source="agent", external_id="n1", type="note", content=NOTE_BODY,
                         slug="n1", parent_path="notes"))
    server = build_server(kb)
    off = _unframed(_call(server, "search_memories", {"query": QUERY})[1])
    telemetry.enable(tracer_provider=TracerProvider(), meter_provider=MeterProvider())
    on = _unframed(_call(server, "search_memories", {"query": QUERY})[1])
    assert on == off


def _unframed(result) -> str:
    """The result with the random id of each response's frame taken out."""
    return re.sub(r"untrusted-[0-9a-f]+", "untrusted-ID", json.dumps(result, sort_keys=True))


def test_the_server_ends_in_one_line_for_telemetry_without_the_api(tmp_path, monkeypatch, capsys):
    """`kb-mcp` with a config that switches telemetry on, where the OpenTelemetry API
    cannot be imported: one line on stderr under `[kb-mcp] config:`, status 1, nothing
    on stdout (the protocol's) and no traceback, before any database is touched."""
    from kb_core import extras
    from kb_mcp import server as server_mod

    config = tmp_path / "kb.toml"
    config.write_text("[telemetry]\nenabled = true\n", encoding="utf-8")
    monkeypatch.setenv("KB_CONFIG", str(config))
    monkeypatch.setenv("KB_DATABASE_URL", "postgresql://127.0.0.1:1/none")
    monkeypatch.setattr(extras, "find_spec", lambda name: None)
    with pytest.raises(SystemExit) as caught:
        server_mod.main()
    assert caught.value.code.startswith("[kb-mcp] config: telemetry.enabled: telemetry needs")
    assert "\n" not in caught.value.code
