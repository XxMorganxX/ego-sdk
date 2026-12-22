"""The query-vector seam: which text is embedded, which
vector reaches which consumer, and what the trace records."""
import ast
import asyncio
import dataclasses
from pathlib import Path

import pytest

import kb_mcp.server as srv
from kb_core.domain import NodeRecord
from kb_core.embedding import QUERY_INSTRUCTION_VERSION, instruct_query
from kb_core.inference_routing import local_embedder_config
from kb_core.ingest.inference import EmbeddingIdentityMismatch, InferenceError
from kb_core.knowledge_base import LOCAL_CONFIDENCE
from kb_mcp.server import (NO_VECTORS, QueryVectors, build_server, embedders_from_env,
                           make_query_embedders)


def _unit(i):
    v = [0.0] * 1024
    v[i] = 1.0
    return v


RETRIEVAL, LABEL, BARE = _unit(3), _unit(7), _unit(9)


def _call(server, tool, args):
    return asyncio.run(server.call_tool(tool, args))[1]


class _FakeClient:
    """Records every /embed batch; replies one distinct unit vector per input."""

    def __init__(self, reply=None, exc=None):
        self.calls, self._reply, self._exc = [], reply, exc

    def embed(self, texts):
        self.calls.append(list(texts))
        if self._exc is not None:
            raise self._exc
        if self._reply is not None:
            return self._reply(texts)
        return [_unit(i + 1) for i in range(len(texts))]


def _qe_spy(seen):
    def qe(text, want_label):
        seen.append((text, want_label))
        return QueryVectors(retrieval=RETRIEVAL, label=LABEL if want_label else None,
                            version=QUERY_INSTRUCTION_VERSION)
    return qe


# ---- the factory --------------------------------------------------------------

def test_search_only_sends_the_instructed_text():
    c = _FakeClient()
    _, qe = make_query_embedders(c)
    qv = qe("pgvector rebuild", False)
    assert c.calls == [[instruct_query("pgvector rebuild")]]
    assert (qv.retrieval, qv.label, qv.version) == (_unit(1), None, QUERY_INSTRUCTION_VERSION)


def test_both_vectors_come_from_one_batch():
    c = _FakeClient()
    _, qe = make_query_embedders(c)
    qv = qe("pgvector rebuild", True)
    assert c.calls == [[instruct_query("pgvector rebuild"), "pgvector rebuild"]]
    assert (qv.retrieval, qv.label) == (_unit(1), _unit(2))


def test_a_blank_query_embeds_nothing():
    c = _FakeClient()
    _, qe = make_query_embedders(c)
    assert qe("   ", True) == NO_VECTORS
    assert c.calls == []


@pytest.mark.parametrize("client", [
    _FakeClient(exc=InferenceError("down")),
    _FakeClient(reply=lambda texts: [_unit(1)]),            # short batch
    _FakeClient(reply=lambda texts: None),                  # "embeddings": null
    _FakeClient(reply=lambda texts: [_unit(1), []]),        # an empty vector
], ids=["error", "short", "null", "empty-vector"])
def test_any_bad_batch_yields_no_vectors_never_a_mixed_pair(client):
    _, qe = make_query_embedders(client)
    assert qe("pgvector rebuild", True) == NO_VECTORS


def test_the_bare_embedder_is_unchanged():
    c = _FakeClient()
    emb, _ = make_query_embedders(c)
    assert emb("x" * 7000) == _unit(1)
    assert c.calls == [["x" * 6000]]


def test_long_queries_are_clipped_after_instructing():
    c = _FakeClient()
    _, qe = make_query_embedders(c)
    qe("y" * 7000, True)
    instructed, bare = c.calls[0]
    assert instructed == instruct_query("y" * 7000)[:6000]
    assert bare == "y" * 6000


def test_no_inference_url_means_no_embedders():
    assert embedders_from_env({}) == (None, None)


def test_production_instructs_the_retrieval_vector(monkeypatch):
    calls = []

    class _Client:
        def __init__(self, url, timeout, token=None):
            pass

        def embed(self, texts):
            calls.append(list(texts))
            return [_unit(1) for _ in texts]

    monkeypatch.setattr("kb_core.inference_routing.HTTPInferenceClient", _Client)
    emb, qe = embedders_from_env({"KB_INFERENCE_URL": "http://127.0.0.1:9"})
    assert callable(emb)
    assert qe("pgvector", False).version == QUERY_INSTRUCTION_VERSION
    assert calls == [[instruct_query("pgvector")]]


def test_embedders_from_env_forwards_the_inference_token(monkeypatch):
    seen = {}

    class _Client:
        def __init__(self, url, timeout, token=None):
            seen["token"] = token

        def embed(self, texts):
            return [_unit(1) for _ in texts]

    monkeypatch.setattr("kb_core.inference_routing.HTTPInferenceClient", _Client)
    embedders_from_env({"KB_INFERENCE_URL": "http://127.0.0.1:9",
                        "KB_INFERENCE_TOKEN": "mcp-token"})
    assert seen["token"] == "mcp-token"


# ---- the embedder's own instruction, marker and thresholds ----------------------

def _with_config(client, **changes):
    """`client` carrying an embedder config, as the factory's `Embedder` does."""
    client.config = dataclasses.replace(local_embedder_config(), **changes)
    return client


def test_an_empty_instruction_embeds_the_bare_query_once_for_both_roles():
    c = _with_config(_FakeClient(), query_instruction="", query_instruction_version=None,
                     thresholds=None)
    _, qe = make_query_embedders(c)
    qv = qe("pgvector rebuild", True)
    assert c.calls == [["pgvector rebuild"]]
    assert qv == QueryVectors(retrieval=_unit(1), label=_unit(1), version=None, thresholds=None)


def test_a_custom_instruction_is_applied_and_marked():
    c = _with_config(_FakeClient(), query_instruction="query: {q}",
                     query_instruction_version="custom-0123456789ab")
    _, qe = make_query_embedders(c)
    qv = qe("pgvector rebuild", True)
    assert c.calls == [["query: pgvector rebuild", "pgvector rebuild"]]
    assert qv.version == "custom-0123456789ab"


def test_a_bare_client_keeps_the_local_instruction_marker_and_thresholds():
    _, qe = make_query_embedders(_FakeClient())
    qv = qe("pgvector rebuild", False)
    assert (qv.version, qv.thresholds) == (QUERY_INSTRUCTION_VERSION, LOCAL_CONFIDENCE)


def test_a_refused_embedder_degrades_to_no_vectors():
    emb, qe = make_query_embedders(_FakeClient(exc=EmbeddingIdentityMismatch("refused")))
    assert qe("pgvector rebuild", True) == NO_VECTORS and emb("pgvector") is None


def test_the_server_never_reads_the_inference_url_itself():
    tree = ast.parse(Path(srv.__file__).read_text(encoding="utf-8"))
    assert not [n for n in ast.walk(tree)
                if isinstance(n, ast.Constant) and n.value == "KB_INFERENCE_URL"]
    assert not hasattr(srv, "HTTPInferenceClient")


def test_building_the_embedder_prints_nothing_on_stdout(capsys, engine_log):
    # Under the stdio transport stdout is the protocol stream. The router warns about a
    # retired routing variable in a log record, which this command writes to the stream
    # the line was always printed on, stdout; while the embedder is built that is stderr.
    # Here nothing is printed and the warning is the record. That the command keeps the
    # line off its stdout is held by the stdio scenario of the output goldens
    # (KB_SDK/tests/test_entry_point_output.py).
    emb, qe = embedders_from_env({"KB_INFERENCE_URL": "http://127.0.0.1:9",
                                  "KB_INFERENCE_PROVIDER": "local"})
    assert callable(emb) and callable(qe)
    out, _err = capsys.readouterr()
    assert out == ""
    assert engine_log("kb_core.inference_routing") == [
        ("WARNING", "WARNING: KB_INFERENCE_PROVIDER is set but no longer read; routing "
                    "lives in inference.toml")]


def test_main_builds_the_embedder_from_the_engines_environment_for_each_tenants_database(
        monkeypatch, tmp_path):
    """main() hands the factory the environment as the engine's config sees it, so a
    kb.toml that relocates the routing file decides the embedder, and the tenant proxy, so
    each call is compared with the database of the tenant it serves."""
    from kb_core import engine as E
    from kb_core.tenancy import TenantKBProxy

    routing = tmp_path / "routing.toml"
    routing.write_text("")
    config = tmp_path / "kb.toml"
    config.write_text(f'[database]\nschema = "public"\n[files]\ninference = "{routing}"\n')
    seen = {}

    class _FakeServer:
        def run(self, transport=None):
            seen["ran"] = True

    def record(environ, kb=None):
        seen["routing"], seen["kb"] = environ.get("KB_INFERENCE_ROUTING"), kb
        return None, None

    monkeypatch.setattr(E, "open_pool", lambda dsn, **kw: object())
    monkeypatch.setattr(E, "migrate_pool", lambda pool: None)
    monkeypatch.setattr(E, "KnowledgeBase", lambda pool, registry, **_kw: object())
    monkeypatch.setattr(srv, "build_server", lambda *a, **kw: _FakeServer())
    monkeypatch.setattr(srv, "embedders_from_env", record)
    monkeypatch.setenv("KB_DATABASE_URL", "postgresql://unused")
    monkeypatch.setenv("KB_CONFIG", str(config))
    for var in ("KB_MCP_TRANSPORT", "KB_MCP_HOST", "KB_MCP_PORT", "KB_MCP_AUTH",
                "KB_MCP_PUBLIC_HOSTNAME", "KB_TENANT", "KB_INFERENCE_ROUTING"):
        monkeypatch.delenv(var, raising=False)

    srv.main()

    assert seen["ran"] and seen["routing"] == str(routing)
    assert isinstance(seen["kb"], TenantKBProxy)


# ---- MCP wiring -----------------------------------------------------------------

def test_search_memories_ranks_on_the_retrieval_vector(kb, monkeypatch):
    seen_q, got = [], {}
    real = kb.search

    def spy(*a, **kw):
        got["embedding"] = kw.get("embedding")
        return real(*a, **kw)

    monkeypatch.setattr(kb, "search", spy)
    server = build_server(kb, embedder=lambda t: BARE, query_embedder=_qe_spy(seen_q))
    out = _call(server, "search_memories", {"query": "pgvector"})
    assert seen_q == [("pgvector", False)]
    assert got["embedding"] == RETRIEVAL
    assert out["embedder"] == "ok"


def _strategy_spy(monkeypatch, got):
    real = srv.get_strategy

    class _Spy:
        def __init__(self, inner):
            self._inner = inner

        def search(self, q):
            got["q"] = q
            return self._inner.search(q)

    monkeypatch.setattr(srv, "get_strategy",
                        lambda name, kb_, **kw: _Spy(real(name, kb_, **kw)))


def test_search_graph_hands_the_strategy_both_vectors_from_one_embed(kb, monkeypatch):
    seen_q, got = [], {}
    _strategy_spy(monkeypatch, got)
    server = build_server(kb, embedder=lambda t: BARE, query_embedder=_qe_spy(seen_q))
    _call(server, "search_graph", {"query": "pgvector", "judge": "none"})
    assert seen_q == [("pgvector", True)]
    assert got["q"].embedding == RETRIEVAL
    assert got["q"].label_embedding == LABEL


def test_find_entity_keeps_the_bare_vector(kb, monkeypatch):
    got, seen_q = {}, []
    real = kb.find_entities

    def spy(name, **kw):
        got.update(kw)
        return real(name, **kw)

    monkeypatch.setattr(kb, "find_entities", spy)
    server = build_server(kb, embedder=lambda t: BARE, query_embedder=_qe_spy(seen_q))
    _call(server, "find_entity", {"name": "Zeta"})
    assert got["embedding"] == BARE
    assert seen_q == []


def test_an_embedder_alone_still_serves_both_roles(kb, monkeypatch):
    """Every pre-existing test injects only embedder=: one bare vector, no marker."""
    got = {}
    _strategy_spy(monkeypatch, got)
    server = build_server(kb, embedder=lambda t: BARE)
    _call(server, "search_graph", {"query": "pgvector", "judge": "none"})
    assert got["q"].embedding == BARE
    assert got["q"].label_vector() == BARE


def test_no_vectors_degrade_to_keyword_only(kb):
    kb.upsert(NodeRecord(source="agent", external_id="k1", type="note",
                         content="zanzibar retrospective", slug="k1"))
    server = build_server(kb, embedder=lambda t: None,
                          query_embedder=lambda t, want_label: NO_VECTORS)
    out = _call(server, "search_memories", {"query": "zanzibar"})
    assert out["embedder"] == "unavailable"
    assert out["confidence"]["level"] == "keyword"
    row = kb.trace_recent()[0]
    assert row["embedder_ok"] is False
    assert "query_vector" not in (kb.trace_get(row["id"])["trace"] or {})


# ---- trace markers ------------------------------------------------------------------

def test_search_traces_carry_the_query_vector_marker(kb):
    server = build_server(kb, embedder=lambda t: BARE, query_embedder=_qe_spy([]))
    _call(server, "search_memories", {"query": "pgvector"})
    _call(server, "search_graph", {"query": "pgvector", "judge": "none"})
    rows = {r["tool"]: r for r in kb.trace_recent()}
    for tool in ("search_memories", "search_graph"):
        trace = kb.trace_get(rows[tool]["id"])["trace"]
        assert trace["query_vector"] == QUERY_INSTRUCTION_VERSION, tool
    # search_graph keeps its own trace payload alongside the marker
    assert "applied_filters" in kb.trace_get(rows["search_graph"]["id"])["trace"]


def test_bare_vectors_leave_no_marker(kb):
    server = build_server(kb, embedder=lambda t: BARE)
    _call(server, "search_memories", {"query": "pgvector"})
    row = kb.trace_recent()[0]
    assert "query_vector" not in (kb.trace_get(row["id"])["trace"] or {})

    # search_graph's trace dict exists for every call (it carries applied_filters
    # regardless of embedder) -- a bare-only embedder must still leave it unmarked.
    _call(server, "search_graph", {"query": "pgvector", "judge": "none"})
    row = kb.trace_recent()[0]
    trace = kb.trace_get(row["id"])["trace"]
    assert "query_vector" not in trace
    assert "applied_filters" in trace


def test_find_entity_records_embedder_health(kb):
    _call(build_server(kb, embedder=lambda t: None), "find_entity", {"name": "Zeta"})
    assert kb.trace_recent()[0]["embedder_ok"] is False
    _call(build_server(kb, embedder=lambda t: BARE), "find_entity", {"name": "Zeta"})
    assert kb.trace_recent()[0]["embedder_ok"] is True


def test_call_discards_stale_trace_notes_before_the_body_runs(kb, monkeypatch):
    """_traced's _call must clear _TRACE_NOTES before `fn(...)` runs, not only read it
    afterwards via the extractor -- otherwise a note left by an earlier call that noted
    and then raised (skipping the extractor entirely) would leak into a LATER call that
    happens to land on the same pooled worker thread.

    `anyio.to_thread.run_sync` does not guarantee which OS thread runs any given call,
    so this test cannot reliably force two calls onto the same thread. Instead it pins
    the call ORDER within a single call: the discard-read must happen before the tool
    body runs, not just after (in the extractor). A spy on `_take_trace_notes` and a
    probe inside the embedder (standing in for "the body ran") makes that order directly
    observable, independent of threading.
    """
    order = []
    real_take = srv._take_trace_notes

    def spy_take():
        order.append("take")
        return real_take()

    def embedder(name):
        order.append("body")
        return BARE

    monkeypatch.setattr(srv, "_take_trace_notes", spy_take)
    server = build_server(kb, embedder=embedder)
    _call(server, "find_entity", {"name": "Zeta"})

    # One "take" at the top of _call (the discard) before the body runs, and a second
    # from _trace_find_entity's own read of the note the body just left.
    assert order == ["take", "body", "take"]
