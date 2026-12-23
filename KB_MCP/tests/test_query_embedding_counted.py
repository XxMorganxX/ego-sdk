"""The MCP server's query embedding is counted, traced and started exactly as it always was.

The query-vector recipe (`make_query_embedders`) and the factory call that builds the
server's embedder are shared code that may live outside this package. What an operator
relies on does not move with it, and is pinned here through `embedders_from_env`, the
server's own entry to that code:

- one query embedding is one `llm_usage` row under the task `embed`, in the database the
  embedder was built for, and one point of `kb.llm.calls` when telemetry is on;
- with embedding off nothing is built and `KB_EMBED_TIMEOUT` is not read, and what the
  start-up writes on each stream stays what it is today: with embedding on, the retired
  routing variable's one warning goes to stderr (stdout is the protocol stream under the
  stdio transport); with embedding off no embedder or router is built, so no such
  warning is written at all, on either stream.

The endpoint is the fake in `tests/fake_embeddings.py`. Every model name and key is
invented; `KB_INFERENCE_URL` names a port this test holds and nothing serves.
"""
from __future__ import annotations

import socket
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

from kb_core import telemetry
from kb_mcp.server import QueryVectors, embedders_from_env
from tests.fake_embeddings import fake_embeddings, remote_routing

RETIRED_WARNING = ("WARNING: KB_INFERENCE_PROVIDER is set but no longer read; "
                   "routing lives in inference.toml")


@contextmanager
def _dead_inference_port() -> Iterator[str]:
    """An address on 127.0.0.1 whose port this test holds bound and never serves, so no
    inference server (and no other socket) can answer there while the test runs."""
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        holder.bind(("127.0.0.1", 0))
        yield f"http://127.0.0.1:{holder.getsockname()[1]}"
    finally:
        holder.close()


@pytest.fixture(autouse=True)
def _telemetry_off():
    telemetry.disable()
    yield
    telemetry.disable()


def _remote_env(tmp_path, server, dead_url: str, **extra: str) -> dict:
    return {"KB_INFERENCE_ROUTING": remote_routing(tmp_path, server.openai_url),
            "KB_EMBED_API_KEY": "not-a-real-key",
            "KB_ENRICHMENT_CONFIG": str(tmp_path / "absent.toml"),
            "KB_INFERENCE_URL": dead_url,
            **extra}


def _usage_rows(pool) -> list:
    with pool.connection() as conn:
        return conn.execute(
            "SELECT task, model, calls, unknown_calls, input_tokens FROM llm_usage "
            "ORDER BY task, model").fetchall()


def test_a_query_embedding_is_counted_for_the_database_it_serves(kb, pool, tmp_path):
    with pool.connection() as conn:
        conn.execute("TRUNCATE llm_usage")
    reader = InMemoryMetricReader()
    telemetry.enable(meter_provider=MeterProvider(metric_readers=[reader]))
    with (_dead_inference_port() as dead,
          fake_embeddings(usage={"prompt_tokens": 7, "total_tokens": 7}) as server):
        embedder, query_embedder = embedders_from_env(_remote_env(tmp_path, server, dead), kb)
        vectors = query_embedder("tide tables for the north quay", False)
    assert isinstance(vectors, QueryVectors) and vectors.retrieval
    assert len(server.requests) == 1                       # one embed call, one batch
    rows = _usage_rows(pool)
    assert [(r["task"], r["model"], r["calls"], r["unknown_calls"], r["input_tokens"])
            for r in rows] == [("embed", "example-embed", 1, 0, 7)]

    data = reader.get_metrics_data()
    points = [(m.name, dict(p.attributes), p.value)
              for r in data.resource_metrics for s in r.scope_metrics
              for m in s.metrics for p in m.data.data_points
              if m.name == telemetry.METRIC_LLM_CALLS]
    assert len(points) == 1
    name, attributes, value = points[0]
    assert value == 1
    assert attributes[telemetry.ATTR_TASK] == "embed"
    assert attributes[telemetry.ATTR_USAGE] == "reported"


def test_embedding_off_keeps_todays_stream_and_skips_the_timeout_parse(
        tmp_path, entry_point_logging, capsys):
    """Recorded before the recipe moved and held after it. Embedding off: no embedder, the
    timeout variable is never parsed (`bogus` raises nothing), the routing file is still
    read, and nothing is written on either stream -- the retired-variable warning comes
    from building a router, and none is built. Embedding on, the same environment parses
    the timeout (so `bogus` is refused), and with a valid timeout the warning is written
    once, on stderr, never on stdout. Which stream an off-branch line ought to use is an
    open question; this pins what happens, and decides nothing."""
    with _dead_inference_port() as dead, fake_embeddings() as server:
        env = _remote_env(tmp_path, server, dead, KB_EMBED_TIMEOUT="bogus",
                          KB_INFERENCE_PROVIDER="local")

        assert embedders_from_env({**env, "KB_EMBED_ENABLED": "0"}, kb=None) == (None, None)
        off = capsys.readouterr()
        assert (off.out, off.err) == ("", "")

        with pytest.raises(ValueError):
            embedders_from_env({**env, "KB_EMBED_ENABLED": "1"}, kb=None)
        capsys.readouterr()

        built = embedders_from_env({**env, "KB_EMBED_ENABLED": "1", "KB_EMBED_TIMEOUT": "5"},
                                   kb=None)
        on = capsys.readouterr()
        assert built != (None, None)
        assert on.out == ""
        assert on.err.splitlines() == [RETIRED_WARNING]
    assert server.requests == []
