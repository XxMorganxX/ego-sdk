"""A host that runs the LLM passes and has no embedder: `[enrichment] llm_passes = true`
with `[embedding] enabled = false`.

That is the install a developer gets from a provider that completes text and embeds
nothing. Nothing of it may depend on an embedding provider: no vector is made for a note,
an entity, a concept or a search query, and no embedding provider is asked anything. The
passes still run, the name two tickets share still becomes an entity, the entity
resolution pass still describes it and looks for merge candidates, and a search still
finds a ticket by its words.

The host is the invented support desk of `tests.hosts`, on the enrichment passes shipped
with the engine. Its completion tasks go to one loopback fake endpoint; `embed` is routed
to the local inference server, as it is in the routing shipped with the engine, and that
server is run twice:

- `recording`: a second fake stands at `KB_INFERENCE_URL` and records every request. It
  must receive none, a health question included.
- `absent`: nothing listens at `KB_INFERENCE_URL`. That is the real install, and nothing
  may fail, warn or be skipped for want of the server.

A second host has a routing file that names a remote embedder whose key variable is not
set, and embedding off. No service of it builds an embedder, so none reads the variable:
`kb serve` starts all five and none of them stops.
"""
import subprocess
import sys
import time

import anyio
import psycopg
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from kb_core.inference_routing import render_routing
from tests.fake_completions import COMPLETIONS, fake_endpoint
from tests.fake_embeddings import fake_embeddings
from tests.hosts import write_host
from tests.processes import free_port, running, stop, wait_for_port

# The one key of this host: plainly not a credential.
_KEY = "fake-llm-key-for-tests-0000"

_EMBEDDING_OFF = ('[files]\ninference = "inference.toml"\n\n'
                  "[embedding]\nenabled = false\n")


def _state(database: str) -> dict:
    """What the engine holds for the host's tickets: how many vectors it stores anywhere
    (notes, their chunks, entities, concepts), the kind each ticket was given, the titles
    of the tickets linked to an active entity named Orchard Pay, and whether that entity
    has its description."""
    with psycopg.connect(database, options="-c search_path=kb,public") as c:
        vectors = c.execute(
            "SELECT (SELECT count(*) FROM nodes WHERE embedding IS NOT NULL) "
            "     + (SELECT count(*) FROM node_chunks) "
            "     + (SELECT count(*) FROM entities WHERE embedding IS NOT NULL) "
            "     + (SELECT count(*) FROM concepts WHERE embedding IS NOT NULL)").fetchone()[0]
        kinds = c.execute(
            "SELECT array_agg(DISTINCT doc_kind) FILTER (WHERE doc_kind IS NOT NULL) "
            "FROM nodes WHERE source = 'tickets'").fetchone()[0]
        linked = [row[0] for row in c.execute(
            "SELECT m.title FROM entity_links l "
            "JOIN nodes m ON m.id = l.memory_id "
            "JOIN nodes e ON e.id = l.entity_id "
            "JOIN entities x ON x.node_id = e.id "
            "WHERE m.source = 'tickets' AND e.title = 'Orchard Pay' AND x.status = 'active' "
            "ORDER BY m.title")]
        described = c.execute(
            "SELECT count(*) FROM nodes e JOIN entities x ON x.node_id = e.id "
            "WHERE e.title = 'Orchard Pay' AND coalesce(x.description, '') <> ''").fetchone()[0]
    return {"vectors": vectors, "kinds": kinds or [], "linked": linked,
            "described": described}


async def _search(port: int, query: str):
    async with streamable_http_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _):
        async with ClientSession(read, write) as client:
            await client.initialize()
            return await client.call_tool("search_memories", {"query": query})


def _resolve_lines(output: str) -> list[str]:
    """The lines the entity resolution daemon wrote, as the supervisor relays them."""
    return [line for line in output.splitlines() if "[entity-resolved]" in line]


@pytest.mark.parametrize("inference_server", ["recording", "absent"])
def test_a_host_with_the_llm_passes_on_and_embedding_off_asks_no_embedder_anything(
        database, tmp_path, inference_server):
    host = tmp_path / "host"
    mcp_port = free_port()
    with fake_endpoint() as fake, fake_embeddings() as local:
        # Where the local inference server would be: the recording fake, or a port that
        # nothing listens on (a fake's own port is free once it is closed).
        with fake_embeddings() as gone:
            closed = gone.url
        inference_url = local.url if inference_server == "recording" else closed
        env = write_host(host, database, mcp_port=mcp_port, sources=("tickets",),
                         own_enrichment=False, extra=_EMBEDDING_OFF,
                         HOST_LLM_API_KEY=_KEY, KB_INFERENCE_URL=inference_url,
                         # The sweep that turns a recurring name into an entity runs every
                         # five minutes, and a resolution pass every ten, unless told.
                         KB_PROMOTE_PERIOD="1", KB_ENTITY_RESOLVE_INTERVAL="1")
        config = (host / "kb.toml").read_text(encoding="utf-8")
        assert "[enrichment]\nllm_passes = true\n" in config
        assert config.count("[embedding]") == 1 and "enabled = false" in config
        # Completions to the endpoint, `embed` to the local server: the embed route the
        # engine ships, which this host never turned into an embedder.
        (host / "inference.toml").write_text(render_routing(
            completion="openai-compatible", embed="local", url=fake.openai_url,
            api_key_env="HOST_LLM_API_KEY", completion_model="example-chat"),
            encoding="utf-8")
        assert env["PATH"] == "/usr/bin:/bin"

        kb = [sys.executable, "-m", "ego_os"]
        synced = subprocess.run([*kb, "sync", "tickets"], env=env, cwd=host,
                                stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                timeout=180)
        assert synced.returncode == 0, synced.stdout + synced.stderr

        with running([*kb, "serve"], env=env, cwd=host) as run:
            wait_for_port(mcp_port, run)
            end = time.monotonic() + 180
            while True:
                state = _state(database)
                passes = [line for line in _resolve_lines(run.output())
                          if "described=" in line and "candidates=" in line]
                # Enriched, promoted and linked; described by a resolution pass; and a
                # whole pass reported after the description was stored.
                if (state["kinds"] == ["support ticket"]
                        and state["linked"] == ["Card reader", "Refund window"]
                        and state["described"] == 1
                        and any("described=0" in line for line in passes[-1:])):
                    break
                skipped = [line for line in _resolve_lines(run.output())
                           if "skipping this pass" in line or "pass failed" in line]
                assert not skipped, "\n".join(skipped) + "\n" + run.errors()
                assert run.proc.poll() is None, run.output() + run.errors()
                assert time.monotonic() < end, f"{state}\n{run.output()}\n{run.errors()}"
                time.sleep(0.25)
            found = anyio.run(_search, mcp_port, "refund window")
            output, errors = run.output(), run.errors()
            assert stop(run) == 0, output + run.errors()
        state = _state(database)

    assert ("[kb-serve] starting: ingest, reanalyze, resolve, consolidate, mcp "
            "(Ctrl-C stops everything)") in output
    # No service stopped and was started again: consolidation included, which has no
    # embedder to build.
    assert "restarting" not in output, output
    resolve = _resolve_lines(output)
    assert any("described=1" in line and "candidates=" in line for line in resolve), resolve
    assert not [line for line in resolve if "skipping this pass" in line
                or "pass failed" in line or "paused" in line], resolve
    # Nothing was said about a provider that does not answer, and no key was printed.
    assert "unreachable" not in errors and "unreachable" not in output, errors
    assert "unavailable" not in output, output
    assert _KEY not in output + errors

    # The search found the ticket by its words: no row was judged by similarity.
    assert not found.isError, found.content
    result = found.structuredContent
    assert ("tickets", "Refund window") in {(row["source"], row["title"])
                                            for row in result["results"]}
    assert all(row["similarity"] is None for row in result["results"])

    # No vector anywhere, and no embedding provider was asked anything: not the endpoint
    # that completes, and not the local server, which got no request of any kind.
    assert state["vectors"] == 0
    assert COMPLETIONS in fake.paths()
    assert "/v1/embeddings" not in fake.paths(), fake.paths()
    assert fake.unanswered == []
    if inference_server == "recording":
        assert local.requests == [], [
            (request.get("method", "POST"), request["path"]) for request in local.requests]


def test_with_embedding_off_a_remote_embedder_s_unset_key_stops_no_service(database, tmp_path):
    """The routing file sends `embed` to an OpenAI-compatible endpoint and names the
    variable its key is read from; the variable is not set, and nothing listens at the
    endpoint. With embedding on that start is refused (a daemon would stop at the first
    embedder it builds). Off, nothing asks for the key: every service starts, stays up,
    and is not started a second time."""
    host = tmp_path / "host"
    mcp_port = free_port()
    with fake_embeddings() as gone:
        closed = gone.openai_url
    env = write_host(host, database, mcp_port=mcp_port, sources=("tickets",), enrich=False,
                     own_enrichment=False, extra=_EMBEDDING_OFF,
                     KB_ENTITY_RESOLVE_INTERVAL="1")
    assert "HOST_EMBED_KEY" not in env
    # The completion tasks stay on the route the engine ships. Nothing this host stores is
    # enrichable, so no completion is ever asked for.
    (host / "inference.toml").write_text(render_routing(
        completion="claude-cli", embed="openai-compatible", url=closed,
        api_key_env="HOST_EMBED_KEY", embed_model="example-embed"), encoding="utf-8")

    up = ("[resolve] [entity-resolved] described=", "[consolidate] [consolidated] up",
          "[ingest] [ingestd] pull tickets")
    with running([sys.executable, "-m", "ego_os", "serve"], env=env, cwd=host) as run:
        wait_for_port(mcp_port, run)
        end = time.monotonic() + 120
        # Each daemon has got past building its clients, and resolution through passes.
        while not (all(line in run.output() for line in up)
                   and len([line for line in _resolve_lines(run.output())
                            if "described=" in line]) >= 2):
            assert run.proc.poll() is None, run.output() + run.errors()
            assert time.monotonic() < end, run.output() + run.errors()
            time.sleep(0.25)
        found = anyio.run(_search, mcp_port, "refund window")
        output, errors = run.output(), run.errors()
        assert stop(run) == 0, output + run.errors()

    assert ("[kb-serve] starting: ingest, reanalyze, resolve, consolidate, mcp "
            "(Ctrl-C stops everything)") in output
    assert "restarting" not in output and "cannot start" not in output, output
    assert "HOST_EMBED_KEY" not in output + errors
    assert "unreachable" not in errors, errors
    assert not found.isError, found.content
    assert ("tickets", "Refund window") in {
        (row["source"], row["title"]) for row in found.structuredContent["results"]}
