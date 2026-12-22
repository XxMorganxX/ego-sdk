"""The end-to-end scenario, run with the `kb` command of the environment the suite runs
in. What the scenario does and asserts is in `tests.end_to_end`.

A second scenario is the host whose LLM passes are on and are served, with its embedder,
by one OpenAI-compatible endpoint and one key: no `claude` command-line tool, no local
inference server."""
import json
import subprocess
import sys
import time

import anyio
import psycopg
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from kb_core.defaults import shipped
from kb_core.inference_routing import TASKS, render_routing
from kb_core.reply import parse_reply
from tests import canned_replies
from tests.end_to_end import run_scenario
from tests.fake_completions import COMPLETIONS, fake_endpoint
from tests.hosts import write_host
from tests.processes import free_port, running, stop, wait_for_port

# The one key of the host below: plainly not a credential, and read from a variable of
# the host's own.
_KEY = "fake-llm-key-for-tests-0000"


def test_serve_and_attach_end_to_end(database, tmp_path):
    """A host's directory, `kb serve` in it, a record pulled and a record pushed, and an
    agent attached with `kb mcp --attach` that finds both by search."""
    run_scenario([sys.executable, "-m", "ego_os"], database=database, work=tmp_path)


def test_the_canned_replies_cover_every_shipped_pass_and_conform_to_their_schemas():
    """The fake endpoint answers by schema, so the table is held to the engine: every
    schema file the shipped enrichment passes name has a reply, each reply is one the
    engine's own reply parser accepts for its schema, and a system prompt built the way a
    client builds it is answered with that reply."""
    from kb_core.ingest.claude_cli_client import system_with_schema
    from kb_core.ingest.llm import load_passes

    enrichment = shipped("schemas/entities.json").parent.parent / "enrichment.toml"
    asked = [p.schema for p in load_passes({"KB_ENRICHMENT_CONFIG": str(enrichment)})
             if p.schema is not None]
    by_file = [json.loads(shipped(f"schemas/{name}").read_text(encoding="utf-8"))
               for name in canned_replies.PASS_REPLIES]
    assert asked and all(schema in by_file for schema in asked)
    assert all(schema in asked for schema in by_file)

    table = canned_replies.replies()
    assert len(table) > len(by_file)                   # and the judges' schemas, from code
    for schema, reply in table:
        assert parse_reply(json.dumps(reply), schema) == reply
        system = system_with_schema("You are a pass.", schema)
        assert canned_replies.schema_of(system) == schema
        assert json.loads(canned_replies.reply_for(system)) == reply
    assert canned_replies.reply_for("You are a pass.") == "ok"
    assert canned_replies.reply_for(
        system_with_schema("You are a pass.", {"type": "object", "required": ["nope"]})) is None


def _enriched(database: str) -> dict:
    """What the engine holds for the host's tickets: how many are embedded, the kind each
    was given, and the titles of the tickets linked to an entity named Orchard Pay."""
    with psycopg.connect(database, options="-c search_path=kb,public") as c:
        embedded, kinds = c.execute(
            "SELECT count(*) FILTER (WHERE embedding IS NOT NULL), "
            "       array_agg(DISTINCT doc_kind) FILTER (WHERE doc_kind IS NOT NULL) "
            "FROM nodes WHERE source = 'tickets'").fetchone()
        linked = [row[0] for row in c.execute(
            "SELECT m.title FROM entity_links l "
            "JOIN nodes m ON m.id = l.memory_id "
            "JOIN nodes e ON e.id = l.entity_id "
            "JOIN entities x ON x.node_id = e.id "
            "WHERE m.source = 'tickets' AND e.title = 'Orchard Pay' AND x.status = 'active' "
            "ORDER BY m.title")]
    return {"embedded": embedded, "kinds": kinds or [], "linked": linked}


async def _search(port: int, query: str):
    async with streamable_http_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _):
        async with ClientSession(read, write) as client:
            await client.initialize()
            return await client.call_tool("search_memories", {"query": query})


def test_a_host_enriches_and_embeds_through_one_endpoint_with_one_key(database, tmp_path):
    """The LLM passes of a host that has no `claude` and no local model.

    Its `kb.toml` turns the passes on and names a routing file written by the engine's
    own renderer: every completion task and the embedder go to one
    `[provider.openai-compatible]` block, whose key is read from one variable. It runs on
    the enrichment passes shipped with the engine. `kb serve`, with every service, pulls
    the tickets, enriches them through the endpoint (each gets a kind, and the name both
    mention becomes an entity linked to them) and embeds them there, and a search finds
    one by meaning. The endpoint is a loopback fake: it saw that one key on every request
    and no route but its three, and nothing told the operator a provider was unreachable.
    """
    host = tmp_path / "host"
    mcp_port = free_port()
    # What the endpoint says each reply used: 50 tokens a completion, 7 an embedding.
    with fake_endpoint(chat_usage={"prompt_tokens": 40, "completion_tokens": 10,
                                   "total_tokens": 50},
                       usage={"prompt_tokens": 7, "total_tokens": 7}) as fake:
        env = write_host(host, database, mcp_port=mcp_port, sources=("tickets",),
                         own_enrichment=False,
                         extra='[files]\ninference = "inference.toml"\n',
                         HOST_LLM_API_KEY=_KEY,
                         # The promotion sweep that turns a recurring name into an
                         # entity runs every five minutes unless told otherwise.
                         KB_PROMOTE_PERIOD="1")
        assert "[enrichment]\nllm_passes = true\n" in (host / "kb.toml").read_text()
        (host / "inference.toml").write_text(render_routing(
            completion="openai-compatible", embed="openai-compatible",
            url=fake.openai_url, api_key_env="HOST_LLM_API_KEY",
            completion_model="example-chat", embed_model="example-embed"), encoding="utf-8")
        # Nothing of this host's can run a `claude`: its search path is the system's own.
        assert env["PATH"] == "/usr/bin:/bin"
        assert not [name for name in env if "CLAUDE" in name or "ANTHROPIC" in name]

        with running([sys.executable, "-m", "ego_os", "serve"], env=env, cwd=host) as run:
            wait_for_port(mcp_port, run)
            end = time.monotonic() + 180
            while True:
                state = _enriched(database)
                if (state["embedded"] == 2 and state["kinds"] == ["support ticket"]
                        and state["linked"] == ["Card reader", "Refund window"]):
                    break
                assert run.proc.poll() is None, run.output() + run.errors()
                assert time.monotonic() < end, f"{state}\n{run.output()}\n{run.errors()}"
                time.sleep(0.25)
            found = anyio.run(_search, mcp_port, "refund window")
            output, errors = run.output(), run.errors()
            assert stop(run) == 0, output + run.errors()
        used = subprocess.run([sys.executable, "-m", "ego_os", "usage", "--json"], env=env,
                              cwd=host, capture_output=True, text=True, timeout=120)

    assert ("[kb-serve] starting: ingest, reanalyze, resolve, consolidate, mcp "
            "(Ctrl-C stops everything)") in output
    assert "restarting" not in output, output
    # Nothing was said about a provider that does not answer, and no key was printed.
    assert "unreachable" not in errors and "unreachable" not in output, errors
    assert _KEY not in output + errors

    assert not found.isError, found.content
    result = found.structuredContent
    assert result["embedder"] == "ok"
    assert any(row["similarity"] is not None for row in result["results"])
    assert ("tickets", "Refund window") in {(row["source"], row["title"])
                                            for row in result["results"]}

    # One endpoint, one key: every request carried it, completions and embeddings alike,
    # and no shape was asked for that the table had no reply to.
    assert fake.authorizations() == {f"Bearer {_KEY}"}
    assert {COMPLETIONS, "/v1/embeddings"} <= fake.paths() <= {
        COMPLETIONS, "/v1/embeddings", "/v1/models"}
    assert fake.unanswered == []
    asked = fake.completions()
    assert {body["model"] for body in asked} == {"example-chat"}
    assert all(set(body) == {"model", "messages"} for body in asked)
    assert all([m["role"] for m in body["messages"]] == ["system", "user"] for body in asked)
    # The tickets' own text went to the endpoint in a pass's user prompt.
    assert any("thirty days after a sale" in body["messages"][1]["content"] for body in asked)
    assert len(TASKS) == 11                       # the routing named every one of them

    # `kb usage`: every reply the endpoint sent was counted with the tokens it reported,
    # under the routing task that asked, by whichever service made the call.
    assert (used.returncode, used.stderr) == (0, ""), used.stderr
    report = json.loads(used.stdout)
    rows = report["rows"]
    assert {row["provider"] for row in rows} == {"openai-compatible"}
    assert {row["task"] for row in rows} <= set(TASKS), rows
    assert {"embed", "extract_entities", "doc_kind"} <= {row["task"] for row in rows}
    for row in rows:
        embed = row["task"] == "embed"
        assert row["model"] == ("example-embed" if embed else "example-chat")
        assert row["unknown_calls"] == 0, row
        assert (row["input_tokens"], row["output_tokens"]) == (
            (7 if embed else 40) * row["calls"], (0 if embed else 10) * row["calls"]), row
        assert (row["cache_read_tokens"], row["cache_write_tokens"]) == (0, 0)
    completions = sum(row["calls"] for row in rows if row["task"] != "embed")
    embeddings = sum(row["calls"] for row in rows if row["task"] == "embed")
    # Never more calls than the endpoint answered. A reply that arrived while the
    # services were being stopped may not have been recorded, so a few fewer is allowed.
    embedded = len([r for r in fake.requests if r["path"] == "/v1/embeddings"])
    assert len(asked) - 3 <= completions <= len(asked), (completions, len(asked))
    assert embedded - 3 <= embeddings <= embedded, (embeddings, embedded)
    assert completions >= 4 and embeddings >= 2
    # Nothing is capped: the routing sets no ceiling, and nothing was paused.
    (provider,) = report["providers"]
    assert (provider["daily_tokens"], provider["paused_until"]) == (None, None)
    assert provider["tokens_today"] == 50 * completions + 7 * embeddings
