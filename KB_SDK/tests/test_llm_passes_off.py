"""A host that embeds and searches and runs no LLM pass, with `[enrichment] llm_passes = false`.

That is also the host whose `kb.toml` has no `[enrichment]` table at all: left out, the
switch is off, so a host that never said what answers a completion never asks for one.
Both are run here.

The host is the invented support desk of `tests.hosts`. It runs plain `kb serve`, with no
`--only`: with the switch off that is the ingest service and the listener. Its tickets are
pulled, embedded by the loopback fake and found by meaning through the listener.

Three things would show a model being asked, or its inputs being read, and none may
happen:

- every task the routing knows, completion tasks included, is sent to the fake, which
  records each request: the only requests it gets are embeddings (and the health probe);
- `[files] enrichment` names a file that is not TOML, so a daemon that read it would stop;
- the prompt directory beside it holds a meaning-judge prompt that does not resolve, so
  a daemon that read it would stop as well. A child that stops is restarted, and the
  supervisor says so on stdout.
"""
import sys
import time

import anyio
import psycopg
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from kb_core.inference_routing import TASKS
from kb_core.meaning_judge import SYSTEM_FILE as MEANING_PROMPT
from tests.fake_embeddings import fake_embeddings
from tests.hosts import write_host
from tests.processes import free_port, running, stop, wait_for_port


def _embedded(database: str) -> int:
    with psycopg.connect(database, options="-c search_path=kb,public") as c:
        return c.execute("SELECT count(*) FROM nodes WHERE source = 'tickets' "
                         "AND embedding IS NOT NULL").fetchone()[0]


async def _search(port: int, query: str):
    async with streamable_http_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _):
        async with ClientSession(read, write) as client:
            await client.initialize()
            return await client.call_tool("search_memories", {"query": query})


_WRITTEN_OFF = "[enrichment]\nllm_passes = false\n"


@pytest.mark.parametrize("left_out", [False, True], ids=["written-false", "left-out"])
def test_a_host_with_the_llm_passes_off_syncs_embeds_and_searches_without_a_model(
        database, tmp_path, left_out):
    host = tmp_path / "host"
    mcp_port = free_port()
    with fake_embeddings() as fake:
        env = write_host(host, database, mcp_port=mcp_port, sources=("tickets",),
                         extra='inference = "inference.toml"\n\n' + _WRITTEN_OFF,
                         KB_INFERENCE_URL=fake.url)
        config = (host / "kb.toml").read_text(encoding="utf-8")
        assert config.count("[enrichment]") == 1 and config.endswith(_WRITTEN_OFF)
        if left_out:
            # The same host with the table taken out: nothing in its config mentions the
            # switch, and it runs exactly as the one that wrote `false`.
            config = config.removesuffix(_WRITTEN_OFF)
            (host / "kb.toml").write_text(config, encoding="utf-8")
            assert "enrichment]" not in config and "llm_passes" not in config
        # Every task routed to the fake, so a completion call would be a request it records.
        (host / "inference.toml").write_text(
            "".join(f'[task.{name}]\nprovider = "local"\n' for name in TASKS),
            encoding="utf-8")
        # Inputs no daemon of this host may read: either one stops the daemon that does.
        (host / "enrichment.toml").write_text("[[pass]\nthis is not toml\n", encoding="utf-8")
        (host / "prompts").mkdir()
        (host / "prompts" / MEANING_PROMPT).write_text("{{include:absent.examples.md}}\n",
                                                       encoding="utf-8")

        with running([sys.executable, "-m", "ego_os", "serve"], env=env, cwd=host) as run:
            wait_for_port(mcp_port, run)
            end = time.monotonic() + 120
            while _embedded(database) < 2:
                assert run.proc.poll() is None, run.output() + run.errors()
                assert time.monotonic() < end, run.output() + run.errors()
                time.sleep(0.25)
            found = anyio.run(_search, mcp_port, "refund window")
            output = run.output()
            assert stop(run) == 0, output + run.errors()

    assert "[kb-serve] starting: ingest, mcp (Ctrl-C stops everything)" in output
    assert "restarting" not in output, output

    assert not found.isError, found.content
    result = found.structuredContent
    assert result["embedder"] == "ok"
    assert any(row["similarity"] is not None for row in result["results"])
    assert ("tickets", "Refund window") in {(row["source"], row["title"])
                                            for row in result["results"]}

    posted = {request["path"] for request in fake.requests if "method" not in request}
    assert posted == {"/embed"}, posted
    asked = {request["path"] for request in fake.requests if request.get("method") == "GET"}
    assert asked <= {"/health"}, asked
