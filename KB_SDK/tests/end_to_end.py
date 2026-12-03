"""The whole path a host takes, as one scenario that any `kb` command can be put through.

    run_scenario([sys.executable, "-m", "ego_os"], database=..., work=...)

The host is the invented one of `tests.hosts.write_host`: a support desk with a pull
source of its own (`tickets`) and a push source (`orders`), an engine schema of its own,
an enrichment file with no passes, and its database URL in a variable of its own. It
brings no model: texts are embedded by the loopback fake, which stands where the host's
local inference server would.

The scenario starts `kb serve` for the ingest service and the listener, waits until what
was pulled and what was pushed are both stored and embedded, then attaches an agent the
way a host's agent is attached (`kb mcp --attach`, in the host's directory, with no
database URL in its environment) and searches for both through it.

`kb` is the command as a list, so the same scenario runs against the environment the
suite runs in and against one a wheel was installed into. Every assertion is in here; a
caller only chooses the command, the database and the directory.
"""
import http.client
import json
import time
from pathlib import Path

import anyio
import psycopg
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

import kb_mcp.server
from kb_core.ingest.receiver import signed_headers
from tests.fake_embeddings import fake_embeddings
from tests.hosts import SECRET, write_host
from tests.processes import Running, clean_env, free_port, running, stop, wait_for_port

# Where the host's engine keeps its tables, and where the extensions are.
_ON_ENGINE_PATH = "-c search_path=kb,public"


def _until(question, run: Running, what: str, deadline: float = 120):
    """Ask `question` until it answers something true, and return that. Fails with what
    the process wrote when the time runs out or the process leaves first."""
    end = time.monotonic() + deadline
    while True:
        answer = question()
        if answer:
            return answer
        gone = run.proc.poll() is not None
        if gone or time.monotonic() >= end:
            why = (f"the process exited with status {run.proc.returncode}" if gone
                   else f"{deadline:g}s passed")
            raise AssertionError(f"{why} before {what}\n--- stdout ---\n{run.output()}\n"
                                 f"--- stderr ---\n{run.errors()}")
        time.sleep(0.25)


def _embedded(database: str, source: str) -> int:
    """How many of the source's records are stored with a vector."""
    with psycopg.connect(database, options=_ON_ENGINE_PATH) as c:
        return c.execute("SELECT count(*) FROM nodes WHERE source = %s "
                         "AND embedding IS NOT NULL", (source,)).fetchone()[0]


def _push_order(receiver_port: int) -> None:
    """Post one order to the push receiver, signed, in the receiver's envelope: the
    record's own fields go under `payload`, which is the part the decoder is handed."""
    body = json.dumps({"external_id": "order-1", "payload": {
        "external_id": "order-1", "title": "Order one",
        "content": "Orchard Pay order for a card reader"}}).encode()
    connection = http.client.HTTPConnection("127.0.0.1", receiver_port, timeout=30)
    try:
        connection.request("POST", "/ingest/orders", body=body,
                           headers=signed_headers(SECRET, "/ingest/orders", body))
        assert connection.getresponse().status == 202
    finally:
        connection.close()


def run_scenario(kb: list[str], *, database: str, work: Path) -> None:
    """Serve, pull, push, embed, attach, search, stop: fails on the first step that does
    not hold. `kb` is the command under test, `database` an empty database of the
    caller's own, and `work` a directory this scenario may fill."""
    host = work / "host"
    mcp_port, receiver_port = free_port(), free_port()

    with fake_embeddings() as fake:
        env = write_host(host, database, mcp_port=mcp_port, receiver_port=receiver_port,
                         sources=("tickets", "orders"), KB_INFERENCE_URL=fake.url)
        with running([*kb, "serve", "--config", "kb.toml", "--only", "ingest,mcp"],
                     env=env, cwd=host) as run:
            wait_for_port(mcp_port, run)
            wait_for_port(receiver_port, run)

            _until(lambda: _embedded(database, "tickets") == 2, run,
                   "both tickets were embedded")
            _push_order(receiver_port)
            _until(lambda: _embedded(database, "orders") == 1, run,
                   "the pushed order was embedded")

            seen = anyio.run(_ask_through_attach, kb, host, work / "agent-home", mcp_port)

            # The host's enrichment file has no prompt beside it and the meaning gate is
            # on, so the ingest daemon found the gate's prompt among the engine's own:
            # in a wheel that is the packaged copy. Neither child was started twice.
            assert "[kb-serve] restarting" not in run.output()
            assert stop(run) == 0, run.output() + run.errors()

    assert seen["instructions"] == kb_mcp.server.SERVER_INSTRUCTIONS
    assert seen["tools"] == seen["tools_over_http"]
    assert "search_memories" in seen["tools"]

    refund = seen["refund"]
    assert not refund.isError, refund.content
    found = refund.structuredContent
    # The query was embedded by the embedder the stored vectors came from, so the search
    # had a semantic arm and judged its rows by similarity.
    assert found["embedder"] == "ok"
    assert found["confidence"]["level"] != "keyword"
    assert any(row["similarity"] is not None for row in found["results"])
    assert ("tickets", "Refund window") in {(row["source"], row["title"])
                                            for row in found["results"]}

    order = seen["order"]
    assert not order.isError, order.content
    assert ("orders", "Order one") in {(row["source"], row["title"])
                                       for row in order.structuredContent["results"]}


async def _ask_through_attach(kb: list[str], host: Path, home: Path, mcp_port: int) -> dict:
    """What an agent attached in the host's directory sees, and the tool names a client
    connected straight to the listener sees.

    The attach process is given the config the server was given and nothing else: its
    environment is built from nothing and holds no database URL of any name, because the
    address of the listener is all it takes from the file."""
    env = clean_env(home)
    assert not [name for name in env if "DATABASE" in name]
    agent = StdioServerParameters(
        command=kb[0], args=[*kb[1:], "mcp", "--attach", "--config", "kb.toml"],
        env=env, cwd=str(host))
    seen: dict = {}
    with anyio.fail_after(180):
        async with stdio_client(agent) as (read, write):
            async with ClientSession(read, write) as client:
                seen["instructions"] = (await client.initialize()).instructions
                seen["tools"] = sorted(tool.name for tool in (await client.list_tools()).tools)
                seen["refund"] = await client.call_tool(
                    "search_memories", {"query": "refund window"})
                seen["order"] = await client.call_tool(
                    "search_memories", {"query": "card reader order"})
        async with streamable_http_client(f"http://127.0.0.1:{mcp_port}/mcp") as (read, write, _):
            async with ClientSession(read, write) as client:
                await client.initialize()
                seen["tools_over_http"] = sorted(
                    tool.name for tool in (await client.list_tools()).tools)
    return seen
