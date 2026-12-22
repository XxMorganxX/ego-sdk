"""`kb serve` as a process: the real command, the real daemons and the real MCP listener,
against a database of the test's own.

The host is the invented one of `tests.hosts.write_host`: a directory with a `kb.toml`, a
connector module and an enrichment file that declares no pass, an engine schema of its
own (`kb`), and the database URL in `HOST_DATABASE_URL`. Every process gets an
environment built from nothing and ports the test asked the system for, and is stopped by
`running` whatever the test's outcome.

What is pinned: a daemon that has nothing to do ends the command instead of being
restarted for ever; the listener is the local one whatever public settings the shell
holds, and turns away a request addressed to another host; a start that would loop is
refused before any child exists and before the database is touched; and a record that is
pulled, and one that is pushed, are stored and embedded, after which the command stops
cleanly and leaves nothing behind; the entity and concept daemons start as children
and stay up; and a start with no selection runs all five services together.
"""
import http.client
import json
import signal
import socket
import sys
import time

import anyio
import psycopg
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

import kb_mcp.server
from kb_core.ingest.receiver import signed_headers
from tests.fake_embeddings import fake_embeddings
from tests.hosts import SECRET, write_host
from tests.stub_claude import write_stub_claude
from tests.processes import free_port, running, stop, wait_for_port

KB = [sys.executable, "-m", "ego_os"]

# Where the host's engine keeps its tables, and where the extensions are.
_ON_ENGINE_PATH = "-c search_path=kb,public"


def _refuses(port: int) -> bool:
    """Whether nothing accepts a connection on the loopback `port`."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return False
    except OSError:
        return True


def _schemas(database: str) -> set[str]:
    with psycopg.connect(database) as c:
        return {row[0] for row in c.execute("SELECT nspname FROM pg_catalog.pg_namespace")}


def _until(question, run, what: str, deadline: float = 90):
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


def test_a_daemon_with_nothing_to_do_ends_serve(tmp_path, database):
    """The reanalysis daemon exits 0 when the enrichment file names no pass for it. It is
    not started again, and with no child left the command is over."""
    host = tmp_path / "host"
    env = write_host(host, database, mcp_port=free_port())

    with running([*KB, "serve", "--config", "kb.toml", "--only", "reanalyze"],
                 env=env, cwd=host) as run:
        assert run.proc.wait(timeout=90) == 0, run.output() + run.errors()
        output = run.output()

    assert output.count("no 'recrawl' passes configured") == 1
    assert "[kb-serve] reanalyze finished (exit 0); not restarting" in output
    assert "restarting reanalyze" not in output
    # No listener was selected, so none is announced.
    assert "MCP listener" not in output
    assert "[kb-serve] starting: reanalyze (Ctrl-C stops everything)" in output
    # The migration ran in the schema the config names.
    with psycopg.connect(database) as c:
        assert c.execute("SELECT count(*) FROM kb.schema_migrations "
                         "WHERE version = '0001_init'").fetchone()[0] == 1


def test_the_listener_ignores_public_settings_and_refuses_a_foreign_host(tmp_path, database):
    """Settings of the authenticated listener sit in the environment `kb serve` is started
    in. The listener it starts is still the local one: a client connects with no
    credential, and a request whose Host header names anything but this machine is turned
    away before the protocol sees it."""
    host = tmp_path / "host"
    port = free_port()
    env = write_host(host, database, mcp_port=port, KB_MCP_AUTH="cf-access",
                     KB_MCP_PUBLIC_HOSTNAME="kb.example.com")
    initialize = json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                   "clientInfo": {"name": "host-test", "version": "0"}}}).encode()

    def answered(host_header: str) -> int:
        """The status of an `initialize` request sent with that Host header."""
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            # The content type is required: the listener checks it before the Host header.
            connection.request("POST", "/mcp", body=initialize, headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream", "Host": host_header})
            return connection.getresponse().status
        finally:
            connection.close()

    async def instructions() -> str:
        with anyio.fail_after(60):
            async with streamable_http_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _):
                async with ClientSession(read, write) as client:
                    return (await client.initialize()).instructions

    with running([*KB, "serve", "--config", "kb.toml", "--only", "mcp"],
                 env=env, cwd=host) as run:
        wait_for_port(port, run)
        assert f"[kb-serve] MCP listener: http://127.0.0.1:{port}/mcp" in run.output()

        assert anyio.run(instructions) == kb_mcp.server.SERVER_INSTRUCTIONS

        assert answered("kb.example.com") == 421
        assert answered(f"127.0.0.1:{port}") == 200

        assert stop(run, signal.SIGINT) == 0, run.output() + run.errors()
        assert _refuses(port)


def test_a_refused_start_exits_1_before_any_child_starts(tmp_path, database):
    """Something already listens on the port the config gives the MCP listener. The
    command says so and leaves, having started no child and created nothing in the
    database."""
    host = tmp_path / "host"
    taken = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        env = write_host(host, database, mcp_port=port)

        with running([*KB, "serve", "--config", "kb.toml"], env=env, cwd=host) as run:
            assert run.proc.wait(timeout=30) == 1, run.output() + run.errors()
            output, errors = run.output(), run.errors()
    finally:
        taken.close()

    assert errors.startswith("kb serve:")
    assert "in use" in errors and str(port) in errors
    assert "[kb-serve] starting" not in output
    assert "kb" not in _schemas(database)


def test_serve_pulls_drains_and_embeds_then_stops_cleanly(tmp_path, database):
    """The ingest daemon and the listener together. The pull source's two tickets are
    stored and embedded; an order pushed to the receiver, in the receiver's envelope, is
    stored and embedded too. A receiver that only acknowledged the push would pass a test
    that stopped at the 202, so this one waits for the row."""
    host = tmp_path / "host"
    mcp_port, receiver_port = free_port(), free_port()

    def embedded(source: str) -> int:
        with psycopg.connect(database, options=_ON_ENGINE_PATH) as c:
            return c.execute("SELECT count(*) FROM nodes WHERE source = %s "
                             "AND embedding IS NOT NULL", (source,)).fetchone()[0]

    def other_sessions() -> int:
        with psycopg.connect(database) as c:
            return c.execute(
                "SELECT count(*) FROM pg_stat_activity "
                "WHERE datname = current_database() AND pid <> pg_backend_pid()").fetchone()[0]

    # This host has the LLM passes on and the engine's routing, which sends them to the
    # `claude` command: a signed-in stand-in is first on its PATH, so the start has
    # nothing to warn about. The host's enrichment file has no pass, so it is only ever
    # asked whether it is signed in.
    claude = write_stub_claude(tmp_path / "claude", replies=False)
    with fake_embeddings() as fake:
        env = write_host(host, database, mcp_port=mcp_port, receiver_port=receiver_port,
                         sources=("tickets", "orders"), KB_INFERENCE_URL=fake.url,
                         PATH=f"{claude.directory}:/usr/bin:/bin")
        with running([*KB, "serve", "--config", "kb.toml", "--only", "ingest,mcp"],
                     env=env, cwd=host) as run:
            wait_for_port(mcp_port, run)
            wait_for_port(receiver_port, run)

            _until(lambda: embedded("tickets") == 2, run, "both tickets were embedded")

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

            _until(lambda: embedded("orders") == 1, run, "the pushed order was embedded")

            # The embedder answered the start-up question and the `claude` command said
            # it is signed in, so nothing was warned about.
            assert "kb serve: warning" not in run.errors()
            assert [call["mode"] for call in claude.calls()] == ["auth status"]
            # This host names an enrichment file of its own with no prompt beside it, and
            # leaves the meaning gate on. The ingest daemon read the gate's prompt from
            # the ones shipped with the engine and was never started a second time.
            assert not (host / "prompts").exists()
            assert "KB_INSTANCE_MEANING_GATE" not in env
            assert "[kb-serve] restarting" not in run.output()

            started = time.monotonic()
            assert stop(run) == 0, run.output() + run.errors()
            assert time.monotonic() - started < 20
        assert _refuses(mcp_port) and _refuses(receiver_port)
        # Every child closed its pool: nothing but this test is connected any more.
        end = time.monotonic() + 15
        while other_sessions() and time.monotonic() < end:
            time.sleep(0.25)
        assert other_sessions() == 0

    # Each text went to the embedder as text to embed, on the local server's route.
    assert any(r["path"] == "/embed" for r in fake.requests)


def test_serve_starts_the_entity_and_concept_daemons(tmp_path, database):
    """The two daemons no other test here starts: entity resolution and concept
    consolidation, as children of `kb serve`, beside the listener. The host runs on the
    enrichment passes shipped with the engine, with no model command on the search path
    and no inference server. Both daemons come up (the concept daemon only after it has
    checked the prompts it reads), and neither is restarted or finishes while they wait
    for their first period. Each period is long, so neither pass runs during the test."""
    host = tmp_path / "host"
    mcp_port = free_port()
    env = write_host(host, database, mcp_port=mcp_port, own_enrichment=False,
                     KB_ENTITY_RESOLVE_INTERVAL="3600", KB_CONSOLIDATE_POLL="3600",
                     KB_CONSOLIDATE_INTERVAL="86400")
    assert env["PATH"] == "/usr/bin:/bin"

    def other_sessions() -> int:
        with psycopg.connect(database) as c:
            return c.execute(
                "SELECT count(*) FROM pg_stat_activity "
                "WHERE datname = current_database() AND pid <> pg_backend_pid()").fetchone()[0]

    with running([*KB, "serve", "--config", "kb.toml", "--only", "resolve,consolidate,mcp"],
                 env=env, cwd=host) as run:
        _until(lambda: "[entity-resolved] up" in run.output(), run,
               "the entity daemon came up")
        _until(lambda: "[consolidated] up" in run.output(), run,
               "the concept daemon came up")
        wait_for_port(mcp_port, run)
        assert ("[kb-serve] starting: resolve, consolidate, mcp (Ctrl-C stops everything)"
                in run.output())

        # All three children are the ones first started, and none has left.
        assert "[kb-serve] restarting" not in run.output()
        assert "finished (exit 0)" not in run.output()

        assert stop(run) == 0, run.output() + run.errors()
    assert _refuses(mcp_port)
    # Every child closed its pool: nothing but this test is connected any more.
    end = time.monotonic() + 15
    while other_sessions() and time.monotonic() < end:
        time.sleep(0.25)
    assert other_sessions() == 0


def test_serve_with_no_selection_starts_all_five_services(tmp_path, database):
    """Plain `kb serve`, as the quickstart tells a host to run it: every service is
    started. The host's enrichment file declares no pass, so the reanalysis daemon has
    nothing to do and finishes once, without being restarted; the other four stay up, the
    pulled tickets are stored and embedded, and the command stops cleanly. The entity and
    concept periods are long, and the embedder is a fake, so no model is asked anything."""
    host = tmp_path / "host"
    mcp_port = free_port()

    def embedded() -> int:
        with psycopg.connect(database, options=_ON_ENGINE_PATH) as c:
            return c.execute("SELECT count(*) FROM nodes WHERE source = 'tickets' "
                             "AND embedding IS NOT NULL").fetchone()[0]

    def other_sessions() -> int:
        with psycopg.connect(database) as c:
            return c.execute(
                "SELECT count(*) FROM pg_stat_activity "
                "WHERE datname = current_database() AND pid <> pg_backend_pid()").fetchone()[0]

    # The passes are on and routed to the `claude` command, so a signed-in stand-in is
    # first on the host's PATH. No pass is declared and both periods are long: it is asked
    # whether it is signed in, once, and never for a completion.
    claude = write_stub_claude(tmp_path / "claude", replies=False)
    with fake_embeddings() as fake:
        env = write_host(host, database, mcp_port=mcp_port, sources=("tickets",),
                         KB_INFERENCE_URL=fake.url, KB_ENTITY_RESOLVE_INTERVAL="3600",
                         KB_CONSOLIDATE_POLL="3600", KB_CONSOLIDATE_INTERVAL="86400",
                         PATH=f"{claude.directory}:/usr/bin:/bin")
        with running([*KB, "serve", "--config", "kb.toml"], env=env, cwd=host) as run:
            _until(lambda: "[entity-resolved] up" in run.output(), run,
                   "the entity daemon came up")
            _until(lambda: "[consolidated] up" in run.output(), run,
                   "the concept daemon came up")
            wait_for_port(mcp_port, run)
            _until(lambda: embedded() == 2, run, "both tickets were embedded")
            _until(lambda: "[kb-serve] reanalyze finished (exit 0); not restarting"
                   in run.output(), run, "the reanalysis daemon finished")

            output = run.output()
            assert ("[kb-serve] starting: ingest, reanalyze, resolve, consolidate, mcp "
                    "(Ctrl-C stops everything)") in output
            # Only the daemon with nothing to do has left, and nothing was started twice.
            assert output.count("finished (exit 0)") == 1
            assert "[kb-serve] restarting" not in output
            assert "kb serve: warning" not in run.errors()
            assert [call["mode"] for call in claude.calls()] == ["auth status"]

            assert stop(run) == 0, run.output() + run.errors()
        assert _refuses(mcp_port)
        # Every child closed its pool: nothing but this test is connected any more.
        end = time.monotonic() + 15
        while other_sessions() and time.monotonic() < end:
            time.sleep(0.25)
        assert other_sessions() == 0

    # The fake was asked for vectors and whether it is up, and nothing else: no text was
    # sent to be completed.
    assert {r["path"] for r in fake.requests} == {"/health", "/embed"}


def test_the_first_run_of_the_quickstart_needs_no_model(tmp_path, database):
    """The config the quickstart starts with: no `[files]` table, so the enrichment passes
    shipped with the engine are the ones loaded; a source with `enrich = false`; the
    meaning gate as shipped; no model command on the search path and no inference server.
    The two services stay up, what is pulled is stored, a search by words finds it through
    the listener, and two things are warned about, because this host's `kb.toml` has
    both switches on: the embedder nobody runs, and the `claude` command nobody
    installed."""
    host = tmp_path / "host"
    port = free_port()
    env = write_host(host, database, mcp_port=port, sources=("tickets",), enrich=False,
                     own_enrichment=False)
    assert "[files]" not in (host / "kb.toml").read_text(encoding="utf-8")
    assert not (host / "enrichment.toml").exists()
    assert "KB_INSTANCE_MEANING_GATE" not in env and env["PATH"] == "/usr/bin:/bin"

    def stored() -> list[tuple[str, bool]]:
        with psycopg.connect(database, options=_ON_ENGINE_PATH) as c:
            return c.execute("SELECT title, embedding IS NULL FROM nodes "
                             "WHERE source = 'tickets' ORDER BY title").fetchall()

    async def search() -> dict:
        with anyio.fail_after(120):
            async with streamable_http_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _):
                async with ClientSession(read, write) as client:
                    await client.initialize()
                    found = await client.call_tool("search_memories", {"query": "refund window"})
                    assert not found.isError, found.content
                    return found.structuredContent

    with running([*KB, "serve", "--config", "kb.toml", "--only", "ingest,mcp"],
                 env=env, cwd=host) as run:
        wait_for_port(port, run)
        _until(lambda: len(stored()) == 2, run, "both tickets were stored")

        found = anyio.run(search)
        assert ("tickets", "Refund window") in {(row["source"], row["title"])
                                                for row in found["results"]}
        # Nothing was embedded, so the answer was found by its words.
        assert stored() == [("Card reader", True), ("Refund window", True)]
        assert all(row["similarity"] is None for row in found["results"])

        # Both children are the ones first started.
        assert "[kb-serve] restarting" not in run.output()
        assert "finished (exit 0)" not in run.output()
        warnings = [line for line in run.errors().splitlines()
                    if line.startswith("kb serve: warning")]
        assert len(warnings) == 2, run.errors()
        assert "embed" in warnings[0] and "unreachable" in warnings[0]
        assert ("the claude-cli inference provider is not ready (claude was not found on "
                "PATH)") in warnings[1]

        assert stop(run) == 0, run.output() + run.errors()
    assert _refuses(port)


@pytest.mark.parametrize("flag", ["--only", "--except"])
def test_a_selection_that_names_no_service_exits_2(tmp_path, database, flag):
    """A usage error is reported by the command line before the config is read."""
    host = tmp_path / "host"
    env = write_host(host, database, mcp_port=free_port())
    value = "backend" if flag == "--only" else "ingest,reanalyze,resolve,consolidate,mcp"

    with running([*KB, "serve", "--config", "kb.toml", flag, value], env=env, cwd=host) as run:
        assert run.proc.wait(timeout=30) == 2, run.output() + run.errors()
        errors = run.errors()

    assert "kb serve: error:" in errors
    assert "kb" not in _schemas(database)
