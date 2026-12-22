"""A developer's own knowledge base, powered by their Claude Code sign-in.

The install is the one `kb init --llm claude-code --embed none` writes on a machine with
no browser: the `claude` command-line tool is first on the service's search path, it is
signed in with a token in `CLAUDE_CODE_OAUTH_TOKEN`, and the shell also holds an API key
and an auth token that belong to something else. From there the host is the invented
support desk of `tests.hosts`: its tickets are pulled, enriched by the passes shipped
with the engine, linked to the entity both name, and found by a search by words.

The `claude` here is the stand-in of `tests.stub_claude`. It answers `auth status` and
`-p` from a table, and it records what every run was handed: the token, by whether it is
the expected one, and the names of the `ANTHROPIC_*` variables it could see. No process
of this test can reach the `claude` installed on the machine: each gets an environment
built from nothing, a home directory inside the test's own, and a search path whose first
directory is the stand-in's.

What the test holds the install to:

- every run of `claude`, by `kb init`, by `kb serve` and by every daemon, had the token
  and neither API-key variable, and none was `--bare`;
- nothing was told to the operator about a provider that is not ready, and no service
  was started a second time;
- the token is in no line any process printed, in no file under the host's directory or
  its home, and in no row of the ingest log, also after a call fails with the token in
  what `claude` printed: the row then says `<secret>` where the token stood.
"""
import json
import subprocess
import sys
import time
import tomllib

import anyio
import psycopg
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from ego_os.init import CLAUDE_CODE_BOUNDARY
from kb_core.inference_routing import COMPLETION, TASKS, load_routing
from tests.hosts import write_connector
from tests.processes import clean_env, free_port, running, stop, wait_for_port
from tests.stub_claude import (
    FAKE_API_KEY,
    FAKE_AUTH_TOKEN,
    FAKE_TOKEN,
    STUB_EMAIL,
    write_stub_claude,
)

_CREDENTIALS = (FAKE_TOKEN, FAKE_API_KEY, FAKE_AUTH_TOKEN)
KB = [sys.executable, "-m", "ego_os"]

# What the host adds by hand to the `kb.toml` that `kb init` wrote, as the quickstart has
# it do: its source, the heartbeat, and the listener.
_ADDED = '''
[[source]]
name = "tickets"
connector = "host_connectors:Tickets"
every = "tick"
enrich = true
[source.options]
project = "orchard"

[ingest]
tick = "1s"

[mcp]
host = "127.0.0.1"
port = {port}
'''

# What the stand-in prints when the test makes it fail: the token it was handed, on both
# streams, in words no quota or sign-in rule matches.
_FAILURE = "the stub failed on purpose and repeats {env:CLAUDE_CODE_OAUTH_TOKEN}\n"


def _state(database: str) -> dict:
    """What the engine holds for the host's tickets: the kind each was given, the titles
    of the tickets linked to an active entity named Orchard Pay, whether that entity has
    its description, and how many vectors are stored anywhere."""
    with psycopg.connect(database, options="-c search_path=kb,public") as c:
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
        vectors = c.execute(
            "SELECT (SELECT count(*) FROM nodes WHERE embedding IS NOT NULL) "
            "     + (SELECT count(*) FROM node_chunks)").fetchone()[0]
    return {"kinds": kinds or [], "linked": linked, "described": described,
            "vectors": vectors}


def _log_rows(database: str) -> list[tuple[str, str]]:
    """Every row of the ingest log, as its event and its detail spelled as text."""
    with psycopg.connect(database, options="-c search_path=kb,public") as c:
        return c.execute("SELECT event, detail::text FROM ingest_log ORDER BY id").fetchall()


def _failures(database: str) -> list[str]:
    """The error of every failed or deferred enrichment of a note an agent wrote."""
    with psycopg.connect(database, options="-c search_path=kb,public") as c:
        return [row[0] for row in c.execute(
            "SELECT detail->>'error' FROM ingest_log WHERE source = 'agent' "
            "AND event IN ('enrichment_failed', 'enrichment_deferred') ORDER BY id")]


async def _call(port: int, tool: str, arguments: dict):
    with anyio.fail_after(120):
        async with streamable_http_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _):
            async with ClientSession(read, write) as client:
                await client.initialize()
                return await client.call_tool(tool, arguments)


def _kb(arguments: list[str], env: dict, cwd) -> subprocess.CompletedProcess:
    return subprocess.run([*KB, *arguments], env=env, cwd=cwd, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=180)


def test_a_knowledge_base_runs_its_llm_passes_on_a_claude_code_token(database, tmp_path):
    stub = write_stub_claude(tmp_path / "claude")
    stub.signed_in(method="oauth_token")
    host, home = tmp_path / "host", tmp_path / "home"
    host.mkdir()
    port = free_port()
    env = clean_env(
        home, PATH=f"{stub.directory}:/usr/bin:/bin", PYTHONPATH=str(host),
        HOST_DATABASE_URL=database, CLAUDE_CODE_OAUTH_TOKEN=FAKE_TOKEN,
        # Keys of something else the developer runs. Either would outrank the token for
        # `claude`; the engine keeps both from it.
        ANTHROPIC_API_KEY=FAKE_API_KEY, ANTHROPIC_AUTH_TOKEN=FAKE_AUTH_TOKEN,
        # The sweep that turns a recurring name into an entity runs every five minutes,
        # and a resolution pass every ten, unless told.
        KB_PROMOTE_PERIOD="1", KB_ENTITY_RESOLVE_INTERVAL="1")
    assert not (home / ".claude").exists()
    printed = []

    # ---- kb init: the config and the routing, with the passes on ----------------------
    made = _kb(["init", "--database-url-env", "HOST_DATABASE_URL", "--llm", "claude-code",
                "--embed", "none"], env, host)
    printed.append(made.stdout + made.stderr)
    assert (made.returncode, made.stderr) == (0, ""), made.stderr
    assert made.stdout.splitlines() == [
        "wrote kb.toml",
        "wrote inference.toml",
        CLAUDE_CODE_BOUNDARY,
        "claude is signed in with a token from the environment (CLAUDE_CODE_OAUTH_TOKEN)",
        f"the LLM passes are on and run through the claude command ({stub.path}), as the "
        "user that runs kb serve",
        "next:", "  kb config check", "  kb serve"]
    config = tomllib.loads((host / "kb.toml").read_text(encoding="utf-8"))
    assert config["enrichment"] == {"llm_passes": True}
    assert config["embedding"] == {"enabled": False}
    routes = load_routing({}, path=str(host / "inference.toml"))
    assert {routes[name].provider for name, spec in TASKS.items()
            if spec.kind == COMPLETION} == {"claude-cli"}

    with (host / "kb.toml").open("a", encoding="utf-8") as config_file:
        config_file.write(_ADDED.format(port=port))
    write_connector(host)
    checked = _kb(["config", "check"], env, host)
    printed.append(checked.stdout + checked.stderr)
    assert checked.returncode == 0, checked.stdout + checked.stderr

    synced = _kb(["sync", "tickets"], env, host)
    printed.append(synced.stdout + synced.stderr)
    assert synced.returncode == 0, synced.stdout + synced.stderr

    # ---- kb serve: every service, the passes through `claude` -------------------------
    with running([*KB, "serve"], env=env, cwd=host) as run:
        wait_for_port(port, run)
        end = time.monotonic() + 240
        while True:
            state = _state(database)
            if (state["kinds"] == ["support ticket"]
                    and state["linked"] == ["Card reader", "Refund window"]
                    and state["described"] == 1):
                break
            assert run.proc.poll() is None, run.output() + run.errors()
            assert time.monotonic() < end, f"{state}\n{run.output()}\n{run.errors()}"
            time.sleep(0.25)
        found = anyio.run(_call, port, "search_memories", {"query": "refund window"})
        enriched_output, enriched_errors = run.output(), run.errors()
        answered = stub.calls()

        # ---- a call that fails with the token in what it printed -----------------------
        stub.fail_print(stdout=_FAILURE, stderr=_FAILURE)
        added = anyio.run(_call, port, "add_memory", {
            "title": "Till firmware",
            "content": "The till firmware is updated from the counter network at night."})
        assert not added.isError, added.content
        end = time.monotonic() + 120
        while not _failures(database):
            assert run.proc.poll() is None, run.output() + run.errors()
            assert time.monotonic() < end, f"{_log_rows(database)}\n{run.output()}"
            time.sleep(0.25)
        failures = _failures(database)

        output, errors = run.output(), run.errors()
        assert stop(run) == 0, output + run.errors()
        printed.append(output + run.errors())

    # ---- kb usage: every call counted, and its tokens unknown --------------------------
    # The routing `kb init` wrote does not ask `claude` for its tokens, so the command
    # line is the plain one and nothing is guessed in the place of a count.
    used = _kb(["usage", "--json"], env, host)
    printed.append(used.stdout + used.stderr)
    assert (used.returncode, used.stderr) == (0, ""), used.stderr
    usage_rows = json.loads(used.stdout)["rows"]
    assert usage_rows and {row["provider"] for row in usage_rows} == {"claude-cli"}
    assert {row["task"] for row in usage_rows} <= set(TASKS), usage_rows
    assert all(row["unknown_calls"] == row["calls"] for row in usage_rows), usage_rows
    assert all(row[kind] == 0 for row in usage_rows for kind in (
        "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"))
    assert 3 <= sum(row["calls"] for row in usage_rows) <= len(stub.calls("-p"))

    # Every service was started, once, and nothing was said about a provider.
    assert ("[kb-serve] starting: ingest, reanalyze, resolve, consolidate, mcp "
            "(Ctrl-C stops everything)") in enriched_output
    assert "restarting" not in enriched_output, enriched_output
    assert "kb serve: warning" not in enriched_errors, enriched_errors
    assert "not ready" not in enriched_errors and "unreachable" not in enriched_errors
    assert "[resolve] [entity-resolved]" in enriched_output
    assert "[consolidate] [consolidated] up" in enriched_output
    # Nor was one started again once calls began to fail.
    assert "restarting" not in output, output

    # The search found the ticket by its words: this install has no embedder.
    assert not found.isError, found.content
    result = found.structuredContent
    assert ("tickets", "Refund window") in {(row["source"], row["title"])
                                            for row in result["results"]}
    assert all(row["similarity"] is None for row in result["results"])
    assert state["vectors"] == 0

    # What `claude` was handed, on every run up to the search: the token, never an
    # `ANTHROPIC_*` variable, never `--bare`. Asked whether it is signed in by `kb init`
    # and by `kb serve`, once each, and for completions by the daemons.
    assert answered and all(call == {"mode": call["mode"], "token": "expected",
                                     "bare": False, "anthropic": []} for call in answered)
    assert [call["mode"] for call in answered].count("auth status") == 2
    assert [call["mode"] for call in answered].count("-p") >= 3
    assert {call["mode"] for call in answered} == {"auth status", "-p"}
    # And on every run after it, the failing ones included.
    assert all((call["token"], call["anthropic"], call["bare"]) == ("expected", [], False)
               for call in stub.calls())
    assert stub.unanswered() == []

    # The failed call is in the ingest log with its reason, and the reason holds
    # `<secret>` where `claude` repeated the token.
    assert failures and all("<secret>" in error for error in failures), failures
    assert any("the stub failed on purpose and repeats <secret>" in error
               for error in failures), failures

    # The sweep: no line printed, no file under the host's directory or its home, and no
    # row of the ingest log holds a credential or the address `claude` reported.
    everything = "\n".join(printed)
    rows = _log_rows(database)
    assert len(rows) >= 4
    swept = 0
    for secret in (*_CREDENTIALS, STUB_EMAIL):
        assert secret not in everything, "a process printed a credential"
        assert not [event for event, detail in rows if secret in detail], (
            "the ingest log holds a credential")
    for root in (host, home):
        for path in root.rglob("*"):
            if path.is_file():
                swept += 1
                content = path.read_bytes().decode("utf-8", errors="replace")
                for secret in (*_CREDENTIALS, STUB_EMAIL):
                    assert secret not in content, f"{path} holds a credential"
    assert swept >= 3
    assert not (home / ".claude").exists()
