"""The `kb` command: `config check`, `config show`, `sync` and the stdio `mcp` server.

Each subcommand hands over to a command that already existed, so what is pinned here is
the handing over: that the answer is the older command's own, which config file is read
(the one named, else the one `KB_CONFIG` names, else `./kb.toml`), which database is
opened (the one `[database] url` points at, by `kb sync` and by `kb mcp` alike), that a
refusal is reported under the name the operator typed with the usage of the command the
operator typed, and that the stdio server stays a stdio server whatever the config says
about a listener.

The host is the invented one of `tests.hosts`: a `kb.toml` whose database URL is read
from `HOST_DATABASE_URL`, and one pull source, `tickets`."""
import json
import os
import subprocess
import sys
from pathlib import Path

import anyio
import psycopg
import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

import kb_core.cli
import kb_core.config.cli as core_config
import kb_mcp.server
from ego_os.cli import main
from tests.hosts import write_config
from tests.processes import clean_env

# A DSN nothing answers on: a test that hands it over shows the command refused before
# it opened the database.
ABSENT = "postgresql://kb:kb@127.0.0.1:1/kb_sdk_test_absent"

# A `kb.toml` no command can run with. A test that leaves `KB_CONFIG` pointing at it
# shows the command read the file it was given instead.
_INVALID_CONFIG = "[database]\nnope = 1\n"


@pytest.fixture
def config(tmp_path, monkeypatch) -> str:
    """The path of the host's `kb.toml`, with its connector importable in this process."""
    path = write_config(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    return str(path)


# ---- config -----------------------------------------------------------------------------

def test_config_check_and_show_match_the_core_command(config, tmp_path, capsys):
    path = config
    assert main(["config", "check", path]) == 0
    ours = capsys.readouterr()
    assert core_config.main(["check", path]) == 0
    theirs = capsys.readouterr()
    assert ours.out == theirs.out == f"ok: {Path(path).resolve()}\n"

    broken = tmp_path / "broken.toml"
    broken.write_text("[database]\nnope = 1\n")
    assert main(["config", "check", str(broken)]) == 1
    ours = capsys.readouterr()
    assert core_config.main(["check", str(broken)]) == 1
    theirs = capsys.readouterr()
    assert ours.err == theirs.err and "database.nope" in ours.err
    assert ours.out == theirs.out == ""

    assert main(["config", "show", path, "--json"]) == 0
    ours = capsys.readouterr()
    assert core_config.main(["show", path, "--json"]) == 0
    theirs = capsys.readouterr()
    assert ours.out == theirs.out
    assert json.loads(ours.out)["path"] == str(Path(path).resolve())


def test_the_kb_command_reads_kb_toml_from_the_working_directory(config, tmp_path, monkeypatch,
                                                                 capsys):
    """Only the `kb` command looks in the working directory. The older command, run in
    the same place, still reads nothing it was not pointed at, and neither does `kb` in a
    tenant process, which never reads the owner's file."""
    monkeypatch.chdir(tmp_path)
    assert main(["config", "show", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["path"] == str(Path(config).resolve())

    assert core_config.main(["show", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["path"] is None

    monkeypatch.setenv("KB_TENANT", "alice")
    assert main(["config", "show", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["path"] is None
    monkeypatch.delenv("KB_TENANT")

    assert main(["config", "check", "--config", "kb.toml"]) == 0
    assert capsys.readouterr().out == f"ok: {Path(config).resolve()}\n"


def test_kb_config_show_forwards_the_prompt_flags(config, tmp_path, monkeypatch):
    """The two prompt flags reach the engine's own command as they were typed. Whether
    they may be combined is that command's to say, so `kb` forwards them unchecked."""
    calls: list[tuple[list[str], str]] = []

    def recorder(argv, *, prog):
        calls.append((argv, prog))
        return 0

    monkeypatch.setattr(core_config, "main", recorder)
    monkeypatch.delenv("KB_CONFIG", raising=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    assert main(["config", "show", "--prompts"]) == 0
    assert main(["config", "show", "--prompt", "concept_judge"]) == 0
    assert calls == [(["show", "--prompts"], "kb config"),
                     (["show", "--prompt", "concept_judge"], "kb config")]

    calls.clear()
    assert main(["config", "show", config, "--json", "--prompts",
                 "--prompt", "concept_judge"]) == 0
    assert calls == [(["show", config, "--json", "--prompts", "--prompt", "concept_judge"],
                      "kb config")]


def test_a_path_given_twice_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["config", "check", "a.toml", "--config", "b.toml"])
    assert stop.value.code == 2
    assert "kb config check: error:" in capsys.readouterr().err


# ---- sync -------------------------------------------------------------------------------

def test_sync_runs_one_pull_and_prints_the_summary(config, database, isolated_environ, capsys):
    """The config names the host's own variable for the database URL, and the engine's
    variable is not set: the command resolves the URL the config points at."""
    isolated_environ["HOST_DATABASE_URL"] = database
    assert "KB_DATABASE_URL" not in isolated_environ

    def stored() -> int:
        with psycopg.connect(database) as c:
            return c.execute("SELECT count(*) FROM nodes WHERE source = 'tickets'").fetchone()[0]

    # A dry run counts what the source yields and writes none of it.
    assert main(["sync", "tickets", "--config", config, "--dry-run"]) == 0
    assert capsys.readouterr().out == "[tickets] upserted=2 deleted=0 errors=0 (dry-run)\n"
    assert stored() == 0

    assert main(["sync", "tickets", "--config", config]) == 0
    assert capsys.readouterr().out == "[tickets] upserted=2 deleted=0 errors=0\n"
    assert stored() == 2


def test_sync_refusals_are_usage_errors(config, isolated_environ, capsys):
    isolated_environ["HOST_DATABASE_URL"] = ABSENT
    with pytest.raises(SystemExit) as stop:
        main(["sync", "nope", "--config", config])
    assert stop.value.code == 2
    delegated = capsys.readouterr().err
    assert "kb sync: error: source not configured: 'nope'" in delegated

    # The variable the config points at is the one named, not the one the older command
    # would ask for.
    del isolated_environ["HOST_DATABASE_URL"]
    assert "KB_DATABASE_URL" not in isolated_environ
    with pytest.raises(SystemExit) as stop:
        main(["sync", "tickets", "--config", config])
    err = capsys.readouterr().err
    assert stop.value.code == 2
    assert "kb sync: error:" in err and "HOST_DATABASE_URL" in err

    # A refusal the older command makes is printed under the usage of the command that
    # was typed, like one made here. The older command's own usage lists options
    # (`--source`, `--vault`, `--database-url`) that `kb sync` does not take.
    def usage(text: str) -> str:
        return text.partition("kb sync: error:")[0]

    assert usage(delegated) == usage(err)
    assert " ".join(usage(delegated).split()) == (
        "usage: kb sync [-h] [--config PATH] [--no-prune] [--dry-run] SOURCE")


def test_sync_answers_an_unknown_source_with_the_configured_ones(config, isolated_environ,
                                                                 capsys):
    """The operator who mistypes a source is told which names the config declares, the
    push source too, without opening the file. Nothing answers at the database URL, so
    the refusal was made before the database was opened."""
    path = Path(config)
    path.write_text(path.read_text() + '\n[[source]]\nname = "orders"\n'
                    'connector = "kb_core.connectors:RecordDecoder"\n')
    isolated_environ["HOST_DATABASE_URL"] = ABSENT

    with pytest.raises(SystemExit) as stop:
        main(["sync", "nope", "--config", config])

    assert stop.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        "kb sync: error: source not configured: 'nope' (configured sources: tickets, orders)")


def test_sync_reports_a_database_the_engine_refuses_as_serve_does(config, database,
                                                                 isolated_environ, capsys):
    """A database the engine must not install itself in is a state of the database, not a
    mistake on the command line and not a fault in the program: the refusal is printed
    once, under the command's name, with its fix, and the status is 1. `kb serve` answers
    the same database the same way. Nothing is created on the way to the refusal.

    The database is one a host application already uses, and the role is one that owns
    the host's table, which is the case the engine refuses for a schema of its own."""
    path = Path(config)
    path.write_text(path.read_text().replace('schema = "public"', 'schema = "kb"'))
    with psycopg.connect(database, autocommit=True) as c:
        c.execute("CREATE TABLE public.orchard_customers (id integer PRIMARY KEY)")
    isolated_environ["HOST_DATABASE_URL"] = database

    assert main(["sync", "tickets", "--config", config]) == 1

    said = capsys.readouterr()
    assert said.out == ""
    assert said.err.startswith('kb sync: The search path of an engine in schema "kb"')
    assert "public.orchard_customers" in said.err
    # The fix follows the problem, and the database URL is in neither.
    assert "Connect as a dedicated role" in said.err
    assert database not in said.err and "Traceback" not in said.err
    with psycopg.connect(database) as c:
        assert c.execute("SELECT to_regnamespace('kb')").fetchone()[0] is None


def test_sync_reads_kb_toml_from_the_working_directory(config, tmp_path, database,
                                                       isolated_environ, monkeypatch, capsys):
    """No `--config` and no `KB_CONFIG`: the file in the working directory is the one
    synced with, and it is written to `KB_CONFIG` as its resolved path, because the
    command this one hands over to reads a config only from there."""
    isolated_environ["HOST_DATABASE_URL"] = database
    assert "KB_CONFIG" not in isolated_environ
    monkeypatch.chdir(tmp_path)

    assert main(["sync", "tickets", "--dry-run"]) == 0

    assert capsys.readouterr().out == "[tickets] upserted=2 deleted=0 errors=0 (dry-run)\n"
    assert isolated_environ["KB_CONFIG"] == str(Path(config).resolve())


def test_sync_runs_with_the_named_config_whatever_kb_config_names(config, tmp_path, database,
                                                                 isolated_environ, capsys):
    """`--config` outranks `KB_CONFIG`, and replaces it for the command handed over to:
    left as it was, that command would read the other file."""
    elsewhere = tmp_path / "elsewhere.toml"
    elsewhere.write_text(_INVALID_CONFIG)
    isolated_environ["KB_CONFIG"] = str(elsewhere)
    isolated_environ["HOST_DATABASE_URL"] = database

    assert main(["sync", "tickets", "--config", config, "--dry-run"]) == 0

    assert capsys.readouterr().out == "[tickets] upserted=2 deleted=0 errors=0 (dry-run)\n"
    assert isolated_environ["KB_CONFIG"] == str(Path(config).resolve())


def test_no_prune_keeps_what_the_source_no_longer_yields(config, database, isolated_environ,
                                                         capsys):
    """The source is synced, then yields two other tickets. With `--no-prune` the first
    two stay; without it the source's own setting applies and they go."""
    isolated_environ["HOST_DATABASE_URL"] = database
    assert main(["sync", "tickets", "--config", config]) == 0
    assert capsys.readouterr().out == "[tickets] upserted=2 deleted=0 errors=0\n"

    path = Path(config)
    path.write_text(path.read_text().replace('project = "orchard"', 'project = "plum"'))

    assert main(["sync", "tickets", "--config", config, "--no-prune"]) == 0
    assert capsys.readouterr().out == "[tickets] upserted=2 deleted=0 errors=0\n"

    assert main(["sync", "tickets", "--config", config]) == 0
    assert capsys.readouterr().out == "[tickets] upserted=2 deleted=2 errors=0\n"


def test_the_engines_own_variable_outranks_the_one_the_config_names(config, database,
                                                                   isolated_environ, capsys):
    """`KB_DATABASE_URL` present in the environment is the database, whatever variable the
    config names: the rule every engine process follows."""
    isolated_environ["KB_DATABASE_URL"] = database
    isolated_environ["HOST_DATABASE_URL"] = ABSENT

    assert main(["sync", "tickets", "--config", config]) == 0

    assert capsys.readouterr().out == "[tickets] upserted=2 deleted=0 errors=0\n"
    with psycopg.connect(database) as c:
        assert c.execute("SELECT count(*) FROM nodes WHERE source = 'tickets'").fetchone()[0] == 2


def test_sync_hands_the_older_command_only_what_it_lacks(config, isolated_environ, monkeypatch):
    """What the older command is called with. The database URL is an argument only when
    the engine's own variable is absent; when it is present that command reads it itself,
    and it is the same URL."""
    calls = []

    def older(argv, **keywords):
        calls.append((list(argv), keywords.get("prog"), os.environ.get("KB_CONFIG")))
        return 0

    monkeypatch.setattr(kb_core.cli, "main", older)
    resolved = str(Path(config).resolve())

    isolated_environ["HOST_DATABASE_URL"] = ABSENT
    assert main(["sync", "tickets", "--config", config, "--no-prune", "--dry-run"]) == 0
    assert calls.pop() == (
        ["--source", "tickets", "--no-prune", "--dry-run", f"--database-url={ABSENT}"],
        "kb sync", resolved)

    isolated_environ["KB_DATABASE_URL"] = "postgresql://kb:kb@127.0.0.1:1/kb_sdk_test_other"
    assert main(["sync", "tickets", "--config", config]) == 0
    assert calls.pop() == (["--source", "tickets"], "kb sync", resolved)


# ---- mcp --------------------------------------------------------------------------------

def test_kb_mcp_runs_the_stdio_server_with_the_named_config(config, isolated_environ,
                                                            monkeypatch):
    """A config or a shell that asks for the HTTP listener must not turn the process a
    client spawned into a second listener. Nor does a `KB_CONFIG` left in the shell
    replace the file that was named."""
    elsewhere = Path(config).with_name("elsewhere.toml")
    elsewhere.write_text(_INVALID_CONFIG)
    isolated_environ["KB_CONFIG"] = str(elsewhere)
    isolated_environ["KB_MCP_TRANSPORT"] = "http"
    isolated_environ["HOST_DATABASE_URL"] = ABSENT
    seen = []
    monkeypatch.setattr(kb_mcp.server, "main", lambda: seen.append(
        (os.environ.get("KB_CONFIG"), os.environ.get("KB_MCP_TRANSPORT"))))

    assert main(["mcp", "--config", config]) == 0

    assert seen == [(str(Path(config).resolve()), "stdio")]


def test_kb_mcp_reads_kb_toml_from_the_working_directory(config, tmp_path, isolated_environ,
                                                         monkeypatch):
    isolated_environ["HOST_DATABASE_URL"] = ABSENT
    assert "KB_CONFIG" not in isolated_environ
    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(kb_mcp.server, "main",
                        lambda: seen.append(os.environ.get("KB_CONFIG")))

    assert main(["mcp"]) == 0

    assert seen == [str(Path(config).resolve())]


def test_kb_mcp_hands_the_server_the_database_url_the_config_names(config, isolated_environ,
                                                                   monkeypatch, capsys):
    """The server takes its database from the engine's own variable and, without it, from
    an address it builds itself, never from `[database] url`. So the URL the config points
    at is handed over in that variable; a URL already there is left alone; and with no URL
    to be had the command refuses, naming the variable the config reads, before the server
    is started."""
    seen = []
    monkeypatch.setattr(kb_mcp.server, "main",
                        lambda: seen.append(os.environ.get("KB_DATABASE_URL")))

    isolated_environ["HOST_DATABASE_URL"] = ABSENT
    assert "KB_DATABASE_URL" not in isolated_environ
    assert main(["mcp", "--config", config]) == 0
    assert seen.pop() == ABSENT

    theirs = "postgresql://kb:kb@127.0.0.1:1/kb_sdk_test_other"
    isolated_environ["KB_DATABASE_URL"] = theirs
    assert main(["mcp", "--config", config]) == 0
    assert seen.pop() == theirs

    del isolated_environ["KB_DATABASE_URL"], isolated_environ["HOST_DATABASE_URL"]
    with pytest.raises(SystemExit) as stop:
        main(["mcp", "--config", config])
    err = capsys.readouterr().err
    assert stop.value.code == 2
    assert "kb mcp: error:" in err and "HOST_DATABASE_URL" in err
    assert seen == [] and "KB_DATABASE_URL" not in isolated_environ


def test_kb_mcp_serves_the_database_the_config_names(config, database, tmp_path):
    """The real command, given a config whose database URL is in the host's own variable
    and nothing in the engine's. It serves that database: the sync it runs for a client
    stores the tickets there."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    env = clean_env(tmp_path / "home", HOST_DATABASE_URL=database, PYTHONPATH=str(tmp_path))
    assert "KB_DATABASE_URL" not in env
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "ego_os", "mcp", "--config", config],
        env=env, cwd=str(elsewhere))

    async def session():
        # A server that went to another address waits out its pool before it gives up;
        # the limit is for a client left waiting on a process that never answers.
        with anyio.fail_after(120):
            async with stdio_client(server) as (read, write):
                async with ClientSession(read, write) as client:
                    await client.initialize()
                    tools = await client.list_tools()
                    synced = await client.call_tool("sync_source", {"source": "tickets"})
                    return {tool.name for tool in tools.tools}, synced.isError

    tools, failed = anyio.run(session)
    assert {"search_memories", "sync_source"} <= tools
    assert not failed
    with psycopg.connect(database) as c:
        assert c.execute("SELECT count(*) FROM nodes WHERE source = 'tickets'").fetchone()[0] == 2


def test_kb_mcp_serves_tools_over_stdio(database, tmp_path):
    """The real command, started the way a client starts it. Its working directory is the
    test's own, so no `kb.toml` lying in the package directory is picked up."""
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "ego_os", "mcp"],
        env=clean_env(tmp_path, KB_DATABASE_URL=database), cwd=str(tmp_path))

    async def session():
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as client:
                started = await client.initialize()
                tools = await client.list_tools()
                return started.instructions, {tool.name for tool in tools.tools}

    instructions, tools = anyio.run(session)
    assert instructions == kb_mcp.server.SERVER_INSTRUCTIONS
    assert {"search_memories", "sync_source"} <= tools


# ---- the command itself -----------------------------------------------------------------

def test_no_command_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as stop:
        main([])
    assert stop.value.code == 2
    assert "usage: kb" in capsys.readouterr().err


def test_python_m_ego_os_does_not_import_from_the_working_directory(tmp_path):
    """`python -m ego_os` imports what the `kb` script imports. Under `python -m` the
    working directory would come first on the import path, and `kb serve` starts every
    child with `-P`, which leaves it off: a connector that only the working directory
    holds would pass the checks and then stop each child at its first import, for ever.
    So the command refuses it, as `kb` does, and a host that puts the directory on
    `PYTHONPATH` is served by both alike."""
    write_config(tmp_path)
    command = [sys.executable, "-m", "ego_os", "config", "check", "--config", "kb.toml"]

    refused = subprocess.run(command, cwd=tmp_path, env=clean_env(tmp_path / "home"),
                             capture_output=True, text=True, timeout=120)
    assert refused.returncode == 1, refused.stderr
    assert "source.tickets.connector" in refused.stderr
    assert "cannot import host_connectors" in refused.stderr
    assert "Traceback" not in refused.stderr

    allowed = subprocess.run(command, cwd=tmp_path,
                             env=clean_env(tmp_path / "home", PYTHONPATH=str(tmp_path)),
                             capture_output=True, text=True, timeout=120)
    assert allowed.returncode == 0, allowed.stderr
    assert allowed.stdout == f"ok: {(tmp_path / 'kb.toml').resolve()}\n"


def test_version_prints_the_distribution(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == "ego-os 0.1.0"
