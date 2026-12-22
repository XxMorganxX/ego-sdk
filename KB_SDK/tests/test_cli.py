"""The `kb` command: `config check`, `config show`, `sync`, `migrate`, `usage` and the
stdio `mcp` server.

Each subcommand hands over to a command that already existed, so what is pinned here is
the handing over: that the answer is the older command's own, which config file is read
(the one named, else the one `KB_CONFIG` names, else `./kb.toml`), which database is
opened (the one `[database] url` points at, by `kb sync` and by `kb mcp` alike), that a
refusal is reported under the name the operator typed with the usage of the command the
operator typed, and that the stdio server stays a stdio server whatever the config says
about a listener.

`kb migrate` hands over to nothing: it is the command an operator runs under `[database]
migrate = "manual"`, so what is pinned for it is what it prints, its exit statuses, that
it applies the pending migrations whatever the setting says, and that the other commands
refuse a schema it has not been run on.

`kb usage` hands over to nothing either: it reads the token counts the engine recorded
and prints them. What is pinned is every line it prints, the JSON form, that it applies
no migration and writes nothing, and its refusals.

The host is the invented one of `tests.hosts`: a `kb.toml` whose database URL is read
from `HOST_DATABASE_URL`, and one pull source, `tickets`."""
import json
import os
import subprocess
import sys
import tomllib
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
from tests.hosts import (
    applied_versions,
    every_version,
    migrate_as_an_older_engine,
    write_config,
    write_host,
)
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


# ---- kb migrate -------------------------------------------------------------------------

def _refusal(missing: list[str], schema: str = "public") -> str:
    """The one line every command gives a schema that lacks `missing` under `manual`."""
    count = "1 migration" if len(missing) == 1 else f"{len(missing)} migrations"
    return (f'[database] migrate is "manual" and the engine\'s tables in schema "{schema}" '
            f'lack {count}: {", ".join(missing)}; nothing was applied; run kb migrate')


@pytest.mark.parametrize("setting", [None, "auto", "manual"])
def test_migrate_lists_then_applies_what_the_database_lacks(setting, tmp_path, database,
                                                            isolated_environ, capsys):
    """On a database an earlier engine migrated: `--list` names the two versions it lacks
    and changes nothing, the command applies them and prints each, and a second run of
    either says there is nothing. It does the same whatever `[database] migrate` says:
    this is the operator's own step. Nothing is written into the environment."""
    config = str(write_config(tmp_path, migrate=setting))
    missing = migrate_as_an_older_engine(database, tmp_path / "older")
    older = set(every_version()) - set(missing)
    isolated_environ["HOST_DATABASE_URL"] = database
    before = dict(isolated_environ)

    assert main(["migrate", "--list", "--config", config]) == 0
    said = capsys.readouterr()
    assert said.out.splitlines() == missing and said.err == ""
    assert applied_versions(database) == older

    assert main(["migrate", "--config", config]) == 0
    said = capsys.readouterr()
    assert said.out.splitlines() == missing and said.err == ""
    assert applied_versions(database) == set(every_version())

    assert main(["migrate", "--config", config]) == 0
    assert capsys.readouterr().out == "nothing to apply\n"
    assert main(["migrate", "--list", "--config", config]) == 0
    assert capsys.readouterr().out == "none pending\n"
    assert isolated_environ == before


def test_migrate_builds_the_schema_of_a_new_database(tmp_path, database, isolated_environ,
                                                     monkeypatch, capsys):
    """Under `manual` an empty database is stale too: `--list` names every migration and
    creates nothing, and the command builds the schema. The config is the `kb.toml` in
    the working directory, and the engine lives in a schema of its own."""
    write_host(tmp_path, database, mcp_port=1, migrate="manual")
    monkeypatch.chdir(tmp_path)
    isolated_environ["HOST_DATABASE_URL"] = database

    assert main(["migrate", "--list"]) == 0
    assert capsys.readouterr().out.splitlines() == every_version()
    with psycopg.connect(database) as c:
        assert c.execute("SELECT to_regnamespace('kb')").fetchone()[0] is None

    assert main(["migrate"]) == 0
    assert capsys.readouterr().out.splitlines() == every_version()
    assert applied_versions(database, "kb") == set(every_version())
    with psycopg.connect(database) as c:
        assert c.execute("SELECT to_regclass('public.schema_migrations')").fetchone()[0] is None


def test_migrate_usage_errors_are_status_two(tmp_path, isolated_environ, capsys):
    """A database URL variable that is not set, a config that cannot be read and an
    option the command does not have: status 2, under the command's own name."""
    config = str(write_config(tmp_path, migrate="manual"))
    isolated_environ.pop("HOST_DATABASE_URL", None)
    isolated_environ.pop("KB_DATABASE_URL", None)

    with pytest.raises(SystemExit) as stop:
        main(["migrate", "--config", config])
    assert stop.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        "kb migrate: error: the environment variable HOST_DATABASE_URL is not set; "
        "the config reads the database URL from it")

    (tmp_path / "broken.toml").write_text(_INVALID_CONFIG)
    isolated_environ["HOST_DATABASE_URL"] = ABSENT
    with pytest.raises(SystemExit) as stop:
        main(["migrate", "--list", "--config", str(tmp_path / "broken.toml")])
    assert stop.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1].startswith(
        "kb migrate: error: database.nope")

    with pytest.raises(SystemExit) as stop:
        main(["migrate", "--config", config, "--down"])
    assert stop.value.code == 2
    assert "error: unrecognized arguments: --down" in capsys.readouterr().err


def test_migrate_reports_a_database_it_cannot_use_as_status_one(tmp_path, database,
                                                                isolated_environ, capsys):
    """A database that does not answer, and one the engine must not install itself in:
    one `kb migrate: ...` refusal, status 1, the same words `kb serve` gives, and never
    the database URL. `--list` is refused the same way and nothing is created."""
    config = write_config(tmp_path, migrate="manual")
    isolated_environ["HOST_DATABASE_URL"] = ABSENT
    # Once, with `--list`: both forms open the database with the same call, and a pool
    # waits out its own limit on an address nothing answers on.
    assert main(["migrate", "--list", "--config", str(config)]) == 1
    said = capsys.readouterr()
    assert said.out == "" and said.err.count("\n") == 1
    assert said.err.startswith(
        "kb migrate: the database HOST_DATABASE_URL names cannot be reached (")
    assert ABSENT not in said.err and "kb:kb" not in said.err

    # A database a host application already uses, and a role that owns the host's table.
    config.write_text(config.read_text().replace('schema = "public"', 'schema = "kb"'))
    with psycopg.connect(database, autocommit=True) as c:
        c.execute("CREATE TABLE public.orchard_customers (id integer PRIMARY KEY)")
    isolated_environ["HOST_DATABASE_URL"] = database
    for arguments in (["migrate"], ["migrate", "--list"]):
        assert main([*arguments, "--config", str(config)]) == 1
        said = capsys.readouterr()
        assert said.out == ""
        assert said.err.startswith('kb migrate: The search path of an engine in schema "kb"')
        assert "Connect as a dedicated role" in said.err
        assert database not in said.err and "Traceback" not in said.err
    with psycopg.connect(database) as c:
        assert c.execute("SELECT to_regnamespace('kb')").fetchone()[0] is None


def test_migrate_list_says_when_the_engine_is_installed_in_another_schema(
        tmp_path, database, isolated_environ, capsys):
    """The engine lives in a schema of its own and the config says `public`: every
    migration would look pending. `--list` gives the refusal the migration itself gives,
    and neither builds a second engine. The schema is not named `kb`, because the suite's
    role may be, and a role finds a schema of its own name through its default path."""
    missing = migrate_as_an_older_engine(database, tmp_path / "older", schema="orchard_kb")
    config = str(write_config(tmp_path, migrate="manual"))          # schema = "public"
    isolated_environ["HOST_DATABASE_URL"] = database

    said = []
    for arguments in (["migrate", "--list"], ["migrate"]):
        assert main([*arguments, "--config", config]) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        said.append(captured.err)
    assert said[0] == said[1]
    assert said[0].startswith("kb migrate: ")
    assert 'install in schema "orchard_kb"' in said[0]
    # The migrations that install lacks are not named: the refusal is about the schema.
    assert len(missing) == 2 and not [version for version in missing if version in said[0]]
    assert not [version for version in missing if version[:4] in said[0]]
    with psycopg.connect(database) as c:
        assert c.execute("SELECT to_regclass('public.schema_migrations')").fetchone()[0] is None


def test_under_manual_sync_refuses_a_stale_schema_until_migrate_is_run(
        tmp_path, database, isolated_environ, monkeypatch, capsys):
    """`kb sync` is one of the commands that used to apply the migrations as it started.
    Under `manual` it applies nothing: one line under its own name, status 1, nothing
    stored. After `kb migrate` the same command runs."""
    config = str(write_config(tmp_path, migrate="manual"))
    monkeypatch.syspath_prepend(str(tmp_path))
    missing = migrate_as_an_older_engine(database, tmp_path / "older")
    older = set(every_version()) - set(missing)
    isolated_environ["HOST_DATABASE_URL"] = database

    assert main(["sync", "tickets", "--config", config]) == 1
    said = capsys.readouterr()
    assert said.out == "" and said.err == f"kb sync: {_refusal(missing)}\n"
    assert database not in said.err
    assert applied_versions(database) == older
    with psycopg.connect(database) as c:
        assert c.execute("SELECT count(*) FROM nodes").fetchone()[0] == 0

    assert main(["migrate", "--config", config]) == 0
    assert capsys.readouterr().out.splitlines() == missing
    assert main(["sync", "tickets", "--config", config]) == 0
    assert capsys.readouterr().out == "[tickets] upserted=2 deleted=0 errors=0\n"


def test_without_manual_sync_applies_what_is_pending_as_it_always_did(
        tmp_path, database, isolated_environ, monkeypatch, capsys):
    config = str(write_config(tmp_path))
    monkeypatch.syspath_prepend(str(tmp_path))
    migrate_as_an_older_engine(database, tmp_path / "older")
    isolated_environ["HOST_DATABASE_URL"] = database

    assert main(["sync", "tickets", "--config", config]) == 0
    assert capsys.readouterr().out == "[tickets] upserted=2 deleted=0 errors=0\n"
    assert applied_versions(database) == set(every_version())


def test_under_manual_kb_mcp_refuses_a_stale_schema_on_stderr_only(tmp_path, database):
    """The real command, started the way a client starts it, on a schema that lacks two
    migrations: it exits 1 with one line on stderr, and writes nothing on the stream a
    client reads the protocol from. Nothing is applied."""
    config = str(write_config(tmp_path, migrate="manual"))
    missing = migrate_as_an_older_engine(database, tmp_path / "older")
    older = set(every_version()) - set(missing)
    env = clean_env(tmp_path / "home", HOST_DATABASE_URL=database, PYTHONPATH=str(tmp_path))

    done = subprocess.run([sys.executable, "-m", "ego_os", "mcp", "--config", config],
                          env=env, cwd=str(tmp_path), stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=120)

    assert done.returncode == 1 and done.stdout == ""
    assert done.stderr.splitlines() == [f"[kb-mcp] {_refusal(missing)}"]
    assert applied_versions(database) == older


def test_the_migrate_command_as_an_operator_runs_it(tmp_path, database):
    """The installed command in a process of its own, with the host's `kb.toml` in the
    working directory: what `--help` offers, then list, apply, and nothing left."""
    write_config(tmp_path, migrate="manual")
    missing = migrate_as_an_older_engine(database, tmp_path / "older")
    env = clean_env(tmp_path / "home", HOST_DATABASE_URL=database)

    def kb(*arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-m", "ego_os", *arguments], env=env,
                              cwd=str(tmp_path), capture_output=True, text=True, timeout=120)

    help_text = kb("migrate", "--help")
    assert help_text.returncode == 0
    assert "--config PATH" in help_text.stdout and "--list" in help_text.stdout

    listed = kb("migrate", "--list")
    assert (listed.returncode, listed.stdout.splitlines(), listed.stderr) == (0, missing, "")
    applied = kb("migrate")
    assert (applied.returncode, applied.stdout.splitlines(), applied.stderr) == (0, missing, "")
    again = kb("migrate")
    assert (again.returncode, again.stdout, again.stderr) == (0, "nothing to apply\n", "")
    assert applied_versions(database) == set(every_version())


# ---- usage ------------------------------------------------------------------------------

# The day every `kb usage` test runs on: the module's clock is held at noon.
_TODAY = "2031-03-10"
_USAGE_COLUMNS = ("day", "provider", "task", "model", "calls", "unknown_calls",
                  "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
_USAGE_ROWS = [
    (_TODAY, "claude-cli", "extract_entities", "claude-example", 3, 1, 200, 40, 1000, 10),
    (_TODAY, "local", "embed", "", 5, 5, 0, 0, 0, 0),
    ("2031-03-09", "anthropic", "doc_kind", "claude-example", 2, 0, 50, 6, 0, 0),
    ("2031-03-03", "anthropic", "doc_kind", "claude-example", 9, 0, 900, 90, 0, 0),
]
_BUDGET_REASON = f"token budget: 1250 of 1000 tokens on {_TODAY} UTC"


def _usage_config(directory: Path, *, blocks: str = "", migrate: str | None = None) -> str:
    """The host's `kb.toml` with a routing file of its own beside it, and its path. The
    routing sends every completion task to the claude CLI and `embed` to the local
    server; `blocks` is whole `[provider.*]` tables put in front."""
    from kb_core.inference_routing import EMBED, TASKS

    path = write_config(directory, migrate=migrate)
    with path.open("a", encoding="utf-8") as config:
        config.write('\n[files]\ninference = "inference.toml"\n')
    tasks = "".join(
        f'[task.{name}]\nprovider = "{"local" if spec.kind == EMBED else "claude-cli"}"\n'
        for name, spec in TASKS.items())
    (directory / "inference.toml").write_text(blocks + tasks, encoding="utf-8")
    return str(path)


@pytest.fixture
def usage_clock(monkeypatch) -> None:
    """Hold the clock `kb usage` reads the day from at noon UTC of `_TODAY`."""
    from datetime import datetime, timezone

    from kb_core import llm_usage

    monkeypatch.setattr(llm_usage, "_now",
                        lambda: datetime(2031, 3, 10, 12, tzinfo=timezone.utc))


def _record(database: str, rows=_USAGE_ROWS, *, pause: bool = True) -> None:
    """Put `rows` in the usage table, and a pause a daily ceiling would have written."""
    with psycopg.connect(database, autocommit=True) as c:
        for row in rows:
            c.execute(f"INSERT INTO llm_usage ({', '.join(_USAGE_COLUMNS)}) VALUES "
                      f"({', '.join(['%s'] * len(_USAGE_COLUMNS))})", row)
        if pause:
            c.execute("INSERT INTO provider_pause (provider, until, reason) VALUES "
                      "('claude-cli', '2031-03-11T00:00:00+00', %s)", (_BUDGET_REASON,))


def _snapshot(database: str) -> tuple:
    """Everything `kb usage` reads, and the migrations applied: what it must not change."""
    with psycopg.connect(database) as c:
        return (c.execute("SELECT * FROM llm_usage ORDER BY 1, 2, 3, 4").fetchall(),
                c.execute("SELECT * FROM provider_pause ORDER BY 1").fetchall(),
                c.execute("SELECT version FROM schema_migrations ORDER BY 1").fetchall())


_CEILINGS = "[provider.claude-cli]\ndaily_tokens = 1000\n[provider.anthropic]\ndaily_tokens = 500\n"


def test_usage_prints_each_row_then_todays_totals_then_the_pauses(
        tmp_path, database, isolated_environ, usage_clock, capsys):
    """One line per day, provider, task and model of the last seven days, newest first; a
    line per provider with today's tokens against its ceiling, for a provider that has a
    ceiling and no call too; and the pause the ceiling wrote, with its reason. Nothing on
    stderr, nothing written to the database or the environment."""
    config = _usage_config(tmp_path, blocks=_CEILINGS)
    isolated_environ["HOST_DATABASE_URL"] = database
    assert main(["migrate", "--config", config]) == 0
    capsys.readouterr()
    _record(database)
    before, environment = _snapshot(database), dict(isolated_environ)

    assert main(["usage", "--config", config]) == 0
    said = capsys.readouterr()
    assert said.err == ""
    assert said.out.splitlines() == [
        f"{_TODAY} claude-cli extract_entities claude-example calls=3 unknown=1 input=200 "
        "output=40 cache_read=1000 cache_write=10",
        f"{_TODAY} local embed - calls=5 unknown=5 input=0 output=0 cache_read=0 "
        "cache_write=0",
        "2031-03-09 anthropic doc_kind claude-example calls=2 unknown=0 input=50 output=6 "
        "cache_read=0 cache_write=0",
        f"today {_TODAY} UTC: anthropic 0 of 500 tokens (calls=0 unknown=0)",
        f"today {_TODAY} UTC: claude-cli 1250 of 1000 tokens (calls=3 unknown=1)",
        f"today {_TODAY} UTC: local 0 tokens, no ceiling (calls=5 unknown=5)",
        f"paused: claude-cli until 2031-03-11T00:00:00+00:00 ({_BUDGET_REASON})",
    ]

    # `--days 1` is today alone, and `--days 8` reaches the row of a week ago.
    assert main(["usage", "--days", "1", "--config", config]) == 0
    assert [line.split()[0] for line in capsys.readouterr().out.splitlines()[:2]] == [_TODAY] * 2
    assert main(["usage", "--days", "8", "--config", config]) == 0
    assert capsys.readouterr().out.splitlines()[3].startswith(
        "2031-03-03 anthropic doc_kind claude-example calls=9 ")

    assert _snapshot(database) == before and isolated_environ == environment


def test_usage_json_is_one_object_with_the_same_facts(tmp_path, database, isolated_environ,
                                                      usage_clock, capsys):
    config = _usage_config(tmp_path, blocks=_CEILINGS)
    isolated_environ["HOST_DATABASE_URL"] = database
    assert main(["migrate", "--config", config]) == 0
    capsys.readouterr()
    _record(database)

    assert main(["usage", "--json", "--days", "2", "--config", config]) == 0
    said = capsys.readouterr()
    assert said.err == ""
    report = json.loads(said.out)
    assert set(report) == {"today", "days", "rows", "providers"}
    assert (report["today"], report["days"]) == (_TODAY, 2)
    assert report["rows"] == [dict(zip(_USAGE_COLUMNS, row)) for row in _USAGE_ROWS[:3]]
    assert report["providers"] == [
        {"provider": "anthropic", "tokens_today": 0, "calls_today": 0,
         "unknown_calls_today": 0, "daily_tokens": 500, "paused_until": None,
         "pause_reason": None},
        {"provider": "claude-cli", "tokens_today": 1250, "calls_today": 3,
         "unknown_calls_today": 1, "daily_tokens": 1000,
         "paused_until": "2031-03-11T00:00:00+00:00", "pause_reason": _BUDGET_REASON},
        {"provider": "local", "tokens_today": 0, "calls_today": 5, "unknown_calls_today": 5,
         "daily_tokens": None, "paused_until": None, "pause_reason": None},
    ]


def test_usage_with_nothing_recorded_says_so_and_shows_no_ceiling_it_was_not_given(
        tmp_path, database, isolated_environ, usage_clock, capsys):
    """A new install, on the routing the engine ships: no call, no ceiling, no pause."""
    config = str(write_config(tmp_path))
    isolated_environ["HOST_DATABASE_URL"] = database
    assert main(["migrate", "--config", config]) == 0
    capsys.readouterr()

    assert main(["usage", "--config", config]) == 0
    said = capsys.readouterr()
    assert (said.out, said.err) == ("no calls recorded in the last 7 days\n", "")
    assert main(["usage", "--days", "1", "--config", config]) == 0
    assert capsys.readouterr().out == "no calls recorded in the last 1 day\n"
    assert main(["usage", "--json", "--config", config]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "today": _TODAY, "days": 7, "rows": [], "providers": []}

    # A pause something else wrote is shown too: the provider is paused, whatever for.
    _record(database, rows=[], pause=True)
    assert main(["usage", "--config", config]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "no calls recorded in the last 7 days",
        f"today {_TODAY} UTC: claude-cli 0 tokens, no ceiling (calls=0 unknown=0)",
        f"paused: claude-cli until 2031-03-11T00:00:00+00:00 ({_BUDGET_REASON})"]


def test_usage_applies_no_migration_and_names_the_one_that_is_missing(
        tmp_path, database, isolated_environ, capsys):
    """On a database an earlier engine migrated, which has no usage table. Under `auto`
    the command says which migration makes the table and applies nothing; under `manual`
    it gives the refusal every other command gives. Status 1 both times, one line, and
    the database is left as it was."""
    missing = migrate_as_an_older_engine(database, tmp_path / "older")
    assert "0065_llm_usage" in missing
    older = set(every_version()) - set(missing)
    isolated_environ["HOST_DATABASE_URL"] = database

    config = str(write_config(tmp_path))
    assert main(["usage", "--config", config]) == 1
    said = capsys.readouterr()
    assert said.out == ""
    assert said.err == ("kb usage: the database has no llm_usage table: migration "
                        "0065_llm_usage has not been applied to it; run kb migrate\n")

    config = str(write_config(tmp_path, migrate="manual"))
    for arguments in (["usage"], ["usage", "--json"]):
        assert main([*arguments, "--config", config]) == 1
        said = capsys.readouterr()
        assert said.out == "" and said.err == f"kb usage: {_refusal(missing)}\n"
    assert database not in said.err
    assert applied_versions(database) == older

    assert main(["migrate", "--config", config]) == 0
    capsys.readouterr()
    assert main(["usage", "--config", config]) == 0
    assert capsys.readouterr().err == ""


def test_usage_reports_a_database_or_a_routing_file_it_cannot_read_as_status_one(
        tmp_path, database, isolated_environ, capsys):
    """A database that does not answer is the line `kb migrate` gives, under this
    command's name. A routing file the engine refuses is the refusal's own line: the
    ceilings are read from it. Neither holds the database URL."""
    config = _usage_config(tmp_path)
    isolated_environ["HOST_DATABASE_URL"] = ABSENT
    assert main(["usage", "--config", config]) == 1
    said = capsys.readouterr()
    assert said.out == "" and said.err.count("\n") == 1
    assert said.err.startswith(
        "kb usage: the database HOST_DATABASE_URL names cannot be reached (")
    assert ABSENT not in said.err and "kb:kb" not in said.err

    isolated_environ["HOST_DATABASE_URL"] = database
    assert main(["migrate", "--config", config]) == 0
    capsys.readouterr()
    for blocks, says in (
            ("[provider.claude-cli]\ndaily_tokens = 0\n", "daily_tokens must be an integer >= 1"),
            ("[provider.local]\ndaily_tokens = 5\n", "takes no daily_tokens")):
        config = _usage_config(tmp_path, blocks=blocks)
        assert main(["usage", "--config", config]) == 1
        said = capsys.readouterr()
        assert said.out == "" and said.err.startswith("kb usage: ") and says in said.err
        assert database not in said.err and "Traceback" not in said.err


def test_usage_usage_errors_are_status_two(tmp_path, isolated_environ, capsys):
    """A config that cannot be read, a URL variable that is not set, a number of days
    that is not one or more, and an option the command does not have."""
    config = str(write_config(tmp_path))
    isolated_environ.pop("HOST_DATABASE_URL", None)
    isolated_environ.pop("KB_DATABASE_URL", None)
    with pytest.raises(SystemExit) as stop:
        main(["usage", "--config", config])
    assert stop.value.code == 2
    said = capsys.readouterr().err
    assert "usage: kb usage" in said and "HOST_DATABASE_URL" in said

    isolated_environ["HOST_DATABASE_URL"] = ABSENT
    for value in ("0", "-3", "week", "1.5"):
        with pytest.raises(SystemExit) as stop:
            main(["usage", "--days", value, "--config", config])
        assert stop.value.code == 2
        assert "argument --days: must be a whole number of days" in capsys.readouterr().err

    with pytest.raises(SystemExit) as stop:
        main(["usage", "--config", str(tmp_path / "absent.toml")])
    assert stop.value.code == 2
    assert "usage: kb usage" in capsys.readouterr().err

    with pytest.raises(SystemExit) as stop:
        main(["usage", "--config", config, "--reset"])
    assert stop.value.code == 2
    assert "error: unrecognized arguments: --reset" in capsys.readouterr().err


def test_usage_counts_what_the_claude_command_reports_and_only_when_asked(
        tmp_path, database, isolated_environ, monkeypatch, capsys):
    """The whole path with a `claude` of the test's own. On the routing as `kb init`
    writes it the command runs in text mode and each call is recorded as unknown. With
    `count_tokens = true` it runs with `--output-format json` and the counts it reports
    are the ones `kb usage` prints; a reply that reports none is unknown again, never a
    guess."""
    from ego_os import Engine, load_config
    from kb_core import reply
    from kb_core.inference_routing import InferenceRouter
    from tests.stub_claude import write_stub_claude

    stub = write_stub_claude(tmp_path / "claude")
    isolated_environ["HOST_DATABASE_URL"] = database
    isolated_environ["KB_CLAUDE_CLI_BIN"] = str(stub.path)
    model = '[provider.claude-cli]\nmodel = "claude-example"\n'

    def ask(config: str, times: int = 1) -> None:
        with Engine.open(load_config(config)) as engine:
            engine.migrate()
            client = InferenceRouter(engine.env, pool=engine.pool).client_for("doc_kind")
            for _ in range(times):
                with reply.watch(client, "doc_kind"):
                    assert client.complete("Name the kind.", "A ticket.") == "ok"

    def rows(config: str) -> list[dict]:
        capsys.readouterr()
        assert main(["usage", "--json", "--config", config]) == 0
        said = capsys.readouterr()
        assert said.err == ""
        return json.loads(said.out)["rows"]

    plain = _usage_config(tmp_path, blocks=model)
    ask(plain, times=2)
    (row,) = rows(plain)
    assert (row["provider"], row["task"], row["model"]) == (
        "claude-cli", "doc_kind", "claude-example")
    assert (row["calls"], row["unknown_calls"]) == (2, 2)
    assert row["input_tokens"] + row["output_tokens"] + row["cache_read_tokens"] == 0

    counting = _usage_config(tmp_path, blocks=model + "count_tokens = true\n")
    ask(counting, times=3)
    stub.report_usage(None)                       # a command that reports no count
    ask(counting)
    (row,) = rows(counting)
    assert (row["calls"], row["unknown_calls"]) == (6, 3)
    assert (row["input_tokens"], row["output_tokens"], row["cache_read_tokens"],
            row["cache_write_tokens"]) == (300, 60, 90, 0)
    assert len(stub.calls("-p")) == 6 and stub.unanswered() == []


def test_the_usage_command_as_an_operator_runs_it(tmp_path, database):
    """The installed command in a process of its own: what `--help` offers, and on a
    migrated database with nothing recorded, one line on stdout and nothing on stderr."""
    write_config(tmp_path)
    env = clean_env(tmp_path / "home", HOST_DATABASE_URL=database)

    def kb(*arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-m", "ego_os", *arguments], env=env,
                              cwd=str(tmp_path), capture_output=True, text=True, timeout=120)

    help_text = kb("usage", "--help")
    assert help_text.returncode == 0
    assert all(option in help_text.stdout for option in ("--config PATH", "--days N", "--json"))

    assert kb("migrate").returncode == 0
    said = kb("usage")
    assert (said.returncode, said.stdout, said.stderr) == (
        0, "no calls recorded in the last 7 days\n", "")
    as_json = kb("usage", "--json", "--days", "3")
    assert as_json.returncode == 0 and as_json.stderr == ""
    assert json.loads(as_json.stdout)["days"] == 3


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
    # The version is read from where it is written, so a release changes one file.
    declared = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml")
                             .read_text(encoding="utf-8"))["project"]["version"]
    assert capsys.readouterr().out.strip() == f"ego-os {declared}"


def test_the_real_claude_cannot_be_run_from_a_test(claude_tripwire):
    """The suite's tripwire (tests/conftest.py) is what the bare name `claude` resolves to
    in every test, ahead of whatever is installed on the machine. Asked with `which`, never
    by running it: running it is what the tripwire fails a test for."""
    import os
    import shutil

    assert os.environ["PATH"].split(os.pathsep)[0] == str(claude_tripwire.parent)
    assert shutil.which("claude") == str(claude_tripwire)
    # Nor by another name: the variable that names the command is not inherited from
    # the shell that started the suite, so the bare name above is what is looked for.
    assert "KB_CLAUDE_CLI_BIN" not in os.environ
