"""Shared fixtures for the `ego-os` package's tests.

Two things every test here needs settled before it runs:

- **Nothing of the developer's own install takes part.** The `kb` command reads the
  process environment and the working directory. So the variables that would point a
  command at a real database, a real config or a running inference server are removed or
  aimed at a port nothing listens on, for every test, whatever the shell exported.
- **A database of its own.** These tests migrate, sync and serve, and some start whole
  processes that do. Each test that needs a database gets a new one and drops it, so no
  test depends on what another left behind and none shares the suite-wide test database
  of the sibling packages.
"""
import itertools
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from kb_core.db import disposable_db_refusal

TEST_DATABASE_URL = os.environ.get(
    "KB_TEST_DATABASE_URL", "postgresql://kb_test:kb_test@localhost:5433/kb_mcp_test"
)

# The extensions the engine needs, created in `public` as an administrator would.
EXTENSIONS = ("ltree", "vector", "pg_trgm")

# Variables that would let a command run in this process reach an install that is not the
# test's own: its database, its config, its tenant, its files, its public listener.
_AMBIENT = (
    "KB_DATABASE_URL", "KB_TENANT", "KB_INFERENCE_ROUTING", "KB_ENRICHMENT_CONFIG",
    "KB_POLICY_CONFIG", "KB_SOURCES_CONFIG", "KB_OBSIDIAN_VAULT", "KB_MCP_AUTH",
    "KB_MCP_PUBLIC_HOSTNAME",
)

# One number per use of the `database` fixture, so two tests of a run never share a name.
_serial = itertools.count()


def pytest_configure(config):
    """The scratch databases are created on the server this DSN names, and dropped with
    FORCE: refuse a DSN that is not a test database (or is the live KB_DATABASE_URL)
    before anything connects."""
    for url in (TEST_DATABASE_URL, *filter(None, [os.environ.get("KB_TEST_DATABASE_URL_B")])):
        refusal = disposable_db_refusal(url)
        if refusal:
            raise pytest.UsageError(refusal)


# What stands where the real `claude` would be found. It never answers: being run at all
# is the fault, so it records the call and exits with a status no real command uses.
_CLAUDE_TRIPWIRE = """#!/bin/sh
echo "claude $*" >> "$(dirname "$0")/calls.log"
exit 97
"""


@pytest.fixture(scope="session")
def claude_tripwire(tmp_path_factory):
    """The path of an executable named `claude`, in a directory of its own, that records
    every time it is run in `calls.log` beside it. One per session."""
    directory = tmp_path_factory.mktemp("claude-tripwire")
    stub = directory / "claude"
    stub.write_text(_CLAUDE_TRIPWIRE)
    stub.chmod(0o755)
    (directory / "calls.log").write_text("")
    return stub


@pytest.fixture(autouse=True)
def _no_real_claude(claude_tripwire, monkeypatch):
    """No test runs the `claude` installed on this machine: it is somebody's signed-in,
    paid login. The tripwire's directory is first on PATH for every test, so the bare
    name resolves to it both for the sign-in check and for the provider's default binary,
    and a test during which it was run fails, naming the calls.

    A test that needs a `claude` brings its own: a runner, KB_CLAUDE_CLI_BIN, or an
    environment mapping with its own PATH. KB_CLAUDE_CLI_BIN is deliberately not set
    here: it would not cover code that runs the bare name. It is removed, though: a
    shell that exported it would otherwise name the command for every test that reads
    the process environment, and that command would be run with nothing recorded here.
    A test that needs the variable sets it itself, after this."""
    log = claude_tripwire.with_name("calls.log")
    before = len(log.read_text())
    monkeypatch.setenv(
        "PATH", f"{claude_tripwire.parent}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.delenv("KB_CLAUDE_CLI_BIN", raising=False)
    yield
    calls = log.read_text()[before:]
    if calls:
        pytest.fail("this test ran the `claude` found on PATH, which outside the suite is "
                    "a real, signed-in command line. Give the test its own stub (a runner, "
                    "KB_CLAUDE_CLI_BIN, or an environment with its own PATH). Calls:\n"
                    + calls)


@pytest.fixture(autouse=True)
def _no_ambient_kb_config(monkeypatch):
    """No test reads a developer's own kb.toml: the `kb` command and the engine look at
    KB_CONFIG in the process environment. A test that wants a kb.toml names it itself."""
    monkeypatch.delenv("KB_CONFIG", raising=False)


@pytest.fixture(autouse=True)
def _no_ambient_install(monkeypatch):
    """A command run in this process can reach neither a developer's own database nor a
    running inference server, whatever the shell exported.

    The two values that are set, not removed, close the two fallbacks a missing variable
    has: without `KB_DATABASE_URL` the tenant registry builds a DSN on `DB_HOST_PORT`, and
    without `KB_INFERENCE_URL` a client asks the default local port.

    `kb init --embed ollama` asks an address that is a constant and no variable, so the
    constant is what is aimed elsewhere: an Ollama may be running on this machine."""
    for name in _AMBIENT:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KB_INFERENCE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("DB_HOST_PORT", "1")
    monkeypatch.setattr("ego_os.init.OLLAMA_URL", "http://127.0.0.1:1/v1")


@pytest.fixture
def isolated_environ(monkeypatch) -> dict[str, str]:
    """A copy of the environment that stands in for `os.environ` until the test ends.

    `kb sync` and `kb mcp` write `KB_CONFIG`, `KB_MCP_TRANSPORT` and `KB_DATABASE_URL`
    into the process environment, because they hand over to entry points that read it.
    Every test that calls `ego_os.cli.main` for one of them in this process takes this
    fixture, so what the command wrote is gone with the test."""
    environ = dict(os.environ)
    monkeypatch.setattr(os, "environ", environ)
    return environ


def admin_url(dbname: str = "postgres") -> str:
    """The suite's own login, pointed at another database of the same server."""
    return make_conninfo(TEST_DATABASE_URL, dbname=dbname)


# How long a drop waits for a session it may not end to leave by itself, in seconds.
DROP_PATIENCE = 30.0
_MAY_NOT_END_A_SESSION = "permission denied to terminate process"


def drop_database(name: str) -> None:
    """FORCE, because a test that failed half-way, or a process it started, may still
    hold a connection.

    FORCE ends every session in the database first, and the server refuses when one of
    them is not this role's to end. For a role that is not a superuser that is the
    server's own autovacuum worker, which visits a database that was just written and
    leaves within seconds. So that one refusal is tried again for up to `DROP_PATIENCE`
    seconds before it is raised; any other error is raised at once."""
    deadline = time.monotonic() + DROP_PATIENCE
    while True:
        try:
            with psycopg.connect(admin_url(), autocommit=True) as c:
                c.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(
                    sql.Identifier(name)))
            return
        except psycopg.errors.InsufficientPrivilege as exc:
            if _MAY_NOT_END_A_SESSION not in str(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(1.0)


@contextmanager
def scratch_database(tag: str) -> Iterator[str]:
    """A new database holding nothing but the three extensions; yields its conninfo.

    Named `kb_sdk_test_<tag>_<pid>`, built from `template0`, and dropped before (a run that
    was killed never reached its cleanup) and after. `tag` is lower-case letters and
    digits, and is the caller's own: two databases alive at once need two tags.

    Skips when the suite's role may not create the database or one of the extensions,
    and only then. Any other failure to build it is an error, because a skip would report
    every test built on it as fine."""
    name = f"kb_sdk_test_{tag}_{os.getpid()}"
    try:
        try:
            drop_database(name)
            with psycopg.connect(admin_url(), autocommit=True) as c:
                c.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(
                    sql.Identifier(name)))
            url = admin_url(name)
            with psycopg.connect(url, autocommit=True) as c:
                for extension in EXTENSIONS:
                    c.execute(sql.SQL("CREATE EXTENSION IF NOT EXISTS {} SCHEMA public").format(
                        sql.Identifier(extension)))
        except psycopg.errors.InsufficientPrivilege as exc:
            # The `finally` below drops whatever was created before the skip leaves.
            pytest.skip(f"cannot create a scratch database with its extensions here: {exc}")
        yield url
    finally:
        drop_database(name)


@pytest.fixture
def database() -> Iterator[str]:
    """The conninfo of a database this test alone uses, dropped when it ends."""
    with scratch_database(f"t{next(_serial)}") as url:
        yield url


# ---- the engine's log ------------------------------------------------------------------------
#
# Library code logs and never prints (kb_core.logs). Under pytest a log record goes to the
# logging plugin's handler on the root logger: not to capsys, and not to Python's
# last-resort handler. So a test says which of three things it is about:
#
# 1. A test that runs a command's `main()` reads capsys as before: `main()` sets up the
#    command's logging, which writes each line to the stream it was always printed to.
# 2. A test that calls a helper of a command's module directly takes `entry_point_logging`
#    and reads capsys as before.
# 3. A test of library code reads `caplog`: the logger's name, the level, the message.
#
# A test that some text is NOT written takes `never_logged`: a capsys assertion alone
# would pass on nothing, because the line it guards against no longer goes there.

import logging
import traceback

from kb_core import logs


def _engine_loggers() -> list:
    names = [name for name in logging.root.manager.loggerDict
             if any(name == root or name.startswith(root + ".") for root in logs.ENGINE_ROOTS)]
    return [logging.getLogger(name) for name in {*logs.ENGINE_ROOTS, *names}]


@pytest.fixture(autouse=True)
def _engine_logging_restored():
    """Every engine logger has, after each test, the handlers, level and propagate flag it
    had before it. A test that ran a command's `main()` set that command's logging up for
    the whole process; left in place, a later test would look for its records in caplog
    and find none, because a logger that writes its own lines does not propagate."""
    before = {logger.name: (list(logger.handlers), logger.level, logger.propagate)
              for logger in _engine_loggers()}
    yield
    logs._applied.clear()
    for logger in _engine_loggers():
        handlers, level, propagate = before.get(logger.name, ([], logging.NOTSET, True))
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate


@pytest.fixture
def entry_point_logging(_engine_logging_restored):
    """The engine's log as a shipped command sets it up with neither `KB_LOG_FORMAT` nor
    `KB_LOG_LEVEL`: each line is written to the stream it was always printed to, so capsys
    holds it. For a test that calls a helper of a command's module without its `main()`."""
    logs.configure_entry_point(env={})


@pytest.fixture
def engine_log(caplog, _engine_logging_restored):
    """`engine_log(name)`: the (level name, message) of every record the logger `name` has
    written since this fixture was set up, in order. Every level is kept (the root logger
    is at DEBUG for the test), so "one WARNING and nothing else" can be asserted as
    equality. `caplog.clear()` forgets what was written up to there."""
    caplog.set_level(logging.DEBUG)

    def records(name: str) -> list:
        return [(record.levelname, record.getMessage())
                for record in caplog.records if record.name == name]

    return records


@pytest.fixture
def never_logged(caplog, capsys, _engine_logging_restored):
    """`never_logged(*texts)`: none of `texts` was written anywhere, and nothing at all was
    printed. Request it before the code under test runs.

    Every record of every logger is kept from the moment the fixture is set up (the root
    logger at DEBUG, and no command's logging in the way). The call asserts that no
    record carries one of the texts in its message or in the text of its exception, that
    neither captured stream does, and that both streams are empty: library code prints
    nothing, so a test that expects output of its own reads it before calling this.
    Returns the records, for a test that goes on to say what was logged."""
    caplog.set_level(logging.DEBUG)

    def check(*texts: str) -> list:
        quiet = [logger.name for logger in _engine_loggers()
                 if not logger.propagate or logger.level > logging.DEBUG]
        assert not quiet, f"records of {quiet} would not have been captured"
        for record in caplog.records:
            written = record.getMessage()
            if record.exc_info:
                written += "\n" + "".join(traceback.format_exception(*record.exc_info))
            if record.exc_text:
                written += "\n" + record.exc_text
            for text in texts:
                assert text not in written, (
                    f"{text!r} was logged by {record.name} at {record.levelname}: {written}")
        captured = capsys.readouterr()
        for text in texts:
            assert text not in captured.out and text not in captured.err, captured
        assert captured.out == "" and captured.err == "", captured
        return list(caplog.records)

    return check


@pytest.fixture
def never_written(caplog, capsys, _engine_logging_restored):
    """`never_written(*texts)`: none of `texts` was written by a command that ran in this
    test, on either stream or in any log record. Request it before the command runs.

    A command's `main()` writes its own answer and the engine's older lines to the two
    streams, which capsys holds; every other record goes to the logging plugin, which
    keeps it from the moment this fixture is set up (the root logger at DEBUG). The call
    asserts that none of the texts is in either place and returns what capsys held, so
    the test goes on to say what the command did write."""
    caplog.set_level(logging.DEBUG)

    def check(*texts: str):
        for record in caplog.records:
            written = record.getMessage()
            if record.exc_info:
                written += "\n" + "".join(traceback.format_exception(*record.exc_info))
            if record.exc_text:
                written += "\n" + record.exc_text
            for text in texts:
                assert text not in written, (
                    f"{text!r} was logged by {record.name} at {record.levelname}: {written}")
        captured = capsys.readouterr()
        for text in texts:
            assert text not in captured.out and text not in captured.err, captured
        return captured

    return check
