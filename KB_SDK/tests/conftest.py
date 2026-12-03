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
    without `KB_INFERENCE_URL` a client asks the default local port."""
    for name in _AMBIENT:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KB_INFERENCE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("DB_HOST_PORT", "1")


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


def drop_database(name: str) -> None:
    """FORCE, because a test that failed half-way, or a process it started, may still
    hold a connection."""
    with psycopg.connect(admin_url(), autocommit=True) as c:
        c.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(
            sql.Identifier(name)))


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
