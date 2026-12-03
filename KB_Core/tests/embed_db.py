"""Fixture helpers for the tests of the embedder a database records.

Two things, and no tests: a second database, migrated or not, for a test that must show
the record belongs to a database and not to a process; and a `KnowledgeBase` over such a
database.

Every database is named `kb_s4_test_<tag>_<pid>`. It is dropped before it is created (a run
that was killed never reached its cleanup) and again on the way out. Where the suite's role
may not create it, or one of its extensions, the test is skipped with the reason; it is
never failed. `tests/conftest.py` must not import this module at its top level, because
`tests.schema_db`, which this module imports, takes the test DSN from there.
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
import pytest
from psycopg import sql
from psycopg_pool import ConnectionPool

from kb_core.db import migrate_pool, open_pool
from kb_core.knowledge_base import KnowledgeBase
from kb_core.registry import default_registry
from tests.legacy_policy import LEGACY_POLICY
from tests.schema_db import admin_url, drop_database

EXTENSIONS = ("ltree", "vector", "pg_trgm")


@contextmanager
def scratch_engine_database(tag: str) -> Iterator[str]:
    """A new database holding only the three extensions, in `public`; yields its conninfo.

    Built from `template0` as the suite's own role, which is also the role the conninfo
    logs in as. Skips when that role may not create the database or an extension, and only
    then: any other failure to build it is an error, because a skip would report every
    test built on it as fine."""
    name = f"kb_s4_test_{tag}_{os.getpid()}"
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
            pytest.skip(f"cannot create a second database with its extensions here: {exc}")
        yield url
    finally:
        drop_database(name)


@contextmanager
def migrated_kb(url: str) -> Iterator[tuple[KnowledgeBase, ConnectionPool]]:
    """`(kb, pool)` for the database at `url`, with every migration applied. The pool is
    closed on the way out, so the database can be dropped behind it."""
    pool = open_pool(url, max_size=4)
    try:
        migrate_pool(pool)
        yield KnowledgeBase(pool, default_registry(), policy=LEGACY_POLICY), pool
    finally:
        pool.close()
