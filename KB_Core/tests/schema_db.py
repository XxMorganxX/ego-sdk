"""Fixture helpers for the tests of an engine that keeps its tables in a schema of its own.

Five things, and no tests: a scratch database that holds nothing but the extensions; a
"shared" database in which a host application already owns tables whose names collide with
the engine's, with one login for the host and one for the engine; a snapshot of
everything outside the engine schema, so a test can assert that the engine left the host's
half of the database exactly as it found it; a conninfo whose session starts in
`public`, for a test that must show the code found the engine's schema and not the role's
default path; and a "stale" database, an engine install that an earlier version of the
code migrated and that therefore lacks the newest migrations.

Every database is named `kb_s3_test_<tag>_<pid>` and every role `kb_s3_<kind>_<pid>_<tag>`.
Each helper first drops whatever carries its own name (a run that was killed never reached
its cleanup), and drops it again on the way out. A helper that lacks a privilege it needs
skips the test with the reason; it never fails it. `tests/conftest.py` must not import this
module at its top level, because this module imports the test DSN from there.
"""

import itertools
import os
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from tests.conftest import TEST_DATABASE_URL

ENGINE_SCHEMA = "kb"
EXTENSIONS = ("ltree", "vector", "pg_trgm")
PASSWORD = "kb_s3"


def admin_url(dbname: str = "postgres") -> str:
    """The suite's own login, pointed at another database of the same server."""
    return make_conninfo(TEST_DATABASE_URL, dbname=dbname)


def _role_url(dbname: str, role: str) -> str:
    return make_conninfo(TEST_DATABASE_URL, dbname=dbname, user=role, password=PASSWORD)


def starting_in_public(url: str) -> str:
    """`url` with the session's starting path pinned to `public`. Postgres' default path
    starts with the schema named after the role, and the role this suite connects as may
    be named like the engine schema: left alone, that role would find the engine's tables
    by accident, whether or not the code under test looked for the schema, and a test of
    "this reads the engine's schema" would prove nothing."""
    return make_conninfo(url, options="-c search_path=public")


def drop_role(name: str) -> None:
    """Drop a role this suite made, if it is there. A suite role that may not drop roles is
    not an error: DROP ROLE checks the privilege before it looks for the role, so such a
    role is refused even for one that does not exist, and a role that may not drop one
    could not have created one either. There is nothing to drop, and raising here, from a
    `finally`, would replace the skip the caller's build just raised with an error."""
    with psycopg.connect(admin_url(), autocommit=True) as c:
        try:
            c.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(name)))
        except psycopg.errors.InsufficientPrivilege:
            pass


def drop_database(name: str) -> None:
    """FORCE, because a test that failed half-way may have left a pool open on it."""
    with psycopg.connect(admin_url(), autocommit=True) as c:
        c.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(
            sql.Identifier(name)))


def needs_superuser() -> None:
    """Skip the calling test unless the suite's role is a superuser.

    `vector` is not a trusted extension, so only a superuser can create it. A developer's
    default test role is not one; the role in CI is."""
    with psycopg.connect(admin_url()) as c:
        row = c.execute("SELECT rolsuper FROM pg_roles WHERE rolname = current_user").fetchone()
    if not (row and row[0]):
        pytest.skip("the suite's role is not a superuser, so it cannot create the vector "
                    "extension")


def _create_database(name: str) -> None:
    """A brand-new database from template0, replacing one a killed run left behind."""
    drop_database(name)
    with psycopg.connect(admin_url(), autocommit=True) as c:
        c.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(
            sql.Identifier(name)))


def _create_extensions(conn: psycopg.Connection, extensions: tuple[str, ...]) -> None:
    for name in extensions:
        conn.execute(sql.SQL("CREATE EXTENSION IF NOT EXISTS {} SCHEMA public").format(
            sql.Identifier(name)))


@contextmanager
def scratch_database(tag: str, *, extensions: tuple[str, ...] = EXTENSIONS) -> Iterator[str]:
    """An otherwise empty database with `extensions` in `public`; yields its conninfo.

    Everything is done as the suite's own role, and the conninfo logs in as that role.
    Skips when the role may not create the database or one of the extensions, and only
    then: any other failure to build it (a mistake in this helper, a server that cannot be
    reached) is an error, because a skip would report every test built on it as fine."""
    name = f"kb_s3_test_{tag}_{os.getpid()}"
    try:
        try:
            _create_database(name)
            url = admin_url(name)
            with psycopg.connect(url, autocommit=True) as c:
                _create_extensions(c, extensions)
        except psycopg.errors.InsufficientPrivilege as exc:
            # The `finally` below drops whatever was created before the skip leaves.
            pytest.skip(f"cannot create a scratch database with its extensions here: {exc}")
        yield url
    finally:
        drop_database(name)


@dataclass(frozen=True)
class SharedDatabase:
    """One database, three logins: the suite's superuser, the engine's dedicated role, and
    the host application's role."""
    name: str
    admin: str
    engine: str
    host: str
    engine_role: str
    host_role: str


def _build_shared(name: str, engine_role: str, host_role: str, *,
                  extensions: tuple[str, ...], engine_schema: bool, database_create: bool,
                  host_migrations: str) -> None:
    engine, host = sql.Identifier(engine_role), sql.Identifier(host_role)
    with psycopg.connect(admin_url(), autocommit=True) as c:
        for role in (engine, host):
            c.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {} NOSUPERUSER NOCREATEDB "
                              "NOCREATEROLE").format(role, sql.Literal(PASSWORD)))
    _create_database(name)
    with psycopg.connect(admin_url(name), autocommit=True) as c:
        _create_extensions(c, extensions)
        c.execute(sql.SQL("GRANT CREATE ON SCHEMA public TO {}").format(host))
        # The host's tables are created BY the host role, so it owns them and the engine
        # role holds nothing on them: the names are the engine's own on purpose.
        c.execute(sql.SQL("SET ROLE {}").format(host))
        c.execute("CREATE TABLE public.nodes (id int PRIMARY KEY, body text)")
        c.execute("INSERT INTO public.nodes VALUES (1, 'host-sentinel-nodes')")
        c.execute("CREATE TABLE public.entities (id int PRIMARY KEY, body text)")
        c.execute("INSERT INTO public.entities VALUES (1, 'host-sentinel-entities')")
        if host_migrations == "versioned":
            c.execute("CREATE TABLE public.schema_migrations (version text PRIMARY KEY)")
            c.execute("INSERT INTO public.schema_migrations VALUES ('host-0001')")
        elif host_migrations == "unversioned":
            c.execute("CREATE TABLE public.schema_migrations (id int PRIMARY KEY, name text)")
            c.execute("INSERT INTO public.schema_migrations VALUES (1, 'host-0001')")
        else:
            raise ValueError(f"host_migrations must be 'versioned' or 'unversioned', "
                             f"got {host_migrations!r}")
        c.execute("CREATE FUNCTION public.kb_notify_change() RETURNS trigger "
                  "LANGUAGE plpgsql AS $$ BEGIN RETURN NULL; END $$")
        c.execute("RESET ROLE")
        if engine_schema:
            c.execute(sql.SQL("CREATE SCHEMA {} AUTHORIZATION {}").format(
                sql.Identifier(ENGINE_SCHEMA), engine))
        if database_create:
            c.execute(sql.SQL("GRANT CREATE ON DATABASE {} TO {}").format(
                sql.Identifier(name), engine))


@contextmanager
def shared_database(tag: str, *, extensions: tuple[str, ...] = EXTENSIONS,
                    engine_schema: bool = True, database_create: bool = False,
                    host_migrations: str = "versioned") -> Iterator[SharedDatabase]:
    """A database a host application already lives in, plus a dedicated engine role.

    The host role owns `public.nodes`, `public.entities`, `public.schema_migrations` and
    the function `public.kb_notify_change()`, each with a sentinel a test can look for
    afterwards. The engine role is granted nothing on any of them. `engine_schema` gives it
    the schema `kb` (as an administrator following the setup recipe would), and
    `database_create` the right to create schemas itself. `host_migrations` chooses whether
    the host's own migrations table happens to have a `version` column."""
    pid = os.getpid()
    name = f"kb_s3_test_{tag}_{pid}"
    engine_role, host_role = f"kb_s3_engine_{pid}_{tag}", f"kb_s3_host_{pid}_{tag}"

    def drop_everything() -> None:
        # The database first: a role that still owns something in it cannot be dropped.
        drop_database(name)
        for role in (engine_role, host_role):
            # Tolerant of a suite role that may not drop roles (see `drop_role`); the build
            # below is what turns that missing privilege into a skip.
            drop_role(role)

    try:
        try:
            drop_everything()
            _build_shared(name, engine_role, host_role, extensions=extensions,
                          engine_schema=engine_schema, database_create=database_create,
                          host_migrations=host_migrations)
        except psycopg.errors.InsufficientPrivilege as exc:
            pytest.skip(f"the suite's role cannot build a shared database here: {exc}")
        yield SharedDatabase(name=name, admin=admin_url(name),
                             engine=_role_url(name, engine_role),
                             host=_role_url(name, host_role),
                             engine_role=engine_role, host_role=host_role)
    finally:
        drop_everything()


# Schemas that are never part of a snapshot: the server's own.
_SYSTEM = "n.nspname NOT IN ('pg_catalog', 'information_schema') AND n.nspname NOT LIKE 'pg_toast%%'"


def outside_snapshot(admin: str, schema: str = ENGINE_SCHEMA) -> dict:
    """Everything in the database that is not in `schema`, as comparable plain data.

    Taken before and after the engine runs, the two must be equal: relations (with owner,
    privileges and the file each is stored in, so a rewrite shows), functions, triggers,
    constraints, schemas, extensions with the schema each lives in, and a digest of every
    row of every ordinary table."""
    with psycopg.connect(admin) as c:
        relations = c.execute(
            "SELECT n.nspname, c.relname, c.relkind::text, pg_get_userbyid(c.relowner), "
            "       c.relacl::text, c.relfilenode "
            "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            f"WHERE n.nspname <> %s AND {_SYSTEM} ORDER BY 1, 2, 3", (schema,)).fetchall()
        functions = c.execute(
            "SELECT n.nspname, p.proname, pg_get_function_identity_arguments(p.oid), "
            "       pg_get_userbyid(p.proowner) "
            "FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
            f"WHERE n.nspname <> %s AND {_SYSTEM} ORDER BY 1, 2, 3", (schema,)).fetchall()
        triggers = c.execute(
            "SELECT n.nspname, c.relname, t.tgname "
            "FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE NOT t.tgisinternal AND n.nspname <> %s ORDER BY 1, 2, 3",
            (schema,)).fetchall()
        constraints = c.execute(
            "SELECT n.nspname, k.conname "
            "FROM pg_constraint k JOIN pg_namespace n ON n.oid = k.connamespace "
            f"WHERE n.nspname <> %s AND {_SYSTEM} ORDER BY 1, 2", (schema,)).fetchall()
        namespaces = [r[0] for r in c.execute(
            "SELECT nspname FROM pg_namespace WHERE nspname NOT LIKE 'pg\\_%%' "
            "AND nspname NOT IN ('information_schema', %s) ORDER BY 1", (schema,))]
        extensions = c.execute(
            "SELECT e.extname, n.nspname "
            "FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace "
            "ORDER BY 1, 2").fetchall()
        rows = {}
        for nspname, relname, relkind, *_ in relations:
            if relkind != "r":
                continue
            rows[f"{nspname}.{relname}"] = c.execute(sql.SQL(
                "SELECT md5(coalesce(string_agg(x::text, '|' ORDER BY x::text), '')) "
                "FROM {} x").format(sql.Identifier(nspname, relname))).fetchone()[0]
    return {"relations": relations, "functions": functions, "triggers": triggers,
            "constraints": constraints, "namespaces": namespaces,
            "extensions": extensions, "rows": rows}


# ---- a stale install ----------------------------------------------------------------------

# How many of the newest migrations a stale database lacks.
STALE_BY = 2
_clones = itertools.count()


def older_migrations(directory: Path, *, lacking: int = STALE_BY) -> list[str]:
    """Copy every migration file but the newest `lacking` into `directory`, and return the
    versions left out, in order. `directory` then stands for the migrations an earlier
    version of the code shipped."""
    import kb_core.db as db

    files = sorted(db.MIGRATIONS_DIR.glob("*.sql"))
    for path in files[:-lacking]:
        shutil.copy(path, directory / path.name)
    return [path.stem for path in files[-lacking:]]


@contextmanager
def migrations_from(directory: Path) -> Iterator[None]:
    """While the block runs, the engine's migrations are the files in `directory`: the
    runner looks `kb_core.db.MIGRATIONS_DIR` up at call time."""
    import kb_core.db as db

    shipped = db.MIGRATIONS_DIR
    db.MIGRATIONS_DIR = directory
    try:
        yield
    finally:
        db.MIGRATIONS_DIR = shipped


@contextmanager
def stale_template(directory: Path, *, schema: str = "public") -> Iterator[tuple[str, list[str]]]:
    """A database whose engine, in `schema`, was migrated by an earlier version of the
    code: every migration but the newest `STALE_BY`. Yields its name and the versions it
    lacks.

    Built by really migrating with only the older files, never by deleting rows from
    `schema_migrations`: applying the newest migrations again to a database that already
    ran them would run a data migration twice. `directory` is an empty directory the older
    files are copied into. Nothing stays connected to the database, so it can serve as
    the template of `clone_database`."""
    from kb_core.db import connect, migrate

    missing = older_migrations(directory)
    with scratch_database("staletpl") as url:
        with migrations_from(directory):
            with connect(url, schema=schema) as conn:
                migrate(conn, schema=schema)
        yield f"kb_s3_test_staletpl_{os.getpid()}", missing


def database_name(url: str) -> str:
    """The database a conninfo names, in either of the two forms a conninfo takes."""
    return conninfo_to_dict(url)["dbname"]


@contextmanager
def clone_database(template: str) -> Iterator[str]:
    """A copy of the database `template` for one test; yields its conninfo. Dropped on the
    way out, with whatever the test left connected to it.

    The server refuses to copy a database somebody is connected to, and its own autovacuum
    worker visits one that was just written. That refusal is tried again for a few
    seconds; any other error is raised."""
    name = f"kb_s3_test_stale{next(_clones)}_{os.getpid()}"
    drop_database(name)
    deadline = time.monotonic() + 30.0
    while True:
        try:
            with psycopg.connect(admin_url(), autocommit=True) as c:
                c.execute(sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(
                    sql.Identifier(name), sql.Identifier(template)))
            break
        except psycopg.errors.ObjectInUse:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)
    try:
        yield admin_url(name)
    finally:
        drop_database(name)
