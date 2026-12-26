"""`migrate` for an engine in a schema of its own.

What is pinned here: before the first migration file runs, the schema exists and the three
extensions exist outside it; the version table is read and written by qualified name, so a
host's own `public.schema_migrations` is never touched; a connection that is not on the
engine's search path is refused before anything is created, and so is one that was put on
it by hand in a database the start-up check refuses; a role that lacks a privilege
is told the SQL an administrator runs; an install in `public` runs the statements it
always ran; and a first migrate in `public` refuses to build a second engine beside one
that lives in another schema. A static audit of the migration files says why they need no change to run
inside any schema.

The last part is `[database] migrate = "manual"`: what a database lacks is read without
writing anything (`pending_migrations`), the refusal is one line that names every missing
version (`MigrationsPending`), every entry point that would have migrated refuses a stale
schema instead and applies nothing, the commands that never migrate refuse it too, and
without the setting every one of them does exactly what it did before.
"""

import importlib
import pickle
import re
import sys
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.rows import dict_row

from kb_core import engine as E
from kb_core.db import (
    ENGINE_EXTENSIONS,
    MIGRATIONS_DIR,
    MigrationsPending,
    SchemaRefusal,
    administrator_extensions,
    applied_versions,
    check_schema,
    connect,
    ensure_extensions,
    extension_schemas,
    install_refusal,
    migrate,
    migrate_pool,
    migrations_table,
    open_pool,
    pending_migrations,
)
from tests.schema_db import (
    migrations_from,
    needs_superuser,
    older_migrations,
    outside_snapshot,
    scratch_database,
    shared_database,
    starting_in_public,
)

EVERY = sorted(p.stem for p in MIGRATIONS_DIR.glob("*.sql"))
FUNCTIONS = ("kb_notify_change", "kb_project_enrichment", "kb_notify_node_processing",
             "kb_notify_llm_job", "mcp_trace_rebuild_turns", "skills_notify_change")


def test_migrate_builds_the_whole_engine_inside_its_schema():
    with scratch_database("migrate") as url:
        pool = open_pool(url, max_size=2, schema="kb")
        try:
            assert migrate_pool(pool, schema="kb") == EVERY
            assert migrate_pool(pool, schema="kb") == []
            with pool.connection() as conn:
                tables = {r["nspname"] for r in conn.execute(
                    "SELECT DISTINCT n.nspname FROM pg_class c JOIN pg_namespace n "
                    "ON n.oid = c.relnamespace WHERE c.relkind = 'r' "
                    "AND n.nspname IN ('kb', 'public')")}
                assert tables == {"kb"}
                assert {r["nspname"] for r in conn.execute(
                    "SELECT DISTINCT n.nspname FROM pg_proc p JOIN pg_namespace n "
                    "ON n.oid = p.pronamespace WHERE p.proname = ANY(%s)",
                    (list(FUNCTIONS),))} == {"kb"}
                assert {r["nspname"] for r in conn.execute(
                    "SELECT DISTINCT n.nspname FROM pg_trigger t "
                    "JOIN pg_class c ON c.oid = t.tgrelid "
                    "JOIN pg_namespace n ON n.oid = c.relnamespace "
                    "WHERE NOT t.tgisinternal")} == {"kb"}
                assert extension_schemas(conn) == dict.fromkeys(ENGINE_EXTENSIONS, "public")
                assert conn.execute("SELECT count(*) AS n FROM kb.schema_migrations"
                                    ).fetchone()["n"] == len(EVERY)
        finally:
            pool.close()


def test_a_first_boot_never_installs_an_extension_into_the_engine_schema():
    needs_superuser()                                        # the engine creates vector here
    with scratch_database("firstboot", extensions=()) as url:
        pool = open_pool(url, max_size=1, schema="kb")       # managed: nothing is installed yet
        try:
            assert migrate_pool(pool, schema="kb") == EVERY
            with pool.connection() as conn:
                assert extension_schemas(conn) == dict.fromkeys(ENGINE_EXTENSIONS, "public")
        finally:
            pool.close()


def test_migrate_refuses_a_connection_that_is_not_on_the_engine_path():
    with scratch_database("plainconn") as url:
        with psycopg.connect(url, row_factory=dict_row) as conn:
            with pytest.raises(SchemaRefusal) as e:
                migrate(conn, schema="kb")
            assert e.value.kind == "path-not-set"
        with psycopg.connect(url) as conn:
            assert conn.execute(
                "SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname IN ('kb', 'public') AND c.relkind = 'r'").fetchone()[0] == 0
            assert conn.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'kb'"
                                ).fetchone() is None


def test_migrate_refuses_a_hand_set_connection_beside_an_engine_install_in_public():
    """A connection somebody put on the path by hand was never through the start-up check.
    The install in `public` is stood in for by what the check recognises one by: its
    version table."""
    with scratch_database("handlegacy") as url:
        with psycopg.connect(url, autocommit=True) as c:
            c.execute("CREATE TABLE public.schema_migrations (version text PRIMARY KEY)")
            c.execute("INSERT INTO public.schema_migrations VALUES ('0001_init')")
        with psycopg.connect(url, row_factory=dict_row,
                             options="-c search_path=kb,public") as conn:
            with pytest.raises(SchemaRefusal) as e:
                migrate(conn, schema="kb")
            assert e.value.kind == "legacy-install"
        with psycopg.connect(url) as c:
            assert c.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'kb'"
                             ).fetchone() is None


def test_migrate_refuses_a_hand_set_connection_that_reaches_host_tables():
    """The role that owns the host's tables, on `kb, public` by its own hand: the files
    would run with every host table one missing name away. Refused before the schema or
    anything in it is created, though this role could create it."""
    with shared_database("handhost", engine_schema=False) as db:
        with psycopg.connect(db.admin, autocommit=True) as c:
            c.execute(sql.SQL("GRANT CREATE ON DATABASE {} TO {}").format(
                sql.Identifier(db.name), sql.Identifier(db.host_role)))
        before = outside_snapshot(db.admin)
        with psycopg.connect(db.host, row_factory=dict_row,
                             options="-c search_path=kb,public") as conn:
            with pytest.raises(SchemaRefusal) as e:
                migrate(conn, schema="kb", mode="integrated")
            assert e.value.kind == "host-relations" and "public.nodes" in str(e.value)
        with psycopg.connect(db.admin) as c:
            assert c.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'kb'"
                             ).fetchone() is None
        assert outside_snapshot(db.admin) == before


def test_migrate_refuses_a_hand_set_connection_that_does_not_search_the_extensions_schema():
    """Step 3 of the check a handed connection gets, through `migrate`: on `kb` alone the
    files would stop half-way at the first `vector` column. Refused, naming the path to
    use, before the schema is created."""
    with scratch_database("handunsearched") as url:
        with psycopg.connect(make_conninfo(url, options="-c search_path=kb"),
                             row_factory=dict_row) as conn:
            with pytest.raises(SchemaRefusal) as e:
                migrate(conn, schema="kb")
            assert e.value.kind == "path-not-set"
            assert '"kb", "public"' in e.value.fix
        with psycopg.connect(url) as c:
            assert c.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'kb'"
                             ).fetchone() is None
            assert c.execute("SELECT to_regclass('public.schema_migrations')"
                             ).fetchone()[0] is None


def test_migrate_refuses_a_hand_set_connection_whose_path_names_a_further_host_schema():
    """Step 4, through `migrate`: the extensions have a schema of their own, so the engine's
    path `kb, kb_ext` reaches nothing of the host's, and the host role that left `public`
    on its own path has put its tables back within reach."""
    needs_superuser()                                        # vector, outside public
    with shared_database("handextra", extensions=()) as db:
        with psycopg.connect(db.admin, autocommit=True) as c:
            c.execute("CREATE SCHEMA kb_ext")
            for name in ENGINE_EXTENSIONS:
                c.execute(sql.SQL("CREATE EXTENSION {} SCHEMA kb_ext").format(sql.Identifier(name)))
            for grant in ("GRANT USAGE ON SCHEMA kb_ext TO {}",
                          "GRANT USAGE, CREATE ON SCHEMA kb TO {}"):
                c.execute(sql.SQL(grant).format(sql.Identifier(db.host_role)))
        before = outside_snapshot(db.admin)
        with psycopg.connect(db.host, row_factory=dict_row,
                             options="-c search_path=kb,kb_ext,public") as conn:
            with pytest.raises(SchemaRefusal) as e:
                migrate(conn, schema="kb", mode="integrated")
            assert e.value.kind == "host-relations"
            assert '"public"' in e.value.problem and "public.nodes" in e.value.problem
            assert '"kb", "kb_ext"' in e.value.fix
        with psycopg.connect(db.admin) as c:
            assert c.execute("SELECT to_regclass('kb.schema_migrations')").fetchone()[0] is None
        assert outside_snapshot(db.admin) == before


def test_migrate_reads_and_records_versions_in_its_own_schema_beside_a_host_table():
    """The role owns schema kb and may not create one: the administrator made it. The host
    owns public.schema_migrations, which the engine may not read."""
    with shared_database("qualified") as db:
        before = outside_snapshot(db.admin)
        with connect(db.engine, schema="kb", mode="integrated", row_factory=dict_row) as conn:
            assert migrate(conn, schema="kb", mode="integrated") == EVERY
        with connect(db.engine, schema="kb", mode="integrated", row_factory=dict_row) as conn:
            assert migrate(conn, schema="kb", mode="integrated") == []
        with psycopg.connect(db.admin) as c:
            assert c.execute("SELECT version FROM public.schema_migrations"
                             ).fetchall() == [("host-0001",)]
            assert c.execute("SELECT count(*) FROM kb.schema_migrations"
                             ).fetchone()[0] == len(EVERY)
        assert outside_snapshot(db.admin) == before


def test_a_role_with_create_on_the_database_gets_its_schema_created():
    with shared_database("creates", engine_schema=False, database_create=True) as db:
        with connect(db.engine, schema="kb", mode="integrated", row_factory=dict_row) as conn:
            assert migrate(conn, schema="kb", mode="integrated") == EVERY
        with psycopg.connect(db.admin) as c:
            assert c.execute("SELECT pg_get_userbyid(nspowner) FROM pg_namespace "
                             "WHERE nspname = 'kb'").fetchone()[0] == db.engine_role


def test_a_role_that_cannot_create_its_schema_is_told_the_sql():
    with shared_database("noschema", engine_schema=False) as db:
        with connect(db.engine, schema="kb", mode="integrated", row_factory=dict_row) as conn:
            with pytest.raises(SchemaRefusal) as e:
                migrate(conn, schema="kb", mode="integrated")
        assert e.value.kind == "schema-missing"
        assert e.value.fix == f'CREATE SCHEMA "kb" AUTHORIZATION "{db.engine_role}";'


def test_what_a_role_lacks_to_install_the_engine_is_read_without_trying():
    """`install_refusal` answers what `migrate` would run into, on a connection that may
    only read, and leaves the database as it was."""
    def refusal(url: str):
        with psycopg.connect(url) as conn:
            conn.read_only = True
            return install_refusal(conn, "kb")

    with shared_database("askmissing", engine_schema=False) as db:
        found = refusal(db.engine)
        assert found.kind == "schema-missing"
        assert found.fix == f'CREATE SCHEMA "kb" AUTHORIZATION "{db.engine_role}";'
        assert refusal(db.admin) is None                     # this role may create it
        with psycopg.connect(db.admin, autocommit=True) as c:
            assert c.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'kb'"
                             ).fetchone() is None
            c.execute("CREATE SCHEMA kb")                    # there, and not this role's
        found = refusal(db.engine)
        assert found.kind == "schema-usage"
        assert found.fix == f'GRANT USAGE, CREATE ON SCHEMA "kb" TO "{db.engine_role}";'
    with shared_database("askowned") as db:
        assert refusal(db.engine) is None


def test_the_extensions_a_role_may_not_create_are_read_without_trying():
    """`vector` is for superusers on a stock server; the two others are trusted, so CREATE
    on the database is enough for them."""
    def statements(url: str) -> str:
        with psycopg.connect(url) as conn:
            conn.read_only = True
            return administrator_extensions(conn, "kb")

    with shared_database("extrights", extensions=()) as db:
        database = conninfo_to_dict(db.admin)["dbname"]
        assert statements(db.admin) == ""                    # a superuser
        assert statements(db.engine).count("CREATE EXTENSION") == 3
        with psycopg.connect(db.admin, autocommit=True) as c:
            c.execute(sql.SQL("GRANT CREATE ON DATABASE {} TO {}").format(
                sql.Identifier(database), sql.Identifier(db.engine_role)))
        assert statements(db.engine) == "CREATE EXTENSION IF NOT EXISTS vector SCHEMA public;"
        with psycopg.connect(db.admin, autocommit=True) as c:
            c.execute("CREATE EXTENSION vector")
        assert statements(db.engine) == ""                   # there already


def test_a_managed_role_that_may_not_create_vector_is_told_the_sql_before_any_migration():
    with shared_database("novector", extensions=("ltree", "pg_trgm")) as db:
        with connect(db.engine, schema="kb", row_factory=dict_row) as conn:
            with pytest.raises(SchemaRefusal) as e:
                migrate(conn, schema="kb")
        assert e.value.kind == "extension-missing"
        assert e.value.fix == "CREATE EXTENSION IF NOT EXISTS vector SCHEMA public;"
        with psycopg.connect(db.admin) as c:
            assert c.execute("SELECT to_regclass('kb.schema_migrations')").fetchone()[0] is None
            assert extension_schemas(c) == {"ltree": "public", "pg_trgm": "public"}


def test_public_migrate_is_what_it_always_was(pool):
    with pool.connection() as conn:
        assert migrate(conn) == [] and ensure_extensions(conn) == []
        assert migrations_table("public").as_string(conn) == '"schema_migrations"'
        assert migrations_table("kb").as_string(conn) == '"kb"."schema_migrations"'


def test_a_public_install_missing_an_extension_gets_todays_statement():
    """An existing provisioning path pre-creates ltree and vector and leaves pg_trgm to the
    migrations. That keeps working, and nothing is given a SCHEMA clause."""
    with scratch_database("publicboot", extensions=("ltree", "vector")) as url:
        with psycopg.connect(url, row_factory=dict_row) as conn:
            assert ensure_extensions(conn) == ["pg_trgm"]
            assert migrate(conn) == EVERY
        with psycopg.connect(url) as c:
            assert c.execute("SELECT to_regclass('public.nodes') IS NOT NULL").fetchone()[0]


def test_integrated_never_creates_an_extension_in_public_either():
    """The suite's role could create pg_trgm here. Integrated mode must not try, in any schema."""
    with scratch_database("publicint", extensions=("ltree", "vector")) as url:
        with psycopg.connect(url, row_factory=dict_row) as conn:
            with pytest.raises(SchemaRefusal) as e:
                migrate(conn, mode="integrated")
            assert e.value.kind == "extension-missing"
            assert e.value.fix == "CREATE EXTENSION IF NOT EXISTS pg_trgm;"
        with psycopg.connect(url) as c:
            assert extension_schemas(c) == {"ltree": "public", "vector": "public"}
            assert c.execute("SELECT to_regclass('public.schema_migrations')"
                             ).fetchone()[0] is None


def test_the_open_check_and_ensure_extensions_refuse_a_missing_extension_in_the_same_words():
    """Integrated mode refuses a missing extension at open (`check_schema`) and again before
    the files run (`ensure_extensions`): an operator must read the same message from both."""
    with scratch_database("samewords", extensions=("ltree",)) as url:
        with psycopg.connect(url) as conn:
            with pytest.raises(SchemaRefusal) as at_open:
                check_schema(conn, "kb", mode="integrated")
            with pytest.raises(SchemaRefusal) as at_migrate:
                ensure_extensions(conn, schema="kb", mode="integrated")
        assert at_open.value.kind == at_migrate.value.kind == "extension-missing"
        assert str(at_open.value) == str(at_migrate.value)


def test_a_public_migrate_never_builds_a_second_engine_beside_one_in_another_schema(schema_db):
    """A process started without the config that names the engine's schema runs as an
    install in `public`. Its first migrate would build a whole second engine there, and
    every correctly configured process would then be refused over it. The session starts in
    `public` because the suite's role may be named like the engine schema, and would then
    find the engine's version table through its default path."""
    with psycopg.connect(starting_in_public(schema_db.url), row_factory=dict_row) as conn:
        with pytest.raises(SchemaRefusal) as e:
            migrate(conn)
        assert e.value.kind == "install-elsewhere"
        assert 'install in schema "kb"' in e.value.problem
        assert "KB_CONFIG" in e.value.fix and 'schema is "kb"' in e.value.fix
    plain = open_pool(starting_in_public(schema_db.url), max_size=1)
    try:
        with pytest.raises(SchemaRefusal):
            migrate_pool(plain)
    finally:
        plain.close()
    with psycopg.connect(schema_db.url) as c:
        assert c.execute("SELECT to_regclass('public.schema_migrations')").fetchone()[0] is None
        assert c.execute("SELECT to_regclass('public.nodes')").fetchone()[0] is None


def test_a_migrate_in_another_schema_never_builds_a_second_engine_beside_one_in_kb():
    """The mirror image of the test above, for a config that names a schema other than
    `public`: the engine lives in `kb`, and a kb.toml that names `kb2` would build a whole
    second, empty engine there. A database of its own, so a failure cannot leave `kb2` in
    the suite's shared engine schema."""
    with scratch_database("secondschema") as url:
        with connect(url, schema="kb", row_factory=dict_row) as conn:
            assert migrate(conn, schema="kb") == EVERY
        with connect(url, schema="kb2", row_factory=dict_row) as conn:
            with pytest.raises(SchemaRefusal) as e:
                migrate(conn, schema="kb2")
        assert e.value.kind == "install-elsewhere"
        assert '"kb"' in e.value.problem and '"kb2"' in e.value.problem
        assert e.value.fix.startswith('Set schema = "kb" under [database] in kb.toml')
        with psycopg.connect(url) as c:
            assert c.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'kb2'"
                             ).fetchone() is None


def test_a_first_public_migrate_is_not_stopped_by_another_applications_version_table():
    """The look for an engine elsewhere recognises one by the first migration's name, never
    by the table's name alone: a host application keeps its own `schema_migrations`, with a
    `version` column, in its own schema."""
    with scratch_database("hostversions") as url:
        with psycopg.connect(url, autocommit=True) as c:
            c.execute("CREATE SCHEMA app")
            c.execute("CREATE TABLE app.schema_migrations (version text PRIMARY KEY)")
            c.execute("INSERT INTO app.schema_migrations VALUES ('20260101000000')")
            c.execute("CREATE SCHEMA other")
            c.execute("CREATE TABLE other.schema_migrations (id int PRIMARY KEY, name text)")
        with psycopg.connect(starting_in_public(url), row_factory=dict_row) as conn:
            assert migrate(conn) == EVERY
        with psycopg.connect(url) as c:
            assert c.execute("SELECT to_regclass('public.nodes') IS NOT NULL").fetchone()[0]
            assert c.execute("SELECT version FROM app.schema_migrations"
                             ).fetchall() == [("20260101000000",)]


def test_a_managed_migrate_creates_a_missing_extension_beside_the_others():
    needs_superuser()                                        # it creates vector itself
    with scratch_database("exthomemig", extensions=()) as url:
        with psycopg.connect(url, autocommit=True) as c:
            c.execute("CREATE SCHEMA kb_ext")
            c.execute("CREATE EXTENSION ltree SCHEMA kb_ext")
            c.execute("CREATE EXTENSION vector SCHEMA kb_ext")
        with connect(url, schema="kb", row_factory=dict_row) as conn:
            assert ensure_extensions(conn, schema="kb") == ["pg_trgm"]
            assert migrate(conn, schema="kb") == EVERY
        with psycopg.connect(url) as c:
            assert extension_schemas(c) == dict.fromkeys(ENGINE_EXTENSIONS, "kb_ext")


def test_no_migration_names_a_schema_or_sets_a_path():
    """Why the files run unchanged inside any schema. A migration that adds an extension
    must also add it to ENGINE_EXTENSIONS, or it would be installed into the engine schema."""
    found = {}
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        code = "\n".join(line.split("--", 1)[0]
                         for line in path.read_text().splitlines()).lower()
        for banned in ("public.", "search_path", "security definer", "create schema"):
            assert banned not in code, (path.name, banned)
        names = re.findall(r"create extension if not exists (\w+)\s*;", code)
        assert len(names) == code.count("create extension"), path.name
        if names:
            found[path.stem] = names
    assert found == {"0001_init": ["ltree"], "0019_entity_merge": ["vector"],
                     "0021_node_embedding": ["vector"], "0032_trgm": ["pg_trgm"]}
    assert {n for names in found.values() for n in names} == set(ENGINE_EXTENSIONS)


def test_every_provisioning_path_creates_the_three_extensions():
    repo = Path(__file__).resolve().parents[2]
    for rel in ("KB_Core/db/init/01-extensions.sql", "KB_Core/db/init/02-roles.sh",
                "scripts/ci/prepare_test_dbs.py"):
        text = (repo / rel).read_text(encoding="utf-8")
        for name in ENGINE_EXTENSIONS:
            assert f"CREATE EXTENSION IF NOT EXISTS {name}" in text, (rel, name)


def test_the_operator_guide_creates_the_three_extensions():
    """The operator guide's commands for a test database by hand are a fourth provisioning
    path: every one that creates an extension creates all three. A tree that carries no
    documentation (the package on its own) skips."""
    guide = Path(__file__).resolve().parents[2] / "docs" / "operations.md"
    if not guide.is_file():
        pytest.skip("the operator guide is not part of this tree")
    lines = [line for line in guide.read_text(encoding="utf-8").splitlines()
             if "CREATE EXTENSION IF NOT EXISTS ltree" in line]
    assert lines, "the guide creates no extension by hand"
    for line in lines:
        for name in ENGINE_EXTENSIONS:
            assert f"CREATE EXTENSION IF NOT EXISTS {name}" in line, (line, name)


def test_the_schema_fixture_is_a_migrated_engine_schema(schema_db):
    with schema_db.pool.connection() as conn:
        assert conn.execute("SELECT to_regclass('nodes')::text AS t").fetchone()["t"] == "nodes"
        assert conn.execute("SELECT to_regclass('public.nodes') AS t").fetchone()["t"] is None


# ---- what a database lacks, read without writing -------------------------------------------

def _versions(url: str, schema: str = "public") -> set[str]:
    with connect(url, schema=schema) as conn:
        return applied_versions(conn, schema)


def test_pending_migrations_on_a_fresh_a_stale_and_a_current_database(stale_db):
    """Everything on a database with no engine, the newest two on one an earlier version
    migrated, nothing once they are applied; and in the order `migrate` applies them."""
    with scratch_database("pendingfresh") as fresh:
        with psycopg.connect(fresh) as conn:
            assert pending_migrations(conn) == EVERY
        with psycopg.connect(fresh) as c:           # it wrote nothing: no version table
            assert c.execute("SELECT to_regclass('public.schema_migrations')"
                             ).fetchone()[0] is None
    assert len(stale_db.missing) == 2 and stale_db.missing == EVERY[-2:]
    with psycopg.connect(stale_db.url) as conn:
        assert pending_migrations(conn) == stale_db.missing
        assert pending_migrations(conn, schema="public") == stale_db.missing
    assert _versions(stale_db.url) == set(EVERY[:-2])          # reading applied nothing
    with psycopg.connect(stale_db.url) as conn:
        assert migrate(conn) == stale_db.missing
    with psycopg.connect(stale_db.url) as conn:
        assert pending_migrations(conn) == []


def test_pending_migrations_reads_the_engines_own_schema(tmp_path):
    """For an engine in `kb` the version table is `kb.schema_migrations`, never the one a
    host keeps in `public` (which the engine's role may not even read), and asking writes
    nothing anywhere: the host's half of the database is exactly as it was."""
    missing = older_migrations(tmp_path)
    with shared_database("pendingkb") as db:
        before = outside_snapshot(db.admin)
        with connect(db.engine, schema="kb", mode="integrated") as conn:
            assert pending_migrations(conn, schema="kb") == EVERY
        with psycopg.connect(db.admin) as c:              # nothing was built by asking
            assert c.execute("SELECT to_regclass('kb.schema_migrations')").fetchone()[0] is None
        with migrations_from(tmp_path), connect(db.engine, schema="kb",
                                                mode="integrated") as conn:
            migrate(conn, schema="kb", mode="integrated")
        with connect(db.engine, schema="kb", mode="integrated") as conn:
            assert pending_migrations(conn, schema="kb") == missing
        assert outside_snapshot(db.admin) == before


def test_a_version_no_file_carries_is_ignored(stale_db):
    """What happens today when the database is newer than the code: a recorded version the
    code has no file for is not an error and is not reported. Pinned so that a change to
    it is a decision, not an accident."""
    with psycopg.connect(stale_db.url) as conn:
        conn.execute("INSERT INTO schema_migrations (version) VALUES ('9999_from_a_newer_engine')")
    with psycopg.connect(stale_db.url) as conn:
        assert pending_migrations(conn) == stale_db.missing
        assert migrate(conn) == stale_db.missing
        assert pending_migrations(conn) == []


def test_pending_migrations_refuses_an_install_in_another_schema_as_migrate_does(schema_db):
    """A process started without the config that names the engine's schema must be told
    that, in the words `migrate` uses, and never that the database lacks every migration.
    For a boot in `public`, and for one whose config names a different schema."""
    with psycopg.connect(starting_in_public(schema_db.url), row_factory=dict_row) as conn:
        with pytest.raises(SchemaRefusal) as by_migrate:
            migrate(conn)
    with psycopg.connect(starting_in_public(schema_db.url)) as conn:
        with pytest.raises(SchemaRefusal) as by_look:
            pending_migrations(conn)
    assert by_look.value.kind == "install-elsewhere"
    assert str(by_look.value) == str(by_migrate.value)
    assert not isinstance(by_look.value, MigrationsPending)

    with scratch_database("pendingelsewhere") as url:
        with connect(url, schema="kb", row_factory=dict_row) as conn:
            migrate(conn, schema="kb")
        with connect(url, schema="kb2", row_factory=dict_row) as conn:
            with pytest.raises(SchemaRefusal) as by_migrate:
                migrate(conn, schema="kb2")
        with connect(url, schema="kb2") as conn:
            with pytest.raises(SchemaRefusal) as by_look:
                pending_migrations(conn, schema="kb2")
        assert by_look.value.kind == "install-elsewhere"
        assert str(by_look.value) == str(by_migrate.value)
        assert '"kb2"' in by_look.value.problem


def test_the_refusal_is_one_line_that_names_every_missing_version():
    refusal = MigrationsPending(["0098_example_one", "0099_example_two"], "kb")
    assert str(refusal) == (
        '[database] migrate is "manual" and the engine\'s tables in schema "kb" lack 2 '
        'migrations: 0098_example_one, 0099_example_two; nothing was applied; run kb migrate')
    assert "\n" not in str(refusal)
    assert isinstance(refusal, SchemaRefusal) and refusal.kind == "migrations-pending"
    assert refusal.pending == ("0098_example_one", "0099_example_two")
    assert refusal.schema == "kb" and refusal.fix == "run kb migrate"
    assert str(MigrationsPending(["0099_example_two"], "public")) == (
        '[database] migrate is "manual" and the engine\'s tables in schema "public" lack 1 '
        'migration: 0099_example_two; nothing was applied; run kb migrate')

    again = pickle.loads(pickle.dumps(refusal))
    assert type(again) is MigrationsPending and str(again) == str(refusal)
    assert (again.pending, again.schema, again.kind) == (refusal.pending, "kb",
                                                         "migrations-pending")


# ---- every entry point, on a schema an earlier version migrated -----------------------------

class _Reached(Exception):
    """Raised in place of building a `KnowledgeBase`: the entry point got past its
    migration step, which is all these tests need of it."""


# Each entry point that applies the pending migrations as it starts: its module, the
# arguments it is run with, whether its `main` takes them as a parameter (else it reads
# `sys.argv`), and what its refusal line starts with.
MIGRATING = {
    "kb-mcp-sync": ("kb_core.cli", ["--source", "notes"], True, "kb-mcp-sync: "),
    "kb-mcp-ingestd": ("kb_core.ingest.daemon", [], False, "[ingestd] "),
    "kb-mcp-reanalyzed": ("kb_core.analysis.daemon", [], False, "[reanalyzed] "),
    "kb-mcp-reanalyzed --adopt-only": ("kb_core.analysis.daemon", ["--adopt-only"], False,
                                       "[reanalyzed] "),
    "kb-mcp-entity-resolved": ("kb_core.entity_resolve_daemon", [], False,
                               "[entity-resolved] "),
    "kb-mcp-consolidated": ("kb_core.consolidate_daemon", [], False, "[consolidated] "),
    "kb-consolidate": ("kb_core.consolidate_cli", [], False, "[kb-consolidate] "),
    "kb-consolidate --list": ("kb_core.consolidate_cli", ["--list"], False,
                              "[kb-consolidate] "),
    "kb-denoise-instances": ("kb_core.denoise_instances", [], False,
                             "[kb-denoise-instances] "),
    "kb-entity-hygiene": ("kb_core.entity_hygiene", [], False, "[kb-entity-hygiene] "),
}

# Each command that never applies a migration and must not run on a stale schema either.
CHECKING = {
    "kb-embed-backfill": ("kb_core.embed_backfill", [], True, "kb-embed-backfill: "),
    "kb-embed-backfill --queue-agent-notes": ("kb_core.embed_backfill",
                                              ["--queue-agent-notes"], True,
                                              "kb-embed-backfill: "),
    "kb-prune-instances": ("kb_core.prune_instances", [], True, "kb-prune-instances: "),
    "kb-reset-entities": ("kb_core.reset_entities", ["--dry-run"], True,
                          "kb-reset-entities: "),
    "kb-turns-rebuild": ("kb_core.turns_rebuild", [], True, "kb-turns-rebuild: "),
}

_AMBIENT = ("KB_TENANT", "KB_OBSIDIAN_VAULT", "KB_OBSIDIAN_LAYER", "KB_OBSIDIAN_STAMP",
            "KB_SOURCES_CONFIG", "KB_INFERENCE_ROUTING", "KB_ENRICHMENT_CONFIG",
            "KB_POLICY_CONFIG", "KB_EMBED_ENABLED", "KB_INGEST_SECRET")


@pytest.fixture
def install(stale_db, tmp_path, monkeypatch):
    """Runs one entry point, in this process, against the stale database: `install(name,
    setting)` returns its exit status, or raises `_Reached` when it got as far as building
    its `KnowledgeBase`. `setting` is the `[database] migrate` line of its `kb.toml`
    ("manual", "auto", or "" for a file that leaves the key out), or None for an install
    with no `kb.toml` at all. Every pool the entry point opened is closed afterwards."""
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text("hello", encoding="utf-8")
    for name in _AMBIENT:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KB_DATABASE_URL", stale_db.url)
    monkeypatch.setenv("KB_INGEST_RECEIVER", "0")
    monkeypatch.setattr(E, "_REPORTED", set())

    pools = []
    real_open = E.open_pool

    def open_and_remember(*args, **kwargs):
        pools.append(real_open(*args, **kwargs))
        return pools[-1]

    def reached(*args, **kwargs):
        raise _Reached

    monkeypatch.setattr(E, "open_pool", open_and_remember)
    monkeypatch.setattr(E, "KnowledgeBase", reached)

    def run(name: str, setting: "str | None", *, url_variable: "str | None" = None,
            url_set: bool = True) -> int:
        module, argv, takes_argv, _prefix = {**MIGRATING, **CHECKING}[name]
        argv = list(argv)
        if setting is None:
            if name == "kb-mcp-sync":       # an install with no kb.toml names its vault
                argv = ["--vault", str(vault)]
        else:
            line = f'migrate = "{setting}"\n' if setting else ""
            if url_variable is not None:
                # The kb.toml `kb init --database-url-env` writes: the URL is in a
                # variable of the host's own, and the engine's variable is not set.
                line = f'url = {{ env = "{url_variable}" }}\n{line}'
                monkeypatch.delenv("KB_DATABASE_URL")
                if url_set:
                    monkeypatch.setenv(url_variable, stale_db.url)
                else:
                    monkeypatch.delenv(url_variable, raising=False)
                # Nothing that falls back to an address built from other variables can
                # reach a server: that address is on this port of the local machine.
                monkeypatch.setenv("DB_HOST_PORT", "1")
            config = tmp_path / "kb.toml"
            # The LLM passes are written on: the daemons that only call models are among
            # the entry points, and with the passes left out (off) each of them stops for
            # that before it looks at the schema.
            config.write_text(
                f'[database]\nschema = "public"\n{line}\n[enrichment]\nllm_passes = true\n'
                '\n[[source]]\nname = "notes"\n'
                'connector = "kb_connectors.obsidian:ObsidianAdapter"\n'
                f'[source.options]\nvault = "{vault}"\nlayer = "Notes"\nstamp = false\n',
                encoding="utf-8")
            monkeypatch.setenv("KB_CONFIG", str(config))
        monkeypatch.setattr(sys, "argv", [name.split()[0], *argv])
        main = importlib.import_module(module).main
        try:
            return (main(argv) if takes_argv else main()) or 0
        except SystemExit as stop:
            return stop.code

    yield run
    for pool in pools:
        pool.close()


@pytest.mark.parametrize("name", [*MIGRATING, *CHECKING])
def test_under_manual_every_entry_point_refuses_a_stale_schema_and_applies_nothing(
        name, install, stale_db, monkeypatch, capsys):
    """One line on stderr that names both missing versions and the command to run, exit
    status 1, `schema_migrations` as it was, and nothing after the check reached: no
    migration, no `KnowledgeBase`, no query of the command's own."""
    import kb_core.embed_backfill as backfill
    import kb_core.reset_entities as reset

    monkeypatch.setattr(E, "migrate_pool", lambda *a, **k: pytest.fail("migrated"))
    monkeypatch.setattr(E, "KnowledgeBase", lambda *a, **k: pytest.fail("built a KnowledgeBase"))
    monkeypatch.setattr(reset, "_counts", lambda pool: pytest.fail("counted the entities"))
    monkeypatch.setattr(backfill, "revival_applied",
                        lambda engine: pytest.fail("read the version table again"))

    assert install(name, "manual") == 1

    prefix = {**MIGRATING, **CHECKING}[name][3]
    out, err = capsys.readouterr()
    assert err.splitlines() == [prefix + str(MigrationsPending(stale_db.missing, "public"))]
    assert all(version in err for version in stale_db.missing) and "run kb migrate" in err
    assert stale_db.url not in err and out == ""
    assert _versions(stale_db.url) == set(EVERY[:-2])


# The variable a host's own kb.toml reads the database URL from, as `kb init
# --database-url-env` writes it. Not the engine's.
HOST_URL_VARIABLE = "ORCHARD_KB_DATABASE_URL"


@pytest.mark.parametrize("name", [*MIGRATING, *CHECKING])
def test_under_manual_every_entry_point_checks_the_database_the_kb_toml_names(
        name, install, stale_db, monkeypatch, capsys):
    """A `kb.toml` whose `[database] url` names a variable of the host's own, with
    `KB_DATABASE_URL` not set: what `kb init` writes for a host that keeps its URL under
    its own name. Every entry point opens the database that file names and refuses its
    stale schema, with the same line. None stops for want of `KB_DATABASE_URL`, and none
    looks for the database anywhere else."""
    import kb_core.embed_backfill as backfill
    import kb_core.reset_entities as reset

    monkeypatch.setattr(E, "migrate_pool", lambda *a, **k: pytest.fail("migrated"))
    monkeypatch.setattr(E, "KnowledgeBase", lambda *a, **k: pytest.fail("built a KnowledgeBase"))
    monkeypatch.setattr(reset, "_counts", lambda pool: pytest.fail("counted the entities"))
    monkeypatch.setattr(backfill, "revival_applied",
                        lambda engine: pytest.fail("read the version table again"))

    assert install(name, "manual", url_variable=HOST_URL_VARIABLE) == 1

    prefix = {**MIGRATING, **CHECKING}[name][3]
    out, err = capsys.readouterr()
    assert err.splitlines() == [prefix + str(MigrationsPending(stale_db.missing, "public"))]
    assert stale_db.url not in err and out == ""
    assert _versions(stale_db.url) == set(EVERY[:-2])


@pytest.mark.parametrize("name", [*MIGRATING, *CHECKING])
def test_with_the_kb_tomls_variable_unset_an_entry_point_names_it_and_opens_nothing(
        name, install, stale_db, monkeypatch, capsys):
    """The `kb.toml` names the host's variable and nothing sets it. The command stops
    before it opens anything, and what it says names that variable, the one the operator
    has to set, whether it is a usage error or the engine's own `KeyError`."""
    monkeypatch.setattr(E, "open_pool", lambda *a, **k: pytest.fail("opened a pool"))
    try:
        status = install(name, "manual", url_variable=HOST_URL_VARIABLE, url_set=False)
    except KeyError as missing:
        status, said = None, str(missing)
    else:
        # A status that is a text is what `SystemExit(text)` carries: the line itself.
        said = f"{status}\n{capsys.readouterr().err}"
    assert status != 0 and HOST_URL_VARIABLE in said
    assert "KB_DATABASE_URL" not in said.replace(HOST_URL_VARIABLE, "")
    assert _versions(stale_db.url) == set(EVERY[:-2])


@pytest.mark.parametrize("setting", ["", "auto"], ids=["left-out", "auto"])
@pytest.mark.parametrize("name", list(MIGRATING))
def test_without_manual_every_migrating_entry_point_applies_what_is_pending(
        name, setting, install, stale_db, monkeypatch):
    """A `kb.toml` that leaves the key out, or writes `auto`, migrates at start as every
    install did before the key existed, and asks nothing about what is pending."""
    monkeypatch.setattr(E, "pending_migrations",
                        lambda *a, **k: pytest.fail("looked for pending migrations"))
    with pytest.raises(_Reached):
        install(name, setting)
    assert _versions(stale_db.url) == set(EVERY)


@pytest.mark.parametrize("name", list(MIGRATING))
def test_an_install_with_no_kb_toml_migrates_as_it_always_did(name, install, stale_db,
                                                              monkeypatch):
    """No `kb.toml`: the pending migrations are applied, nothing is asked about them, and
    an engine opened with no config in hand still has none afterwards (resolving it would
    read `sources.toml` in a daemon that never looked at it)."""
    engines = []
    real_open = E.Engine.open.__func__

    def open_and_remember(cls, *args, **kwargs):
        engines.append(real_open(cls, *args, **kwargs))
        return engines[-1]

    monkeypatch.setattr(E.Engine, "open", classmethod(open_and_remember))
    monkeypatch.setattr(E, "pending_migrations",
                        lambda *a, **k: pytest.fail("looked for pending migrations"))
    with pytest.raises(_Reached):
        install(name, None)
    assert _versions(stale_db.url) == set(EVERY)
    (engine,) = engines
    if name not in ("kb-mcp-sync", "kb-mcp-ingestd"):
        # These two resolve the whole config before they open, with or without a kb.toml.
        assert engine._config is None


@pytest.mark.parametrize("setting", [None, "", "auto"], ids=["no-kb-toml", "left-out", "auto"])
@pytest.mark.parametrize("name", list(CHECKING))
def test_without_manual_the_data_commands_check_nothing_and_apply_nothing(
        name, setting, install, stale_db, monkeypatch):
    """The four commands that never migrate still never do, and outside `manual` they do
    not look either: they run on the stale schema exactly as they did before."""
    import kb_core.embed_backfill as backfill

    monkeypatch.setattr(E, "pending_migrations",
                        lambda *a, **k: pytest.fail("looked for pending migrations"))
    monkeypatch.setattr(E, "migrate_pool", lambda *a, **k: pytest.fail("migrated"))
    asked = []
    real = backfill.revival_applied
    monkeypatch.setattr(backfill, "revival_applied",
                        lambda engine: asked.append(1) or real(engine))
    try:
        status = install(name, setting)
    except _Reached:
        status = None                     # it went on to its own work
    if name == "kb-embed-backfill --queue-agent-notes":
        # Its own, older refusal, untouched: the revival migration is one this schema lacks.
        assert status == 1 and asked == [1]
    elif name == "kb-reset-entities":
        assert status == 0                # --dry-run: counted, and changed nothing
    else:
        assert status is None
    assert _versions(stale_db.url) == set(EVERY[:-2])


def test_a_current_schema_starts_under_manual(install, stale_db):
    """`manual` refuses a stale schema, not a start: once the operator has applied the
    migrations, the same entry point goes on."""
    with psycopg.connect(stale_db.url) as conn:
        migrate(conn)
    with pytest.raises(_Reached):
        install("kb-mcp-reanalyzed", "manual")
    with pytest.raises(_Reached):
        install("kb-turns-rebuild", "manual")


def test_the_check_closes_the_engine_and_leaves_an_adopted_pool_open(stale_db, tmp_path):
    """`require_migrated` closes the engine before it raises, as `Engine.migrate` does for
    a migration that fails: a pool the engine opened is closed, one it was handed is its
    owner's. `start_schema(migrate=False)` is the same check behind a daemon's line."""
    from kb_core.config import Database, EngineConfig, Secret

    config = EngineConfig(database=Database(url=Secret.value(stale_db.url), schema="public",
                                            migrate="manual"))
    engine = E.Engine.open(config)
    with pytest.raises(MigrationsPending) as refused:
        E.require_migrated(engine)
    assert list(refused.value.pending) == stale_db.missing and engine.pool.closed
    engine = E.Engine.open(config)
    with pytest.raises(MigrationsPending):
        E.migrate_at_start(engine)
    assert engine.pool.closed

    pool = open_pool(stale_db.url, max_size=1)
    try:
        engine = E.Engine.open(config, pool=pool)
        with pytest.raises(SystemExit) as stop:
            E.start_schema(engine, "example", migrate=False)
        assert stop.value.code == 1 and not pool.closed
        with pool.connection() as conn:
            assert pending_migrations(conn) == stale_db.missing
    finally:
        pool.close()

    # The operator's step is not governed by the setting: Engine.migrate applies them.
    with E.Engine.open(config) as engine:
        assert engine.migrate() == stale_db.missing
        assert E.migrate_at_start(engine) == []
