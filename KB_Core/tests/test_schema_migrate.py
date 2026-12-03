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
"""

import re
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row

from kb_core.db import (
    ENGINE_EXTENSIONS,
    MIGRATIONS_DIR,
    SchemaRefusal,
    check_schema,
    connect,
    ensure_extensions,
    extension_schemas,
    migrate,
    migrate_pool,
    migrations_table,
    open_pool,
)
from tests.schema_db import (
    needs_superuser,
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
