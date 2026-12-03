"""The pool and the connect helper for an engine in a schema of its own.

What is pinned here: a schema other than `public` puts every connection on a fixed search
path that starts with the engine schema; a caller's own connection options survive that;
`public` changes nothing at all; and the start-up check refuses, with the fix, a database
in which an unqualified name could reach a table that is not the engine's, having read
nothing but the catalog to find out.
"""

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row

from kb_core.db import (
    SchemaRefusal,
    check_schema,
    connect,
    extension_schemas,
    extension_target,
    open_pool,
    require_engine_path,
)
from tests import schema_db as fixtures
from tests.conftest import TEST_DATABASE_URL
from tests.schema_db import needs_superuser, outside_snapshot, scratch_database, shared_database


def _path(conn):
    row = conn.execute("SHOW search_path").fetchone()
    return row["search_path"] if isinstance(row, dict) else row[0]


def test_public_leaves_search_path_and_conninfo_untouched():
    with psycopg.connect(TEST_DATABASE_URL) as plain:
        default = _path(plain)
    pool = open_pool(TEST_DATABASE_URL, max_size=1)
    try:
        assert pool.conninfo == TEST_DATABASE_URL and pool.kwargs == {"row_factory": dict_row}
        with pool.connection() as conn:
            assert _path(conn) == default
    finally:
        pool.close()
    with connect(TEST_DATABASE_URL) as conn:
        assert _path(conn) == default


def test_every_connection_of_a_schema_pool_starts_on_the_engine_schema():
    with scratch_database("path") as url:
        pool = open_pool(url, max_size=2, schema="kb")
        try:
            assert pool.conninfo == url and "options" not in pool.kwargs
            with pool.connection() as a, pool.connection() as b:
                assert _path(a) == _path(b) == '"kb", "public"'
                a.rollback()
            with pool.connection() as conn:                 # a rollback never undoes it
                assert _path(conn) == '"kb", "public"'
                require_engine_path(conn, "kb")
        finally:
            pool.close()


def test_the_path_names_the_schemas_the_extensions_really_live_in():
    needs_superuser()                                        # it creates vector itself
    with scratch_database("extpath", extensions=()) as url:
        with psycopg.connect(url, autocommit=True) as c:
            c.execute("CREATE SCHEMA ext_a")
            c.execute("CREATE SCHEMA ext_b")
            c.execute("CREATE EXTENSION vector SCHEMA ext_a")
            c.execute("CREATE EXTENSION ltree SCHEMA ext_b")
            c.execute("CREATE EXTENSION pg_trgm SCHEMA ext_a")
        with connect(url, schema="kb", mode="integrated") as conn:
            assert extension_schemas(conn) == {"ltree": "ext_b", "vector": "ext_a",
                                               "pg_trgm": "ext_a"}
            assert check_schema(conn, "kb", mode="integrated") == ("kb", "ext_b", "ext_a")
            assert _path(conn) == '"kb", "ext_b", "ext_a"'  # public is not assumed


def test_a_callers_own_options_survive_the_engine_path():
    with scratch_database("options") as url:
        guarded = make_conninfo(url, options="-c default_transaction_read_only=on")
        pool = open_pool(guarded, max_size=1, schema="kb")
        try:
            with pool.connection() as conn:
                assert conn.execute("SHOW default_transaction_read_only").fetchone()[
                    "default_transaction_read_only"] == "on"
                assert _path(conn) == '"kb", "public"'
        finally:
            pool.close()
        with connect(guarded, schema="kb") as conn:
            assert conn.execute("SHOW default_transaction_read_only").fetchone()[0] == "on"
            assert _path(conn) == '"kb", "public"'


def test_a_managed_boot_expects_missing_extensions_in_public_and_writes_nothing():
    with scratch_database("managed", extensions=()) as url:
        with connect(url, schema="kb") as conn:
            assert check_schema(conn, "kb") == ("kb", "public")
            assert extension_schemas(conn) == {}
            assert conn.execute(
                "SELECT 1 FROM pg_namespace WHERE nspname = 'kb'").fetchone() is None


def test_integrated_refuses_a_missing_extension_with_the_sql_and_never_creates_it():
    with scratch_database("integrated", extensions=("ltree",)) as url:
        with pytest.raises(SchemaRefusal) as e:
            open_pool(url, schema="kb", mode="integrated")
        assert e.value.kind == "extension-missing"
        assert e.value.fix == ("CREATE EXTENSION IF NOT EXISTS vector SCHEMA public;\n"
                               "CREATE EXTENSION IF NOT EXISTS pg_trgm SCHEMA public;")
        assert e.value.fix in str(e.value)
        with psycopg.connect(url) as c:                     # the suite's role could have created them
            assert extension_schemas(c) == {"ltree": "public"}


def test_a_dedicated_role_passes_beside_host_tables_it_cannot_reach():
    with shared_database("pass") as db:
        with connect(db.engine, schema="kb", mode="integrated") as conn:
            assert check_schema(conn, "kb", mode="integrated") == ("kb", "public")


def test_the_start_up_check_never_reads_a_host_migrations_table_it_has_no_privilege_on():
    """A read would raise InsufficientPrivilege: the host owns public.schema_migrations."""
    with shared_database("hostmig") as db:
        before = outside_snapshot(db.admin)
        pool = open_pool(db.engine, max_size=1, schema="kb", mode="integrated")
        pool.close()
        assert outside_snapshot(db.admin) == before


def test_a_readable_host_migrations_table_without_a_version_column_is_not_an_install():
    with shared_database("unversioned", host_migrations="unversioned") as db:
        with psycopg.connect(db.admin, autocommit=True) as c:
            c.execute(sql.SQL("GRANT SELECT ON public.schema_migrations TO {}").format(
                sql.Identifier(db.engine_role)))
        with pytest.raises(SchemaRefusal) as e:             # never UndefinedColumn
            connect(db.engine, schema="kb", mode="integrated")
        assert e.value.kind == "host-relations" and "public.schema_migrations" in str(e.value)


def test_a_role_that_reaches_host_tables_is_refused_and_told_the_fix():
    with shared_database("refuse") as db:
        before = outside_snapshot(db.admin)
        with pytest.raises(SchemaRefusal) as e:
            open_pool(db.host, schema="kb")
        assert e.value.kind == "host-relations"
        assert "public.entities" in str(e.value) and "public.nodes" in str(e.value)
        assert "dedicated role" in e.value.fix
        assert outside_snapshot(db.admin) == before


def test_one_granted_privilege_on_one_host_table_is_enough_to_refuse():
    with shared_database("grant") as db:
        with psycopg.connect(db.admin, autocommit=True) as c:
            c.execute(sql.SQL("GRANT REFERENCES ON public.entities TO {}").format(
                sql.Identifier(db.engine_role)))
        with pytest.raises(SchemaRefusal) as e:
            connect(db.engine, schema="kb", mode="integrated")
        assert e.value.kind == "host-relations"
        assert "public.entities" in str(e.value) and "public.nodes" not in str(e.value)


def test_a_superuser_is_refused_in_a_shared_database():
    with shared_database("super") as db:
        with pytest.raises(SchemaRefusal) as e:
            open_pool(db.admin, schema="kb")
        assert e.value.kind == "host-relations"


def test_relations_that_belong_to_an_extension_are_not_host_tables():
    with scratch_database("extrel") as url:
        try:
            with psycopg.connect(url, autocommit=True) as c:
                c.execute("CREATE EXTENSION pg_stat_statements SCHEMA public")
        except psycopg.Error as exc:
            pytest.skip(f"pg_stat_statements is not available here: {exc}")
        with connect(url, schema="kb") as conn:             # its two views are readable by everyone
            assert check_schema(conn, "kb") == ("kb", "public")


def test_an_engine_install_in_public_refuses_another_schema(pool):
    with pytest.raises(SchemaRefusal) as e:
        connect(TEST_DATABASE_URL, schema="kb")
    assert e.value.kind == "legacy-install"
    assert e.value.fix == 'Set schema = "public" under [database] in kb.toml.'
    with pool.connection() as conn:
        assert conn.execute(
            "SELECT 1 AS x FROM pg_namespace WHERE nspname = 'kb'").fetchone() is None


def test_two_installs_are_both_named_and_the_fix_never_says_to_switch_schema(schema_db):
    """A process started without the config runs as an install in `public`, and a build
    that let it migrate left a second, empty engine there. The engine in `kb` is the real
    one, so "set schema = public" would move the install onto the empty copy. The stray is
    stood in for by what the check recognises one by: its version table."""
    with psycopg.connect(schema_db.url, autocommit=True) as c:
        c.execute("CREATE TABLE public.schema_migrations (version text PRIMARY KEY)")
        c.execute("INSERT INTO public.schema_migrations VALUES ('0001_init')")
    try:
        with pytest.raises(SchemaRefusal) as e:
            connect(schema_db.url, schema="kb")
        assert e.value.kind == "two-installs"
        assert '"public"' in e.value.problem and '"kb"' in e.value.problem
        assert "KB_CONFIG" in e.value.problem and "KB_CONFIG" in e.value.fix
        assert 'schema = "public"' not in str(e.value)
        assert e.value.fix.startswith("Do not change [database] schema")
    finally:
        with psycopg.connect(schema_db.url, autocommit=True) as c:
            c.execute("DROP TABLE IF EXISTS public.schema_migrations")
    connect(schema_db.url, schema="kb").close()             # and with the stray gone it opens


def test_a_missing_extension_is_asked_for_beside_the_ones_already_installed():
    """An administrator gives the extensions a schema of their own when the engine's role
    can reach tables in `public`, and here forgot two of the three. Asking for them in
    `public` would put those tables on the path and turn this refusal into the next one."""
    with scratch_database("exthome", extensions=()) as url:
        with psycopg.connect(url, autocommit=True) as c:
            c.execute("CREATE SCHEMA kb_ext")
            c.execute("CREATE EXTENSION ltree SCHEMA kb_ext")
            c.execute("CREATE TABLE public.host_orders (id int PRIMARY KEY)")
        with pytest.raises(SchemaRefusal) as e:
            connect(url, schema="kb", mode="integrated")
        assert e.value.kind == "extension-missing"
        assert e.value.fix == ('CREATE EXTENSION IF NOT EXISTS vector SCHEMA "kb_ext";\n'
                               'CREATE EXTENSION IF NOT EXISTS pg_trgm SCHEMA "kb_ext";')
        with connect(url, schema="kb") as conn:             # managed: public never joins the path
            assert check_schema(conn, "kb") == ("kb", "kb_ext")


def test_a_role_without_usage_on_the_extensions_schema_is_refused_at_open():
    """The extensions have a schema of their own and the administrator forgot the GRANT.
    Postgres leaves such a schema out of what a connection searches, so a process that
    never migrates (the dashboard, a read-only command) would fail on its first `vector`
    or `ltree` with a driver error. It is refused when the pool opens, with the GRANT."""
    needs_superuser()                                        # vector, outside public
    with shared_database("extusage", extensions=()) as db:
        with psycopg.connect(db.admin, autocommit=True) as c:
            c.execute("CREATE SCHEMA kb_ext")
            for name in ("ltree", "vector", "pg_trgm"):
                c.execute(sql.SQL("CREATE EXTENSION {} SCHEMA kb_ext").format(sql.Identifier(name)))
        with pytest.raises(SchemaRefusal) as e:
            open_pool(db.engine, schema="kb", mode="integrated")
        assert e.value.kind == "schema-usage"
        assert '"kb_ext"' in e.value.problem
        assert e.value.fix == f'GRANT USAGE ON SCHEMA "kb_ext" TO "{db.engine_role}";'
        with psycopg.connect(db.admin, autocommit=True) as c:  # the control: the GRANT is enough
            c.execute(sql.SQL("GRANT USAGE ON SCHEMA kb_ext TO {}").format(
                sql.Identifier(db.engine_role)))
        open_pool(db.engine, max_size=1, schema="kb", mode="integrated").close()


def test_a_role_without_usage_on_the_engine_schema_is_refused_at_open():
    """An administrator created the engine schema for another role. The path still starts
    with it, but nothing there resolves for this role, and its migrate would stop on a
    driver error."""
    with shared_database("engusage", engine_schema=False) as db:
        with psycopg.connect(db.admin, autocommit=True) as c:
            c.execute(sql.SQL("CREATE SCHEMA kb AUTHORIZATION {}").format(
                sql.Identifier(db.host_role)))
        with pytest.raises(SchemaRefusal) as e:
            open_pool(db.engine, schema="kb")
        assert e.value.kind == "schema-usage" and '"kb"' in e.value.problem
        assert e.value.fix == f'GRANT USAGE, CREATE ON SCHEMA "kb" TO "{db.engine_role}";'


def test_a_missing_extension_goes_to_public_unless_the_installed_ones_name_one_other_place():
    assert extension_target({}, "kb") == "public"
    assert extension_target({"ltree": "public", "vector": "public"}, "kb") == "public"
    assert extension_target({"ltree": "kb_ext"}, "kb") == "kb_ext"
    assert extension_target({"ltree": "ext_b", "vector": "ext_a"}, "kb") == "public"
    assert extension_target({"ltree": "kb"}, "kb") == "public"       # never the engine's own


def test_a_scratch_database_skips_for_a_missing_privilege_and_for_nothing_else(monkeypatch):
    """The fixture every test of this kind is built on. Turning any database error into a
    skip would report a mistake in the fixture itself as a suite with nothing to say."""
    def unprivileged(conn, extensions):
        raise psycopg.errors.InsufficientPrivilege("permission denied to create extension")

    def broken(conn, extensions):
        conn.execute("SELECT 1 FROM kb_s3_no_such_table")

    monkeypatch.setattr(fixtures, "_create_extensions", unprivileged)
    with pytest.raises(pytest.skip.Exception):
        with scratch_database("fixtureskip"):
            pass
    monkeypatch.setattr(fixtures, "_create_extensions", broken)
    try:
        with scratch_database("fixtureerror"):
            pass
    except pytest.skip.Exception:
        pytest.fail("a failure that is not a missing privilege was reported as a skip")
    except psycopg.errors.UndefinedTable:
        pass
    else:
        pytest.fail("the broken build raised nothing")


def test_require_engine_path_refuses_a_plain_connection():
    with psycopg.connect(TEST_DATABASE_URL) as conn:
        with pytest.raises(SchemaRefusal) as e:
            require_engine_path(conn, "kb")
        assert e.value.kind == "path-not-set"
