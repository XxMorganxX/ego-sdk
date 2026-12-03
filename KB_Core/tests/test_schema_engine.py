"""`Engine` and `KnowledgeBase` over an engine that keeps its tables in a schema of its own.

What is pinned here is everything above the pool that still has to be right once the tables
are not in `public`: the code that looks a table up in the catalog by its bare name
(`reidentify`), the two database functions whose bodies are resolved when they run rather
than when they were created (the enrichment projection and the turn rebuild), the
dashboard's table browser, which must show the engine's schema and nothing a host
application keeps beside it, and the engine itself: it opens, migrates and serves in the
schema its config names, and refuses a pool it was handed that is not on that schema's
search path, or that is on it and still fails the start-up check a pool the engine
opens itself has to pass.

The last five tests are about the commands that are given a database URL and no config,
or that run beside the engine without opening one: a one-shot command, the entity reset's
pre-wipe dump, the health check and the backup each learn the schema from the `kb.toml`
the process was told to read, and a command that was told to read none refuses to migrate
a second engine into `public`.
"""

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from kb_core import backup as B
from kb_core import healthcheck, reset_entities
from kb_core.config import Database, EngineConfig, Secret
from kb_core.db import SchemaRefusal, open_pool
from kb_core.domain import NodeRecord
from kb_core.engine import Engine
from kb_core.identity import node_id
from kb_core.knowledge_base import KnowledgeBase
from kb_core.registry import default_registry
from tests import test_backup
from tests.conftest import TEST_DATABASE_URL
from tests.legacy_policy import LEGACY_POLICY
from tests.schema_db import (
    needs_superuser,
    outside_snapshot,
    scratch_database,
    shared_database,
    starting_in_public,
)


@pytest.fixture
def store(schema_db):
    """A KnowledgeBase over the migrated engine schema, with the tables these tests write cleared."""
    with schema_db.pool.connection() as conn:
        conn.execute("TRUNCATE nodes CASCADE")
        conn.execute("TRUNCATE mcp_trace CASCADE")
    return KnowledgeBase(schema_db.pool, default_registry(), policy=LEGACY_POLICY, schema="kb")


def _note(eid, slug, parent="A"):
    return NodeRecord(source="obsidian", external_id=eid, type="note", content="c", slug=slug,
                      parent_path=parent)


def _config(url, mode="managed"):
    return EngineConfig(database=Database(url=Secret.value(url), schema="kb", mode=mode))


def _hand_set(url, path):
    """A pool as a host application would open it for itself: a plain pool, with the search
    path put on every connection by the host (here through its own connection options)."""
    return open_pool(make_conninfo(url, options=f"-c search_path={path}"), max_size=1)


def _assert_still_the_owners(pool, path):
    """An adopted pool is checked and never reconfigured: after `Engine.open` accepted or
    refused it, its connection still has the path its owner gave it and no transaction
    left open. `max_size=1`, so this is the connection the check ran on."""
    with pool.connection() as conn:
        # Before any statement of this test's own, which would open a transaction.
        assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
        assert conn.execute("SHOW search_path").fetchone()["search_path"] == path


def test_reidentify_carries_every_referrer_inside_a_dedicated_schema(store, schema_db):
    a = store.upsert(_note("A/x.md", "x"))
    b = store.upsert(_note("A/y.md", "y"))
    count = "SELECT count(*) AS n FROM pg_constraint WHERE confrelid = 'kb.nodes'::regclass AND contype = 'f'"
    with schema_db.pool.connection() as c:
        c.execute("INSERT INTO edges (source_id, target_id, relation_type) VALUES (%s, %s, 'relates_to')",
                  (a.id, b.id))
        c.execute("INSERT INTO node_processing (node_id, task, status, queued_at, updated_at) "
                  "VALUES (%s, 'recrawl', 'pending', now(), now())", (a.id,))
        before = c.execute(count).fetchone()["n"]
    assert store.reidentify([(a.id, "stable-1")]) == 1
    new_id = node_id("obsidian", "stable-1")
    assert store.get(a.id) is None and store.get(new_id).path == a.path
    with schema_db.pool.connection() as c:
        assert c.execute("SELECT count(*) AS n FROM edges WHERE source_id = %s AND target_id = %s",
                         (new_id, b.id)).fetchone()["n"] == 1
        assert c.execute("SELECT count(*) AS n FROM node_processing WHERE node_id = %s",
                         (new_id,)).fetchone()["n"] == 1
        assert c.execute(count).fetchone()["n"] == before > 0      # every foreign key was put back


def test_the_enrichment_projection_writes_inside_the_engine_schema(store, schema_db):
    n = store.upsert(NodeRecord(source="agent", external_id="m1", type="note", content="hello world",
                                slug="hello", parent_path=""))
    store.flag_stale_enrichment()                                   # fires kb_project_enrichment
    with schema_db.pool.connection() as c:
        row = c.execute("SELECT status FROM kb.node_processing WHERE node_id = %s AND task = 'enrichment'",
                        (n.id,)).fetchone()
    assert row["status"] == "pending"


def test_rebuild_turns_runs_inside_the_engine_schema(store):
    store.log_trace(tool="get_memory", args={"id": "x"}, latency_ms=5, session_id="s1")
    store.log_trace(tool="get_memory", args={"id": "y"}, latency_ms=5, session_id="s1")
    assert store.rebuild_turns() == 0                               # calls mcp_trace_rebuild_turns
    assert len(store.trace_recent()) == 2


def test_the_table_browser_lists_and_reads_only_the_engine_schema(store, schema_db):
    with psycopg.connect(schema_db.url, autocommit=True) as c:
        c.execute("CREATE TABLE IF NOT EXISTS public.host_orders (id int PRIMARY KEY, note text)")
    try:
        listed = store.browse_tables()
        assert {t["schema"] for t in listed} == {"kb"} and "nodes" in {t["name"] for t in listed}
        assert store.browse_table_page("kb", "nodes", limit=5, offset=0)["total"] == 0
        assert store.browse_table_page("public", "host_orders", limit=5, offset=0) is None
        unrestricted = KnowledgeBase(schema_db.pool, default_registry(), policy=LEGACY_POLICY)
        assert "public" in {t["schema"] for t in unrestricted.browse_tables()}     # the control
    finally:
        with psycopg.connect(schema_db.url, autocommit=True) as c:
            c.execute("DROP TABLE IF EXISTS public.host_orders")


def test_an_engine_opens_migrates_and_serves_from_its_schema():
    needs_superuser()                                               # the engine creates vector here
    with scratch_database("engine", extensions=()) as url:
        with Engine.open(_config(url), policy=LEGACY_POLICY, env={}) as eng:
            assert eng.migrate()[0] == "0001_init" and eng.migrate() == []
            node = eng.kb.upsert(NodeRecord(source="agent", external_id="e", type="note",
                                            content="body", slug="e"))
            assert eng.kb.get(node.id).content == "body"
            with eng.pool.connection() as conn:
                assert conn.execute("SELECT to_regclass('nodes')::oid = 'kb.nodes'::regclass::oid AS same"
                                    ).fetchone()["same"]
                assert conn.execute("SELECT to_regclass('public.nodes') AS t").fetchone()["t"] is None


def test_an_adopted_pool_must_already_be_on_the_engine_path(schema_db):
    Engine.open(_config(schema_db.url), pool=schema_db.pool, policy=LEGACY_POLICY, env={})
    plain = open_pool(schema_db.url, max_size=1)
    try:
        with pytest.raises(SchemaRefusal) as e:
            Engine.open(_config(schema_db.url), pool=plain, env={})
        assert e.value.kind == "path-not-set"
    finally:
        plain.close()


def test_an_adopted_pool_is_refused_for_a_role_that_reaches_host_tables():
    """Being on the path is not enough. The host application's own role, with the path set
    by hand, would have every name the engine schema lacks resolve to a host table it owns:
    the case the start-up check exists for, whoever opened the pool."""
    with shared_database("adopthost", engine_schema=False) as db:
        before = outside_snapshot(db.admin)
        hand = _hand_set(db.host, "kb,public")
        try:
            with pytest.raises(SchemaRefusal) as e:
                Engine.open(_config(db.host, mode="integrated"), pool=hand, env={})
            assert e.value.kind == "host-relations" and "public.nodes" in str(e.value)
            assert not hand.closed                                  # it is still its owner's
            _assert_still_the_owners(hand, "kb,public")
        finally:
            hand.close()
        assert outside_snapshot(db.admin) == before


def test_an_adopted_pool_is_refused_beside_an_engine_install_in_public(pool):
    """A pool the engine opens in this database is refused with `legacy-install`; one it is
    handed must be too, or its migrate would build a second engine in `kb`."""
    hand = _hand_set(TEST_DATABASE_URL, "kb,public")
    try:
        with pytest.raises(SchemaRefusal) as e:
            Engine.open(_config(TEST_DATABASE_URL), pool=hand, env={})
        assert e.value.kind == "legacy-install"
        assert e.value.fix == 'Set schema = "public" under [database] in kb.toml.'
    finally:
        hand.close()
    with pool.connection() as conn:
        assert conn.execute(
            "SELECT 1 AS x FROM pg_namespace WHERE nspname = 'kb'").fetchone() is None


def test_every_schema_on_an_adopted_pools_path_is_checked_not_only_the_first():
    """The extensions have a schema of their own here, so the engine's own path is
    `kb, kb_ext` and holds nothing of the host's. A host that also left `public` on its
    pool's path has put its tables back within reach. The first open is the control: the
    same role on the engine's own path is accepted, so what refuses the second is the
    extra schema and nothing else."""
    needs_superuser()                                               # vector, outside public
    with shared_database("adoptextra", extensions=()) as db:
        with psycopg.connect(db.admin, autocommit=True) as c:
            c.execute("CREATE SCHEMA kb_ext")
            for name in ("ltree", "vector", "pg_trgm"):
                c.execute(sql.SQL("CREATE EXTENSION {} SCHEMA kb_ext").format(sql.Identifier(name)))
            c.execute(sql.SQL("GRANT USAGE ON SCHEMA kb_ext TO {}").format(
                sql.Identifier(db.host_role)))
            # The engine schema belongs to the engine role. Without this grant the host
            # role could use nothing in it, and is refused for that (`schema-usage`) before
            # its path is looked at.
            c.execute(sql.SQL("GRANT USAGE, CREATE ON SCHEMA kb TO {}").format(
                sql.Identifier(db.host_role)))
        config = _config(db.host, mode="integrated")
        exact = _hand_set(db.host, "kb,kb_ext")
        try:
            Engine.open(config, pool=exact, policy=LEGACY_POLICY, env={})
        finally:
            exact.close()
        wider = _hand_set(db.host, "kb,kb_ext,public")
        try:
            with pytest.raises(SchemaRefusal) as e:
                Engine.open(config, pool=wider, env={})
            assert e.value.kind == "host-relations"
            assert "public.nodes" in e.value.problem and '"public"' in e.value.problem
            assert '"kb", "kb_ext"' in e.value.fix                 # the path it should be on
        finally:
            wider.close()


@pytest.mark.parametrize("extensions", [("ltree", "vector", "pg_trgm"), ()])
def test_an_adopted_pool_must_also_search_the_schema_the_extensions_live_in(extensions):
    """On `kb` alone a `vector` column or an `ltree` operator does not resolve, so the
    migration files would stop half-way on a driver error. With none installed (the second
    case) a managed engine creates them in `public`, which the path has to name just the
    same."""
    with scratch_database("adoptext", extensions=extensions) as url:
        alone = _hand_set(url, "kb")
        try:
            with pytest.raises(SchemaRefusal) as e:
                Engine.open(_config(url), pool=alone, env={})
            assert e.value.kind == "path-not-set"
            assert 'schema "public"' in e.value.problem and '"kb", "public"' in e.value.fix
            _assert_still_the_owners(alone, "kb")
        finally:
            alone.close()
        both = _hand_set(url, "kb,public")
        try:
            Engine.open(_config(url), pool=both, policy=LEGACY_POLICY, env={})
            _assert_still_the_owners(both, "kb,public")
        finally:
            both.close()
        with psycopg.connect(url) as c:                             # and nothing was created
            assert c.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'kb'").fetchone() is None
            assert len(c.execute("SELECT 1 FROM pg_extension WHERE extname = ANY(%s)",
                                 (["ltree", "vector", "pg_trgm"],)).fetchall()) == len(extensions)


def test_a_command_given_only_a_dsn_takes_the_schema_from_the_named_kb_toml(schema_db, tmp_path):
    p = tmp_path / "kb.toml"
    p.write_text("[embedding]\nenabled = false\n")                  # [database] left at its default, kb
    with Engine.open(dsn=schema_db.url, env={"KB_CONFIG": str(p)}) as eng:
        assert eng.schema == "kb"
        with eng.pool.connection() as conn:
            assert conn.execute("SELECT count(*) AS n FROM nodes").fetchone()["n"] >= 0


def test_a_command_started_without_the_config_builds_no_second_engine_in_public(schema_db):
    """The other half of the test above: the same command with `KB_CONFIG` not exported is
    an install in `public`. It is not checked when it opens, as no such install is, but
    its migrate refuses, naming the schema the engine really lives in."""
    with Engine.open(dsn=starting_in_public(schema_db.url), policy=LEGACY_POLICY, env={}) as eng:
        assert eng.schema == "public"
        with pytest.raises(SchemaRefusal) as e:
            eng.migrate()
        assert e.value.kind == "install-elsewhere" and '"kb"' in str(e.value)
    with psycopg.connect(schema_db.url) as c:
        assert c.execute("SELECT to_regclass('public.schema_migrations')").fetchone()[0] is None


def test_the_entity_reset_dumps_only_the_schema_the_engine_lives_in(schema_db, tmp_path,
                                                                    monkeypatch, capsys):
    p = tmp_path / "kb.toml"
    p.write_text("[embedding]\nenabled = false\n")
    monkeypatch.setenv("KB_CONFIG", str(p))
    monkeypatch.delenv("KB_POLICY_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)                                     # no policy file lying around
    seen = {}

    def backup(dsn, **kwargs):
        seen.update(kwargs)
        return "the-dump"
    monkeypatch.setattr(reset_entities, "_backup", backup)
    assert reset_entities.main(["--database-url", schema_db.url, "--yes", "--no-requeue"]) == 0
    assert seen["schema"] == "kb" and "Backup written: the-dump" in capsys.readouterr().out


def test_the_health_check_reads_the_schema_from_the_named_kb_toml(schema_db, tmp_path, monkeypatch):
    """The session starts in `public`, so only the schema read from the file can lead the
    probe to the engine's tables: the suite's role may be named like the engine schema, and
    its default path would then find them whether or not the file was read. The first call
    is the control: with no file named, the same probe sees no tables at all."""
    dsn = starting_in_public(schema_db.url)
    monkeypatch.delenv("KB_CONFIG", raising=False)
    with pytest.raises(psycopg.errors.UndefinedTable):
        healthcheck._db_signals([], [], {}, dsn=dsn)
    p = tmp_path / "kb.toml"
    p.write_text("[embedding]\nenabled = false\n")
    monkeypatch.setenv("KB_CONFIG", str(p))
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=dsn)
    assert "enrichment_failed" in info


def test_kb_backup_run_scopes_the_owner_database_from_the_named_kb_toml(tmp_path, monkeypatch):
    p = tmp_path / "kb.toml"
    p.write_text("[embedding]\nenabled = false\n")
    monkeypatch.setenv("KB_CONFIG", str(p))
    seen = {}

    def report(registry, **kwargs):
        seen.update(kwargs)
        return B.BackupReport()
    monkeypatch.setattr(B, "run_backups_report", report)
    monkeypatch.setattr(B, "load_registry", test_backup._registry)
    monkeypatch.setenv("KB_BACKUP_AGE_RECIPIENT", "age1example")
    monkeypatch.setenv("KB_BACKUP_DIR", str(tmp_path / "out"))
    assert B.main(["run"]) == 0 and seen["owner_schema"] == "kb"
