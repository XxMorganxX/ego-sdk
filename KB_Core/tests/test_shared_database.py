"""An engine sharing a host application's database.

The host's tables live in `public`, owned by another role, and three of them carry names
the engine also uses. The engine connects as a role that owns only schema `kb`. It must
migrate, ingest, back up and restore without creating, reading, altering or dumping
anything outside `kb`. It may not read the host's tables at all, so any read would raise.

Everything here goes through `Engine`, the way a host application would use it: these are
the pieces the other test files pin one at a time (the search path, the start-up check,
the migration, the dump and the restore), run together against one database. The last test
is the other half of the promise: an install that already lives in `public` is opened with
nothing about its connections or its database changed.
"""

import subprocess
from pathlib import Path

import psycopg
import pytest
from pydantic import BaseModel

from kb_core import backup as B
from kb_core.config import Database, EngineConfig, Secret, Source
from kb_core.db import SchemaRefusal
from kb_core.domain import NodeRecord
from kb_core.engine import Engine
from kb_core.ingest.daemon import build_jobs
from kb_core.ingest.scheduler import IngestScheduler
from tests.conftest import TEST_DATABASE_URL
from tests.legacy_policy import LEGACY_POLICY
from tests.schema_db import outside_snapshot, shared_database


class Tickets:
    """A pull connector whose corpus is whatever the test puts in `LIVE`."""

    LIVE: list[str] = []

    class Options(BaseModel):
        ids: list[str]

    def __init__(self, options):
        self.options = options

    def fetch(self):
        for i in self.LIVE:
            yield NodeRecord(source=self.source, external_id=i, type="note",
                             content=f"ticket {i}", slug=i)


def _config(url):
    """One pulled source and one pushed source, in schema `kb`, in a database whose
    extensions an administrator installed (the engine role could not create them)."""
    return EngineConfig(
        database=Database(url=Secret.value(url), schema="kb", mode="integrated"),
        sources=[Source(name="tickets", connector=Tickets, every="tick", enrich=False,
                        options={"ids": []}),
                 Source(name="orders", connector="kb_core.connectors:RecordDecoder",
                        every="tick", enrich=False)])


def _age_stand_in(argv, **kw):
    """`age` replaced by cp and cat: the archive under test is the plain `pg_dump` one."""
    if argv[0] == "age" and "--recipient" in argv:
        argv = ["cp", argv[-1], argv[argv.index("--output") + 1]]
    elif argv[0] == "age":
        argv = ["cat", argv[-1]]
    return subprocess.run(argv, **kw)


def _one_tick(eng):
    """One heartbeat of the ingest daemon's source jobs: every pull, every inbox drain."""
    lines, errors = [], []

    def on_error(name, exc):
        errors.append((name, repr(exc)))

    # The meaning gate is switched off for the build: with it on, build_jobs constructs a
    # model router and resolves a prompt, and a tick of the source jobs needs neither.
    jobs = [j for j in build_jobs(eng.kb, eng.pool, eng.sources(), log=lines.append,
                                  env={"KB_INSTANCE_MEANING_GATE": "off"})
            if j.lane == "fast"]
    ran = IngestScheduler(jobs, on_error=on_error).tick()
    return sorted(ran), errors, lines


def test_an_engine_shares_a_database_without_touching_anything_outside_its_schema(tmp_path):
    if not Path(B.pg_bin("pg_dump")).exists():
        pytest.skip(f"no pg_dump at {B.pg_bin('pg_dump')}")
    with shared_database("accept") as db:
        before = outside_snapshot(db.admin)
        Tickets.LIVE = ["t1", "t2"]
        with Engine.open(_config(db.engine), policy=LEGACY_POLICY, env={}) as eng:
            applied = eng.migrate()
            assert applied[0] == "0001_init" and eng.migrate() == []
            eng.push("orders", external_id="o1",
                     payload={"external_id": "o1", "title": "Order 1"})
            ran, errors, lines = _one_tick(eng)
            assert ran == ["orders", "tickets"] and errors == []
            assert all("errors=0" in line for line in lines if line.startswith("[ingestd] "))
            assert eng.kb.external_ids_for_source("tickets") == {"t1", "t2"}
            assert eng.kb.external_ids_for_source("orders") == {"o1"}
            with eng.pool.connection() as conn:               # the names resolve inside kb
                for name in ("nodes", "schema_migrations", "entities"):
                    assert conn.execute(
                        "SELECT to_regclass(%s)::oid = to_regclass(%s)::oid AS same",
                        (name, f"kb.{name}")).fetchone()["same"]
            dump = B.dump_encrypted(db.engine, tmp_path / "db" / "x.dump.age", recipient="r",
                                    run=_age_stand_in, schema=eng.schema)
            with eng.pool.connection() as conn:
                conn.execute("TRUNCATE nodes CASCADE")
        assert outside_snapshot(db.admin) == before           # after migrate, tick and dump
        listing = subprocess.run([B.pg_bin("pg_restore"), "--list", str(dump)],
                                 check=True, capture_output=True).stdout.splitlines()
        assert B.archive_schema(listing) == "kb"
        assert not any(b" EXTENSION " in ln for ln in listing)
        text = subprocess.run([B.pg_bin("pg_restore"), "-f", "-", str(dump)],
                              check=True, capture_output=True).stdout
        assert b"ticket t1" in text and b"host-sentinel" not in text
        assert B.restore(dump, into_dsn=db.engine, identity=tmp_path / "k",
                         run=_age_stand_in) == []
        with Engine.open(_config(db.engine), policy=LEGACY_POLICY, env={}) as eng:
            assert eng.kb.external_ids_for_source("tickets") == {"t1", "t2"}
            assert eng.kb.external_ids_for_source("orders") == {"o1"}
            assert eng.migrate() == []
        with psycopg.connect(db.admin) as c:
            assert c.execute("SELECT pg_get_userbyid(nspowner) FROM pg_namespace "
                             "WHERE nspname = 'kb'").fetchone()[0] == db.engine_role
            assert c.execute("SELECT count(*) FROM pg_extension e JOIN pg_namespace n "
                             "ON n.oid = e.extnamespace WHERE n.nspname = 'kb'").fetchone()[0] == 0
        assert outside_snapshot(db.admin) == before           # after the restore


@pytest.mark.parametrize("who", ["host", "admin"])
def test_the_role_that_owns_the_host_tables_is_refused_before_anything_is_created(who):
    with shared_database(f"refused_{who}", engine_schema=False) as db:
        before = outside_snapshot(db.admin)
        with pytest.raises(SchemaRefusal) as e:
            Engine.open(_config(getattr(db, who)), env={})
        assert e.value.kind == "host-relations" and "public.nodes" in str(e.value)
        with psycopg.connect(db.admin) as c:
            assert c.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'kb'").fetchone() is None
        assert outside_snapshot(db.admin) == before


def test_an_existing_public_database_boots_exactly_as_before(pool):
    probe = ("SELECT (SELECT count(*) FROM schema_migrations), "
             "(SELECT string_agg(extname || ':' || extnamespace::regnamespace::text, ',' "
             "                   ORDER BY extname) FROM pg_extension)")
    with psycopg.connect(TEST_DATABASE_URL) as plain:
        default_path = plain.execute("SHOW search_path").fetchone()[0]
        state = plain.execute(probe).fetchone()
    with Engine.open(dsn=TEST_DATABASE_URL, max_size=1, env={}) as eng:
        assert eng.schema == "public" and eng.migrate() == []
        assert eng.pool.conninfo == TEST_DATABASE_URL
        with eng.pool.connection() as conn:
            assert conn.execute("SHOW search_path").fetchone()["search_path"] == default_path
    with psycopg.connect(TEST_DATABASE_URL) as plain:
        assert plain.execute(probe).fetchone() == state
        assert plain.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'kb'").fetchone() is None
