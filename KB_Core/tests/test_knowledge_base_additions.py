"""What `KnowledgeBase` gained for the memory API, and that none of it changes a default.

Three keywords, each defaulting to what the method always did:

- `search(..., track_access=True)`: False records no access, so a search writes nothing;
- `list(..., after=None)`: a path, for keyset paging in the order `ORDER BY path` gives;
- `delete(..., reconcile=True)`: False leaves the entity sweep to the caller;

and one method, `add_note`, the write of a note a program keeps under a key: an agent
note labelled from its id, filed only under folders and never under `entities`, never
moved away from nodes filed beneath it, and stamped with the time of its first write.

Every test runs against the suite's test database; every note, folder and name is
invented.
"""
from contextlib import contextmanager
from datetime import datetime, timezone

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from kb_core.db import open_pool
from kb_core.domain import AGENT_SOURCE, NodeRecord
from kb_core.identity import node_id
from kb_core.knowledge_base import _COLUMNS, KnowledgeBase, PathConflict
from kb_core.registry import default_registry
from kb_core.validation import ValidationError
from tests.conftest import TEST_DATABASE_URL
from tests.legacy_policy import LEGACY_POLICY


def _rec(**over):
    base = dict(source="agent", external_id="m1", type="note",
                content="body", slug="m1", title="T")
    base.update(over)
    return NodeRecord(**base)


def _label(key: str) -> str:
    return "m_" + node_id(AGENT_SOURCE, key).hex


def _row(pool, nid):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT path::text AS path, access_count, last_accessed_at, xmin::text AS xmin, "
            "source_created_at, source_updated_at, enrichment_status "
            "FROM nodes WHERE id = %s", (nid,)).fetchone()


def _node_count(pool) -> int:
    with pool.connection() as conn:
        return conn.execute("SELECT count(*) AS n FROM nodes").fetchone()["n"]


def _orphanable_instance(kb, note, name="Avery"):
    """An instance of the category `people` whose only support is `note`."""
    kb.stage_entity_candidate(note.id, "people", name)
    kb.promote_entity("people", name)
    assert name in [e.canonical_name for e in kb.instances_of("people")]


# ---- the defaults ---------------------------------------------------------------------------

def test_the_new_keywords_default_to_the_old_behaviour(kb, pool):
    # search still records an access on every hit.
    hit = kb.upsert(_rec(external_id="s1", slug="s1", content="harbour tide ledger"))
    assert [r.node.id for r in kb.search("tide ledger")] == [hit.id]
    assert _row(pool, hit.id)["access_count"] == 1
    assert _row(pool, hit.id)["last_accessed_at"] is not None

    # list with no `after` returns every row, in path order, limit and offset as before.
    for slug, parent in (("b", "shelf"), ("a", "shelf"), ("c", "shelf.inner"), ("z", "")):
        kb.upsert(_rec(external_id=f"l_{slug}", slug=slug, parent_path=parent))
    every = kb.list(limit=1000)
    assert every == kb.list(limit=1000, after=None)
    assert [n.path for n in every] == sorted(n.path for n in every)
    assert kb.list(limit=2, offset=1) == every[1:3]

    # upsert still accepts any parent: beneath a note, and beneath an entity instance.
    owner = kb.upsert(_rec(external_id="owner", slug="owner", parent_path="box"))
    child = kb.upsert(_rec(external_id="child", slug="child", parent_path=owner.path))
    assert child.parent_id == owner.id
    support = kb.upsert(_rec(external_id="support", slug="support"))
    _orphanable_instance(kb, support, name="Rowan")
    instance = kb.instances_of("people")[0].node
    under_entity = kb.upsert(_rec(external_id="ue", slug="ue", parent_path=instance.path))
    assert under_entity.parent_id == instance.id
    kb.delete(under_entity.id, reconcile=False)

    # delete still sweeps an instance its memory was the only support of.
    kb.delete(support.id)
    assert kb.instances_of("people") == []


class _Recorded:
    """A pool stand-in that hands out the real pool's connections and keeps the text of
    every statement run on them, in order."""

    def __init__(self, pool) -> None:
        self._pool = pool
        self.statements: "list[str]" = []

    @contextmanager
    def connection(self, *args, **kwargs):
        recorded = self.statements

        class _Conn:
            def __init__(self, conn) -> None:
                self._conn = conn

            def execute(self, query, params=None, **kw):
                recorded.append(str(query))
                return self._conn.execute(query, params, **kw)

            def __getattr__(self, name):
                return getattr(self._conn, name)

        with self._pool.connection(*args, **kwargs) as conn:
            yield _Conn(conn)


# The statement `list` sent before `after` existed, byte for byte.
_OLD_LIST_STATEMENT = f"""
                SELECT {_COLUMNS} FROM nodes
                WHERE (%(under)s::ltree IS NULL OR path <@ %(under)s::ltree)
                  AND (%(source)s::text IS NULL OR source = %(source)s::text)
                  AND (%(type)s::text IS NULL OR type = %(type)s::text)
                  AND (%(tags)s::text[] IS NULL OR tags @> %(tags)s::text[])
                  AND (%(kind)s::text IS NULL OR doc_kind = %(kind)s::text)
                ORDER BY path
                LIMIT %(limit)s OFFSET %(offset)s
                """


def test_the_defaults_send_the_statements_they_always_sent(kb, pool):
    """The live install runs these methods with no new keyword; what reaches Postgres is
    then the same text as before, and the same steps: an access recorded after a search,
    a sweep after a delete."""
    kept = kb.upsert(_rec(external_id="s1", slug="s1", content="harbour tide ledger"))
    gone = kb.upsert(_rec(external_id="s2", slug="s2", content="another note"))
    recorded = _Recorded(pool)
    spy = KnowledgeBase(recorded, default_registry(), policy=LEGACY_POLICY)

    spy.list()
    assert recorded.statements[-1] == _OLD_LIST_STATEMENT
    spy.list(after="s1")
    assert recorded.statements[-1] != _OLD_LIST_STATEMENT

    recorded.statements.clear()
    spy.search("tide ledger")
    assert recorded.statements[-1].startswith("UPDATE nodes SET access_count")
    recorded.statements.clear()
    spy.search("tide ledger", track_access=False)
    assert not any(s.startswith("UPDATE") for s in recorded.statements)

    recorded.statements.clear()
    spy.delete(gone.id)
    assert any("DELETE FROM nodes n" in s for s in recorded.statements)    # the sweep ran
    assert kb.get(kept.id) is not None


# ---- search(track_access) -------------------------------------------------------------------

def test_search_with_tracking_off_writes_nothing(kb, pool):
    hit = kb.upsert(_rec(external_id="s1", slug="s1", content="harbour tide ledger"))
    before = _row(pool, hit.id)
    results = kb.search("tide ledger", track_access=False)
    assert [r.node.id for r in results] == [hit.id]
    after = _row(pool, hit.id)
    assert (after["access_count"], after["last_accessed_at"]) == (0, None)
    assert after["xmin"] == before["xmin"]              # the row was not rewritten at all

    # On connections that may not write, the search still runs with tracking off, and
    # the default (which records accesses) is refused: the switch is the only write.
    readonly = make_conninfo(TEST_DATABASE_URL,
                             options="-c default_transaction_read_only=on")
    ro_pool = open_pool(readonly, max_size=2)
    try:
        ro_kb = KnowledgeBase(ro_pool, default_registry(), policy=LEGACY_POLICY)
        assert [r.node.id for r in ro_kb.search("tide ledger", track_access=False)] == [hit.id]
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            ro_kb.search("tide ledger")
    finally:
        ro_pool.close()
    assert _row(pool, hit.id)["access_count"] == 0


# ---- list(after) ----------------------------------------------------------------------------

def test_list_after_is_a_keyset(kb):
    # Paths chosen so that ltree order and the order `list` returns disagree: `list`
    # orders by the text it selects (`path::text AS path`), in the database's collation,
    # where `a0` and `a_b` interleave with `a.b`, and `A` with `a`; ltree puts `A` first
    # and `a.b` before `a0`. A predicate that compared ltrees would skip or repeat rows.
    for slug, parent in (("b", "a"), ("c", "a.b"), ("x", "a0"), ("y", "a_b"), ("q", "A"),
                         ("n1", "notes"), ("n2", "notes"), ("n3", "notes.deep")):
        kb.upsert(_rec(external_id=f"{parent}.{slug}", slug=slug, parent_path=parent))
    every = kb.list(limit=1000)
    paths = [n.path for n in every]

    # Following `after` page by page visits each row exactly once, in path order.
    seen, cursor = [], None
    while True:
        page = kb.list(limit=3, after=cursor)
        if not page:
            break
        seen.extend(n.path for n in page)
        cursor = page[-1].path
    assert seen == paths

    # `after=p` is exactly the rows that sort after p, alone and with the other filters.
    for i, p in enumerate(paths):
        assert [n.path for n in kb.list(limit=1000, after=p)] == paths[i + 1:]
    notes = [n.path for n in kb.list(under="notes", type="note", limit=1000)]
    assert [n.path for n in kb.list(under="notes", type="note", after=notes[0],
                                    limit=1)] == notes[1:2]
    assert kb.list(after=paths[-1]) == []


# ---- delete(reconcile) ----------------------------------------------------------------------

def test_delete_without_reconcile_leaves_the_sweep_to_the_caller(kb):
    note = kb.upsert(_rec(external_id="solo", slug="solo"))
    _orphanable_instance(kb, note)
    assert kb.delete(note.id, reconcile=False) == 1
    assert kb.get(note.id) is None
    assert [e.canonical_name for e in kb.instances_of("people")] == ["Avery"]   # not swept
    kb.reconcile_instances()
    assert kb.instances_of("people") == []


# ---- add_note -------------------------------------------------------------------------------

def test_add_note_refuses_a_parent_that_is_not_a_folder(kb, pool):
    note = kb.upsert(_rec(external_id="n1", slug="n1", parent_path="desk"))
    support = kb.upsert(_rec(external_id="support", slug="support"))
    _orphanable_instance(kb, support)
    instance = kb.instances_of("people")[0].node
    count = _node_count(pool)

    refused = (note.path, note.path + ".inner", instance.path, instance.path + ".inner",
               "entities", "entities.instances", "entities.instances.NewCo")
    for under in refused:
        with pytest.raises(ValidationError):
            kb.add_note(key=f"k:{under}", content="filed somewhere it must not be",
                        under=under)
        assert kb.get(node_id(AGENT_SOURCE, f"k:{under}")) is None, under
    assert _node_count(pool) == count                       # no row and no folder made
    assert kb.get_by_path(note.path + ".inner") is None
    assert kb.get_by_path("entities.instances.NewCo") is None

    # Nothing was filed beneath an entity, so collecting one and promoting another work.
    kb.delete(support.id)
    assert kb.instances_of("people") == []
    backer = kb.upsert(_rec(external_id="backer", slug="backer"))
    kb.stage_entity_candidate(backer.id, "people", "NewCo")
    assert kb.promote_entity("people", "NewCo").canonical_name == "NewCo"
    assert kb.reconcile_instances() == 0

    # A folder is a fine parent, and so is the root.
    filed = kb.add_note(key="ok", content="filed under a folder", under="desk")
    assert filed.path == f"desk.{_label('ok')}"
    assert kb.add_note(key="top", content="at the root").path == _label("top")


def test_add_note_moves_a_leaf_and_refuses_a_parent(kb):
    first = kb.add_note(key="k1", content="travelling note", under="one")
    moved = kb.add_note(key="k1", content="travelling note", under="two")
    assert moved.id == first.id and moved.path == f"two.{_label('k1')}"
    assert kb.get_by_path(first.path) is None

    child = kb.upsert(_rec(external_id="child", slug="child", parent_path=moved.path))
    with pytest.raises(PathConflict):
        kb.add_note(key="k1", content="travelling note, edited", under="three")
    kept = kb.get(moved.id)
    assert (kept.path, kept.content) == (moved.path, "travelling note")   # nothing written
    assert kb.get_by_path("three") is None                              # no folder made
    assert kb.get(child.id).path == f"{moved.path}.child"
    # Without a move the note can still be rewritten in place.
    assert kb.add_note(key="k1", content="edited in place", under="two").content == \
        "edited in place"


def test_add_note_keeps_the_first_write_time(kb, pool):
    first = kb.add_note(key="clock", content="first words")
    created, updated = first.source_created_at, first.source_updated_at
    assert created is not None and created == updated

    second = kb.add_note(key="clock", content="second words")
    assert second.source_created_at == created
    assert second.source_updated_at > updated

    same = kb.add_note(key="clock", content="second words")   # nothing changed: no rewrite
    assert same.source_updated_at == second.source_updated_at

    # A note first written with no time (as an MCP agent's add_memory writes it) gains one
    # only when its content changes.
    kb.upsert(_rec(external_id="untimed", slug="untimed", content="old words"))
    nid = node_id(AGENT_SOURCE, "untimed")
    kb.add_note(key="untimed", content="old words", title="T")
    assert _row(pool, nid)["source_created_at"] is None
    before = datetime.now(timezone.utc)
    kb.add_note(key="untimed", content="new words", title="T")
    stamped = _row(pool, nid)
    assert stamped["source_created_at"] is not None
    assert stamped["source_created_at"] >= before


def test_add_note_writes_a_pending_agent_note_once(kb, pool):
    note = kb.add_note(key="inbox-1", content="call the harbour office", title="Call",
                       under="inbox", tags=["todo"], summary="a call", uri="https://example.com/1")
    nid = node_id(AGENT_SOURCE, "inbox-1")
    assert note.id == nid
    assert (note.source, note.type, note.external_id) == (AGENT_SOURCE, "note", "inbox-1")
    assert note.slug == _label("inbox-1") and note.path == f"inbox.{_label('inbox-1')}"
    assert (note.title, note.tags, note.summary, note.uri) == (
        "Call", ["todo"], "a call", "https://example.com/1")
    assert note.enrichment_status == "pending"
    assert kb.get_by_path("inbox").type == "folder"

    def created_events():
        with pool.connection() as conn:
            return conn.execute(
                "SELECT event FROM ingest_log WHERE node_id = %s ORDER BY id",
                (nid,)).fetchall()

    assert [r["event"] for r in created_events()] == ["node_created"]
    xmin, writes = _row(pool, nid)["xmin"], kb.node_writes()
    again = kb.add_note(key="inbox-1", content="call the harbour office", title="Call",
                        under="inbox", tags=["todo"], summary="a call",
                        uri="https://example.com/1")
    assert again == note
    assert _row(pool, nid)["xmin"] == xmin and kb.node_writes() == writes
    assert [r["event"] for r in created_events()] == ["node_created"]


def test_add_note_refuses_blank_content(kb):
    with pytest.raises(ValidationError):
        kb.add_note(key="blank", content="   ")
    assert kb.get(node_id(AGENT_SOURCE, "blank")) is None


def _exclude_folder(kb, path):
    """Materialize `path` as a folder (via a throwaway child note) and flag it excluded."""
    kb.upsert(_rec(external_id=f"_ph:{path}", slug="_ph", parent_path=path))
    kb.set_analysis_excluded(kb.get_by_path(path).id, True)


def test_add_note_reconciles_an_excluded_boundary_like_upsert(kb, pool):
    _exclude_folder(kb, "completed")
    cls = kb.upsert_entity_class("people")
    note = kb.add_note(key="task", content="ask Avery about the ledger", under="todos")
    kb.link_entity(note.id, cls.node.id, "belongs_to")
    _orphanable_instance(kb, note)
    assert kb.entities_of(note.id)

    # Into the excluded folder: influence retracted, the orphaned instance collected.
    kb.add_note(key="task", content="ask Avery about the ledger", under="completed")
    assert kb.entities_of(note.id) == []
    assert kb.instances_of("people") == []

    # And back out: the note is queued for a fresh pass, as upsert does.
    with pool.connection() as conn:
        conn.execute("UPDATE nodes SET enrichment_status = 'done', enriched_hash = 'h' "
                     "WHERE id = %s", (note.id,))
    kb.add_note(key="task", content="ask Avery about the ledger", under="todos")
    assert _row(pool, note.id)["enrichment_status"] == "pending"
