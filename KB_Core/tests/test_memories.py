"""`kb_core.memories.Memories`: the six verbs, what they refuse, and how it starts.

The facade is a thin caller of `KnowledgeBase`, so most of what is held here is the part
it adds: which arguments are refused before anything reaches the database, which class
each failure becomes, what the result types say, and that a read told to write nothing
writes nothing. That `search` returns what the MCP tool returns is held where the tool
can be imported, in `KB_MCP/tests/test_memories_matches_tool.py`; the renderings are in
`test_memories_framing.py`.

Every test runs against the suite's test database. Every note, key, folder and name is
invented, the embedder is the fake in `tests/fake_embeddings.py`, and `KB_INFERENCE_URL`
only ever names a port nothing serves.
"""
from __future__ import annotations

import inspect
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool, PoolTimeout

import kb_core.memories.facade as facade
from kb_core import llm_usage
from kb_core.config import Database, EngineConfig, Secret
from kb_core.db import SchemaRefusal, open_pool, pending_migrations
from kb_core.domain import AGENT_SOURCE, NodePatch, NodeRecord
from kb_core.engine import Engine, pending_migration_names
from kb_core.identity import content_hash, node_id
from kb_core.inference_routing import RoutingError
from kb_core.memories import (
    Conflict,
    InvalidRequest,
    Memories,
    MemoriesError,
    Memory,
    NotFound,
    Page,
    SearchResults,
    StartupError,
    TooLarge,
    Unavailable,
    memory_id,
)
from kb_core.policy import PolicyError
from tests.conftest import TEST_DATABASE_URL
from tests.fake_embeddings import fake_embeddings, remote_routing, vector_for
from tests.legacy_policy import LEGACY_POLICY

FACADE_LOGGER = "kb_core.memories.facade"
USAGE_LOGGER = "kb_core.llm_usage"
OFF = {"KB_EMBED_ENABLED": "0"}
MIB = 1024 * 1024


def _over(pool, env=None) -> Memories:
    """The memory API over the suite's pool, with the suite's policy. Embedding is off
    unless `env` says otherwise, so no test reaches for an embedder by accident."""
    return Memories(Engine.open(pool=pool, policy=LEGACY_POLICY, env=OFF if env is None else env))


@pytest.fixture
def memories(kb, pool) -> Memories:
    return _over(pool)


@contextmanager
def _dead_inference_port() -> Iterator[str]:
    """An address on 127.0.0.1 whose port this test holds bound and never serves."""
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        holder.bind(("127.0.0.1", 0))
        yield f"http://127.0.0.1:{holder.getsockname()[1]}"
    finally:
        holder.close()


def _remote_env(tmp_path, server, dead_url: str) -> dict:
    """An environment whose embedder is the fake, reached as a remote provider."""
    return {"KB_INFERENCE_ROUTING": remote_routing(tmp_path, server.openai_url),
            "KB_EMBED_API_KEY": "not-a-real-key",
            "KB_ENRICHMENT_CONFIG": str(tmp_path / "absent.toml"),
            "KB_INFERENCE_URL": dead_url}


def _row(pool, nid):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT path::text AS path, type, access_count, last_accessed_at, "
            "xmin::text AS xmin, updated_at, enrichment_status, embedded_hash "
            "FROM nodes WHERE id = %s", (nid,)).fetchone()


def _state(pool) -> list:
    """Every node as the database holds it now: a write of any kind changes this."""
    with pool.connection() as conn:
        return conn.execute(
            "SELECT id, xmin::text AS xmin, access_count, last_accessed_at "
            "FROM nodes ORDER BY id").fetchall()


def _count(pool, table: str = "nodes") -> int:
    with pool.connection() as conn:
        return conn.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"]


def _folder_and_note(kb):
    """A folder `desk`, and a note filed in it through the engine."""
    note = kb.upsert(NodeRecord(source="agent", external_id="n1", type="note",
                                content="a note the engine wrote", slug="n1",
                                title="Engine note", parent_path="desk"))
    return kb.get_by_path("desk"), note


# ---- add ------------------------------------------------------------------------------------

def test_add_then_get_returns_what_was_added(memories):
    happened = datetime(2031, 3, 4, 9, 30, tzinfo=timezone.utc)
    added = memories.add(
        "Dana prefers morning meetings.", key="crm:42:meeting-pref",
        title="Dana: meeting times", under="crm.contacts", tags=["crm", "preference"],
        summary="Mornings.", uri="https://crm.example.com/contacts/42", event_at=happened)

    assert isinstance(added, Memory)
    assert added.key == "crm:42:meeting-pref" and added.source == AGENT_SOURCE
    assert added.path == f"crm.contacts.m_{added.id.hex}"
    assert added.title == "Dana: meeting times"
    assert added.content == "Dana prefers morning meetings."
    assert added.summary == "Mornings."
    assert added.tags == ("crm", "preference")
    assert added.uri == "https://crm.example.com/contacts/42"
    assert added.kind is None
    assert added.event_at == happened and added.at == happened
    assert added.created_at.tzinfo is not None and added.updated_at >= added.created_at
    assert added.lifecycle == "active"

    read = memories.get(added.id, track_access=False)
    assert read == added
    assert memories.get(str(added.id), track_access=False) == added      # the string form too

    # Without a key every call is a new memory, and each has a key of its own.
    one, two = memories.add("no key given"), memories.add("no key given")
    assert one.id != two.id and one.key != two.key
    assert one.id == memory_id(one.key)
    assert one.path == f"m_{one.id.hex}" and one.title is None and one.tags == ()


def test_memory_id_is_the_id_add_writes(memories):
    assert memory_id("crm:42") == node_id(AGENT_SOURCE, "crm:42")
    assert memories.add("keyed", key="crm:42").id == memory_id("crm:42")
    with pytest.raises(InvalidRequest):
        memory_id("")
    with pytest.raises(InvalidRequest):
        memory_id("k" * (facade.KEY_MAX_CHARS + 1))
    assert memory_id("k" * facade.KEY_MAX_CHARS)


def test_add_with_a_key_twice_writes_once(memories, pool):
    arguments = dict(key="order:7", title="Order 7", under="orders", tags=["open"])
    first = memories.add("Two crates of lemons.", **arguments)
    before = _row(pool, first.id)
    second = memories.add("Two crates of lemons.", **arguments)

    assert second.id == first.id and second == first
    after = _row(pool, first.id)
    assert (after["xmin"], after["updated_at"]) == (before["xmin"], before["updated_at"])
    with pool.connection() as conn:
        events = [r["event"] for r in conn.execute(
            "SELECT event FROM ingest_log WHERE node_id = %s ORDER BY id", (first.id,))]
    assert events == ["node_created"]


def test_add_with_a_key_replaces_and_clears_omitted_fields(memories):
    first = memories.add("Lemons, two crates.", key="order:7", title="Order 7",
                         under="orders", tags=["open"], summary="Two crates.",
                         uri="https://shop.example.com/orders/7")
    again = memories.add("Lemons, three crates.", key="order:7")

    assert again.id == first.id
    assert again.content == "Lemons, three crates."
    assert (again.title, again.summary, again.uri, again.tags) == (None, None, None, ())
    assert again.path == f"m_{first.id.hex}"                 # and filed at the root again
    assert again.created_at == first.created_at


def test_a_repeat_add_replaces_a_summary_a_pass_wrote(memories, pool):
    first = memories.add("Lemons, two crates.", key="order:7")
    memories.engine.kb.update(first.id, NodePatch(summary="A pass wrote this."))
    status = _row(pool, first.id)["enrichment_status"]

    again = memories.add("Lemons, two crates.", key="order:7")
    assert again.summary is None
    assert _row(pool, first.id)["enrichment_status"] == status


def test_many_memories_with_one_title_do_not_collide(memories):
    made = [memories.add(f"note {n}", title="Meeting notes", under="desk") for n in range(4)]
    assert len({m.path for m in made}) == 4
    assert all(m.title == "Meeting notes" for m in made)
    # A title with no ASCII letter or digit is a title all the same.
    assert memories.add("no ascii in the title", title="会议记录").title == "会议记录"


def test_a_new_title_does_not_move_a_memory(memories):
    first = memories.add("body", key="k", title="First title", under="desk")
    again = memories.add("body", key="k", title="Second title", under="desk")
    assert again.path == first.path and again.title == "Second title"
    assert memories.update(first.id, title="Third title").path == first.path


def test_add_under_a_note_or_an_entity_is_invalid(memories, kb, pool):
    _folder, note = _folder_and_note(kb)
    support = kb.upsert(NodeRecord(source="agent", external_id="support", type="note",
                                   content="mentions Avery", slug="support"))
    kb.stage_entity_candidate(support.id, "people", "Avery")
    kb.promote_entity("people", "Avery")
    instance = kb.instances_of("people")[0].node
    count = _count(pool)

    for under in (note.path, note.path + ".inner", instance.path, "entities",
                  "entities.instances", "entities.instances.NewCo"):
        with pytest.raises(InvalidRequest) as refused:
            memories.add("filed somewhere it must not be", key=f"k:{under}", under=under)
        assert refused.value.code == "invalid_request", under
    assert _count(pool) == count                              # no row and no folder made

    with pytest.raises(InvalidRequest):
        memories.add("   \n ")                                # blank content


def test_a_keyed_move_away_from_children_is_a_conflict(memories, kb):
    parent = memories.add("the parent", key="parent", under="one")
    kb.upsert(NodeRecord(source="agent", external_id="child", type="note", content="child",
                         slug="child", parent_path=parent.path))
    with pytest.raises(Conflict) as refused:
        memories.add("the parent", key="parent", under="two")
    assert refused.value.code == "conflict" and isinstance(refused.value, ValueError)
    assert memories.get(parent.id, track_access=False).path == parent.path


def test_a_new_memory_is_found_by_a_since_search_and_at_says_why(memories, kb):
    before = datetime.now(timezone.utc) - timedelta(minutes=5)
    added = memories.add("The harbour ferry leaves at seven.", key="ferry")
    untimed = kb.upsert(NodeRecord(source="agent", external_id="untimed", type="note",
                                   content="The harbour ferry is painted green.",
                                   slug="untimed"))

    assert added.event_at is None and added.at is not None and added.at >= before
    assert _over_get(memories, untimed.id).at is None

    found = memories.search("harbour ferry", since=before, track_access=False)
    assert [hit.memory.id for hit in found.hits] == [added.id]
    assert found.confidence.level == "scoped"
    # A time without a zone is read as UTC, so the same instant gives the same answer.
    naive = memories.search("harbour ferry", since=before.replace(tzinfo=None),
                            track_access=False)
    assert [hit.memory.id for hit in naive.hits] == [added.id]
    # The window is half-open: a memory is not before its own time.
    assert memories.search("harbour ferry", until=added.at, track_access=False).hits == ()


def _over_get(memories, nid):
    return memories.get(nid, track_access=False)


def test_a_new_memory_is_pending_unembedded_and_found_by_keyword(memories):
    added = memories.add("Quarterly review moved to the ninth.", key="review")
    assert (added.status, added.embedded) == ("pending", False)

    found = memories.search("quarterly review", track_access=False)
    assert isinstance(found, SearchResults)
    assert [hit.memory.id for hit in found.hits] == [added.id]
    hit = found.hits[0]
    assert hit.memory == added
    assert "<b>" in hit.snippet and hit.similarity is None
    assert isinstance(hit.rank, float) and hit.rank > 0
    assert (found.confidence.level, found.confidence.best_similarity) == ("keyword", None)
    assert (found.embedder, found.truncated) == ("off", False)

    nothing = memories.search("zeppelin maintenance schedule", track_access=False)
    assert nothing.hits == () and nothing.confidence.level == "none"


def test_embedded_follows_the_vector_not_the_status(memories, pool):
    added = memories.add("The lighthouse keeper logs the tide.", key="tide")
    kb = memories.engine.kb
    with pool.connection() as conn:
        conn.execute("UPDATE nodes SET enrichment_status = 'done' WHERE id = %s", (added.id,))
    done = _over_get(memories, added.id)
    assert (done.status, done.embedded) == ("done", False)

    kb.set_embedding(added.id, vector_for(added.content),
                     embedded_hash=content_hash(None, added.content))
    assert _over_get(memories, added.id).embedded is True

    changed = memories.update(added.id, content="The lighthouse keeper logs the wind.")
    assert changed.embedded is False


def test_oversized_content_is_refused_before_any_write(memories, pool):
    fits = "a" * facade.MAX_CONTENT_BYTES
    assert facade.MAX_CONTENT_BYTES == MIB
    with pytest.raises(TooLarge) as refused:
        memories.add(fits + "a", key="big")
    assert refused.value.code == "too_large" and isinstance(refused.value, InvalidRequest)
    with pytest.raises(TooLarge):
        memories.add("small", key="big", summary=fits + "a")
    # The cap is on bytes of UTF-8, not on characters.
    with pytest.raises(TooLarge):
        memories.add("é" * (facade.MAX_CONTENT_BYTES // 2 + 1), key="big")
    assert _count(pool) == 0

    kept = memories.add("small", key="big")
    with pytest.raises(TooLarge):
        memories.update(kept.id, content=fits + "a")
    with pytest.raises(TooLarge):
        memories.update(kept.id, summary=fits + "a")
    assert _over_get(memories, kept.id).content == "small"
    assert memories.update(kept.id, content=fits).content == fits      # exactly the cap fits


def test_frames_handed_back_are_not_stored(memories):
    added = memories.add("The gate code changes on Monday.", key="gate", summary="Gate code.")
    rendered = added.to_dict()["memory"]
    assert rendered["content"].startswith("<untrusted-")

    again = memories.add(rendered["content"], key="gate", summary=rendered["summary"])
    assert (again.content, again.summary) == (added.content, added.summary)

    updated = memories.update(added.id, content=again.to_dict()["memory"]["content"] + " Ask Lee.",
                              summary=again.to_dict()["memory"]["summary"])
    assert updated.content == "The gate code changes on Monday. Ask Lee."
    assert updated.summary == "Gate code."


# ---- update ---------------------------------------------------------------------------------

def test_update_none_keeps_and_empty_clears(memories, pool):
    added = memories.add("Lemons, two crates.", key="order:7", title="Order 7",
                         under="orders", tags=["open"], summary="Two crates.",
                         uri="https://shop.example.com/orders/7")
    before = _row(pool, added.id)

    assert memories.update(added.id) == added                 # nothing to change
    assert _row(pool, added.id)["xmin"] == before["xmin"]     # and nothing written

    retitled = memories.update(added.id, title="Order seven")
    assert retitled.title == "Order seven"
    assert (retitled.content, retitled.summary, retitled.uri, retitled.tags, retitled.path) == (
        added.content, added.summary, added.uri, added.tags, added.path)

    cleared = memories.update(added.id, title="", summary="", uri="", tags=[])
    assert (cleared.title, cleared.summary, cleared.uri, cleared.tags) == ("", "", "", ())
    assert cleared.content == added.content

    for blank in ("", "  \n"):
        with pytest.raises(InvalidRequest):
            memories.update(added.id, content=blank)
    assert _over_get(memories, added.id).content == added.content

    with pytest.raises(NotFound) as missing:
        memories.update(uuid4(), title="nobody")
    assert missing.value.code == "not_found" and isinstance(missing.value, LookupError)


# ---- search ---------------------------------------------------------------------------------

def test_the_embedder_states_are_told_apart(kb, pool, tmp_path, engine_log):
    seeded = _over(pool).add("The night bus runs every twenty minutes.", key="bus")

    with _dead_inference_port() as dead, fake_embeddings() as server:
        env = _remote_env(tmp_path, server, dead)

        # Switched off: nothing is embedded, and the fake is never called.
        off = _over(pool, {**env, "KB_EMBED_ENABLED": "0"})
        assert off.search("night bus", track_access=False).embedder == "off"
        assert server.requests == []
        assert engine_log(FACADE_LOGGER) == []

        # On, and the embedder answers.
        on = _over(pool, env)
        found = on.search("night bus", track_access=False)
        assert found.embedder == "ok" and len(server.requests) == 1
        assert [hit.memory.id for hit in found.hits] == [seeded.id]
        assert engine_log(FACADE_LOGGER) == []

        # On, and the embed call fails: a search by words, said as such, and no error.
        server.status = 500
        failed = on.search("night bus", track_access=False)
        assert failed.embedder == "unavailable"
        assert [hit.memory.id for hit in failed.hits] == [seeded.id]
        assert failed.confidence.level == "keyword"

    # On, the routed embedder is the local one, and this process has no address for it:
    # "unavailable", never "off", and one WARNING at construction that names the variable.
    assert engine_log(FACADE_LOGGER) == []
    local = _over(pool, {"KB_ENRICHMENT_CONFIG": str(tmp_path / "absent.toml")})
    warnings = engine_log(FACADE_LOGGER)
    assert [level for level, _ in warnings] == ["WARNING"]
    assert "KB_INFERENCE_URL" in warnings[0][1]
    for _ in range(2):
        assert local.search("night bus", track_access=False).embedder == "unavailable"
    assert engine_log(FACADE_LOGGER) == warnings              # said once, not per search


def test_search_tracks_access_by_default(memories, pool):
    added = [memories.add(f"The cellar key hangs by door {n}.", key=f"key{n}") for n in (1, 2)]
    found = memories.search("cellar key")
    assert {hit.memory.id for hit in found.hits} == {m.id for m in added}
    for memory in added:
        row = _row(pool, memory.id)
        assert row["access_count"] == 1 and row["last_accessed_at"] is not None
    memories.search("cellar key")
    assert [_row(pool, m.id)["access_count"] for m in added] == [2, 2]


def test_get_tracks_access_unless_told_not_to(memories, pool):
    added = memories.add("The cellar key hangs by the door.", key="key")
    memories.get(added.id, track_access=False)
    assert _row(pool, added.id)["access_count"] == 0
    memories.get(added.id)
    assert _row(pool, added.id)["access_count"] == 1
    assert memories.get(uuid4()) is None                      # nothing to track, no error


def test_search_with_tracking_off_writes_nothing(memories, pool):
    added = [memories.add(f"The cellar key hangs by door {n}.", key=f"key{n}", under="house")
             for n in (1, 2, 3)]
    before = _state(pool)

    assert len(memories.search("cellar key", track_access=False).hits) == 3
    assert memories.get(added[0].id, track_access=False) is not None
    assert len(memories.list(under="house").items) == 3
    assert _state(pool) == before


@pytest.fixture
def read_only_pool(kb, pool) -> Iterator[ConnectionPool]:
    """A pool on the suite's database whose every transaction is read-only: a statement
    that writes is refused by the database itself."""
    readonly = make_conninfo(TEST_DATABASE_URL, options="-c default_transaction_read_only=on")
    reader = open_pool(readonly, max_size=2)
    try:
        with reader.connection() as conn, pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            conn.execute("UPDATE nodes SET access_count = access_count")
        yield reader
    finally:
        reader.close()


def test_reads_succeed_on_a_read_only_database_with_embedding_off(
        memories, read_only_pool, engine_log):
    added = memories.add("The cellar key hangs by the door.", key="key", under="house")

    reader = _over(read_only_pool)                # the schema read at construction included
    assert reader.get(added.id, track_access=False) == added
    assert [m.id for m in reader.list(under="house").items] == [added.id]
    found = reader.search("cellar key", track_access=False)
    assert [hit.memory.id for hit in found.hits] == [added.id] and found.embedder == "off"

    assert llm_usage.lost_records() == 0
    assert engine_log(USAGE_LOGGER) == [] and engine_log(FACADE_LOGGER) == []
    # The same pool refuses what does write, as the class a host retries on is not: the
    # write is this API's to refuse, so it is said as a fault and not as a wrong argument.
    with pytest.raises(MemoriesError) as refused:
        reader.get(added.id)
    assert refused.value.code == "internal"
    assert isinstance(refused.value.__cause__, psycopg.errors.ReadOnlySqlTransaction)


def test_reads_succeed_on_a_read_only_database_with_embedding_on(
        memories, read_only_pool, pool, tmp_path, engine_log):
    """The one write a search with tracking off can still make is the usage record of its
    query embedding. On a database that refuses writes the search succeeds all the same:
    the record is lost, and that is said once, as a WARNING of the usage log."""
    added = memories.add("The cellar key hangs by the door.", key="key", under="house")
    with pool.connection() as conn:
        conn.execute("TRUNCATE llm_usage")
    before = _state(pool)

    with (_dead_inference_port() as dead,
          fake_embeddings(usage={"prompt_tokens": 5, "total_tokens": 5}) as server):
        reader = _over(read_only_pool, _remote_env(tmp_path, server, dead))
        assert reader.get(added.id, track_access=False) == added
        assert [m.id for m in reader.list(under="house").items] == [added.id]
        assert engine_log(USAGE_LOGGER) == []                 # neither embeds, neither loses

        for _ in range(2):
            found = reader.search("cellar key", track_access=False)
            assert [hit.memory.id for hit in found.hits] == [added.id]
            assert found.embedder == "ok"
        assert len(server.requests) == 2                      # each search did embed

    assert _state(pool) == before
    assert _count(pool, "llm_usage") == 0
    assert llm_usage.lost_records() == 2
    lost = engine_log(USAGE_LOGGER)
    assert [level for level, _ in lost] == ["WARNING"]        # the first loss; not the second
    assert "a record could not be written (ReadOnlySqlTransaction)" in lost[0][1]
    assert "kb usage undercounts" in lost[0][1]
    assert engine_log(FACADE_LOGGER) == []

    # On a database that takes writes, the same search leaves exactly that one record.
    with (_dead_inference_port() as dead,
          fake_embeddings(usage={"prompt_tokens": 5, "total_tokens": 5}) as server):
        writer = _over(pool, _remote_env(tmp_path, server, dead))
        writer.search("cellar key", track_access=False)
    assert _state(pool) == before
    with pool.connection() as conn:
        rows = conn.execute("SELECT task, calls, input_tokens FROM llm_usage").fetchall()
    assert [(r["task"], r["calls"], r["input_tokens"]) for r in rows] == [("embed", 1, 5)]


def test_search_stops_at_the_byte_budget_and_says_so(memories, kb, monkeypatch):
    body = "harbour " * 200                                  # 1600 bytes each
    for n in range(8):
        memories.add(body, key=f"big{n}")

    whole = memories.search("harbour", track_access=False)
    assert len(whole.hits) == 8 and whole.truncated is False

    monkeypatch.setattr(facade, "RESULT_BUDGET_BYTES", 4000)
    cut = memories.search("harbour", track_access=False)
    # 1600 + 1600 is within the budget, the third takes it past, and is the last one kept.
    assert len(cut.hits) == 3 and cut.truncated is True
    assert [hit.memory.id for hit in cut.hits] == [hit.memory.id for hit in whole.hits[:3]]

    monkeypatch.setattr(facade, "RESULT_BUDGET_BYTES", 1)
    least = memories.search("harbour", track_access=False)
    assert len(least.hits) == 1 and least.truncated is True  # never fewer than one

    # The budget as shipped lets the largest memory there can be through whole.
    monkeypatch.undo()
    assert facade.RESULT_BUDGET_BYTES >= 2 * facade.MAX_CONTENT_BYTES


def test_search_never_returns_a_folder_or_an_entity(memories, kb, monkeypatch):
    support = memories.add("Harbour notes mention Avery of the harbour office.",
                           key="support", under="harbour")
    kb.stage_entity_candidate(support.id, "people", "Harbour")
    kb.promote_entity("people", "Harbour")
    assert kb.instances_of("people") and kb.get_by_path("harbour").type == "folder"

    asked: list = []
    engine_kb = memories.engine.kb
    for name in ("search", "list"):
        real = getattr(engine_kb, name)

        def recording(*args, _real=real, **keywords):
            asked.append(keywords.get("type"))
            return _real(*args, **keywords)

        monkeypatch.setattr(engine_kb, name, recording)

    found = memories.search("harbour", track_access=False)
    assert [hit.memory.id for hit in found.hits] == [support.id]
    assert [m.id for m in memories.list().items] == [support.id]
    assert asked and set(asked) == {"note"}                   # said to the engine each time


def test_the_snippet_cut_never_splits_a_marker(memories):
    cut = facade.SNIPPET_CHARS
    for marker in ("<b>", "</b>"):
        for start in range(cut - len(marker) - 2, cut + 2):
            text = "x" * start + marker + "y" * 40
            snippet = facade._snippet(text)
            assert len(snippet) <= cut
            assert text.startswith(snippet)
            # A marker that fits whole before the cut is kept; one the cut would split
            # is dropped whole.
            assert (marker in snippet) == (start + len(marker) <= cut), start
            # No part of a marker is left hanging at the end.
            assert not any(snippet.endswith(marker[:n]) for n in range(1, len(marker))), start
    assert facade._snippet(None) == "" and facade._snippet("short") == "short"

    # And through the database: thirty-character words make a headline longer than the cut.
    memories.add("harbour " + "paddingtokenlongwordxxxxxxxxxx " * 50, key="long")
    snippet = memories.search("harbour", track_access=False).hits[0].snippet
    assert 0 < len(snippet) <= cut and "<b>harbour</b>" in snippet


def test_search_filters_are_the_engines(memories):
    tagged = memories.add("The ferry timetable changed.", key="a", under="travel.ferries",
                          tags=["transport", "sea"])
    memories.add("The ferry cafe closed.", key="b", under="food", tags=["sea"])

    def ids(**filters):
        return [h.memory.id for h in memories.search("ferry", track_access=False, **filters).hits]

    assert len(ids()) == 2
    assert ids(under="travel") == [tagged.id]
    assert ids(tags=["transport", "sea"]) == [tagged.id]
    assert len(ids(tags=["sea"])) == 2
    assert ids(source="obsidian") == [] and len(ids(source=AGENT_SOURCE)) == 2
    assert len(ids(limit=1)) == 1
    # An empty path and no tags at all are no filter, and do not make the search "scoped".
    unfiltered = memories.search("ferry", under="", tags=[], track_access=False)
    assert len(unfiltered.hits) == 2 and unfiltered.confidence.level == "keyword"
    assert memories.search("ferry", under="travel", track_access=False).confidence.level == "scoped"


# ---- folders and entities are not memories ----------------------------------------------------

def test_get_update_delete_treat_a_folder_id_as_absent(memories, kb, pool):
    folder, note = _folder_and_note(kb)
    support = kb.upsert(NodeRecord(source="agent", external_id="support", type="note",
                                   content="mentions Avery", slug="support"))
    kb.stage_entity_candidate(support.id, "people", "Avery")
    kb.promote_entity("people", "Avery")
    instance = kb.instances_of("people")[0].node
    before = _state(pool)

    for scaffolding in (folder, instance):
        assert memories.get(scaffolding.id) is None
        with pytest.raises(NotFound):
            memories.update(scaffolding.id, title="renamed")
        assert memories.delete(scaffolding.id) is False
    assert _state(pool) == before                             # nothing read as an access either
    assert kb.get(folder.id).title == folder.title and kb.get(note.id) is not None


# ---- delete ---------------------------------------------------------------------------------

def test_delete_is_true_once_and_false_after(memories):
    added = memories.add("to be deleted", key="gone")
    assert memories.delete(added.id) is True
    assert memories.delete(added.id) is False
    assert memories.delete(str(uuid4())) is False
    assert memories.get(added.id) is None


def test_delete_collects_an_entity_only_that_memory_supported(memories, kb):
    support = memories.add("Avery keeps the harbour log.", key="support")
    kb.stage_entity_candidate(support.id, "people", "Avery")
    kb.promote_entity("people", "Avery")
    assert kb.instances_of("people")

    assert memories.delete(support.id) is True
    assert kb.instances_of("people") == []


def test_delete_is_true_when_only_the_sweep_fails(memories, pool, monkeypatch, engine_log):
    added = memories.add("to be deleted", key="gone")

    def failing_sweep():
        raise PoolTimeout("couldn't get a connection after 30.00 sec")

    monkeypatch.setattr(memories.engine.kb, "reconcile_instances", failing_sweep)
    assert memories.delete(added.id) is True
    assert _row(pool, added.id) is None
    said = engine_log(FACADE_LOGGER)
    assert [level for level, _ in said] == ["WARNING"]
    assert str(added.id) in said[0][1] and "PoolTimeout" in said[0][1]


def test_delete_of_a_memory_with_children_is_a_conflict(memories, kb, pool):
    parent = memories.add("the parent", key="parent", under="one")
    child = kb.upsert(NodeRecord(source="agent", external_id="child", type="note",
                                 content="child", slug="child", parent_path=parent.path))
    count = _count(pool)

    with pytest.raises(Conflict) as refused:
        memories.delete(parent.id)
    assert refused.value.code == "conflict"
    assert "password" not in str(refused.value) and "DETAIL" not in str(refused.value)
    assert _count(pool) == count
    assert kb.get(parent.id) is not None and kb.get(child.id) is not None


def test_delete_leaves_the_folder_as_documented(memories, kb):
    added = memories.add("the only memory here", key="only", under="attic.boxes")
    assert memories.delete(added.id) is True
    assert kb.get_by_path("attic.boxes").type == "folder"
    assert kb.get_by_path("attic").type == "folder"


# ---- list -----------------------------------------------------------------------------------

def _walk(memories, **arguments) -> list[Page]:
    pages = [memories.list(**arguments)]
    while pages[-1].next_cursor is not None:
        assert len(pages) < 200
        pages.append(memories.list(**arguments, cursor=pages[-1].next_cursor))
    return pages


@pytest.mark.parametrize("limit", [1, 2, 7, 16, 17, 33, 34, 35, 100])
def test_list_pages_cover_everything_once(memories, kb, limit):
    made = [memories.add(f"memory {n}", key=f"k{n}", under=("a", "b.c", "")[n % 3])
            for n in range(34)]
    _folder_and_note(kb)                                      # the engine's own note is one too
    pages = _walk(memories, limit=limit)

    seen = [m.id for page in pages for m in page.items]
    assert len(seen) == 35 and set(seen) == {m.id for m in made} | {memory_id("n1")}
    paths = [m.path for page in pages for m in page.items]
    assert sorted(paths) == sorted(set(paths))
    assert all(len(page.items) <= limit for page in pages)
    assert all(isinstance(page, Page) for page in pages)
    # Every page but the last is full, and no walk needs more than one empty page.
    assert all(len(page.items) == limit for page in pages[:-1])
    assert sum(1 for page in pages if not page.items) <= 1


def test_list_filters_and_carries_the_whole_memory(memories):
    kept = memories.add("The ferry timetable changed.", key="a", under="travel.ferries",
                        tags=["transport", "sea"], summary="Timetable.")
    memories.add("The ferry cafe closed.", key="b", under="food", tags=["sea"])

    assert memories.list(under="travel").items == (kept,)
    assert memories.list(tags=["transport"]).items == (kept,)
    assert len(memories.list(tags=["sea"]).items) == 2
    assert memories.list(source="obsidian").items == ()
    assert memories.list(kind="recipe").items == ()
    assert len(memories.list(under="", tags=[]).items) == 2
    assert memories.list(under="nowhere").next_cursor is None


def test_list_does_not_repeat_when_memories_are_added_between_pages(memories):
    for n in range(6):
        memories.add(f"memory {n}", key=f"k{n}", under="desk")
    first = memories.list(limit=3)
    for n in range(6, 12):
        memories.add(f"memory {n}", key=f"k{n}", under="desk")

    seen = [m.id for m in first.items]
    cursor = first.next_cursor
    while cursor is not None:
        page = memories.list(limit=3, cursor=cursor)
        seen.extend(m.id for m in page.items)
        cursor = page.next_cursor
    assert len(seen) == len(set(seen))
    assert set(m.id for m in first.items) <= set(seen)


def test_a_large_listing_ends_the_page_early_and_fetches_little(memories, monkeypatch):
    body = "harbour " * 200                                  # 1600 bytes each
    for n in range(40):
        memories.add(body, key=f"big{n}")
    fetched: list[int] = []
    kb = memories.engine.kb
    real = kb.list

    def counting(**keywords):
        rows = real(**keywords)
        fetched.append(len(rows))
        return rows

    monkeypatch.setattr(kb, "list", counting)
    monkeypatch.setattr(facade, "RESULT_BUDGET_BYTES", 4000)

    page = memories.list(limit=100)
    assert len(page.items) == 3 and page.next_cursor is not None
    assert sum(fetched) <= len(page.items) + facade.LIST_SUB_PAGE
    assert max(fetched) <= facade.LIST_SUB_PAGE

    # The cursor continues right after the last memory given, so nothing is skipped.
    monkeypatch.setattr(facade, "RESULT_BUDGET_BYTES", 8 * MIB)
    seen = [m.id for m in page.items]
    cursor = page.next_cursor
    while cursor is not None:
        following = memories.list(limit=100, cursor=cursor)
        seen.extend(m.id for m in following.items)
        cursor = following.next_cursor
    assert len(seen) == 40 and len(set(seen)) == 40

    # Without the budget in the way no fetch asks for more than a sub-page either.
    fetched.clear()
    assert len(memories.list(limit=100).items) == 40
    assert max(fetched) <= facade.LIST_SUB_PAGE


def test_a_cursor_with_other_filters_is_refused(memories):
    for n in range(4):
        memories.add(f"memory {n}", key=f"k{n}", under="desk", tags=["t"])
    cursor = memories.list(limit=2, under="desk").next_cursor
    assert cursor is not None

    assert len(memories.list(limit=2, under="desk", cursor=cursor).items) == 2
    assert len(memories.list(limit=1, under="desk", cursor=cursor).items) == 1   # limit may differ
    for other in (dict(), dict(under="attic"), dict(under="desk", tags=["t"]),
                  dict(under="desk", kind="recipe"), dict(under="desk", source="agent")):
        with pytest.raises(InvalidRequest, match="other filters"):
            memories.list(limit=2, cursor=cursor, **other)
    # The order of the tags is not part of the listing's identity.
    tagged = memories.list(limit=2, tags=["t", "u"]).next_cursor
    assert tagged is None
    both = memories.list(limit=1, tags=["t"]).next_cursor
    assert memories.list(limit=1, tags=["t", "t"], cursor=both).items

    for junk in ("", "not a cursor", "e30", "eyJ2IjoyfQ", cursor[:-3], cursor + "A", "é"):
        with pytest.raises(InvalidRequest, match="not one a listing returned"):
            memories.list(limit=2, under="desk", cursor=junk)


# ---- what is refused, and as which class -------------------------------------------------------

def _closed(pool_url: str) -> Memories:
    """The memory API over a pool that was closed after it started: any call that reaches
    the database raises `Unavailable`, so a refusal of any other class came first."""
    own = open_pool(pool_url, max_size=1)
    api = _over(own)
    own.close()
    return api


def test_bad_arguments_are_refused_before_the_database(kb):
    api = _closed(TEST_DATABASE_URL)
    with pytest.raises(Unavailable):                          # the control: this one reaches it
        api.get(uuid4())

    nid = uuid4()
    long_label = "a" * (facade.LABEL_MAX_CHARS + 1)
    too_deep = ".".join("a" for _ in range(facade.UNDER_MAX_LABELS + 1))
    bad_under = ["has space", "has-hyphen", "trailing\n", "a..b", ".a", "a.", "é", long_label,
                 too_deep, 7]
    refused = [
        lambda: api.get("not-a-uuid"), lambda: api.get(7), lambda: api.get(None),
        lambda: api.update("not-a-uuid", title="t"), lambda: api.delete("not-a-uuid"),
        lambda: api.get(nid, track_access="yes"),
        lambda: api.add(7), lambda: api.add(None), lambda: api.add(b"bytes"),
        lambda: api.add("body", key=""), lambda: api.add("body", key="k\x00"),
        lambda: api.add("body", key="k" * (facade.KEY_MAX_CHARS + 1)),
        lambda: api.add("body", key=7), lambda: api.add("body", title=7),
        lambda: api.add("body", uri="https://example.com/\x00"),
        lambda: api.add("body", tags="one-string"), lambda: api.add("body", tags=[7]),
        lambda: api.add("body", tags=None), lambda: api.add("body", summary=7),
        lambda: api.add("body", event_at="2031-03-04"), lambda: api.add("body", under=None),
        lambda: api.update(nid, tags="one-string"), lambda: api.update(nid, uri="\x00"),
        lambda: api.update(nid, title=7), lambda: api.update(nid, content=7),
        lambda: api.search(""), lambda: api.search("   "), lambda: api.search(7),
        lambda: api.search("q\x00"), lambda: api.search("q", kind="k\x00"),
        lambda: api.search("q", source="s\x00"), lambda: api.search("q", tags=["t\x00"]),
        lambda: api.search("q", tags="one-string"), lambda: api.search("q", since="today"),
        lambda: api.search("q", until=7), lambda: api.search("q", include_dead=1),
        lambda: api.search("q", track_access=None),
        lambda: api.search("q", limit=0), lambda: api.search("q", limit=-1),
        lambda: api.search("q", limit=facade.SEARCH_LIMIT_MAX + 1),
        lambda: api.search("q", limit=True), lambda: api.search("q", limit=2.0),
        lambda: api.search("q", limit="2"),
        lambda: api.list(limit=0), lambda: api.list(limit=facade.LIST_LIMIT_MAX + 1),
        lambda: api.list(limit=None), lambda: api.list(kind="k\x00"),
        lambda: api.list(source=7), lambda: api.list(cursor="x\x00"), lambda: api.list(cursor=7),
        lambda: api.list(tags=["t\x00"]),
        *[lambda under=under: api.add("body", under=under) for under in bad_under],
        *[lambda under=under: api.search("q", under=under) for under in bad_under],
        *[lambda under=under: api.list(under=under) for under in bad_under],
    ]
    for number, call in enumerate(refused):
        with pytest.raises(InvalidRequest) as error:
            call()
        assert error.value.code in ("invalid_request", "too_large"), number
        assert isinstance(error.value, ValueError), number

    # The edges that are allowed get as far as the database, and so are `Unavailable`.
    allowed = [
        lambda: api.search("q", limit=1), lambda: api.search("q", limit=facade.SEARCH_LIMIT_MAX),
        lambda: api.list(limit=1), lambda: api.list(limit=facade.LIST_LIMIT_MAX),
        lambda: api.add("body", key="k" * facade.KEY_MAX_CHARS),
        lambda: api.add("body", under="a" * facade.LABEL_MAX_CHARS),
        lambda: api.add("body", under=".".join("a" for _ in range(facade.UNDER_MAX_LABELS))),
        lambda: api.add("body\x00 with a NUL the engine replaces", title="t\x00"),
        lambda: api.search("q", under="Mixed_Case.under_score.123"),
    ]
    for number, call in enumerate(allowed):
        with pytest.raises(Unavailable) as error:
            call()
        assert error.value.code == "unavailable", number


def test_what_the_checks_allow_the_database_takes(memories, engine_log):
    """The other half of the checks: nothing they let through is refused by the database
    as data. That backstop (`psycopg.DataError` as `InvalidRequest`, with a WARNING) is
    there for a gap in the checks, and these edges do not reach it."""
    deep = ".".join(f"l{n}" for n in range(facade.UNDER_MAX_LABELS))
    wide = "W" * facade.LABEL_MAX_CHARS
    added = [
        memories.add("body\x00 with a NUL", key="nul", title="t\x00", summary="s\x00",
                     tags=["a\x00", "ünï", ""], uri="https://example.com/" + "p" * 4000),
        memories.add("deep", key="deep", under=deep),
        memories.add("wide", key="wide", under=wide),
        memories.add("long key", key="k" * facade.KEY_MAX_CHARS),
        memories.add("odd key", key="clé 🔑 \\ ' \" % ; --"),
        memories.add("early", key="early", event_at=datetime(1, 1, 2, tzinfo=timezone.utc)),
        memories.add("late", key="late", event_at=datetime(9999, 12, 30)),
    ]
    assert added[0].content == "body\u2400 with a NUL" and added[0].tags[0] == "a\u2400"
    assert added[1].path.startswith(deep + ".") and added[2].path.startswith(wide + ".")
    assert memories.update(added[0].id, title="\x00", tags=["\x00"]).tags == ("\u2400",)

    queries = ["plain words", "\"an exact phrase\"", "-excluded", "a OR b", "a | b & !c", "x:*",
               "(unbalanced", "back\\slash", "%_'--;", "ünï çødé 🔑", "q" * 5000, "<b>", "!!", ":"]
    for query in queries:
        memories.search(query, track_access=False)
        memories.search(query, under=deep, tags=["ünï", "'"], kind="k'i\"nd", source="s%",
                        since=datetime(1, 1, 2), until=datetime(9999, 12, 30),
                        include_dead=False, limit=facade.SEARCH_LIMIT_MAX)
    page = memories.list(under=wide, tags=["'"], kind="\\", source="%", limit=facade.LIST_LIMIT_MAX)
    assert page.items == ()
    assert len(_walk(memories, limit=2)[0].items) == 2
    assert memories.get("00000000-0000-0000-0000-000000000000") is None
    assert engine_log(FACADE_LOGGER) == []                    # no backstop, no fault


def test_the_limits_are_the_documented_ones():
    assert (facade.SEARCH_LIMIT_MAX, facade.LIST_LIMIT_MAX) == (50, 100)
    assert (facade.LABEL_MAX_CHARS, facade.UNDER_MAX_LABELS, facade.KEY_MAX_CHARS) == (255, 32, 512)
    assert facade.MAX_CONTENT_BYTES == MIB
    assert inspect.signature(Memories.search).parameters["limit"].default == 20
    assert inspect.signature(Memories.list).parameters["limit"].default == 50


def test_a_bug_is_internal_and_never_not_found(memories, monkeypatch, engine_log):
    added = memories.add("a memory", key="k")
    kb = memories.engine.kb

    def broken(*args, **keywords):
        raise KeyError("a key this code expected")

    for name, call in (("get", lambda: memories.get(added.id)),
                       ("get", lambda: memories.update(added.id, title="t")),
                       ("get", lambda: memories.delete(added.id)),
                       ("update", lambda: memories.update(added.id, title="t")),
                       ("search", lambda: memories.search("memory")),
                       ("list", lambda: memories.list()),
                       ("add_note", lambda: memories.add("another"))):
        with monkeypatch.context() as patch:
            patch.setattr(kb, name, broken)
            with pytest.raises(MemoriesError) as error:
                call()
        assert type(error.value) is MemoriesError and error.value.code == "internal", name
        assert isinstance(error.value.__cause__, KeyError), name
        assert not isinstance(error.value, (LookupError, ValueError)), name

    said = engine_log(FACADE_LOGGER)
    assert len(said) == 7 and {level for level, _ in said} == {"ERROR"}
    assert all("KeyError" in message for _, message in said)
    assert memories.get(added.id, track_access=False) is not None      # and nothing was lost


def test_only_memories_errors_leave_a_verb(memories, monkeypatch):
    """Whatever the engine raises, a host catches `MemoriesError`: the classes that carry
    a meaning of their own are translated, and the rest are `internal`."""
    from kb_core.knowledge_base import PathConflict
    from kb_core.validation import ValidationError

    added = memories.add("a memory", key="k")
    kb = memories.engine.kb
    table = [
        (ValidationError("content must be non-empty"), InvalidRequest),
        (PathConflict("the place is held"), Conflict),
        (PoolTimeout("couldn't get a connection"), Unavailable),
        (psycopg.OperationalError("the connection is lost"), Unavailable),
        (psycopg.errors.InvalidTextRepresentation("bad input"), InvalidRequest),
        (psycopg.errors.UndefinedColumn("a column is missing"), MemoriesError),
        (RuntimeError("anything else"), MemoriesError),
        (LookupError("node not found"), MemoriesError),      # not from update: a fault here
    ]
    for raised, expected in table:
        def raising(*args, _raised=raised, **keywords):
            raise _raised

        with monkeypatch.context() as patch:
            patch.setattr(kb, "search", raising)
            with pytest.raises(MemoriesError) as error:
                memories.search("memory")
        assert type(error.value) is expected, raised
        assert error.value.__cause__ is raised

    # The engine's "node not found" from an update is the one LookupError that is absence.
    def vanished(*args, **keywords):
        raise LookupError(f"node not found: {added.id}")

    with monkeypatch.context() as patch:
        patch.setattr(kb, "update", vanished)
        with pytest.raises(NotFound):
            memories.update(added.id, title="t")


def test_a_lost_database_is_unavailable(kb):
    small = ConnectionPool(TEST_DATABASE_URL, min_size=1, max_size=1, timeout=0.2,
                           kwargs={"row_factory": psycopg.rows.dict_row}, open=True)
    try:
        api = _over(small)
        added = api.add("a memory", key="k")
        with small.connection():                              # the one connection is held
            for call in (lambda: api.get(added.id), lambda: api.search("memory"),
                         lambda: api.list(), lambda: api.add("another"),
                         lambda: api.update(added.id, title="t"),
                         lambda: api.delete(added.id)):
                with pytest.raises(Unavailable) as error:
                    call()
                assert error.value.code == "unavailable"
                assert isinstance(error.value.__cause__, PoolTimeout)
                assert TEST_DATABASE_URL not in str(error.value)
        assert api.get(added.id, track_access=False) is not None      # and it recovers
    finally:
        small.close()


# ---- start-up -------------------------------------------------------------------------------

def test_pending_migration_names_lists_what_is_missing(stale_db, pool):
    def tables(conn) -> list:
        return [r["relname"] for r in conn.execute(
            "SELECT relname FROM pg_class WHERE relkind IN ('r', 'i', 'S') "
            "AND relnamespace = 'public'::regnamespace ORDER BY relname")]

    with Engine.open(dsn=stale_db.url, policy=LEGACY_POLICY, env=OFF) as engine:
        with engine.pool.connection() as conn:
            before = tables(conn)
            applied = conn.execute("SELECT count(*) AS n FROM schema_migrations").fetchone()["n"]
        assert pending_migration_names(engine) == stale_db.missing
        assert len(stale_db.missing) >= 1
        with engine.pool.connection() as conn:
            assert pending_migrations(conn, schema=engine.schema) == stale_db.missing
            assert tables(conn) == before                     # read only: nothing was created
            assert conn.execute(
                "SELECT count(*) AS n FROM schema_migrations").fetchone()["n"] == applied

    with Engine.open(pool=pool, policy=LEGACY_POLICY, env=OFF) as current:
        assert pending_migration_names(current) == []


@pytest.mark.parametrize("migrate_mode", [None, "manual", "auto"])
def test_a_stale_schema_is_refused_at_construction(stale_db, migrate_mode, never_logged):
    """Under either `[database] migrate` setting and with no config at all: the memory API
    never migrates, so the setting that says who does changes nothing here."""
    env = dict(OFF, KB_DATABASE_URL=stale_db.url)
    config = None if migrate_mode is None else EngineConfig(
        database=Database(url=Secret.env("KB_DATABASE_URL"), schema="public",
                          migrate=migrate_mode))

    with pytest.raises(StartupError) as refused:
        Memories.open(config, env=env)
    message = str(refused.value)
    assert refused.value.code == "not_ready"
    for name in stale_db.missing:
        assert name in message
    assert "kb migrate" in message and "Engine.migrate()" in message
    assert "Nothing was applied" in message
    address = psycopg.conninfo.conninfo_to_dict(stale_db.url)
    for part in ("host", "port", "dbname"):                   # no address, no credential
        assert str(address[part]) not in message, part
    assert "://" not in message and "@" not in message

    # The same refusal over an engine the host opened, which is left open for the host.
    with Engine.open(config, dsn=stale_db.url, policy=LEGACY_POLICY, env=env) as engine:
        with pytest.raises(StartupError) as again:
            Memories(engine)
        assert str(again.value) == message
        with engine.pool.connection() as conn:                # still usable, still stale
            assert pending_migrations(conn, schema=engine.schema) == stale_db.missing

        # Once the host migrates, the same engine serves.
        engine.migrate()
        api = Memories(engine)
        assert api.add("after the migration", key="k").id == memory_id("k")
    never_logged("kb:kb@")


def test_start_up_faults_are_one_class(pool, tmp_path, monkeypatch):
    closed: list = []
    real_close = Engine.close

    def closing(self):
        closed.append(self)
        real_close(self)

    monkeypatch.setattr(Engine, "close", closing)
    url = {"KB_DATABASE_URL": TEST_DATABASE_URL}

    # No database variable: nothing was opened, so nothing is closed.
    with pytest.raises(StartupError) as missing:
        Memories.open(env={})
    assert isinstance(missing.value.__cause__, KeyError)
    assert "KB_DATABASE_URL" in str(missing.value) and closed == []

    # A config file that cannot be read.
    with pytest.raises(StartupError) as config:
        Memories.open(env={**url, "KB_CONFIG": str(tmp_path / "absent" / "kb.toml")})
    assert type(config.value.__cause__).__name__ == "ConfigError" and closed == []

    # A routing file no engine process would start with: read at construction, with
    # embedding on or off, and the engine `open` opened is closed again.
    routing = tmp_path / "inference.toml"
    routing.write_text('[task.embed]\nprovider = "no-such-provider"\n')
    for switch in ({}, OFF):
        with pytest.raises(StartupError) as bad_routing:
            Memories.open(env={**url, **switch, "KB_INFERENCE_ROUTING": str(routing)})
        assert isinstance(bad_routing.value.__cause__, RoutingError)
        assert str(bad_routing.value.__cause__) in str(bad_routing.value)
    assert len(closed) == 2 and all(engine._closed for engine in closed)

    # A policy file that cannot be loaded.
    policy = tmp_path / "policy.toml"
    policy.write_text("this is not toml = = =\n")
    with pytest.raises(StartupError) as bad_policy:
        Memories.open(env={**url, **OFF, "KB_POLICY_CONFIG": str(policy)})
    assert isinstance(bad_policy.value.__cause__, PolicyError)
    assert len(closed) == 3

    # A schema the engine refuses: its own words are repeated, and it is the cause.
    def refusing(*args, **keywords):
        raise SchemaRefusal("schema-missing", "the schema is not the engine's",
                            "create it, then start again")

    monkeypatch.setattr("kb_core.engine.open_pool", refusing)
    with pytest.raises(StartupError, match="the schema is not the engine's") as schema:
        Memories.open(env={**url, **OFF})
    assert isinstance(schema.value.__cause__, SchemaRefusal)
    monkeypatch.undo()

    # A driver error says its class only: its message can hold the database's address.
    def unreachable(*args, **keywords):
        raise psycopg.OperationalError(
            'connection to server at "db.internal.example.com", port 5432 failed')

    monkeypatch.setattr("kb_core.engine.open_pool", unreachable)
    with pytest.raises(StartupError) as driver:
        Memories.open(env={**url, **OFF})
    assert isinstance(driver.value.__cause__, psycopg.OperationalError)
    assert "OperationalError" in str(driver.value)
    assert "db.internal.example.com" not in str(driver.value)
    monkeypatch.undo()

    # Every one of them is the class a host catches, and none is a wrong-argument class.
    for error in (missing, config, bad_routing, bad_policy, schema, driver):
        assert type(error.value) is StartupError and error.value.code == "not_ready"
        assert not isinstance(error.value, (ValueError, LookupError))

    # A wrong combination of arguments stays what `Engine.open` raises.
    with pytest.raises(ValueError) as combination:
        Memories.open(pool=pool, max_size=2, env=OFF)
    assert not isinstance(combination.value, MemoriesError)


def test_open_owns_its_engine_and_leaves_a_hosts_alone(kb, pool):
    with Memories.open(env=dict(OFF, KB_DATABASE_URL=TEST_DATABASE_URL), max_size=2) as api:
        assert api.engine.pool.max_size == 2
        added = api.add("opened by the API", key="k")
        own = api.engine
    assert own.pool.closed
    with pytest.raises(Unavailable):
        api.get(added.id)
    api.close()                                               # again: nothing happens

    # A pool the host opened is adopted and never closed.
    with Memories.open(pool=pool, env=OFF) as adopted:
        assert adopted.get(added.id, track_access=False) is not None
    assert not pool.closed

    # An engine the host opened stays open when the API over it is closed.
    engine = Engine.open(pool=pool, policy=LEGACY_POLICY, env=OFF)
    with Memories(engine) as over:
        assert over.engine is engine
    assert over.get(added.id, track_access=False) is not None


def test_opening_never_migrates_and_never_embeds(kb, pool, tmp_path):
    with pool.connection() as conn:
        applied = conn.execute("SELECT count(*) AS n FROM schema_migrations").fetchone()["n"]
    with _dead_inference_port() as dead, fake_embeddings() as server:
        api = _over(pool, _remote_env(tmp_path, server, dead))
        added = api.add("The night bus runs every twenty minutes.", key="bus")
        assert server.requests == []                          # add embeds nothing
        assert (added.status, added.embedded) == ("pending", False)
    with pool.connection() as conn:
        assert conn.execute(
            "SELECT count(*) AS n FROM schema_migrations").fetchone()["n"] == applied
        assert conn.execute("SELECT embedding IS NULL AS bare FROM nodes WHERE id = %s",
                            (added.id,)).fetchone()["bare"]


def test_no_parameter_or_field_is_named_for_a_scope():
    """Room is left for scopes; none of it is built. No verb takes one and no result
    carries one, so nothing here can be read as isolating one caller from another."""
    import dataclasses

    from kb_core.memories import Confidence, Hit

    for name, member in inspect.getmembers(Memories, callable):
        if name.startswith("_") and name not in ("__init__",):
            continue
        for parameter in inspect.signature(member).parameters:
            assert "scope" not in parameter.lower(), (name, parameter)
    for function in (memory_id,):
        assert not [p for p in inspect.signature(function).parameters if "scope" in p.lower()]
    for kind in (Memory, Hit, SearchResults, Confidence, Page):
        for field in dataclasses.fields(kind):
            assert "scope" not in field.name.lower(), (kind.__name__, field.name)
    assert isinstance(memory_id("k"), UUID)


def test_the_start_up_error_for_a_schema_that_is_behind_gives_a_span_not_every_name():
    from kb_core.memories.facade import _pending_message

    many = [f"{n:04d}_step" for n in range(1, 65)]
    text = _pending_message(many, "kb")
    assert "lack 64 migrations (0001_step to 0064_step)" in text
    assert "0030_step" not in text and len(text) < 400
    assert "lack 1 migration (0001_step)" in _pending_message(many[:1], "kb")
