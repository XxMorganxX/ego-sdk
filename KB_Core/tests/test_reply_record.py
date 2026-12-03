"""The stored record of a bad model reply: one `ingest_log` row per reply, the counter
table `llm_call_attempts` that holds a per-tick subject back between tries, and the
summary the health check and the dashboard read.

Every reason in these tests is built the way the check builds one (a place and what was
expected there); no row ever holds text from a reply."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from kb_core.domain import NodeRecord
from kb_core.knowledge_base import KnowledgeBase
from kb_core.registry import default_registry
from kb_core.reply import MalformedReply
from kb_core.reply_record import summary
from tests.legacy_policy import LEGACY_POLICY

MIGRATION = (Path(__file__).resolve().parents[1]
             / "src" / "kb_core" / "migrations" / "0063_llm_call_attempts.sql")


def _bad(call="extract_entities", route="claude-cli:m1", where="entities[1].types",
         expected="a list"):
    """A MalformedReply stamped as `watch` stamps one."""
    exc = MalformedReply(where, expected)
    exc.call = call
    exc.route = route
    exc.provider = route.split(":", 1)[0]
    return exc


def _age(pool, *, minutes=0, days=0):
    """Put every counter row's last failure `days` and `minutes` in the past."""
    with pool.connection() as conn:
        conn.execute("UPDATE llm_call_attempts "
                     "SET last_at = now() - make_interval(days => %s, mins => %s)",
                     (days, minutes))


def _age_log(pool, *, minutes):
    """Move every bad-reply log row `minutes` further into the past."""
    with pool.connection() as conn:
        conn.execute("UPDATE ingest_log SET at = at - make_interval(mins => %s) "
                     "WHERE event = 'reply_malformed'", (minutes,))


def _note(kb, eid="x1"):
    return kb.upsert(NodeRecord(source="agent", external_id=eid, type="note",
                                content=f"An invented note about Acme ({eid}).",
                                slug=eid, title=eid))


def _failed_notes(kb) -> int:
    return kb.bad_reply_summary()["notes_with_failed_pass"]


# ---- the table -----------------------------------------------------------------------

def test_the_migration_creates_one_table_and_touches_nothing_else():
    lines = [line for line in MIGRATION.read_text().lower().splitlines()
             if not line.strip().startswith("--")]
    text = "\n".join(lines)
    assert "create table llm_call_attempts" in text
    for word in ("alter table", "update ", "create index", "public.", "drop "):
        assert word not in text, word


def test_the_counter_table_lands_in_the_engine_schema(schema_db):
    with schema_db.pool.connection() as conn:
        rows = conn.execute("SELECT schemaname FROM pg_tables "
                            "WHERE tablename = 'llm_call_attempts'").fetchall()
        # That database is shared by the session: start from no rows whatever ran before.
        conn.execute("DELETE FROM llm_call_attempts")
    assert [row["schemaname"] for row in rows] == ["kb"]
    base = KnowledgeBase(schema_db.pool, default_registry(), policy=LEGACY_POLICY, schema="kb")
    try:
        assert base.note_call_failure("merge_judge", "a:b", route="",
                                      reason="same: expected true or false") == 1
        base.clear_call_attempts("merge_judge", "a:b")
        with schema_db.pool.connection() as conn:
            left = conn.execute("SELECT count(*) AS n FROM llm_call_attempts").fetchone()
        assert left["n"] == 0
    finally:
        with schema_db.pool.connection() as conn:
            conn.execute("DELETE FROM llm_call_attempts")


# ---- the log row ---------------------------------------------------------------------

def test_a_bad_reply_is_one_row_with_its_call_route_subject_and_reason(kb):
    n = _note(kb)
    assert kb.record_bad_reply(_bad(), subject=str(n.id), node_id=n.id) is False
    rows = kb.ingest_log(event="reply_malformed")
    assert len(rows) == 1
    row = rows[0]
    assert row["node_id"] == n.id
    assert row["source"] == "agent"
    assert row["external_id"] == "x1"
    assert row["path"] == n.path
    assert row["content_hash"] == n.content_hash
    assert row["detail"] == {"call": "extract_entities", "route": "claude-cli:m1",
                             "subject": str(n.id),
                             "reason": "entities[1].types: expected a list"}


def test_a_bad_reply_with_no_node_is_still_one_row(kb):
    exc = _bad(call="meaning_gate", where="keep", expected="true or false")
    kb.record_bad_reply(exc, subject="acme tool")
    kb.record_bad_reply(exc, subject="acme tool", node_id=uuid4())
    rows = kb.ingest_log(event="reply_malformed")
    assert len(rows) == 2
    for row in rows:
        assert row["node_id"] == UUID(int=0)
        assert row["source"] == "enrichment"
        assert row["external_id"] is None and row["path"] is None
        assert row["content_hash"] is None
        assert row["detail"]["subject"] == "acme tool"
        assert row["detail"]["reason"] == "keep: expected true or false"


def test_a_cut_off_reply_is_marked_in_its_row(kb):
    exc = MalformedReply.cut()
    exc.call, exc.route, exc.provider = "describe_entity", "local:g", "local"
    assert kb.record_bad_reply(exc, subject="e1") is False
    (row,) = kb.ingest_log(event="reply_malformed")
    assert row["detail"]["cut_off"] is True
    assert "brake" not in row["detail"]


def test_a_reply_that_tripped_the_brake_pauses_the_provider_for_an_hour(kb):
    exc = _bad()
    exc.brake = True
    assert kb.record_bad_reply(exc, subject="s1") is True
    until = kb.provider_paused("claude-cli")
    assert until is not None
    left = until - datetime.now(timezone.utc)
    assert timedelta(minutes=59) < left < timedelta(minutes=61)
    (pause,) = kb.active_pauses()
    assert pause["provider"] == "claude-cli"
    assert pause["reason"] == "bad replies: 10 in a row on claude-cli:m1"
    (row,) = kb.ingest_log(event="reply_malformed")
    assert row["detail"]["brake"] is True


def test_a_brake_without_a_provider_pauses_nothing(kb):
    exc = _bad()
    exc.brake = True
    exc.provider = None
    assert kb.record_bad_reply(exc, subject="s1") is False
    assert kb.active_pauses() == []


# ---- the counter table ---------------------------------------------------------------

def test_three_failures_hold_a_subject_and_the_waits_are_ten_and_forty_minutes(kb, pool):
    call, subject = "describe_entity", "e1"
    assert kb.note_call_failure(call, subject, route="r", reason="description: expected text") == 1
    assert kb.held_subjects(call, route="r") == {subject}
    _age(pool, minutes=11)
    assert kb.held_subjects(call, route="r") == set()

    assert kb.note_call_failure(call, subject, route="r", reason="description: expected text") == 2
    _age(pool, minutes=39)
    assert kb.held_subjects(call, route="r") == {subject}
    _age(pool, minutes=41)
    assert kb.held_subjects(call, route="r") == set()

    assert kb.note_call_failure(call, subject, route="r", reason="description: expected text") == 3
    _age(pool, days=29)
    assert kb.held_subjects(call, route="r") == {subject}
    _age(pool, days=31)
    assert kb.held_subjects(call, route="r") == set()

    # Thirty days on, the subject is asked again and its count starts afresh.
    assert kb.note_call_failure(call, subject, route="r", reason="description: expected text") == 1


def test_a_cut_off_reply_puts_the_subject_at_its_limit_at_once(kb, pool, monkeypatch):
    reason = "reply: expected a complete reply (cut off at the token limit)"
    assert kb.note_call_failure("merge_judge", "a:b", route="r", reason=reason,
                                final=True) == 3
    _age(pool, days=29)
    assert kb.held_subjects("merge_judge", route="r") == {"a:b"}
    _age(pool, days=31)
    assert kb.held_subjects("merge_judge", route="r") == set()

    kb.note_call_failure("merge_judge", "c:d", route="r", reason="same: expected true or false")
    assert kb.note_call_failure("merge_judge", "c:d", route="r",
                                reason="same: expected true or false") == 2
    assert kb.note_call_failure("merge_judge", "c:d", route="r", reason=reason, final=True) == 3

    monkeypatch.setenv("KB_ENRICH_MAX_ATTEMPTS", "1")
    assert kb.note_call_failure("merge_judge", "e:f", route="r", reason=reason, final=True) == 1


def test_a_route_change_asks_again_at_once_and_starts_a_fresh_count(kb, pool):
    for _ in range(3):
        kb.note_call_failure("meaning_gate", "acme tool", route="r1",
                             reason="keep: expected true or false")
    assert kb.held_subjects("meaning_gate", route="r1") == {"acme tool"}
    assert kb.held_subjects("meaning_gate", route="r2") == set()
    assert kb.note_call_failure("meaning_gate", "acme tool", route="r2",
                                reason="keep: expected true or false") == 1
    with pool.connection() as conn:
        row = conn.execute("SELECT route, last_reason FROM llm_call_attempts "
                           "WHERE call = 'meaning_gate' AND subject = 'acme tool'").fetchone()
    assert row == {"route": "r2", "last_reason": "keep: expected true or false"}


def test_a_usable_reply_clears_the_row_and_calls_are_kept_apart(kb):
    for call in ("describe_entity", "meaning_gate"):
        kb.note_call_failure(call, "s1", route="r", reason="x: expected text")
    kb.clear_call_attempts("describe_entity", "s1")
    assert kb.held_subjects("describe_entity", route="r") == set()
    assert kb.held_subjects("meaning_gate", route="r") == {"s1"}
    # Clearing a subject that holds no row is not an error.
    kb.clear_call_attempts("describe_entity", "s1")


def test_reset_entities_forgets_every_held_subject(kb, pool):
    kb.note_call_failure("describe_entity", "e1", route="r", reason="description: expected text")
    kb.note_call_failure("merge_judge", "a:b", route="r", reason="same: expected true or false")
    result = kb.reset_entities()
    assert set(result) == {"entities", "links", "candidates"}
    assert kb.held_subjects("describe_entity", route="r") == set()
    with pool.connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM llm_call_attempts").fetchone()["n"] == 0


# ---- the two readers of a node's latest event ----------------------------------------

def test_a_bad_reply_row_neither_hides_a_stuck_ingest_record_nor_blocks_its_dismissal(kb):
    n = _note(kb, "x1")
    assert kb.log_ingest_failed("agent", "x1", "boom") is True
    kb.record_bad_reply(_bad(), subject=str(n.id), node_id=n.id)
    assert [r["external_id"] for r in kb.stuck_ingest_records()] == ["x1"]
    assert kb.log_ingest_resolved("agent", "x1", reason="dismissed") is True
    assert kb.stuck_ingest_records() == []
    assert kb.log_ingest_resolved("agent", "x1", reason="dismissed") is False


# ---- the summary ---------------------------------------------------------------------

def test_the_summary_counts_the_last_day_per_call_and_route(kb, pool):
    kb.record_bad_reply(_bad(), subject="old")
    _age_log(pool, minutes=25 * 60)
    for i in range(3):
        kb.record_bad_reply(_bad(), subject=f"s{i}")
    kb.record_bad_reply(_bad(call="merge_judge", route="local:g", where="same",
                             expected="true or false"), subject="a:b")
    got = kb.bad_reply_summary()
    assert got["last_24h"] == [
        {"call": "extract_entities", "route": "claude-cli:m1", "count": 3},
        {"call": "merge_judge", "route": "local:g", "count": 1},
    ]
    assert got["last_24h_total"] == 4


def test_the_summary_counts_notes_that_ended_with_a_failed_pass(kb):
    n = _note(kb)
    kb.mark_enriched(n.id, detail={"failed_pass": "classify_memory",
                                   "reason": "classes: expected a list", "tries": 3})
    # A pass with no cursor is counted until the note is enriched again.
    assert _failed_notes(kb) == 1
    kb.mark_enriched(n.id)
    assert _failed_notes(kb) == 0


def test_a_note_leaves_the_count_once_the_failed_pass_has_run_again(kb, pool):
    def set_column(node, column, value):
        with pool.connection() as conn:
            conn.execute(f"UPDATE nodes SET {column} = %s WHERE id = %s", (value, node.id))

    # Document kind.
    a = _note(kb, "a")
    kb.mark_enriched(a.id, detail={"failed_pass": "doc_kind",
                                   "reason": "kind: expected text", "tries": 3})
    assert _failed_notes(kb) == 0        # no attempted hash: nothing says the failure stands
    set_column(a, "attempted_kind_hash", "h1")
    assert _failed_notes(kb) == 1
    kb.mark_analysis_failed(a.id, kind_hash="h2")     # failed again under a moved vocabulary
    assert _failed_notes(kb) == 1
    kb.mark_analyzed(a.id, kind_hash="h3")
    assert _failed_notes(kb) == 0

    # Extraction.
    b = _note(kb, "b")
    kb.mark_enriched(b.id, detail={"failed_pass": "extract_entities",
                                   "reason": "entities: expected a list", "tries": 3})
    assert _failed_notes(kb) == 0
    set_column(b, "attempted_class_hash", "h1")
    assert _failed_notes(kb) == 1
    kb.mark_analysis_failed(b.id, class_hash="h2")
    assert _failed_notes(kb) == 1
    kb.mark_analyzed(b.id, class_hash="h3")
    assert _failed_notes(kb) == 0

    # The gate: counted until re-analysis next stamps the gate clock.
    c = _note(kb, "c")
    kb.mark_enriched(c.id, detail={"failed_pass": "entity_gate",
                                   "reason": "noise: expected true or false", "tries": 3})
    assert _failed_notes(kb) == 1
    kb.mark_analysis_failed(c.id, gate=True)
    assert _failed_notes(kb) == 0


def _blank_entity(kb, name):
    """The id, as a describer subject, of an active entity with no description."""
    return str(kb.upsert_entity_class(name, active=True).node.id)


def test_a_subject_settled_another_way_is_not_counted_at_its_limit(kb, pool):
    def at_limit(call, subject):
        for _ in range(3):
            kb.note_call_failure(call, subject, route="r", reason="x: expected text")

    def counted():
        return kb.bad_reply_summary()["subjects_at_limit"]

    # The describer: an entity described by hand, or gone, no longer needs it.
    blank = _blank_entity(kb, "alpha")
    at_limit("describe_entity", blank)
    assert counted() == {"describe_entity": 1}
    kb.set_entity_description(UUID(blank), "An invented class.")
    at_limit("describe_entity", str(uuid4()))          # no such entity
    assert counted() == {}

    # The merge judge: a pair a person blocked no longer needs it.
    left, right = _blank_entity(kb, "gamma"), _blank_entity(kb, "delta")
    at_limit("merge_judge", f"{left}:{right}")
    assert counted() == {"merge_judge": 1}
    with pool.connection() as conn:
        conn.execute("INSERT INTO entity_merge_blocks (left_id, right_id, origin) "
                     "VALUES (%s, %s, 'human')", (right, left))
    assert "merge_judge" not in counted()

    # The meaning judge: a name with an unpromoted candidate needs it until it is blocked.
    note = _note(kb, "m1")
    kb.stage_entity_candidate(note.id, "company", "Acme", confidence=0.9)
    at_limit("meaning_gate", "acme")
    assert counted().get("meaning_gate") == 1
    with pool.connection() as conn:
        conn.execute("INSERT INTO entity_instance_blocks (normalized_name, origin) "
                     "VALUES ('acme', 'human')")
    assert "meaning_gate" not in counted()


def test_each_other_way_of_settling_a_subject_stops_it_being_counted(kb, pool):
    # Each of the conditions the calls' own selections read, one at a time: the subject is
    # counted at its limit, then settled that one way, and counted no more.
    def at_limit(call, subject):
        for _ in range(3):
            kb.note_call_failure(call, subject, route="r", reason="x: expected text")

    def counted(call):
        return kb.bad_reply_summary()["subjects_at_limit"].get(call, 0)

    def sql(statement, *args):
        with pool.connection() as conn:
            conn.execute(statement, args)

    # The describer: an entity whose blank description a person locked.
    locked = _blank_entity(kb, "epsilon")
    at_limit("describe_entity", locked)
    assert counted("describe_entity") == 1
    sql("UPDATE entities SET description_locked = true WHERE node_id = %s", UUID(locked))
    assert counted("describe_entity") == 0

    # The merge judge: a pair staged as a merge candidate (in the other order) ...
    left, right = _blank_entity(kb, "zeta"), _blank_entity(kb, "eta")
    at_limit("merge_judge", f"{left}:{right}")
    assert counted("merge_judge") == 1
    sql("INSERT INTO entity_merge_candidates (left_id, right_id, kind, distance, judge_same) "
        "VALUES (%s, %s, 'class', 0.1, true)", UUID(right), UUID(left))
    assert counted("merge_judge") == 0
    # ... and a pair one of whose entities is no longer active (merged away).
    left, right = _blank_entity(kb, "theta"), _blank_entity(kb, "iota")
    at_limit("merge_judge", f"{left}:{right}")
    assert counted("merge_judge") == 1
    sql("UPDATE entities SET status = 'inactive' WHERE node_id = %s", UUID(right))
    assert counted("merge_judge") == 0

    # The meaning judge: a name promoted by another of its candidates ...
    for eid in ("p1", "p2"):
        kb.stage_entity_candidate(_note(kb, eid).id, "company", "Orchard", confidence=0.9)
    at_limit("meaning_gate", "orchard")
    assert counted("meaning_gate") == 1
    sql("UPDATE entity_candidates SET promoted = true WHERE ctid = (SELECT ctid FROM "
        "entity_candidates WHERE normalized_name = 'orchard' LIMIT 1)")
    assert counted("meaning_gate") == 0
    # ... and a name whose candidates are gone (their notes deleted).
    kb.stage_entity_candidate(_note(kb, "k1").id, "company", "Kestrel", confidence=0.9)
    at_limit("meaning_gate", "kestrel")
    assert counted("meaning_gate") == 1
    sql("DELETE FROM entity_candidates WHERE normalized_name = 'kestrel'")
    assert counted("meaning_gate") == 0


def _rows(pool) -> list:
    with pool.connection() as conn:
        return [(r["call"], r["subject"], r["attempts"]) for r in conn.execute(
            "SELECT call, subject, attempts FROM llm_call_attempts ORDER BY call, subject")]


def test_a_row_past_the_reask_wait_is_deleted_by_the_next_failure_written(kb, pool):
    # Subjects that vanished (a deleted note's name, a merged pair) are never asked again,
    # so nothing would clear their rows: the next failure written deletes every row whose
    # wait has run out, which holds nothing any more.
    for subject in ("gone-entity", "held-entity"):
        for _ in range(3):
            kb.note_call_failure("describe_entity", subject, route="r",
                                 reason="description: expected text")
    kb.note_call_failure("merge_judge", "gone:pair", route="r",
                         reason="same: expected true or false")
    kb.note_call_failure("meaning_gate", "acme", route="r", reason="keep: expected true")
    kb.note_call_failure("meaning_gate", "acme", route="r", reason="keep: expected true")
    _age(pool, days=31)
    with pool.connection() as conn:          # at its limit and 29 days into its wait
        conn.execute("UPDATE llm_call_attempts SET last_at = now() - interval '29 days' "
                     "WHERE subject = 'held-entity'")
    assert len(_rows(pool)) == 4

    # A name whose count is past the wait starts again at 1, as after the wait at the limit.
    assert kb.note_call_failure("meaning_gate", "acme", route="r",
                                reason="keep: expected true") == 1
    assert _rows(pool) == [("describe_entity", "held-entity", 3), ("meaning_gate", "acme", 1)]
    assert kb.held_subjects("describe_entity", route="r") == {"held-entity"}


def test_a_tenants_summary_reads_its_own_schema_under_its_own_role():
    # The engine's role here may not read the host's tables, and the host owns tables named
    # like the engine's in `public` (`entities` among them): every name the summary reads
    # resolves in the engine's schema, as the rest of the module's queries do.
    from kb_core.db import migrate_pool, open_pool
    from tests.schema_db import shared_database

    with shared_database("replies") as db:
        pool = open_pool(db.engine, max_size=2, schema="kb")
        try:
            migrate_pool(pool, schema="kb")
            base = KnowledgeBase(pool, default_registry(), policy=LEGACY_POLICY, schema="kb")
            blank = _blank_entity(base, "alpha")
            for _ in range(3):
                base.note_call_failure("describe_entity", blank, route="r",
                                       reason="description: expected text")
                base.note_call_failure("merge_judge", f"{blank}:{uuid4()}", route="r",
                                       reason="same: expected true or false")
            assert base.bad_reply_summary()["subjects_at_limit"] == {"describe_entity": 1}
        finally:
            pool.close()


def test_the_summary_counts_subjects_at_their_limit_and_recent_brakes(kb, pool):
    # Two blank entities, so both still need the describer: only the count decides.
    e1, e2 = _blank_entity(kb, "alpha"), _blank_entity(kb, "beta")
    for _ in range(3):
        kb.note_call_failure("describe_entity", e1, route="r",
                             reason="description: expected text")
    kb.note_call_failure("describe_entity", e2, route="r", reason="description: expected text")
    assert kb.bad_reply_summary()["subjects_at_limit"] == {"describe_entity": 1}

    def brake(route):
        exc = _bad(route=route)
        exc.brake = True
        kb.record_bad_reply(exc, subject="s")

    brake("claude-cli:m1")
    brakes = kb.bad_reply_summary()["brakes"]
    assert [b["route"] for b in brakes] == ["claude-cli:m1"]
    assert datetime.fromisoformat(brakes[0]["at"]) <= datetime.now(timezone.utc)
    brake("claude-cli:m1")
    assert [b["route"] for b in kb.bad_reply_summary()["brakes"]] == ["claude-cli:m1"]
    brake("local:g")
    assert [b["route"] for b in kb.bad_reply_summary()["brakes"]] == ["local:g",
                                                                     "claude-cli:m1"]
    _age_log(pool, minutes=61)
    assert kb.bad_reply_summary()["brakes"] == []


def test_a_clean_database_summarises_to_nothing(kb):
    assert kb.bad_reply_summary() == {"last_24h": [], "last_24h_total": 0,
                                      "notes_with_failed_pass": 0, "subjects_at_limit": {},
                                      "brakes": []}


class _RollBack(Exception):
    """Raised out of a transaction so that it is rolled back."""


def test_the_summary_reads_a_database_that_has_no_counter_table_yet(pool):
    seen = {}
    with pytest.raises(_RollBack), pool.connection() as conn:
        with conn.transaction():
            conn.execute("ALTER TABLE llm_call_attempts RENAME TO llm_call_attempts_gone")
            seen.update(summary(conn))
            raise _RollBack
    assert seen["subjects_at_limit"] == {}
    with pool.connection() as conn:
        assert conn.execute("SELECT to_regclass('llm_call_attempts') IS NOT NULL "
                            "AS here").fetchone()["here"]
