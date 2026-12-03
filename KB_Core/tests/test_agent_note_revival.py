"""The once-only revival of the notes an agent wrote that the triage gate retired.

The gate is no longer asked about a note with source `agent`, so a verdict it gave on one
before is taken back once, by a data migration. The row does not say who retired a note:
the gate and a person (the dashboard API's retire route) both write `dead_at` and a free
text reason. What tells them apart is the order of the stamps inside the run that asked the
gate, in the enrichment lane (claimed, then retired, then settled with the gate reported)
or in re-analysis (first enrichment, then retired, then the gate clock and the re-analysis
row stamped together). These tests build each such run with stand-in enrichers that do
what a stale verdict did, and every way a note retired by hand could look like one, and
run the migration's own statement against them.
"""

import re
from pathlib import Path

import pytest

from kb_core.analysis.reanalysis import ReanalysisWorker
from kb_core.db import MIGRATIONS_DIR
from kb_core.domain import NodeRecord
from kb_core.ingest.enrichment import EnrichmentWorker
from kb_core.knowledge_base import KnowledgeBase
from kb_core.registry import default_registry
from tests.legacy_policy import LEGACY_POLICY

SQL = (MIGRATIONS_DIR / "0064_revive_gated_agent_notes.sql").read_text(encoding="utf-8")
GUIDE = Path(__file__).resolve().parents[2] / "docs" / "operations.md"


class _Retires:
    """What a stale verdict did before the gate stopped being asked about agent notes:
    `mark_dead` inside the run, then the worker's own settle with the gate reported."""

    def enrich(self, node, kb, *, only=None):
        kb.mark_dead(node.id, reason="the event has passed")
        return {"passes": ["entity_gate"]}


class _Gate:
    """A run that asked the gate and was told to keep the note: it touches nothing."""

    def enrich(self, node, kb, *, only=None):
        return {"passes": ["entity_gate"]}


def _run(pool) -> int:
    with pool.connection() as conn:
        return conn.execute(SQL).rowcount


def _note(kb, source: str, ext: str):
    return kb.upsert(NodeRecord(source=source, external_id=ext, type="note",
                                content=f"Acme shipped the Orchard release {ext}",
                                slug=ext, title="T"))


def _killed_in_the_lane(kb, source: str = "agent", ext: str = "k1"):
    n = _note(kb, source, ext)
    kb.flag_stale_enrichment()
    assert EnrichmentWorker(kb, [_Retires()]).run() == 1
    n = kb.get(n.id)
    assert n.dead_at is not None
    return n


def _enriched(kb, source: str = "agent", ext: str = "e1"):
    n = _note(kb, source, ext)
    kb.flag_stale_enrichment()
    assert EnrichmentWorker(kb, [_Gate()]).run() == 1
    n = kb.get(n.id)
    assert n.dead_at is None and n.enrichment_status == "done"
    return n


def _row(pool, id) -> dict:
    with pool.connection() as conn:
        return dict(conn.execute("SELECT * FROM nodes WHERE id = %s", (id,)).fetchone())


def _snapshot(pool, id) -> dict:
    """Every column of the row but the two the revival may write."""
    row = _row(pool, id)
    del row["dead_at"], row["dead_reason"]
    return row


def _fold(text: str) -> str:
    """Lower-cased, `--` comments removed, runs of white space folded to one space."""
    code = "\n".join(line.split("--", 1)[0] for line in text.lower().splitlines())
    return " ".join(code.split())


# ---- what comes back -------------------------------------------------------------------

def test_a_note_the_gate_retired_in_the_enrichment_lane_comes_back(kb, pool):
    n = _killed_in_the_lane(kb)
    before = _snapshot(pool, n.id)
    assert _run(pool) == 1
    after = kb.get(n.id)
    assert after.dead_at is None and after.dead_reason is None
    assert after.lifecycle == "active"
    assert after.enrichment_status == "done"
    assert _snapshot(pool, n.id) == before        # updated_at and enriched_hash included
    assert kb.claim_enrichment(10) == []          # not queued


def test_a_note_the_gate_retired_during_re_analysis_comes_back(kb, pool, monkeypatch):
    # The re-analysis worker no longer counts the gate among the cursors of an agent note
    # it runs (it drops the cursor by comparing the source with AGENT_SOURCE). The run this
    # test builds is one of an earlier version, which stamped that clock as for any note,
    # so the worker is made to see no agent note while it runs.
    import kb_core.analysis.reanalysis as reanalysis

    n = _enriched(kb)
    monkeypatch.setattr(reanalysis, "AGENT_SOURCE", "an earlier version's agent source")
    assert ReanalysisWorker(kb, [_Retires()], ["agent"]).run_node(n.id) == 1
    monkeypatch.undo()
    assert kb.get(n.id).dead_at is not None
    assert _run(pool) == 1
    after = kb.get(n.id)
    assert after.dead_at is None and after.enrichment_status == "done"


class _Fails:
    """A later pass of the same re-analysis run that fails after the verdict."""

    def enrich(self, node, kb, *, only=None):
        raise RuntimeError("the inference server went away")


def test_a_note_the_gate_retired_during_a_re_analysis_run_that_then_failed_comes_back(
        kb, pool, monkeypatch):
    # As in the test above, the run is one of an earlier version. It fails after the
    # verdict, so the worker records it with `mark_analysis_failed`, which stamps the gate
    # clock and the recrawl row's last_done_at together, as a completion does.
    import kb_core.analysis.reanalysis as reanalysis

    n = _enriched(kb)
    failed, completed = [], []
    record_failure, record_completion = kb.mark_analysis_failed, kb.mark_analyzed
    monkeypatch.setattr(kb, "mark_analysis_failed",
                        lambda id, **kw: (failed.append(id), record_failure(id, **kw))[1])
    monkeypatch.setattr(kb, "mark_analyzed",
                        lambda id, **kw: (completed.append(id), record_completion(id, **kw))[1])
    monkeypatch.setattr(reanalysis, "AGENT_SOURCE", "an earlier version's agent source")
    assert ReanalysisWorker(kb, [_Retires(), _Fails()], ["agent"]).run_node(n.id) == 1
    monkeypatch.undo()
    assert failed == [n.id] and completed == []    # recorded as a failure, not a completion
    row = _row(pool, n.id)
    with pool.connection() as conn:
        done = conn.execute("SELECT last_done_at FROM node_processing "
                            "WHERE node_id = %s AND task = 'recrawl'", (n.id,)).fetchone()
    assert row["enriched_at"] < row["dead_at"] <= row["last_gate_analyzed_at"]
    assert done["last_done_at"] == row["last_gate_analyzed_at"]
    assert _run(pool) == 1
    after = kb.get(n.id)
    assert after.dead_at is None and after.enrichment_status == "done"


def test_a_gate_retired_note_a_person_retired_again_comes_back(kb, pool):
    # `mark_dead` keeps the first death time (COALESCE) and replaces only the reason, so a
    # second retire through the dashboard API's route leaves the gate's stamps in place.
    n = _killed_in_the_lane(kb)
    kb.mark_dead(n.id, reason="filed away")      # what POST /api/node/{id}/retire calls
    again = kb.get(n.id)
    assert again.dead_at == n.dead_at and again.dead_reason == "filed away"
    assert _run(pool) == 1
    after = kb.get(n.id)
    assert after.dead_at is None and after.dead_reason is None


# ---- what stays retired ----------------------------------------------------------------

def test_a_note_retired_by_hand_stays_retired(kb, pool):
    n = _enriched(kb)
    kb.mark_dead(n.id, reason="filed away")      # what POST /api/node/{id}/retire calls
    assert _run(pool) == 0
    assert kb.get(n.id).dead_reason == "filed away"


def test_a_note_retired_by_hand_and_enriched_again_later_stays_retired(kb, pool):
    n = _enriched(kb)
    kb.mark_dead(n.id, reason="filed away")
    kb.requeue_enrichment(source="agent")        # what kb-reset-entities does to every note
    assert EnrichmentWorker(kb, [_Gate()]).run() == 1
    row = _row(pool, n.id)
    assert row["last_gate_analyzed_at"] > row["dead_at"]    # the clock is later than the death
    assert _run(pool) == 0
    assert kb.get(n.id).dead_reason == "filed away"


def test_a_note_retired_by_hand_before_it_was_ever_enriched_stays_retired(kb, pool):
    n = _note(kb, "agent", "h1")
    kb.mark_dead(n.id, reason="filed away")
    kb.flag_stale_enrichment()
    assert EnrichmentWorker(kb, [_Gate()]).run() == 1
    assert _run(pool) == 0
    assert kb.get(n.id).dead_reason == "filed away"


def test_a_note_retired_by_hand_whose_clocks_an_earlier_migration_seeded_stays_retired(kb, pool):
    """No current code path produces this row: a later lane run that failed wrote the
    general clock, and the two earlier migrations seeded the gate clock and the re-analysis
    row from it. It carries the stamp order the re-analysis signature reads, but it is not
    at `done`."""
    n = _enriched(kb)
    kb.mark_dead(n.id, reason="filed away")
    with pool.connection() as conn:
        conn.execute("UPDATE nodes SET enrichment_status = 'failed', last_analyzed_at = now(), "
                     "last_gate_analyzed_at = now() WHERE id = %s", (n.id,))
        conn.execute("INSERT INTO node_processing "
                     "(node_id, task, status, queued_at, last_done_at, run_count, updated_at) "
                     "VALUES (%s, 'recrawl', 'done', now(), now(), 1, now()) "
                     "ON CONFLICT (node_id, task) DO UPDATE SET last_done_at = now()", (n.id,))
    row = _row(pool, n.id)
    with pool.connection() as conn:
        done = conn.execute("SELECT last_done_at FROM node_processing "
                            "WHERE node_id = %s AND task = 'recrawl'", (n.id,)).fetchone()
    # The row does carry the order the re-analysis signature reads, so the test cannot
    # pass for the wrong reason.
    assert row["enriched_at"] < row["dead_at"] <= row["last_gate_analyzed_at"]
    assert done["last_done_at"] == row["last_gate_analyzed_at"]
    assert _run(pool) == 0
    assert kb.get(n.id).dead_reason == "filed away"


def test_a_gate_retired_note_of_another_source_stays_retired(kb, pool):
    n = _killed_in_the_lane(kb, source="notes")
    assert _run(pool) == 0
    assert kb.get(n.id).dead_at is not None


def test_a_live_agent_note_and_an_agent_node_that_is_not_a_note_are_untouched(kb, pool):
    live = _enriched(kb)
    killed = _killed_in_the_lane(kb, ext="k2")
    with pool.connection() as conn:
        conn.execute("UPDATE nodes SET type = 'folder' WHERE id = %s", (killed.id,))
    before = _row(pool, live.id)
    assert _run(pool) == 0
    assert _row(pool, live.id) == before
    assert _row(pool, killed.id)["dead_at"] is not None


def test_running_it_twice_changes_nothing_more(kb, pool):
    a = _killed_in_the_lane(kb, ext="k1")
    b = _killed_in_the_lane(kb, ext="k2")
    assert _run(pool) == 2
    assert _run(pool) == 0
    assert kb.get(a.id).dead_at is None and kb.get(b.id).dead_at is None


def test_the_revival_runs_in_an_engine_schema(schema_db):
    # That database is shared by the session and its tests clear the rows they write, as
    # tests/test_schema_engine.py does: a note another test left queued would otherwise be
    # claimed by the lane run below.
    with schema_db.pool.connection() as conn:
        conn.execute("TRUNCATE nodes CASCADE")
    kb = KnowledgeBase(schema_db.pool, default_registry(), policy=LEGACY_POLICY, schema="kb")
    try:
        n = _killed_in_the_lane(kb, ext="s1")
        assert _run(schema_db.pool) == 1
        assert kb.get(n.id).dead_at is None
    finally:
        with schema_db.pool.connection() as conn:
            conn.execute("DELETE FROM nodes WHERE source = 'agent' AND external_id = 's1'")


# ---- the statement and the guide -------------------------------------------------------

def test_the_migration_is_one_update_of_nodes():
    code = _fold(SQL)
    assert code.count("update nodes") == 1
    for banned in ("insert ", "delete ", "alter ", "create ", "drop ", "truncate ",
                   "public.", "search_path"):
        assert banned not in code, banned
    # The status is read in the WHERE and never written: a revived note is not queued.
    assert code.split(" set ", 1)[1].split(" where ", 1)[0] == "dead_at = null, dead_reason = null"


def test_the_guide_prints_the_migrations_own_condition():
    """The guide's query of what the update will revive is the migration's own condition,
    so the two cannot drift. A tree that carries no guide (the package on its own) skips."""
    if not GUIDE.is_file():
        pytest.skip("the operations guide is not part of this tree")
    code = _fold(SQL)
    condition = code[code.index("where "):code.rindex(";")].strip()
    text = GUIDE.read_text(encoding="utf-8")
    section = text.split("\n## Notes an agent writes\n", 1)[1].split("\n## ", 1)[0]
    assert condition in " ".join(section.lower().split())
    assert re.search(r"select n\.id, n\.path::text as path, n\.dead_at from nodes as n",
                     " ".join(section.lower().split()))


def test_the_guides_two_queries_split_the_retired_agent_notes(kb, pool):
    """The guide's first query lists what the update will revive and its second what it
    will leave, every retired agent note in exactly one of them, a note whose gate clock
    was never stamped included."""
    if not GUIDE.is_file():
        pytest.skip("the operations guide is not part of this tree")
    section = GUIDE.read_text(encoding="utf-8").split(
        "\n## Notes an agent writes\n", 1)[1].split("\n## ", 1)[0]
    revives, leaves = re.findall(r"```sql\n(.*?)```", section, re.S)
    gated = _killed_in_the_lane(kb)
    by_hand = _enriched(kb)
    kb.mark_dead(by_hand.id, reason="filed away")
    never = _note(kb, "agent", "h1")
    kb.mark_dead(never.id, reason="filed away")
    assert _row(pool, never.id)["last_gate_analyzed_at"] is None
    with pool.connection() as conn:
        first = {r["id"] for r in conn.execute(revives).fetchall()}
        second = {r["id"] for r in conn.execute(leaves).fetchall()}
    assert first == {gated.id}
    assert second == {by_hand.id, never.id}
    assert _run(pool) == 1
