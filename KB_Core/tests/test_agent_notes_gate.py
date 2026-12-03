"""The triage gate never judges a note an agent wrote.

A note with the source an agent's writes carry (`agent`) holds what the agent chose to
write down, so no model is asked whether it is noise or stale: `LLMEnricher.enrich` skips
the `entity_gate` pass for it (in the enrichment lane, in re-analysis, in the manual
re-crawl and in the re-analysis backfill alike), clears a noise mark an earlier run left on
it, and `KnowledgeBase.due_for_reanalysis` never reports the gate's clock as due for it, or
a clock that is never stamped would select the note on every tick. A note of any other
source is gated exactly as before.
"""
from kb_core.analysis.reanalysis import ReanalysisWorker
from kb_core.ingest.enrichment import EnrichmentWorker
from kb_core.ingest.llm import LLMEnricher
from kb_core.knowledge_base import DueReasons
from tests.agent_notes import GOOD, BySystem, agent_note, ingested_note, shipped_passes, stored

NOISE_AND_STALE = '{"noise": true, "stale": true, "reason": "x"}'
AFTER_THE_GATE = ["discover", "classify", "extract", "kind"]


def _done(pool, id, *, gate_days_ago=None):
    """Set a note to 'done' (first enrichment finished) and, when given, its gate clock."""
    with pool.connection() as conn:
        conn.execute("UPDATE nodes SET enrichment_status = 'done' WHERE id = %s", (id,))
        if gate_days_ago is not None:
            conn.execute(
                "UPDATE nodes SET last_gate_analyzed_at = now() - make_interval(days => %s) "
                "WHERE id = %s", (gate_days_ago, id))


def _hashes(kb) -> dict:
    return {"class_hash": kb.active_class_hash(), "kind_hash": kb.doc_kind_vocab_hash()}


def _db_now(pool):
    with pool.connection() as conn:
        return conn.execute("SELECT now() AS now").fetchone()["now"]


def _recrawl(*names):
    return [p for p in shipped_passes("recrawl") if p.name in names]


def test_the_gate_is_never_asked_about_an_agent_note(kb):
    client = BySystem({**GOOD, "gate": NOISE_AND_STALE})
    n = agent_note(kb)
    report = LLMEnricher(client, shipped_passes()).enrich(n, kb)
    assert client.systems == AFTER_THE_GATE
    assert report["passes"] == ["discover_classes", "classify_memory", "extract_entities",
                                "doc_kind"]
    after = kb.get(n.id)
    assert after.lifecycle == "active"
    assert after.entity_eligible is True
    assert after.dead_at is None
    assert after.doc_kind == "memo"


def test_an_ingested_note_is_still_asked(kb):
    client = BySystem({**GOOD, "gate": NOISE_AND_STALE})
    n = ingested_note(kb)
    LLMEnricher(client, shipped_passes()).enrich(n, kb)
    # A noise and stale verdict keeps the entity passes off, as it always has.
    assert client.systems == ["gate", "kind"]
    assert kb.get(n.id).lifecycle != "active"


def test_an_agent_note_an_earlier_run_marked_noise_is_eligible_again_when_next_enriched(
        kb, pool):
    n = agent_note(kb)
    kb.set_entity_eligible(n.id, False, reason="mashed keys")
    client = BySystem()
    LLMEnricher(client, shipped_passes()).enrich(kb.get(n.id), kb)
    after = kb.get(n.id)
    assert after.entity_eligible is True
    assert after.entity_skip_reason is None
    assert client.systems == AFTER_THE_GATE
    with pool.connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM entity_candidates WHERE memory_id = %s AND normalized_name = 'acme'",
            (n.id,)).fetchone()
    assert row is not None


def test_an_ingested_note_marked_noise_stays_noise_until_its_gate_says_otherwise(kb):
    n = ingested_note(kb)
    kb.set_entity_eligible(n.id, False, reason="mashed keys")
    client = BySystem()
    LLMEnricher(client, shipped_passes()[1:]).enrich(kb.get(n.id), kb)
    assert client.systems == ["kind"]
    assert kb.get(n.id).entity_eligible is False


def test_a_retired_agent_note_is_not_brought_back_by_enrichment(kb):
    n = agent_note(kb)
    kb.mark_dead(n.id, reason="filed away")
    client = BySystem()
    LLMEnricher(client, shipped_passes()).enrich(kb.get(n.id), kb)
    after = kb.get(n.id)
    assert client.systems == ["kind"]
    assert after.dead_at is not None
    assert after.dead_reason == "filed away"


def test_an_agent_note_under_an_excluded_folder_gets_no_entity_pass(kb):
    n = agent_note(kb, parent_path="archive")
    kb.set_analysis_excluded(kb.get_by_path("archive").id, True)
    client = BySystem()
    LLMEnricher(client, shipped_passes()).enrich(kb.get(n.id), kb)
    assert client.systems == ["kind"]


def test_re_analysis_never_finds_the_gate_due_for_an_agent_note(kb, pool):
    a = agent_note(kb)
    i = ingested_note(kb)
    for n in (a, i):
        _done(pool, n.id)
        kb.mark_analyzed(n.id, **_hashes(kb))

    def due():
        return {n.id: r for n, r in kb.due_for_reanalysis(["agent", "notes"], limit=10,
                                                          **_hashes(kb))}

    first = due()
    assert a.id not in first
    assert first[i.id].due_gate is True

    for n in (a, i):
        _done(pool, n.id, gate_days_ago=31)
    later = due()
    assert a.id not in later
    assert later[i.id].due_gate is True

    kb.upsert_entity_class("pattern", description="a recurring shape", active=True)
    moved = due()
    assert moved[a.id] == DueReasons(due_class=True, due_kind=False, due_gate=False)


def test_an_agent_note_with_no_gate_clock_is_not_selected_tick_after_tick(kb, pool):
    n = agent_note(kb)
    _done(pool, n.id)
    # The kind cursor is current, so the run below cannot move a vocabulary it is due on.
    kb.mark_analyzed(n.id, kind_hash=kb.doc_kind_vocab_hash())
    client = BySystem()
    worker = ReanalysisWorker(
        kb, [LLMEnricher(client, _recrawl("entity_gate", "extract_entities"))], ["agent"])
    assert worker.run() == 1
    assert client.systems == ["extract"]
    assert worker.run() == 0
    assert stored(pool, n.id)["last_gate_analyzed_at"] is None


def test_a_manual_re_crawl_of_an_agent_note_runs_every_pass_but_the_gate(kb, pool):
    n = agent_note(kb)
    _done(pool, n.id)
    class_hash = kb.active_class_hash()
    client = BySystem()
    passes = _recrawl("entity_gate", "extract_entities", "doc_kind")
    worker = ReanalysisWorker(kb, [LLMEnricher(client, passes)], ["agent"])
    assert worker.run_node(n.id) == 1
    assert client.systems == ["extract", "kind"]
    row = stored(pool, n.id)
    assert row["last_gate_analyzed_at"] is None
    assert row["analyzed_class_hash"] == class_hash


def test_the_re_analysis_backfill_of_an_agent_note_runs_every_pass_but_the_gate(kb, pool):
    n = agent_note(kb)
    _done(pool, n.id)
    before = _db_now(pool)
    client = BySystem()
    passes = _recrawl("entity_gate", "extract_entities", "doc_kind")
    worker = ReanalysisWorker(kb, [LLMEnricher(client, passes)], ["agent"])
    assert worker.backfill(before) == 1
    assert client.systems == ["extract", "kind"]
    assert stored(pool, n.id)["last_gate_analyzed_at"] is None
    assert kb.get(n.id).lifecycle == "active"


def test_a_failed_manual_re_crawl_leaves_an_agent_notes_gate_clock_unset(kb, pool):
    """A failed re-analysis records the cursors it was asked for as attempted. The gate
    is never asked about an agent note, so its clock is not one of them: stamped, it would
    read to `KnowledgeBase.queue_agent_notes` as a run through the gate after the note's
    completion, and the queueing flag would send an analysed note through the lane again
    after every failed re-crawl."""
    from kb_core.embed_backfill import queue_agent_notes

    class Unreachable:
        provider = "claude-cli"
        model = "m1"

        def complete(self, *_a, **_kw):
            raise RuntimeError("the model was unreachable")

    n = agent_note(kb)
    assert EnrichmentWorker(kb, [LLMEnricher(BySystem(), shipped_passes())]).run() == 1
    passes = _recrawl("entity_gate", "extract_entities", "doc_kind")
    worker = ReanalysisWorker(kb, [LLMEnricher(Unreachable(), passes)], ["agent"])
    assert worker.run_node(n.id) == 1
    row = stored(pool, n.id)
    assert row["attempted_class_hash"] == kb.active_class_hash()
    assert row["last_gate_analyzed_at"] is None
    assert queue_agent_notes(kb) == 0


def test_the_lane_leaves_an_agent_notes_gate_clock_unset(kb, pool):
    n = agent_note(kb)
    kb.flag_stale_enrichment(source="agent")
    class_hash = kb.active_class_hash()
    worker = EnrichmentWorker(kb, [LLMEnricher(BySystem(), shipped_passes())])
    assert worker.run() == 1
    row = stored(pool, n.id)
    assert row["enrichment_status"] == "done"
    assert row["last_gate_analyzed_at"] is None
    assert row["analyzed_class_hash"] == class_hash
    (done,) = kb.ingest_log(event="enrichment_done")
    assert done["detail"] == {"providers": ["claude-cli:m1"],
                              "passes": ["classify_memory", "discover_classes", "doc_kind",
                                         "extract_entities"]}
