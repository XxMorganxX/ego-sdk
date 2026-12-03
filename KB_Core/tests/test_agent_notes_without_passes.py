"""A note an agent writes, completed by the enrichment lane while no LLM pass runs.

A note an agent writes is analysed like any other note (every pass but the triage gate).
Only `[enrichment] llm_passes = false`, an enrichment file with no pass, or no enricher
stops the model calls, for every source alike: the lane then completes the note with no
LLM pass, and the embedding enricher, when there is one, gives it its vector. Such a
completion, of an agent note whose text moved since it was last completed, clears the
class and kind cursors of its earlier text, so re-analysis finds extraction and the
document kind due once the passes are back. A note completed again on unchanged text, and
a note of any other source, keep their cursors. `LLMEnricher` and the ingest daemon's
`_build_enrichers` take no setting for agent notes.
"""
import pytest

from kb_core.config import ConfigError
from kb_core.ingest import daemon as D
from kb_core.ingest.embedding import EmbeddingEnricher
from kb_core.ingest.enrichment import EnrichmentWorker
from kb_core.ingest.llm import LLMEnricher
from tests.agent_notes import (
    BySystem,
    FakeEmbeddingClient,
    agent_note,
    ingested_note,
    shipped_passes,
    stored,
)
from tests.test_llm_passes_switch import _wire_with_switch


def _analysed_then_settled(kb, pool, note):
    """Run `note` through the full lane, then settle its cursors on the vocabularies as
    they stand after that run (which itself moved the kind vocabulary), so nothing is due
    for it before whatever the test does next. Returns the stored row."""
    full = EnrichmentWorker(kb, [LLMEnricher(BySystem(), shipped_passes()),
                                 EmbeddingEnricher(FakeEmbeddingClient())])
    assert full.run() == 1
    hashes = {"class_hash": kb.active_class_hash(), "kind_hash": kb.doc_kind_vocab_hash()}
    kb.mark_analyzed(note.id, **hashes)
    assert kb.due_for_reanalysis([note.source], limit=10, **hashes) == []
    row = stored(pool, note.id)
    assert row["analyzed_class_hash"] is not None
    assert row["analyzed_kind_hash"] is not None
    return row


def _due(kb, sources) -> dict:
    hashes = {"class_hash": kb.active_class_hash(), "kind_hash": kb.doc_kind_vocab_hash()}
    return {node.id: r for node, r in kb.due_for_reanalysis(sources, limit=10, **hashes)}


def test_an_agent_note_edited_with_no_llm_enricher_is_queued_by_the_flag(kb, pool):
    """Analysed under the passes, then edited while no LLM enricher is built: the lane's
    completion of the new text names no pass, so the queueing flag reads the note as not
    analysed for its current text and queues it; once a full run has analysed it, a second
    call queues nothing."""
    from kb_core.domain import NodePatch
    from kb_core.embed_backfill import queue_agent_notes

    n = agent_note(kb)
    _analysed_then_settled(kb, pool, n)
    kb.update(n.id, NodePatch(content="the corrected text"))
    assert EnrichmentWorker(kb, [EmbeddingEnricher(FakeEmbeddingClient())]).run() == 1
    assert stored(pool, n.id)["enrichment_status"] == "done"

    assert queue_agent_notes(kb) == 1
    full = EnrichmentWorker(kb, [LLMEnricher(BySystem(), shipped_passes()),
                                 EmbeddingEnricher(FakeEmbeddingClient())])
    assert full.run() == 1
    assert queue_agent_notes(kb) == 0


@pytest.mark.parametrize("enrichers", ["embedder only", "none"])
def test_an_agent_note_edited_with_no_llm_enricher_is_due_for_extraction_and_kind_again(
        kb, pool, enrichers):
    """The same edit made while no LLM enricher is built at all (`llm_passes = false`, an
    enrichment file with no pass, or no enricher): the run completes the new text with no
    LLM pass, so the class and kind cursors of the old text are cleared, and re-analysis
    finds extraction and the document kind due once the passes are back. No model is asked
    by the run itself."""
    from kb_core.domain import NodePatch

    n = agent_note(kb)
    _analysed_then_settled(kb, pool, n)
    kb.update(n.id, NodePatch(content="the corrected text"))
    worker = EnrichmentWorker(
        kb, [EmbeddingEnricher(FakeEmbeddingClient())] if enrichers == "embedder only"
        else [])
    assert worker.run() == 1
    after = stored(pool, n.id)
    assert after["enrichment_status"] == "done"
    assert after["enriched_hash"] == after["content_hash"]
    assert after["analyzed_class_hash"] is None
    assert after["analyzed_kind_hash"] is None
    assert after["attempted_class_hash"] is None
    due = _due(kb, ["agent"])
    assert due[n.id].due_class is True
    assert due[n.id].due_kind is True


def test_an_agent_note_failed_on_its_new_text_is_reset_when_settled_with_no_pass(kb, pool):
    """A failed run pins `enriched_hash` to the text it failed on, so what tells a moved
    text is the note's last completion, not that hash: analysed at one text, edited, failed
    on the new text, then settled with no LLM pass, the note still has the cursors of the
    text it was last completed on cleared. The failed note is put back to `pending` by the
    retry sweep's statement, which leaves `enriched_hash` where the failure pinned it, so
    a reading of that hash would see no moved text here."""
    from kb_core.domain import NodePatch

    n = agent_note(kb)
    _analysed_then_settled(kb, pool, n)
    kb.update(n.id, NodePatch(content="the corrected text"))
    (claimed,) = kb.claim_enrichment(10)
    assert kb.mark_enrichment_failed(n.id, error="X: y",
                                     claimed_hash=claimed.content_hash) is True
    assert stored(pool, n.id)["enriched_hash"] == stored(pool, n.id)["content_hash"]
    assert kb.retry_failed_enrichment(source="agent") == 1
    row = stored(pool, n.id)
    assert row["enrichment_status"] == "pending"
    assert row["enriched_hash"] == row["content_hash"]
    assert EnrichmentWorker(kb, []).run() == 1
    after = stored(pool, n.id)
    assert after["analyzed_class_hash"] is None
    assert after["analyzed_kind_hash"] is None


def test_an_unchanged_agent_note_run_again_with_no_llm_enricher_keeps_its_cursors(kb, pool):
    """A note queued again without an edit (here by `requeue_enrichment`, which clears
    `enriched_hash` as several re-queues do) and settled with no LLM pass completed the
    same text its cursors were stamped for, so they are kept and re-analysis does not redo
    it when the passes return."""
    n = agent_note(kb)
    before = _analysed_then_settled(kb, pool, n)
    assert kb.requeue_enrichment(source="agent") == 1
    assert EnrichmentWorker(kb, [EmbeddingEnricher(FakeEmbeddingClient())]).run() == 1
    after = stored(pool, n.id)
    assert after["enrichment_status"] == "done"
    assert after["analyzed_class_hash"] == before["analyzed_class_hash"]
    assert after["analyzed_kind_hash"] == before["analyzed_kind_hash"]
    assert n.id not in _due(kb, ["agent"])


def test_an_agent_note_edited_then_run_twice_with_no_llm_enricher_stays_due(kb, pool):
    """An edit settled with no LLM pass clears the cursors of the earlier text, and a
    second such run on the same new text (queued again without an edit) does not bring
    them back: both passes are still due once the passes are back."""
    from kb_core.domain import NodePatch

    n = agent_note(kb)
    _analysed_then_settled(kb, pool, n)
    kb.update(n.id, NodePatch(content="the corrected text"))
    assert EnrichmentWorker(kb, [EmbeddingEnricher(FakeEmbeddingClient())]).run() == 1
    assert kb.requeue_enrichment(source="agent") == 1
    assert EnrichmentWorker(kb, [EmbeddingEnricher(FakeEmbeddingClient())]).run() == 1
    after = stored(pool, n.id)
    assert after["analyzed_class_hash"] is None
    assert after["analyzed_kind_hash"] is None
    due = _due(kb, ["agent"])
    assert due[n.id].due_class is True
    assert due[n.id].due_kind is True


def test_an_ingested_note_edited_with_no_llm_enricher_keeps_its_cursors(kb, pool):
    """Only a note an agent wrote gets the reset: a note of any other source edited while
    no LLM enricher is built settles as it always did, with the cursors of its old text and
    the completion row it always had."""
    from kb_core.domain import NodePatch

    n = ingested_note(kb)
    kb.flag_stale_enrichment()
    before = _analysed_then_settled(kb, pool, n)
    kb.update(n.id, NodePatch(content="the corrected text"))
    # The full run made entity nodes, which the same sweep flags beside the edited note.
    assert kb.flag_stale_enrichment() >= 1
    assert stored(pool, n.id)["enrichment_status"] == "pending"
    assert EnrichmentWorker(kb, [EmbeddingEnricher(FakeEmbeddingClient())]).run(
        limit=100) >= 1
    after = stored(pool, n.id)
    assert after["enrichment_status"] == "done"
    assert after["analyzed_class_hash"] == before["analyzed_class_hash"]
    assert after["analyzed_kind_hash"] == before["analyzed_kind_hash"]
    (latest, *_) = [r for r in kb.ingest_log(event="enrichment_done")
                    if r["node_id"] == n.id]
    assert latest["detail"] == {}


@pytest.mark.parametrize("value", ["embed", "full"])
def test_the_enricher_and_build_enrichers_take_no_agent_notes_argument(
        tmp_path, monkeypatch, value):
    with pytest.raises(TypeError):
        LLMEnricher(None, [], agent_notes=value)
    monkeypatch.setattr(D, "InferenceRouter", lambda *_a, **_k: pytest.fail("a router was built"))
    with pytest.raises(TypeError):
        D._build_enrichers({}, llm_passes=False, agent_notes=value)


def test_the_ingest_daemon_refuses_a_kb_toml_naming_agent_notes(monkeypatch, tmp_path):
    """The key is unknown, so the daemon stops at load, naming it, before it builds any
    enricher."""
    seen = _wire_with_switch(monkeypatch, tmp_path,
                             '[database]\nschema = "public"\n[enrichment]\n'
                             'agent_notes = "embed"\n')
    with pytest.raises(ConfigError) as e:
        D.main()
    assert e.value.field == "enrichment.agent_notes"
    assert "enrichers_switch" not in seen
