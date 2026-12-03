"""A note an agent writes or edits is queued by the write itself, then embedded and analysed.

`KnowledgeBase._persist_node` (what `add_memory` and the dashboard's new note call through
`upsert`) and `KnowledgeBase.update` (what `update_memory` calls) set a note with source
`agent` to 'pending' in the statement that writes it, when the note is created or its
content hash (title and text) changes. A move, a write of the summary, tags, link or
document kind alone, and the same text sent again queue nothing; a row a worker holds stays
'processing' and is queued again when its run settles. The enrichment lane then embeds the
note and runs every pass but the gate, with no command run by anyone. A note of any other
source is queued as before, only by its source's own stage.
"""
from pathlib import Path

import pytest

from kb_core.domain import NodePatch, NodeRecord
from kb_core.ingest import daemon as D
from kb_core.ingest.embedding import EmbeddingEnricher
from kb_core.ingest.enrichment import EnrichmentWorker
from kb_core.ingest.llm import LLMEnricher, load_passes
from tests.agent_notes import (
    BySystem,
    FakeEmbeddingClient,
    agent_note,
    ingested_note,
    shipped_passes,
    stored,
)

AFTER_THE_GATE = ["discover", "classify", "extract", "kind"]


def _settle(kb):
    """Finish every queued note as a run that saw its current text would."""
    for node in kb.claim_enrichment(10):
        kb.mark_enriched(node.id)


def _status(kb, id) -> str:
    return kb.get(id).enrichment_status


def _candidates(pool, id) -> "list[str]":
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT normalized_name FROM entity_candidates WHERE memory_id = %s "
            "ORDER BY normalized_name", (id,)).fetchall()
    return [r["normalized_name"] for r in rows]


def _done_rows(kb, id) -> list:
    return [r for r in kb.ingest_log(event="enrichment_done") if r["node_id"] == id]


def test_a_new_agent_note_is_pending_in_the_write_that_made_it(kb, pool):
    n = agent_note(kb)
    assert n.enrichment_status == "pending"
    assert n.enriched_at is None and n.enriched_hash is None
    assert [c.id for c in kb.claim_enrichment(10)] == [n.id]
    with pool.connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM node_processing WHERE node_id = %s AND task = 'enrichment'",
            (n.id,)).fetchone()
    assert row is not None


def test_writing_the_same_text_again_queues_nothing(kb):
    agent_note(kb)
    _settle(kb)
    assert agent_note(kb).enrichment_status == "done"
    assert agent_note(kb, summary="a summary", tags=["x"]).enrichment_status == "done"


def test_a_changed_text_or_title_queues_the_note_again(kb):
    n = agent_note(kb)
    _settle(kb)
    assert agent_note(kb, content="other text").enrichment_status == "pending"
    _settle(kb)
    assert kb.update(n.id, NodePatch(content="third text")).enrichment_status == "pending"
    _settle(kb)
    assert kb.update(n.id, NodePatch(title="Renamed")).enrichment_status == "pending"


def test_an_update_that_leaves_the_text_alone_queues_nothing(kb):
    n = agent_note(kb)
    _settle(kb)
    for patch in (NodePatch(summary="s"), NodePatch(tags=["a"]),
                  NodePatch(uri="https://example.com/a"), NodePatch(doc_kind="memo")):
        assert kb.update(n.id, patch).enrichment_status == "done", patch


def test_a_move_queues_nothing(kb):
    n = agent_note(kb, parent_path="inbox")
    _settle(kb)
    kb.move(n.id, "projects")
    assert _status(kb, n.id) == "done"


def test_a_note_being_processed_is_left_processing_and_runs_again(kb):
    n = agent_note(kb)
    [claimed] = kb.claim_enrichment(10)
    assert kb.update(n.id, NodePatch(content="edited")).enrichment_status == "processing"
    assert agent_note(kb, content="edited twice").enrichment_status == "processing"
    # The run settles on the text it claimed, which the note no longer holds.
    assert kb.mark_enriched(n.id, claimed_hash=claimed.content_hash) is False
    assert _status(kb, n.id) == "pending"


def test_only_an_agent_note_is_queued_by_a_write(kb):
    i = ingested_note(kb)
    assert i.enrichment_status == "none"
    assert ingested_note(kb, content="other").enrichment_status == "none"
    assert kb.update(i.id, NodePatch(content="third")).enrichment_status == "none"
    folder = kb.upsert(NodeRecord(source="agent", external_id="f1", type="folder",
                                  content="a folder", slug="f1"))
    assert folder.enrichment_status == "none"


def test_a_note_stored_before_is_untouched_until_it_is_edited(kb, pool):
    first = agent_note(kb)
    # What a note stored by an earlier version looks like: never queued.
    with pool.connection() as conn:
        conn.execute("UPDATE nodes SET enrichment_status = 'none' WHERE id = %s", (first.id,))
    second = agent_note(kb, ext="a2", content="Orchard opened a second office")
    assert _status(kb, first.id) == "none"
    assert agent_note(kb).enrichment_status == "none"            # sent again, unchanged
    assert [c.id for c in kb.claim_enrichment(10)] == [second.id]
    assert kb.update(first.id, NodePatch(content="edited")).enrichment_status == "pending"


def test_an_agent_note_gets_a_vector_entities_and_a_document_kind_with_no_command(kb, pool):
    n = agent_note(kb)
    client = BySystem()
    embedder = FakeEmbeddingClient()
    worker = EnrichmentWorker(kb, [LLMEnricher(client, shipped_passes()),
                                   EmbeddingEnricher(embedder)])
    assert worker.run() == 1
    after = kb.get(n.id)
    assert after.enrichment_status == "done"
    assert after.embedded_hash is not None
    assert len(embedder.calls) == 1
    assert after.doc_kind == "memo"
    assert client.systems == AFTER_THE_GATE
    assert "acme" in _candidates(pool, n.id)
    assert after.lifecycle == "active"


class _EditOnce:
    """An enricher that edits the note on its first call only (an agent editing the note
    while the lane works on it) and writes nothing of its own."""
    name = "edit-once"

    def __init__(self):
        self.calls = 0

    def enrich(self, node, kb, *, only=None):
        self.calls += 1
        if self.calls == 1:
            kb.update(node.id, NodePatch(content="Orchard moved to Acme Tower"))
        return None


def test_an_edited_agent_note_is_analysed_again_also_when_the_edit_lands_mid_run(kb, pool):
    n = agent_note(kb)
    client = BySystem()
    worker = EnrichmentWorker(kb, [_EditOnce(), LLMEnricher(client, shipped_passes())])
    assert worker.run() == 1
    assert _status(kb, n.id) == "pending"
    assert _done_rows(kb, n.id) == []
    assert worker.run() == 1
    row = stored(pool, n.id)
    assert row["enrichment_status"] == "done"
    assert row["enriched_hash"] == row["content_hash"]
    assert client.systems == AFTER_THE_GATE * 2
    assert kb.update(n.id, NodePatch(content="a third text")).enrichment_status == "pending"
    assert worker.run() == 1
    assert _status(kb, n.id) == "done"


def test_an_agent_note_in_an_excluded_folder_gets_a_kind_and_a_vector_and_no_entity_pass(
        kb, pool):
    agent_note(kb, parent_path="archive")
    _settle(kb)
    kb.set_analysis_excluded(kb.get_by_path("archive").id, True)
    b = agent_note(kb, ext="a2", content="Orchard archived the old plan",
                   parent_path="archive")
    assert b.enrichment_status == "pending"
    client = BySystem()
    embedder = FakeEmbeddingClient()
    worker = EnrichmentWorker(kb, [LLMEnricher(client, shipped_passes()),
                                   EmbeddingEnricher(embedder)])
    assert worker.run() == 1
    after = kb.get(b.id)
    assert after.enrichment_status == "done"
    assert client.systems == ["kind"]
    assert after.embedded_hash is not None
    assert _candidates(pool, b.id) == []


def test_with_no_enricher_a_queued_agent_note_is_settled_without_a_model(kb):
    n = agent_note(kb)
    assert EnrichmentWorker(kb, []).run() == 1
    assert _status(kb, n.id) == "done"


def test_the_demo_settings_build_no_enricher():
    """The README's demo names an enrichment file with no pass and turns embedding off, so
    a note an agent writes while trying it is settled at once and sent to no model."""
    root = Path(__file__).resolve().parents[2]
    if not (root / "examples").is_dir():
        pytest.skip("no examples/ beside this package")
    demo = root / "examples" / "demo-enrichment.toml"
    # A missing file also loads no pass, so the file's presence is asserted on its own.
    assert demo.is_file()
    assert load_passes({"KB_ENRICHMENT_CONFIG": str(demo)}) == []
    assert D._build_enrichers({"KB_ENRICHMENT_CONFIG": str(demo),
                               "KB_EMBED_ENABLED": "0"}) == []
    readme = (root / "README.md").read_text(encoding="utf-8")
    if "examples/demo-sources.toml" not in readme:
        pytest.skip("this tree's README carries no demo")
    assert "examples/demo-enrichment.toml" in readme
    assert '"KB_EMBED_ENABLED": "0"' in readme
