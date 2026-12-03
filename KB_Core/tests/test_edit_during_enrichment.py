"""A note edited while the enrichment lane is working on it is processed again.

The worker claims a note and hands each settle (`mark_enriched`, `mark_enrichment_failed`)
the content hash it claimed. When the row's hash has moved since, the settle leaves the
note at 'pending' and records nothing else: the run saw text the note no longer holds, so
it is neither the new text's completion nor one of its tries. These tests use a note of an
ingested source, flagged by hand, because the rule holds for every source.
"""
from uuid import uuid4

from kb_core.domain import NodePatch
from kb_core.identity import content_hash
from kb_core.ingest.enrichment import EnrichmentWorker
from kb_core.ingest.inference import InferenceError
from kb_core.reply import MalformedReply
from tests.agent_notes import ingested_note, stored

ROUTE = "claude-cli:m1"


class _Edits:
    """Runs `action(node, kb)` on its first call only (an edit landing mid-run), then
    returns or raises by `outcome`: None returns nothing, "error" raises a timeout, "bad"
    raises a bad extraction reply stamped by hand as `kb_core.reply.watch` would stamp it,
    cut off at the token limit when `cut` is set."""
    name = "edits"

    def __init__(self, action, outcome=None, *, cut=False):
        self.action = action
        self.outcome = outcome
        self.cut = cut
        self.calls = 0

    def enrich(self, node, kb, *, only=None):
        self.calls += 1
        if self.calls == 1:
            self.action(node, kb)
        if self.outcome == "error":
            raise InferenceError("timed out")
        if self.outcome == "bad":
            exc = MalformedReply.cut() if self.cut else MalformedReply("entities", "a list")
            exc.call = "extract_entities"
            exc.route = ROUTE
            exc.provider = "claude-cli"
            exc.report = {"passes": [], "providers": [ROUTE]}
            raise exc
        return None


def _edit(node, kb):
    kb.update(node.id, NodePatch(content="second text"))


def _flagged(kb, ext="n1"):
    n = ingested_note(kb, ext=ext)
    kb.flag_stale_enrichment()
    return n


def test_a_note_edited_while_it_is_processed_stays_pending_and_is_processed_again(kb, pool):
    n = _flagged(kb)
    worker = EnrichmentWorker(kb, [_Edits(_edit)])

    assert worker.run() == 1
    row = stored(pool, n.id)
    assert row["enrichment_status"] == "pending"
    assert row["enriched_at"] is None
    assert row["enriched_hash"] is None
    assert kb.ingest_log(event="enrichment_done") == []

    assert worker.run() == 1
    row = stored(pool, n.id)
    assert row["enrichment_status"] == "done"
    assert row["enriched_hash"] == row["content_hash"]
    done = kb.ingest_log(event="enrichment_done")
    assert len(done) == 1
    assert done[0]["content_hash"] == content_hash("T", "second text")


def test_a_failure_on_text_that_has_since_changed_is_not_a_try_of_the_new_text(kb, pool):
    n = _flagged(kb)

    assert EnrichmentWorker(kb, [_Edits(_edit, "error")]).run() == 1

    row = stored(pool, n.id)
    assert row["enrichment_status"] == "pending"
    assert kb.ingest_log(event="enrichment_failed") == []
    assert row["last_analyzed_at"] is None
    assert kb.enrichment_tries(n.id, route=None) == 0


def test_a_last_try_on_text_that_has_since_changed_does_not_end_the_new_text(kb, pool):
    n = _flagged(kb)
    worker = EnrichmentWorker(kb, [_Edits(_edit, "bad", cut=True)])

    assert worker.run() == 1
    row = stored(pool, n.id)
    assert row["enrichment_status"] == "pending"
    assert kb.ingest_log(event="enrichment_done") == []
    assert kb.ingest_log(event="enrichment_failed") == []
    assert row["attempted_class_hash"] is None
    assert kb.bad_reply_summary()["notes_with_failed_pass"] == 0

    # The enricher no longer edits and is cut off again: the last try ends the text it
    # was made on.
    assert worker.run() == 1
    row = stored(pool, n.id)
    assert row["enrichment_status"] == "done"
    assert row["attempted_class_hash"] == kb.active_class_hash()


def test_an_edit_back_to_the_claimed_text_settles_the_note(kb, pool):
    n = _flagged(kb)

    def there_and_back(node, kb):
        kb.update(node.id, NodePatch(content="second text"))
        kb.update(node.id, NodePatch(content=n.content))

    assert EnrichmentWorker(kb, [_Edits(there_and_back)]).run() == 1

    row = stored(pool, n.id)
    assert row["enrichment_status"] == "done"
    assert row["enriched_hash"] == row["content_hash"]


def test_an_edit_of_the_summary_alone_settles_the_note(kb, pool):
    n = _flagged(kb)

    def summarise(node, kb):
        kb.update(node.id, NodePatch(summary="a summary"))

    assert EnrichmentWorker(kb, [_Edits(summarise)]).run() == 1

    assert stored(pool, n.id)["enrichment_status"] == "done"


def test_without_a_claimed_hash_both_marks_do_what_they_did(kb, pool):
    n = _flagged(kb)
    m = _flagged(kb, ext="n2")

    assert kb.mark_enriched(n.id) is True
    assert stored(pool, n.id)["enrichment_status"] == "done"

    assert kb.mark_enrichment_failed(m.id, error="X: y") is True
    assert stored(pool, m.id)["enrichment_status"] == "failed"
    assert len(kb.ingest_log(event="enrichment_failed")) == 1

    assert kb.mark_enriched(uuid4()) is False


def test_the_claimed_hash_of_unchanged_text_settles_the_note(kb, pool):
    n = _flagged(kb)
    m = _flagged(kb, ext="n2")

    assert kb.mark_enriched(n.id, claimed_hash=n.content_hash) is True
    assert stored(pool, n.id)["enrichment_status"] == "done"

    assert kb.mark_enrichment_failed(m.id, error="X: y", claimed_hash=m.content_hash) is True
    assert stored(pool, m.id)["enrichment_status"] == "failed"
    assert len(kb.ingest_log(event="enrichment_failed")) == 1


def test_a_moved_hash_stamps_no_cursor_and_no_clock(kb, pool):
    n = _flagged(kb)
    m = _flagged(kb, ext="n2")
    kb.claim_enrichment(10)

    assert kb.mark_enriched(n.id, claimed_hash="0" * 64, class_hash="c", kind_hash="k",
                            gate=True, attempted_class_hash="a", reset_kind=True,
                            detail={"providers": [ROUTE]}) is False
    row = stored(pool, n.id)
    assert row["enrichment_status"] == "pending"
    for column in ("enriched_at", "enriched_hash", "analyzed_class_hash",
                   "attempted_class_hash", "last_gate_analyzed_at", "last_analyzed_at"):
        assert row[column] is None, column
    assert kb.ingest_log(event="enrichment_done") == []

    assert kb.mark_enrichment_failed(m.id, error="X: y", route="r",
                                     claimed_hash="0" * 64) is False
    row = stored(pool, m.id)
    assert row["enrichment_status"] == "pending"
    for column in ("enriched_at", "enriched_hash", "last_analyzed_at"):
        assert row[column] is None, column
    assert kb.ingest_log(event="enrichment_failed") == []
