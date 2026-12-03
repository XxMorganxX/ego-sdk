"""backfill() embeds every node with embedding IS NULL, in batches, and stops cleanly.

That default takes folders, entity nodes and the notes of a source that is never queued
for enrichment along with everything else. `enriched_only` (`--enriched-only` on the
command) narrows it to the notes the enrich lane finished without a vector, which is what
a refused embedder leaves behind, and is the selection the recovery guides name.
"""

import pytest

from kb_core.domain import NodeRecord
from kb_core.embed_backfill import backfill, queue_agent_notes, stale_backfill
from kb_core.ingest.embedding import EmbeddingEnricher


class FakeEmbeddingClient:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return [[0.0] * 1024 for _ in texts]


def test_backfill_embeds_all_unembedded(kb):
    for i in range(3):
        kb.upsert(NodeRecord(source="agent", external_id=f"b{i}", type="note",
                             content=f"content {i}", slug=f"b{i}", title="T"))
    client = FakeEmbeddingClient()
    n = backfill(kb, EmbeddingEnricher(client), batch=2)
    assert n == 3
    assert kb.unembedded_nodes() == []
    assert len(client.calls) == 3


def test_backfill_skips_already_embedded(kb):
    pre = kb.upsert(NodeRecord(source="agent", external_id="pre", type="note",
                               content="x", slug="pre", title="T"))
    kb.set_embedding(pre.id, [0.0] * 1024, embedded_hash="pre")
    kb.upsert(NodeRecord(source="agent", external_id="new", type="note",
                         content="y", slug="new", title="T"))
    client = FakeEmbeddingClient()
    n = backfill(kb, EmbeddingEnricher(client), batch=10)
    assert n == 1
    assert len(client.calls) == 1


def _a_database_after_a_refused_embedder(kb):
    """One of each kind of node that has no vector, and one note that has one.

    `skipped` is what a refused embedder leaves: a note the enrich lane finished, with no
    vector. Around it are the nodes that lane never embeds: the folders above it, an
    entity with its class, a note of a source that is never queued for enrichment (as
    `is_enrichable = false` leaves it), and a note still waiting for the lane.
    """
    done = kb.upsert(NodeRecord(source="agent", external_id="done", type="note",
                                content="the ferry timetable", slug="done", title="T",
                                parent_path="harbour.logs"))
    kb.set_embedding(done.id, [0.0] * 1024, embedded_hash="done")
    skipped = kb.upsert(NodeRecord(source="agent", external_id="skipped", type="note",
                                   content="the tide table", slug="skipped", title="T",
                                   parent_path="harbour.logs"))
    kb.flag_stale_enrichment(source="agent")
    for node in kb.claim_enrichment(limit=10):
        kb.mark_enriched(node.id)
    unqueued = kb.upsert(NodeRecord(source="feed", external_id="unqueued", type="note",
                                    content="the lamp schedule", slug="unqueued", title="T"))
    waiting = kb.upsert(NodeRecord(source="agent", external_id="waiting", type="note",
                                   content="the buoy survey", slug="waiting", title="T"))
    kb.flag_stale_enrichment(source="agent")
    kb.upsert_entity("Harbour office", categories=["organization"])
    return skipped, unqueued, waiting


def test_enriched_only_selects_the_notes_enrichment_finished_without_a_vector(kb):
    skipped, unqueued, waiting = _a_database_after_a_refused_embedder(kb)
    everything = kb.unembedded_nodes(limit=100)
    # The default selection is every node with no vector: scaffolding and all.
    assert {"folder", "entity", "note"} <= {n.type for n in everything}
    assert {skipped.id, unqueued.id, waiting.id} <= {n.id for n in everything}
    assert [n.id for n in kb.unembedded_nodes(limit=100, enriched_only=True)] == [skipped.id]


def test_backfill_enriched_only_embeds_what_a_refusal_skipped_and_nothing_else(kb):
    skipped, unqueued, waiting = _a_database_after_a_refused_embedder(kb)
    before = {n.id for n in kb.unembedded_nodes(limit=100)}
    client = FakeEmbeddingClient()
    n = backfill(kb, EmbeddingEnricher(client), batch=2, enriched_only=True)
    assert n == 1
    assert client.calls == [["T\nthe tide table"]]          # no other text was sent
    # Every other node is as it was: the folders, the entity and its class, the note of
    # the source that is never enriched, and the note the enrich lane has yet to take.
    assert {n.id for n in kb.unembedded_nodes(limit=100)} == before - {skipped.id}
    assert kb.get(unqueued.id).enrichment_status == "none"
    assert kb.get(waiting.id).enrichment_status == "pending"


def test_backfill_by_default_still_embeds_every_node_without_a_vector(kb):
    """The tool's default is unchanged: with no flag it drains `embedding IS NULL`."""
    _a_database_after_a_refused_embedder(kb)
    waiting_for_a_vector = len(kb.unembedded_nodes(limit=100))
    assert backfill(kb, EmbeddingEnricher(FakeEmbeddingClient()), batch=3) == waiting_for_a_vector
    assert kb.unembedded_nodes(limit=100) == []


def _wire_main(monkeypatch, order):
    """Stub the database side of `main`; `order` records what happened when."""
    from types import SimpleNamespace

    from kb_core import engine as E

    pool = SimpleNamespace(close=lambda: order.append("closed"))
    monkeypatch.setenv("KB_DATABASE_URL", "postgresql://unused")
    monkeypatch.setattr(E, "open_pool", lambda dsn: order.append("pool") or pool)
    monkeypatch.setattr(E, "default_registry", lambda: object())
    monkeypatch.setattr(E, "KnowledgeBase", lambda p, r, **_kw: SimpleNamespace(
        unembedded_nodes=lambda limit, enriched_only=False: []))


def test_main_routes_the_embedder_by_the_kb_toml_routing_file(tmp_path, monkeypatch):
    """`kb-embed-backfill` embeds through the routing file its kb.toml names, and still
    builds its router before any pool opens."""
    import kb_core.embed_backfill as cli
    from kb_core.inference_routing import load_routing
    from tests.relocated_routing import relocate_routing

    routing = relocate_routing(tmp_path, monkeypatch)
    order: list = []
    _wire_main(monkeypatch, order)
    real = cli.InferenceRouter

    def recording(env):
        router = real(env)
        order.append(router)
        return router

    monkeypatch.setattr(cli, "InferenceRouter", recording)
    assert cli.main([]) == 0
    assert order[0].routes == load_routing(path=routing)
    assert order[1:] == ["pool", "closed"]


def test_main_without_a_kb_toml_routes_by_the_process_environment(monkeypatch):
    import os
    from types import SimpleNamespace

    import kb_core.embed_backfill as cli

    order: list = []
    _wire_main(monkeypatch, order)
    monkeypatch.setattr(cli, "load_config", lambda **_kw: order.append("config read"))
    monkeypatch.setattr(cli, "InferenceRouter", lambda env: order.append(env) or SimpleNamespace(
        embedder=lambda: object(), embedder_config=SimpleNamespace(api_key=None)))
    assert cli.main([]) == 0
    assert order[0] is os.environ and order[1:] == ["pool", "closed"]    # and no config read


def test_main_refuses_an_unset_embed_key_before_the_pool_opens(tmp_path, monkeypatch):
    """A remote embedder whose key variable is unset stops the command with nothing
    connected: the key reference is resolved by the check before the pool, not first by
    the engine's embedder after it."""
    import kb_core.embed_backfill as cli
    from kb_core.inference_routing import RoutingError
    from tests.fake_embeddings import remote_routing

    monkeypatch.delenv("KB_CONFIG", raising=False)
    monkeypatch.delenv("KB_TENANT", raising=False)
    monkeypatch.delenv("KB_EMBED_API_KEY", raising=False)
    monkeypatch.setenv("KB_INFERENCE_ROUTING", remote_routing(tmp_path, "https://example.com/v1"))
    order: list = []
    _wire_main(monkeypatch, order)
    with pytest.raises(RoutingError, match="KB_EMBED_API_KEY"):
        cli.main([])
    assert "pool" not in order


@pytest.mark.parametrize("argv, enriched_only", [([], False), (["--enriched-only"], True)])
def test_main_hands_the_selection_to_the_backfill(monkeypatch, argv, enriched_only):
    """`--enriched-only` reaches the query, and without it the command selects as it
    always has."""
    from types import SimpleNamespace

    import kb_core.embed_backfill as cli
    from kb_core import engine as E

    asked: list = []
    _wire_main(monkeypatch, [])
    monkeypatch.setattr(E, "KnowledgeBase", lambda p, r, **_kw: SimpleNamespace(
        unembedded_nodes=lambda limit, enriched_only=False: asked.append(enriched_only) or []))
    monkeypatch.setattr(E, "build_embedder", lambda env, kb, timeout=None: SimpleNamespace(
        provider=None))
    assert cli.main(argv) == 0
    assert asked == [enriched_only]


# ---- --stale: vectors made from older text --------------------------------------------

def _a_database_with_a_stale_vector(kb):
    """`stale` was embedded, then edited while no embed reached it, so its vector is of
    the old text; `current` is embedded from the text it has; `bare` has no vector."""
    enricher = EmbeddingEnricher(FakeEmbeddingClient())
    stale = kb.upsert(NodeRecord(source="agent", external_id="stale", type="note",
                                 content="the old tide table", slug="stale", title="T"))
    current = kb.upsert(NodeRecord(source="agent", external_id="current", type="note",
                                   content="the ferry timetable", slug="current", title="T"))
    enricher.enrich(stale, kb)
    enricher.enrich(current, kb)
    kb.upsert(NodeRecord(source="agent", external_id="stale", type="note",
                         content="the new tide table", slug="stale", title="T"))
    bare = kb.upsert(NodeRecord(source="agent", external_id="bare", type="note",
                                content="the buoy survey", slug="bare", title="T"))
    return stale, current, bare


def test_embedded_nodes_walks_every_node_with_a_vector_in_pages(kb):
    stale, current, bare = _a_database_with_a_stale_vector(kb)
    first = kb.embedded_nodes(limit=1)
    second = kb.embedded_nodes(limit=1, after=first[0].id)
    assert kb.embedded_nodes(limit=1, after=second[0].id) == []
    assert {first[0].id, second[0].id} == {stale.id, current.id}


def test_stale_re_embeds_only_a_vector_made_from_older_text(kb):
    stale, current, bare = _a_database_with_a_stale_vector(kb)
    old_hash = kb.get(stale.id).embedded_hash
    client = FakeEmbeddingClient()
    progress: list = []
    assert stale_backfill(kb, EmbeddingEnricher(client), batch=1,
                          on_progress=lambda c, r: progress.append((c, r))) == (2, 1)
    assert client.calls == [["T\nthe new tide table"]]       # no other text was sent
    assert kb.get(stale.id).embedded_hash not in (None, old_hash)
    assert bare.id in {n.id for n in kb.unembedded_nodes(limit=100)}   # filled by no one here
    assert progress[-1] == (2, 1)
    # Run again, there is nothing left to re-embed.
    again = FakeEmbeddingClient()
    assert stale_backfill(kb, EmbeddingEnricher(again), batch=10) == (2, 0)
    assert again.calls == []


def test_stale_stops_on_a_refused_embedder_as_the_other_modes_do(kb):
    from kb_core.ingest.inference import EmbedderConfigError

    _a_database_with_a_stale_vector(kb)

    class Refused(FakeEmbeddingClient):
        def embed(self, texts):
            raise EmbedderConfigError("not the embedder this database records")

    with pytest.raises(EmbedderConfigError):
        stale_backfill(kb, EmbeddingEnricher(Refused(), strict=True), batch=10)


def test_main_refuses_stale_with_enriched_only_before_anything_opens(monkeypatch, capsys):
    import kb_core.embed_backfill as cli

    order: list = []
    _wire_main(monkeypatch, order)
    monkeypatch.setattr(cli, "InferenceRouter", lambda env: order.append("router"))
    assert cli.main(["--stale", "--enriched-only"]) == 2
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "--stale" in err and "--enriched-only" in err
    assert order == []


def test_main_hands_stale_to_the_walk_and_reports_both_counts(monkeypatch, capsys):
    from types import SimpleNamespace

    import kb_core.embed_backfill as cli
    from kb_core import engine as E

    _wire_main(monkeypatch, [])
    asked: list = []
    monkeypatch.setattr(E, "KnowledgeBase", lambda p, r, **_kw: SimpleNamespace(
        unembedded_nodes=lambda **_k: asked.append("unembedded") or [],
        embedded_nodes=lambda limit, after=None: asked.append(("embedded", after)) or []))
    monkeypatch.setattr(E, "build_embedder", lambda env, kb, timeout=None: SimpleNamespace(
        provider=None))
    assert cli.main(["--stale"]) == 0
    assert asked == [("embedded", None)]
    assert "0 node(s) with a vector checked, 0 re-embedded" in capsys.readouterr().out


# ---- --queue-agent-notes: the agent notes stored before agent notes were queued --------

def test_queue_agent_notes_queues_every_stored_agent_note_and_nothing_else(kb, pool):
    """The stored agent notes an earlier version left go back to `pending` with their
    enriched hash cleared: one never queued (as a note stored by an earlier version is),
    one an earlier version analysed (through the triage gate, which stamped the gate clock
    with the completion, as every run that asked the gate did), one whose analysis failed.
    (What the flag leaves is pinned by the tests below.)
    A note of another source and an agent node that is not a note are left as they are."""
    from tests.agent_notes import agent_note, ingested_note

    untouched = agent_note(kb, ext="q1", content="the ferry timetable")
    with pool.connection() as conn:
        conn.execute("UPDATE nodes SET enrichment_status = 'none' WHERE id = %s",
                     (untouched.id,))
    done = agent_note(kb, ext="q2", content="the tide table")
    failed = agent_note(kb, ext="q3", content="the lamp schedule")
    assert {n.id for n in kb.claim_enrichment(10)} == {done.id, failed.id}
    kb.mark_enriched(done.id, gate=True)
    kb.mark_enrichment_failed(failed.id, error="the model was unreachable")
    ingested = ingested_note(kb, ext="q4", content="the buoy survey")
    folder = kb.upsert(NodeRecord(source="agent", external_id="qf", type="folder",
                                  content="a folder", slug="qf"))
    assert kb.get(untouched.id).enrichment_status == "none"
    assert kb.get(done.id).enrichment_status == "done"
    assert kb.get(failed.id).enrichment_status == "failed"

    assert queue_agent_notes(kb) == 3

    for id in (untouched.id, done.id, failed.id):
        node = kb.get(id)
        assert node.enrichment_status == "pending"
        assert node.enriched_hash is None
    assert kb.get(ingested.id).enrichment_status == "none"
    assert kb.get(folder.id).enrichment_status == "none"
    assert {n.id for n in kb.claim_enrichment(10)} == {untouched.id, done.id, failed.id}


def test_main_queues_agent_notes_and_builds_no_embedder(monkeypatch, capsys):
    """The flag opens the engine, queues, prints the count and returns. It builds no
    router, so it reads no routing file and needs no embed key, and no embedder."""
    from types import SimpleNamespace

    import kb_core.embed_backfill as cli
    from kb_core import engine as E

    order: list = []
    _wire_main(monkeypatch, order)
    monkeypatch.setattr(E, "KnowledgeBase", lambda p, r, **_kw: SimpleNamespace(
        queue_agent_notes=lambda: 7))

    def refused(*_a, **_kw):
        raise AssertionError("--queue-agent-notes built a router or an embedder")

    monkeypatch.setattr(cli, "InferenceRouter", refused)
    monkeypatch.setattr(E.Engine, "embedder", refused)
    # The stub pool has no connection to read the version table from (the refusal below
    # is pinned by the tests after this one).
    monkeypatch.setattr(cli, "revival_applied", lambda engine: True)
    assert cli.main(["--queue-agent-notes"]) == 0
    assert capsys.readouterr().out == (
        "[embed-backfill] queued 7 agent note(s) for enrichment; the ingest daemon embeds "
        "and analyses them from here.\n")
    assert order == ["pool", "closed"]


def test_main_refuses_queue_agent_notes_before_the_revival_migration(monkeypatch, capsys):
    """On a database that has not applied the migration reviving the agent notes the
    triage gate retired, the flag queues nothing: a gate-retired note it queued would no
    longer match the migration's re-analysis condition (a note at `done`), so it would
    stay retired when a service applies the migration, which runs once. It says so in one
    line, exits non-zero and closes the pool."""
    from types import SimpleNamespace

    import kb_core.embed_backfill as cli
    from kb_core import engine as E

    order: list = []
    _wire_main(monkeypatch, order)

    def refused():
        raise AssertionError("the flag queued notes before the revival migration")

    monkeypatch.setattr(E, "KnowledgeBase", lambda p, r, **_kw: SimpleNamespace(
        queue_agent_notes=refused))
    monkeypatch.setattr(cli, "revival_applied", lambda engine: False)
    assert cli.main(["--queue-agent-notes"]) == 1
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.count("\n") == 1
    assert cli.REVIVAL_MIGRATION in out.err and "Nothing was queued" in out.err
    assert order == ["pool", "closed"]


def test_revival_applied_reads_the_engines_version_table(pool):
    """`revival_applied` is true on a database that recorded the revival migration and
    false on one that did not (the row is removed inside a transaction that is rolled
    back, so the test database keeps it)."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    import kb_core.embed_backfill as cli

    with pool.connection() as conn:
        engine = SimpleNamespace(schema="public", pool=SimpleNamespace(
            connection=lambda: nullcontext(conn)))
        assert cli.revival_applied(engine) is True
        with conn.transaction(force_rollback=True):
            conn.execute("DELETE FROM schema_migrations WHERE version = %s",
                         (cli.REVIVAL_MIGRATION,))
            assert cli.revival_applied(engine) is False
        assert cli.revival_applied(engine) is True


def test_revival_applied_reads_a_real_engine_in_public_and_in_its_own_schema(pool, schema_db):
    """The same read through `Engine` itself, as `main` makes it: an engine on the test
    database's `public` tables, and one that keeps its tables in the schema `kb`, whose
    version table `revival_applied` must find by the engine's schema. Both adopt a pool the
    suite opened, which the engine never closes."""
    import kb_core.embed_backfill as cli
    from kb_core.config import Database, EngineConfig, Secret
    from kb_core.engine import Engine
    from tests.legacy_policy import LEGACY_POLICY

    public = Engine.open(pool=pool, policy=LEGACY_POLICY, env={})
    assert public.schema == "public" and cli.revival_applied(public) is True
    own = Engine.open(EngineConfig(database=Database(url=Secret.value(schema_db.url),
                                                     schema="kb")),
                      pool=schema_db.pool, policy=LEGACY_POLICY, env={})
    assert own.schema == "kb" and cli.revival_applied(own) is True


@pytest.mark.parametrize("other", ["--stale", "--enriched-only"])
def test_main_refuses_queue_agent_notes_with_another_mode_before_anything_opens(
        monkeypatch, capsys, other):
    import kb_core.embed_backfill as cli

    order: list = []
    _wire_main(monkeypatch, order)
    monkeypatch.setattr(cli, "InferenceRouter", lambda env: order.append("router"))
    monkeypatch.setattr(cli, "load_config", lambda **_kw: order.append("config read"))
    assert cli.main(["--queue-agent-notes", other]) == 2
    err = capsys.readouterr().err
    assert err.startswith("kb-embed-backfill: --queue-agent-notes cannot be combined")
    assert err.count("\n") == 1
    assert order == []


def test_main_without_the_flag_queues_nothing(monkeypatch):
    from types import SimpleNamespace

    import kb_core.embed_backfill as cli
    from kb_core import engine as E

    order: list = []
    _wire_main(monkeypatch, order)

    def refused(**_kw):
        raise AssertionError("the bare command queued notes")

    monkeypatch.setattr(E, "KnowledgeBase", lambda p, r, **_kw: SimpleNamespace(
        unembedded_nodes=lambda limit, enriched_only=False: [],
        requeue_enrichment=refused, queue_agent_notes=refused))
    monkeypatch.setattr(cli, "load_config", lambda **_kw: order.append("config read"))
    monkeypatch.setattr(cli, "InferenceRouter", lambda env: SimpleNamespace(
        embedder=lambda: object(), embedder_config=SimpleNamespace(api_key=None)))
    assert cli.main([]) == 0
    assert order == ["pool", "closed"]


def test_a_second_run_queues_nothing_the_first_one_queued(kb, pool):
    """Run, lane, run again: the second call queues nothing and no model is asked again.
    The notes the first call queued are done for their text, analysed without the gate,
    so they are not queued a second time; and a call made while they still wait counts
    none of them again."""
    from kb_core.ingest.enrichment import EnrichmentWorker
    from kb_core.ingest.llm import LLMEnricher
    from tests.agent_notes import BySystem, FakeEmbeddingClient, agent_note, shipped_passes

    a = agent_note(kb, ext="r1", content="the ferry timetable")
    b = agent_note(kb, ext="r2", content="the tide table")
    with pool.connection() as conn:
        conn.execute("UPDATE nodes SET enrichment_status = 'none' WHERE id = ANY(%s)",
                     ([a.id, b.id],))
    assert queue_agent_notes(kb) == 2
    assert queue_agent_notes(kb) == 0                      # still pending: not counted again
    client = BySystem()
    worker = EnrichmentWorker(kb, [LLMEnricher(client, shipped_passes()),
                                   EmbeddingEnricher(FakeEmbeddingClient())])
    assert worker.run() == 2
    asked = len(client.systems)
    assert asked > 0
    assert {kb.get(i).enrichment_status for i in (a.id, b.id)} == {"done"}

    assert queue_agent_notes(kb) == 0
    assert {kb.get(i).enrichment_status for i in (a.id, b.id)} == {"done"}
    assert worker.run() == 0
    assert len(client.systems) == asked


def test_queue_agent_notes_leaves_a_note_a_worker_holds_and_queues_one_whose_text_moved(
        kb, pool):
    """A note at `processing` is left to its worker (the claimed-hash check queues it again
    if its text moves meanwhile). A note at `done` whose text moved since its completion,
    one whose gate clock a re-analysis stamped after it, and one whose latest completion
    records a gate reply that could not be used (the count of notes ended with a failed
    pass reads it until the note is enriched again) are queued: none is done for its
    current text without the gate. A completion that records another failed pass is
    left: re-analysis runs that pass again by its own cursor."""
    from tests.agent_notes import agent_note

    held = agent_note(kb, ext="h1", content="the ferry timetable")
    moved = agent_note(kb, ext="h2", content="the tide table")
    regated = agent_note(kb, ext="h3", content="the lamp schedule")
    current = agent_note(kb, ext="h4", content="the buoy survey")
    gate_failed = agent_note(kb, ext="h5", content="the harbour log")
    extract_failed = agent_note(kb, ext="h6", content="the pier inventory")
    assert {n.id for n in kb.claim_enrichment(10)} == {
        held.id, moved.id, regated.id, current.id, gate_failed.id, extract_failed.id}
    # Each completion names the pass that ran and stamps its kind cursor, as the worker's
    # settle of a run that asked the document-kind pass does: a completion that names no
    # pass is a note settled without any pass, which the flag queues for that reason alone
    # (the tests after this one).
    for n in (moved, regated, current):
        kb.mark_enriched(n.id, kind_hash="a kind hash", detail={"passes": ["doc_kind"]})
    kb.mark_enriched(gate_failed.id, detail={"failed_pass": "entity_gate"},
                     kind_hash="a kind hash")
    kb.mark_enriched(extract_failed.id, detail={"failed_pass": "extract_entities"},
                     attempted_class_hash="a class hash")
    with pool.connection() as conn:
        conn.execute("UPDATE nodes SET enriched_hash = 'an older hash' WHERE id = %s",
                     (moved.id,))
        conn.execute("UPDATE nodes SET last_gate_analyzed_at = enriched_at + interval '1 day'"
                     " WHERE id = %s", (regated.id,))

    assert queue_agent_notes(kb) == 3

    assert kb.get(held.id).enrichment_status == "processing"
    for id in (current.id, extract_failed.id):
        node = kb.get(id)
        assert node.enrichment_status == "done"
        assert node.enriched_hash == node.content_hash
    for id in (moved.id, regated.id, gate_failed.id):
        node = kb.get(id)
        assert node.enrichment_status == "pending"
        assert node.enriched_hash is None


def test_queue_agent_notes_queues_an_agent_note_settled_with_no_pass(kb, pool):
    """A note the lane settled without asking any model was not analysed: with no
    enricher (the demo, the quickstart's first level) or with the LLM passes off (the
    embedder alone), its completion stamps no class or kind cursor. The flag is how such a
    note reaches class discovery and classification once the passes are on, so it is
    queued; queuing it again costs no model call while the install still runs none. A
    completion whose last try failed on a pass did ask a model about the current text,
    even when the cursors of the passes after the failed one were cleared, and is left."""
    from kb_core.ingest.enrichment import EnrichmentWorker
    from tests.agent_notes import FakeEmbeddingClient, agent_note

    bare = agent_note(kb, ext="s1", content="the ferry timetable")
    assert EnrichmentWorker(kb, []).run() == 1
    embedded = agent_note(kb, ext="s2", content="the tide table")
    assert EnrichmentWorker(kb, [EmbeddingEnricher(FakeEmbeddingClient())]).run() == 1
    failed_early = agent_note(kb, ext="s3", content="the lamp schedule")
    assert {n.id for n in kb.claim_enrichment(10)} == {failed_early.id}
    kb.mark_enriched(failed_early.id, detail={"failed_pass": "discover_classes"},
                     reset_class=True, reset_kind=True)
    for n in (bare, embedded, failed_early):
        node = kb.get(n.id)
        assert node.enrichment_status == "done"
        assert node.enriched_hash == node.content_hash

    assert queue_agent_notes(kb) == 2

    for id in (bare.id, embedded.id):
        node = kb.get(id)
        assert node.enrichment_status == "pending"
        assert node.enriched_hash is None
    assert kb.get(failed_early.id).enrichment_status == "done"


def test_queue_agent_notes_queues_a_no_pass_note_re_analysis_has_visited(kb, pool):
    """Re-analysis runs extraction and the document kind of a note settled with no pass,
    and stamps their cursors, but never discovery or classification. The flag reads
    whether a model was asked from the lane's own completion row, not from cursors
    re-analysis also stamps, so the note is still queued once the passes are on, whichever
    of the two reached it first; after the lane has analysed it, a second call queues
    nothing."""
    from kb_core.analysis.reanalysis import ReanalysisWorker
    from kb_core.ingest.enrichment import EnrichmentWorker
    from kb_core.ingest.llm import LLMEnricher
    from tests.agent_notes import (
        BySystem,
        FakeEmbeddingClient,
        agent_note,
        shipped_passes,
        stored,
    )

    n = agent_note(kb, ext="v1", content="the ferry timetable")
    assert EnrichmentWorker(kb, [EmbeddingEnricher(FakeEmbeddingClient())]).run() == 1
    assert kb.get(n.id).enrichment_status == "done"

    recrawl = [p for p in shipped_passes("recrawl")
               if p.name in ("entity_gate", "extract_entities", "doc_kind")]
    reanalysis = BySystem()
    assert ReanalysisWorker(kb, [LLMEnricher(reanalysis, recrawl)], ["agent"]).run() == 1
    assert reanalysis.systems == ["extract", "kind"]
    row = stored(pool, n.id)
    assert row["analyzed_class_hash"] is not None
    assert row["analyzed_kind_hash"] is not None

    assert queue_agent_notes(kb) == 1
    assert kb.get(n.id).enrichment_status == "pending"

    lane = BySystem()
    assert EnrichmentWorker(kb, [LLMEnricher(lane, shipped_passes()),
                                 EmbeddingEnricher(FakeEmbeddingClient())]).run() == 1
    assert "discover" in lane.systems and "classify" in lane.systems
    assert queue_agent_notes(kb) == 0
    assert kb.get(n.id).enrichment_status == "done"


def _full_lane():
    """The enrichers of a lane that runs the shipped passes and the embedder."""
    from kb_core.ingest.llm import LLMEnricher
    from tests.agent_notes import BySystem, FakeEmbeddingClient, shipped_passes

    return [LLMEnricher(BySystem(), shipped_passes()),
            EmbeddingEnricher(FakeEmbeddingClient())]


def test_queue_agent_notes_reads_the_latest_completion_not_an_older_one_of_the_same_text(
        kb, pool):
    """Only the completion written with the note's latest settle counts. A note analysed
    in full at its current text and then completed again on that same text with no pass
    (queued without an edit, as `requeue_enrichment`, a class block or a merge do, while
    the passes are off) is queued: the older row names passes, but it was written before
    the latest settle. So is a note analysed at one text, edited, then edited back, each
    edit settled with no pass: the full row is of the same text again, and older still."""
    from kb_core.domain import NodePatch
    from kb_core.ingest.enrichment import EnrichmentWorker
    from tests.agent_notes import FakeEmbeddingClient, agent_note

    again = agent_note(kb, ext="w1", content="the ferry timetable")
    assert EnrichmentWorker(kb, _full_lane()).run() == 1
    assert queue_agent_notes(kb) == 0                     # analysed for its current text
    assert kb.requeue_enrichment(source="agent") == 1
    assert EnrichmentWorker(kb, [EmbeddingEnricher(FakeEmbeddingClient())]).run() == 1

    back = agent_note(kb, ext="w2", content="the tide table")
    assert EnrichmentWorker(kb, _full_lane()).run() == 1
    kb.update(back.id, NodePatch(content="the corrected tide table"))
    assert EnrichmentWorker(kb, [EmbeddingEnricher(FakeEmbeddingClient())]).run() == 1
    kb.update(back.id, NodePatch(content="the tide table"))
    assert EnrichmentWorker(kb, [EmbeddingEnricher(FakeEmbeddingClient())]).run() == 1
    for n in (again, back):
        node = kb.get(n.id)
        assert node.enrichment_status == "done"
        assert node.enriched_hash == node.content_hash

    assert queue_agent_notes(kb) == 2
    assert {kb.get(n.id).enrichment_status for n in (again, back)} == {"pending"}
