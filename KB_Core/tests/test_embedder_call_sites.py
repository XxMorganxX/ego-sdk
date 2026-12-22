"""Every place the engine embeds for storage, with an embedder built by the one factory.

What is pinned here is what each caller does when its embedder cannot be used, because
that is where a caller can do damage:

- an embedder that is not the database's own, or one that answers with the wrong width,
  costs the vector and nothing else: the note still finishes enrichment, the entity scan
  and judge still run, the concept run still commits, and the refusal is printed once;
- the one-shot backfill is the exception and stops, because skipping would hand it the
  same notes for ever;
- a remote embedder that is down defers the work and idles the lane, as a completion
  provider that is down does, and a local embedder takes none of those branches;
- a default install is untouched: the request to the local server is byte-identical, and
  a database that held vectors before embedders were recorded is adopted by the local
  embedder and refused to a remote one.

The remote and the local endpoint are both the loopback fake. Every note, model name and
key is invented.
"""
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from kb_core.consolidate import _embed_labels
from kb_core.consolidate import run_once as consolidate_once
from kb_core.domain import NodeRecord
from kb_core.embed_backfill import backfill
from kb_core.embedder import build_embedder
from kb_core.embedding import QUERY_INSTRUCTION, EmbeddingIdentity
from kb_core.entity_resolve import run_once as resolve_once
from kb_core.inference_routing import TASKS
from kb_core.ingest.daemon import _build_enrichers, build_jobs, enrich_gate_providers
from kb_core.ingest.embedding import EmbeddingEnricher, build_embedding_enricher
from kb_core.ingest.enrichment import EnrichmentWorker
from kb_core.ingest.inference import EmbeddingIdentityMismatch, ProviderUnavailable
from tests.embed_db import migrated_kb, scratch_engine_database
from tests.fake_embeddings import fake_embeddings, remote_routing
from tests.test_consolidate import LabelOnlyClient, _seed_two_projects

KEY = "not-a-real-key"
REMOTE = EmbeddingIdentity("openai-compatible", "example-embed", 1024, "")
# A record no embedder in this file matches: whatever is configured is "not the one".
OTHER = EmbeddingIdentity("local", "example-other", 1024, QUERY_INSTRUCTION)


def _note(kb, n, content=None):
    """Upsert one note and return it."""
    return kb.upsert(NodeRecord(
        source="agent", external_id=f"survey-{n}", type="note", slug=f"survey-{n}",
        title="Lighthouse survey",
        content=content or f"tide tables for the north quay, sheet {n}"))


def _remote_env(tmp_path, server, **kw):
    """An environment that embeds through `server`'s OpenAI-compatible endpoint and runs
    no completion pass (the enrichment file it names does not exist)."""
    return {"KB_INFERENCE_ROUTING": remote_routing(tmp_path, server.openai_url, **kw),
            "KB_EMBED_API_KEY": KEY,
            "KB_ENRICHMENT_CONFIG": str(tmp_path / "absent.toml")}


class _Marker:
    """An enricher that only records the notes it was handed: the proof that the passes
    beside the embedding step still ran."""
    name = "marker"

    def __init__(self, seen):
        self._seen = seen

    def enrich(self, node, kb, *, only=None):
        self._seen.append(node.id)
        return None


# ---- a refused embedder costs the vector and nothing else --------------------------------

def test_a_mismatch_skips_the_vector_and_the_node_still_finishes(kb, tmp_path):
    kb.check_embedding_identity(OTHER, record=True)
    nodes, seen = [_note(kb, i) for i in range(2)], []
    kb.flag_stale_enrichment()
    with fake_embeddings() as server:
        env = _remote_env(tmp_path, server)
        marker = _Marker(seen)
        assert EnrichmentWorker(kb, [marker, build_embedding_enricher(env, kb)]).run(limit=10) == 2
    assert sorted(seen) == sorted(n.id for n in nodes)            # the other passes ran
    for node in nodes:
        stored = kb.get(node.id)
        assert stored.enrichment_status != "failed" and stored.embedded_hash is None
    assert server.requests == []                                  # no text was sent
    assert kb.unembedded_nodes(limit=10) != []                    # no vector was written
    assert kb.embedding_identity() == OTHER


def test_a_mismatch_is_reported_once_for_many_nodes(kb, tmp_path, caplog, engine_log):
    kb.check_embedding_identity(OTHER, record=True)
    for i in range(5):
        _note(kb, i)
    kb.flag_stale_enrichment()
    caplog.clear()
    with fake_embeddings() as server:
        EnrichmentWorker(kb, [build_embedding_enricher(_remote_env(tmp_path, server), kb)]).run(limit=10)
    [(level, message)] = engine_log("kb_core.knowledge_base")
    assert level == "ERROR" and "is not supported" in message
    assert message.startswith("[kb] embedding: this database's vectors were made by ")


def test_backfill_stops_on_a_mismatch_instead_of_looping(kb, tmp_path):
    kb.check_embedding_identity(OTHER, record=True)
    _note(kb, 0)
    with fake_embeddings() as server:
        embedder = build_embedder(_remote_env(tmp_path, server), kb)
        with pytest.raises(EmbeddingIdentityMismatch):
            backfill(kb, EmbeddingEnricher(embedder, strict=True))


def test_the_recovery_backfill_fills_what_a_refusal_skipped_and_only_that(kb, tmp_path):
    """The step the guides give once a refused embedder is put right. Two notes arrive
    while another model is configured and finish enrichment without a vector. With the
    database's own embedder restored, the recovery run embeds those two and sends the
    provider nothing else: not the folders, and not the note of a source that is never
    queued for enrichment, whose text the operator kept away from every model."""
    kb.check_embedding_identity(REMOTE, record=True)
    unqueued = kb.upsert(NodeRecord(
        source="feed", external_id="lamp-1", type="note", slug="lamp-1",
        parent_path="quay.surveys", title="Lamp schedule",
        content="the lamp is lit at dusk"))
    arrived = [_note(kb, i) for i in range(2)]
    kb.flag_stale_enrichment(source="agent")
    with fake_embeddings() as server:
        refused = build_embedding_enricher(_remote_env(tmp_path, server, model="example-other"), kb)
        assert EnrichmentWorker(kb, [refused]).run(limit=10) == 2
        assert server.requests == []
        assert all(kb.get(n.id).enrichment_status == "done" for n in arrived)
        restored = build_embedder(_remote_env(tmp_path, server), kb)
        assert backfill(kb, EmbeddingEnricher(restored, strict=True), enriched_only=True) == 2
        sent = [text for request in server.requests for text in request["body"]["input"]]
    assert sorted(sent) == sorted(f"{n.title}\n{n.content}" for n in arrived)
    assert all(kb.get(n.id).embedded_hash for n in arrived)
    left = kb.unembedded_nodes(limit=100)
    assert unqueued.id in {n.id for n in left} and "folder" in {n.type for n in left}


def test_a_wrong_length_reply_stores_no_vector(kb, tmp_path):
    node = _note(kb, 0)
    kb.flag_stale_enrichment()
    with fake_embeddings(dimensions=3) as server:
        enricher = build_embedding_enricher(_remote_env(tmp_path, server), kb)
        assert EnrichmentWorker(kb, [enricher]).run(limit=10) == 1
    stored = kb.get(node.id)
    assert stored.enrichment_status != "failed" and stored.embedded_hash is None
    assert kb.unembedded_nodes(limit=10) != []
    assert kb.embedding_identity() is None        # a reply of the wrong width records nobody


# ---- a default install, and the step from it to a remote embedder ------------------------

def test_a_local_install_with_vectors_and_no_record_is_adopted_on_the_first_write(
        kb, engine_log):
    old = _note(kb, 0)
    kb.set_embedding(old.id, [0.0] * 1024, embedded_hash="before-the-record-existed")
    new = _note(kb, 1)
    with fake_embeddings(model="example-local-embed") as server:
        enricher = build_embedding_enricher({"KB_INFERENCE_URL": server.url}, kb)
        result = enricher.enrich(new, kb)
    assert [r["path"] for r in server.requests] == ["/embed"]
    assert server.requests[0]["body"] == {"input": [f"{new.title}\n{new.content}"]}
    assert result == {"providers": ["local:example-local-embed"]}
    assert kb.embedding_identity() == EmbeddingIdentity(
        "local", "example-local-embed", 1024, QUERY_INSTRUCTION)
    assert kb.get(old.id).embedded_hash == "before-the-record-existed"   # nothing re-embedded
    assert engine_log("kb_core.knowledge_base") == [
        ("INFO", "[kb] embedding: this database already held vectors and no embedder record; "
                 "adopted them as local:example-local-embed (1024 dimensions)")]


def test_switching_an_existing_local_install_to_a_remote_embedder_is_refused(
        kb, tmp_path, caplog, engine_log):
    """The vectors of a database with no record were made by the local embedder. A remote
    one must not be recorded as their maker, and must be sent nothing."""
    old = _note(kb, 0)
    kb.set_embedding(old.id, [0.0] * 1024, embedded_hash="before-the-record-existed")
    new, seen = [_note(kb, i) for i in (1, 2)], []
    kb.flag_stale_enrichment()
    caplog.clear()
    with fake_embeddings() as server:
        env = _remote_env(tmp_path, server)
        ran = EnrichmentWorker(kb, [_Marker(seen), build_embedding_enricher(env, kb)]).run(limit=10)
    # Every pending note was processed: the two new ones and `old`, whose summary pass
    # never ran either.
    assert ran == 3 and sorted(seen) == sorted(n.id for n in (old, *new))
    for node in (old, *new):
        assert kb.get(node.id).enrichment_status != "failed"
    assert server.requests == []
    assert all(kb.get(n.id).embedded_hash is None for n in new)
    assert kb.get(old.id).embedded_hash == "before-the-record-existed"
    assert kb.embedding_identity() is None
    [(level, message)] = engine_log("kb_core.knowledge_base")
    assert level == "ERROR" and "is not supported" in message
    assert message.startswith("[kb] embedding: this database's vectors were made by the local ")


def test_the_enrichers_build_with_the_local_server_down(kb, tmp_path):
    """Nothing listens on that port. Building an embedder contacts no server, so ingest
    starts while the local server is still down."""
    enrichers = _build_enrichers({"KB_INFERENCE_URL": "http://127.0.0.1:9",
                                  "KB_ENRICHMENT_CONFIG": str(tmp_path / "absent.toml")}, kb=kb)
    assert len(enrichers) == 1 and isinstance(enrichers[0], EmbeddingEnricher)


# ---- a remote embedder end to end --------------------------------------------------------

def test_a_remote_embedder_ingests_on_a_fresh_database(tmp_path):
    with scratch_engine_database("ingest") as url, migrated_kb(url) as (kb, pool):
        for i in range(2):
            _note(kb, i)
        kb.flag_stale_enrichment()
        with fake_embeddings() as server:
            enricher = build_embedding_enricher(_remote_env(tmp_path, server), kb)
            assert EnrichmentWorker(kb, [enricher]).run() == 2
            assert kb.unembedded_nodes(limit=10) == []
            provenance = enricher.enrich(_note(kb, 2), kb)
        assert kb.embedding_identity() == REMOTE
        with pool.connection() as conn:
            assert conn.execute("SELECT adopted FROM embedding_identity").fetchone()["adopted"] is False
        assert server.requests and all(
            r["headers"].get("Authorization") == f"Bearer {KEY}" for r in server.requests)
        assert provenance == {"providers": ["openai-compatible:example-embed"]}


def test_a_long_note_sends_its_chunks_to_the_remote_endpoint(kb, tmp_path):
    body = ("tide tables for the north quay " * 300)[:9000]
    assert len(body) == 9000
    node = _note(kb, 0, content=body)
    with fake_embeddings() as server:
        build_embedding_enricher(_remote_env(tmp_path, server), kb).enrich(node, kb)
    (whole,) = server.requests[0]["body"]["input"]
    assert len(whole) == 6000                     # the remote client clips the whole note
    assert kb.chunk_count(node.id) > 0            # and its tail is still reachable


def test_the_enricher_names_its_provider():
    def embed(texts):
        return [[0.0] * 1024 for _ in texts]

    remote = EmbeddingEnricher(SimpleNamespace(provider="openai-compatible", embed=embed))
    assert remote.provider == "openai-compatible"
    assert EmbeddingEnricher(SimpleNamespace(embed=embed)).provider is None


# ---- the outage gate ---------------------------------------------------------------------

def _all_local_routing(tmp_path) -> str:
    """An inference.toml in which every task, `embed` included, routes `local`."""
    path = tmp_path / "all-local.toml"
    path.write_text("".join(f'[task.{name}]\nprovider = "local"\n' for name in TASKS))
    return str(path)


def test_the_gate_includes_a_remote_embed_provider_only_while_embedding_is_on(kb, tmp_path):
    with fake_embeddings() as server:
        env = _remote_env(tmp_path, server)
    assert enrich_gate_providers(env, kb.policy) == ("openai-compatible",)
    assert enrich_gate_providers({**env, "KB_EMBED_ENABLED": "0"}, kb.policy) == ("claude-cli",)
    local = {**env, "KB_INFERENCE_ROUTING": _all_local_routing(tmp_path)}
    assert enrich_gate_providers(local, kb.policy) == ("claude-cli",)


def test_a_remote_embedder_outage_defers_the_node_and_idles_the_lane(kb, pool, tmp_path):
    node = _note(kb, 0)
    kb.flag_stale_enrichment()
    lines = []
    with fake_embeddings(status=503, retry_after="120") as server:
        env = _remote_env(tmp_path, server)
        gate = enrich_gate_providers(env, kb.policy)
        assert gate == ("openai-compatible",)
        jobs = {j.name: j for j in build_jobs(
            kb, pool, [], enrichers=[build_embedding_enricher(env, kb)], log=lines.append,
            gate_providers=gate, env={**env, "KB_INSTANCE_MEANING_GATE": "off"})}
        jobs["enrichment"].run()
        assert kb.get(node.id).enrichment_status == "pending"     # deferred, not failed
        assert kb.provider_paused("openai-compatible") is not None
        sent = len(server.requests)
        assert jobs["enrichment"].run() == 0 and len(server.requests) == sent
    assert any("enrichment paused: openai-compatible" in line for line in lines)


# ---- entity resolution -------------------------------------------------------------------

class _Describes:
    """The describe and judge client of a resolution pass: every completion is a
    description, which is all a pass over one entity asks for."""

    def complete(self, system, user, *, schema=None):
        return '{"description": "a survey of the north quay"}'


class _Reembeds:
    """An embed client that raises `error` on every call and counts the calls."""

    def __init__(self, error, provider=None):
        self._error, self.calls = error, 0
        if provider is not None:
            self.provider = provider

    def embed(self, texts):
        self.calls += 1
        raise self._error


def _recorded(kb, monkeypatch) -> list:
    """Record, by name, each call to the scan and the judge on `kb`, and still make it."""
    seen = []
    for name in ("find_merge_candidates", "judge_and_stage_candidates"):
        def call(*args, _real=getattr(kb, name), _name=name, **kwargs):
            seen.append(_name)
            return _real(*args, **kwargs)
        monkeypatch.setattr(kb, name, call)
    return seen


def test_resolution_runs_its_scan_and_judge_when_the_embedder_is_refused(kb, monkeypatch):
    kb.upsert_entity("Lighthouse survey")
    seen = _recorded(kb, monkeypatch)
    raising = _Reembeds(EmbeddingIdentityMismatch("refused"))
    result = resolve_once(kb, describe_client=_Describes(), judge_client=_Describes(),
                          embed_client=raising)
    assert raising.calls == 1 and result["reembedded"] == 0
    assert seen == ["find_merge_candidates", "judge_and_stage_candidates"]
    assert "embed" not in result["paused"]


def test_a_remote_reembed_outage_pauses_only_that_role(kb, monkeypatch):
    kb.upsert_entity("Lighthouse survey")
    seen = _recorded(kb, monkeypatch)
    down = _Reembeds(ProviderUnavailable("down", provider="openai-compatible", until=None),
                     provider="openai-compatible")
    result = resolve_once(kb, describe_client=_Describes(), judge_client=_Describes(),
                          embed_client=down)
    assert result["paused"] == {"embed": "openai-compatible"} and result["reembedded"] == 0
    assert kb.provider_paused("openai-compatible") is not None
    assert seen == ["find_merge_candidates", "judge_and_stage_candidates"]     # the scan ran

    again = resolve_once(kb, describe_client=_Describes(), judge_client=_Describes(),
                         embed_client=down)
    assert down.calls == 1                                        # held: not called again
    assert again["paused"]["embed"] == "openai-compatible"


def test_a_local_reembed_outage_still_ends_the_pass(kb):
    """Unchanged for the local embedder: the outage leaves the pass, and the daemon's loop
    reports a skipped pass."""
    kb.upsert_entity("Lighthouse survey")
    down = _Reembeds(ProviderUnavailable("down", provider="local", until=None),
                     provider="local")
    with pytest.raises(ProviderUnavailable):
        resolve_once(kb, describe_client=_Describes(), judge_client=_Describes(),
                     embed_client=down)
    assert kb.provider_paused("local") is None


# ---- concept consolidation ---------------------------------------------------------------

def test_consolidation_commits_its_concepts_when_the_embedder_is_refused(kb):
    """Label embedding was already fail-open. This pins that the branches added for a
    remote embedder leave that alone."""
    _seed_two_projects(kb)
    refused = _Reembeds(EmbeddingIdentityMismatch("refused"))
    r = consolidate_once(kb, LabelOnlyClient(), embedding_client=refused, min_memories=3)
    assert r["kept"] == 2 and r["embed_failures"] == 2
    assert "refused" in r["embed_error"]
    assert len(kb.active_concepts()) == 2


def test_label_embedding_waits_out_a_remote_pause(kb):
    upserts = [{"name": "A", "description": "d"}]

    held = _Reembeds(AssertionError("a paused provider must not be called"),
                     provider="openai-compatible")
    kb.pause_provider("openai-compatible",
                      until=datetime.now(timezone.utc) + timedelta(minutes=10), reason="down")
    errors = []
    assert _embed_labels(held, upserts, errors, kb=kb) == 1
    assert held.calls == 0
    assert len(errors) == 1 and "openai-compatible" in str(errors[0])


def test_label_embedding_records_a_remote_outage(kb):
    upserts = [{"name": "A", "description": "d"}]
    down = _Reembeds(ProviderUnavailable("down", provider="openai-compatible", until=None),
                     provider="openai-compatible")
    errors = []
    assert _embed_labels(down, upserts, errors, kb=kb) == 1
    assert down.calls == 1 and len(errors) == 1
    assert kb.provider_paused("openai-compatible") is not None


def test_label_embedding_never_gates_the_local_embedder(kb):
    upserts = [{"name": "A", "description": "d"}]
    down = _Reembeds(ProviderUnavailable("down", provider="local", until=None),
                     provider="local")
    errors = []
    assert _embed_labels(down, upserts, errors, kb=kb) == 1
    assert down.calls == 1 and len(errors) == 1                   # called, and failed open
    assert kb.provider_paused("local") is None                    # and recorded no pause
    # A pause on `local` is the ingest lane's business: label embedding still tries.
    kb.pause_provider("local", until=datetime.now(timezone.utc) + timedelta(minutes=10),
                      reason="down")
    assert _embed_labels(down, upserts, errors, kb=kb) == 1
    assert down.calls == 2


# ---- the backfill command ----------------------------------------------------------------

def _wire_main(monkeypatch):
    """Stub the database side of `kb-embed-backfill`'s `main`: a pool that only closes and
    a KnowledgeBase with nothing left to embed."""
    from kb_core import engine as E

    monkeypatch.setenv("KB_DATABASE_URL", "postgresql://unused")
    monkeypatch.setattr(E, "open_pool", lambda dsn: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(E, "default_registry", lambda: object())
    monkeypatch.setattr(E, "KnowledgeBase", lambda p, r, **_kw: SimpleNamespace(
        unembedded_nodes=lambda limit, enriched_only=False: []))


def test_the_backfill_command_embeds_through_the_engine(monkeypatch):
    import kb_core.embed_backfill as cli
    from kb_core import engine as E

    _wire_main(monkeypatch)
    built = []

    def record(env, kb, timeout=None):
        built.append((env, kb))
        return SimpleNamespace(provider=None)

    monkeypatch.setattr(E, "build_embedder", record)
    assert cli.main([]) == 0
    assert len(built) == 1
    assert built[0][0] is os.environ and built[0][1] is not None


def test_the_backfill_enricher_is_strict(monkeypatch):
    import kb_core.embed_backfill as cli

    _wire_main(monkeypatch)
    made = []

    def enricher(client, **kwargs):
        made.append(kwargs)
        return SimpleNamespace(enrich=lambda node, kb: None)

    monkeypatch.setattr(cli, "EmbeddingEnricher", enricher)
    assert cli.main([]) == 0
    assert made == [{"strict": True}]


def _unmigrated_backfill(monkeypatch, missing: str):
    """Wire `kb-embed-backfill` over one unembedded note and an embedder check that finds
    the table `missing` absent, as Postgres reports it."""
    import psycopg

    import kb_core.embed_backfill as cli
    from kb_core import engine as E

    _wire_main(monkeypatch)
    monkeypatch.setattr(E, "KnowledgeBase", lambda p, r, **_kw: SimpleNamespace(
        unembedded_nodes=lambda limit, enriched_only=False: [SimpleNamespace(id="n1")]))

    def refuse(node, kb):
        raise psycopg.errors.UndefinedTable(f'relation "{missing}" does not exist')

    monkeypatch.setattr(cli, "EmbeddingEnricher",
                        lambda client, **kwargs: SimpleNamespace(enrich=refuse))
    return cli


def test_the_backfill_command_names_a_database_whose_migrations_are_behind(monkeypatch):
    """The command applies no migration. On a database that has not had the embedder
    record's migration it must say that, not die on a bare driver error."""
    cli = _unmigrated_backfill(monkeypatch, "embedding_identity")
    with pytest.raises(SystemExit) as stopped:
        cli.main([])
    message = str(stopped.value)
    assert "embedding_identity" in message and "migrations are behind" in message
    assert "Nothing was stored" in message


def test_the_backfill_command_explains_no_other_missing_table(monkeypatch):
    import psycopg

    cli = _unmigrated_backfill(monkeypatch, "nodes")
    with pytest.raises(psycopg.errors.UndefinedTable):
        cli.main([])
