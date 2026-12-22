"""The search tools over a remote embedder, end to end against a loopback endpoint.

What is pinned here is what an agent sees when the embedder is not the local one:

- on a database that never held a vector, a remote embedder ingests and then answers a
  search, and the search says `uncalibrated` instead of judging the similarity with
  numbers that were measured on another model;
- a search is a read path: it compares its embedder with the one the database records and
  never writes that record;
- when the embedder is not the database's own, the tools fall back to keyword search and
  say so, and no query text is sent to the wrong model.

The endpoint is the fake in `tests/fake_embeddings.py`. Every note, model name and key is
invented.
"""
import asyncio
import os
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from kb_core.domain import NodeRecord
from kb_core.embedding import EmbeddingIdentity
from kb_core.engine import Engine
from kb_core.ingest.embedding import build_embedding_enricher
from kb_core.ingest.enrichment import EnrichmentWorker
from kb_core.policy import Policy
from kb_mcp.server import build_server, embedders_from_env
from tests.conftest import TEST_DATABASE_URL
from tests.fake_embeddings import fake_embeddings, remote_routing, vector_for

EXTENSIONS = ("ltree", "vector", "pg_trgm")
REMOTE = EmbeddingIdentity("openai-compatible", "example-embed", 1024, "")


def _call(server, tool, args):
    return asyncio.run(server.call_tool(tool, args))[1]


def _admin_url(dbname: str = "postgres") -> str:
    """The suite's own login, pointed at another database of the same server."""
    return make_conninfo(TEST_DATABASE_URL, dbname=dbname)


def _drop_database(name: str) -> None:
    """FORCE, because a test that failed half-way may have left a pool open on it."""
    with psycopg.connect(_admin_url(), autocommit=True) as c:
        c.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(
            sql.Identifier(name)))


@contextmanager
def scratch_database() -> Iterator[str]:
    """A new database holding only the three extensions, in `public`; yields its conninfo.

    Built from `template0` as the suite's own role. It is dropped before it is created (a
    run that was killed never reached its cleanup) and again on the way out. Skips when
    that role may not create the database or an extension, and only then: any other
    failure to build it is an error, because a skip would report the test as fine."""
    name = f"kb_s4_test_mcp_{os.getpid()}"
    try:
        try:
            _drop_database(name)
            with psycopg.connect(_admin_url(), autocommit=True) as c:
                c.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(
                    sql.Identifier(name)))
            url = _admin_url(name)
            with psycopg.connect(url, autocommit=True) as c:
                for extension in EXTENSIONS:
                    c.execute(sql.SQL("CREATE EXTENSION IF NOT EXISTS {} SCHEMA public").format(
                        sql.Identifier(extension)))
        except psycopg.errors.InsufficientPrivilege as exc:
            # The `finally` below drops whatever was created before the skip leaves.
            pytest.skip(f"cannot create a second database with its extensions here: {exc}")
        yield url
    finally:
        _drop_database(name)


def _env(tmp_path, server, **kw):
    """An environment that embeds through `server`'s OpenAI-compatible endpoint and runs
    no completion pass (the enrichment file it names does not exist)."""
    return {"KB_INFERENCE_ROUTING": remote_routing(tmp_path, server.openai_url, **kw),
            "KB_EMBED_API_KEY": "not-a-real-key",
            "KB_ENRICHMENT_CONFIG": str(tmp_path / "absent.toml")}


def test_a_fake_remote_embedder_passes_ingest_and_query_embedding_on_a_fresh_database(tmp_path):
    with scratch_database() as url, fake_embeddings() as server:
        env = _env(tmp_path, server)
        with Engine.open(dsn=url, env=env, policy=Policy()) as engine:
            engine.migrate()
            kb = engine.kb
            note = kb.upsert(NodeRecord(source="agent", external_id="n1", type="note",
                                        title="Lighthouse survey", slug="n1",
                                        content="tide tables for the north quay"))
            kb.flag_stale_enrichment()
            assert EnrichmentWorker(kb, [build_embedding_enricher(env, kb)]).run(limit=10) == 1
            assert kb.get(note.id).embedded_hash is not None
            assert kb.embedding_identity() == REMOTE
            emb, qe = embedders_from_env(env, kb)
            mcp = build_server(kb, pool=engine.pool, embedder=emb, query_embedder=qe)
            out = _call(mcp, "search_memories", {"query": "tide tables for the north quay"})
            assert out["embedder"] == "ok"
            assert out["results"][0]["id"] == str(note.id)
            assert out["results"][0]["similarity"] > 0.5
            assert out["confidence"]["level"] == "uncalibrated"
            graph = _call(mcp, "search_graph", {"query": "tide tables for the north quay",
                                                "judge": "none"})
            assert graph["embedder"] == "ok" and graph["confidence"]["level"] == "uncalibrated"
    assert all(r["headers"]["Authorization"] == "Bearer not-a-real-key" for r in server.requests)


def test_a_search_never_writes_the_identity_row(kb, pool, tmp_path):
    with fake_embeddings() as server:
        emb, qe = embedders_from_env(_env(tmp_path, server), kb)
        mcp = build_server(kb, pool=pool, embedder=emb, query_embedder=qe)
        assert _call(mcp, "search_memories", {"query": "tide tables"})["embedder"] == "ok"
        _call(mcp, "find_entity", {"name": "lighthouse"})
    assert len(server.requests) == 2 and kb.embedding_identity() is None


def test_search_falls_back_to_keywords_when_the_database_has_another_embedder(kb, pool, tmp_path):
    kb.upsert(NodeRecord(source="agent", external_id="n1", type="note", title="Lighthouse survey",
                         slug="n1", content="tide tables for the north quay"))
    kb.check_embedding_identity(REMOTE, record=True)
    with fake_embeddings() as server:
        emb, qe = embedders_from_env(_env(tmp_path, server, model="example-embed-b"), kb)
        mcp = build_server(kb, pool=pool, embedder=emb, query_embedder=qe)
        out = _call(mcp, "search_memories", {"query": "tide tables"})
    assert out["embedder"] == "unavailable" and out["confidence"]["level"] == "keyword"
    assert [r["similarity"] for r in out["results"]] == [None]
    assert server.requests == []                       # nothing was sent to the wrong model


def test_search_stays_on_keywords_when_a_remote_embedder_meets_vectors_made_before_the_record(
        kb, pool, tmp_path):
    node = kb.upsert(NodeRecord(source="agent", external_id="n1", type="note",
                                title="Lighthouse survey", slug="n1",
                                content="tide tables for the north quay"))
    kb.set_embedding(node.id, [0.0] * 1024, embedded_hash="h")     # no record: a local install
    with fake_embeddings() as server:
        emb, qe = embedders_from_env(_env(tmp_path, server), kb)
        mcp = build_server(kb, pool=pool, embedder=emb, query_embedder=qe)
        out = _call(mcp, "search_memories", {"query": "tide tables"})
    assert out["embedder"] == "unavailable" and out["confidence"]["level"] == "keyword"
    assert server.requests == [] and kb.embedding_identity() is None


def test_a_remote_embedder_without_thresholds_reports_uncalibrated(kb, pool, tmp_path):
    # The record comes first, on the empty database, as the first ingest would write it:
    # vectors with no record would be the local embedder's (the test above).
    kb.check_embedding_identity(REMOTE, record=True)
    node = kb.upsert(NodeRecord(source="agent", external_id="n1", type="note", title="Lighthouse",
                                slug="n1", content="tide tables for the north quay"))
    kb.set_embedding(node.id, vector_for("tide tables for the north quay"), embedded_hash="h")
    with fake_embeddings() as server:
        for extra, level in (("", "uncalibrated"),
                             ("confidence_strong = 0.9\nconfidence_weak = 0.8\n", "strong")):
            emb, qe = embedders_from_env(_env(tmp_path, server, extra=extra), kb)
            mcp = build_server(kb, pool=pool, embedder=emb, query_embedder=qe)
            out = _call(mcp, "search_memories", {"query": "tide tables for the north quay"})
            assert out["confidence"]["level"] == level


# ---- embedding off: the install has no embedder -----------------------------------------

def test_with_embedding_off_there_is_no_query_embedder_whatever_the_routing_says(
        kb, pool, tmp_path):
    """`KB_EMBED_ENABLED` off is how `[embedding] enabled = false` reaches this server (the
    engine's view of the environment). The install then has no embedder: none is built for
    a remote endpoint or for the local server with its address set, the remote one's key
    variable is not read (unset, it stops nothing), and a search is by words and sends
    nothing anywhere."""
    node = kb.upsert(NodeRecord(source="agent", external_id="n1", type="note", title="Lighthouse",
                                slug="n1", content="tide tables for the north quay"))
    with fake_embeddings() as server:
        remote = _env(tmp_path, server)
        local = {"KB_INFERENCE_URL": server.url}
        for off in ("0", "false", "no", ""):
            assert embedders_from_env({**remote, "KB_EMBED_ENABLED": off}, kb) == (None, None)
            assert embedders_from_env({**local, "KB_EMBED_ENABLED": off}, kb) == (None, None)
        del remote["KB_EMBED_API_KEY"]
        emb, qe = embedders_from_env({**remote, "KB_EMBED_ENABLED": "0"}, kb)
        assert (emb, qe) == (None, None)
        # Said the other way round: on, the same two environments do build one.
        assert embedders_from_env(_env(tmp_path, server), kb) != (None, None)
        assert embedders_from_env(local, kb) != (None, None)

        mcp = build_server(kb, pool=pool, embedder=emb, query_embedder=qe)
        out = _call(mcp, "search_memories", {"query": "tide tables"})
        assert out["results"][0]["id"] == str(node.id)
        assert out["results"][0]["similarity"] is None
        assert out["confidence"]["level"] == "keyword"
    assert server.requests == []


def test_with_embedding_off_a_routing_file_no_process_would_start_with_still_stops_the_server(
        tmp_path):
    """Off skips the embedder, not the routing file: every daemon refuses one that does
    not validate, and so does this server, before it opens a database."""
    from kb_core.inference_routing import RoutingError

    with pytest.raises(RoutingError):
        embedders_from_env({"KB_INFERENCE_ROUTING": str(tmp_path / "absent.toml"),
                            "KB_EMBED_ENABLED": "0"})
