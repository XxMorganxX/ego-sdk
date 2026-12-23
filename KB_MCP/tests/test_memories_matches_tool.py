"""`Memories.search` returns what the MCP tool `search_memories` returns.

The Python memory API (`kb_core.memories.Memories`) and the tool are two callers of one
search: the same query-vector recipe, the same `KnowledgeBase.search`, the same confidence
rule. This holds them to it on one database, with one embedder: the same memories in the
same order, with the same similarity, snippet and confidence. It lives here because it
needs the server, which the engine's own test tree cannot import.

The facade searches first, with `track_access=False`, and the tool second: the tool
records an access for every hit, which moves the keyword ranking of the searches after it.

The endpoint is the fake in `tests/fake_embeddings.py`. Every note, model name and key is
invented; `KB_INFERENCE_URL` names a port this test holds and nothing serves.
"""
from __future__ import annotations

import asyncio
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone

import pytest

from kb_core.domain import NodeRecord
from kb_core.embedding import EmbeddingIdentity
from kb_core.engine import Engine
from kb_core.identity import content_hash
from kb_core.memories import Memories
from kb_core.policy import Policy
from kb_mcp.server import build_server, embedders_from_env, unframe
from tests.fake_embeddings import fake_embeddings, remote_routing, vector_for

REMOTE = EmbeddingIdentity("openai-compatible", "example-embed", 1024, "")
NOTES = [
    ("ferry", "travel.sea", ["transport"], "The harbour ferry leaves the north quay at seven."),
    ("quay", "travel.sea", ["transport", "works"], "The north quay is closed for repairs in May."),
    ("bus", "travel.road", ["transport"], "The night bus to the harbour runs every twenty minutes."),
    ("cafe", "food", [], "The harbour cafe serves lemon cake until the ferry leaves."),
    ("tide", "travel.sea", [], "Tide tables for the north quay are posted at the ferry office."),
    ("garden", "home", [], "Tomatoes want the south wall and a deep pot."),
    ("long", "home", [], "harbour " + "paddingtokenlongwordxxxxxxxxxx " * 50),
]


@contextmanager
def _dead_inference_port() -> Iterator[str]:
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        holder.bind(("127.0.0.1", 0))
        yield f"http://127.0.0.1:{holder.getsockname()[1]}"
    finally:
        holder.close()


def _seed(kb) -> dict:
    """The notes, each with the vector the fake embedder gives its text, so the vector
    arm of a search has something to rank."""
    made = {}
    # The database's vectors are the fake's, and it says so, as an ingest would have.
    kb.check_embedding_identity(REMOTE, record=True)
    for key, under, tags, content in NOTES:
        node = kb.upsert(NodeRecord(
            source="agent", external_id=key, type="note", content=content, slug=key,
            title=key.title(), parent_path=under, tags=tags,
            event_at=datetime(2031, 3, 1 + len(made), tzinfo=timezone.utc)))
        kb.set_embedding(node.id, vector_for(content),
                         embedded_hash=content_hash(node.title, content))
        made[key] = node
    return made


def _tool(server, arguments: dict) -> dict:
    return asyncio.run(server.call_tool("search_memories", arguments))[1]


def _same(found, told) -> None:
    """The facade's result and the tool's, field by field."""
    assert [str(hit.memory.id) for hit in found.hits] == [row["id"] for row in told["results"]]
    for hit, row in zip(found.hits, told["results"], strict=True):
        assert hit.similarity == row["similarity"]
        assert hit.snippet == unframe(row["snippet"])
        # The tool's rank is the database's numeric and the facade's a float.
        assert hit.rank == pytest.approx(float(row["rank"]), rel=1e-9)
        assert hit.memory.path == row["path"] and hit.memory.title == row["title"]
        assert hit.memory.summary == unframe(row["summary"])
        assert len(hit.memory.content) == row["content_chars"]
    assert found.confidence.level == told["confidence"]["level"]
    assert found.confidence.best_similarity == told["confidence"]["best_similarity"]


QUERIES = [
    ({"query": "harbour ferry"}, {}),
    ({"query": "when does the boat leave the quay"}, {}),
    ({"query": "north quay", "limit": 2}, {}),
    ({"query": "ferry", "under": "travel.sea"}, {}),
    ({"query": "harbour", "tags": ["transport"]}, {}),
    ({"query": "quay", "since": "2031-03-02T00:00:00+00:00",
      "until": "2031-03-06T00:00:00+00:00"},
     {"since": datetime(2031, 3, 2, tzinfo=timezone.utc),
      "until": datetime(2031, 3, 6, tzinfo=timezone.utc)}),
    ({"query": "harbour", "include_dead": False}, {}),
    ({"query": "zeppelin maintenance schedule"}, {}),
    ({"query": "harbour -cafe"}, {}),
]


def test_search_matches_the_mcp_tool(kb, pool, tmp_path):
    made = _seed(kb)
    with _dead_inference_port() as dead, fake_embeddings() as endpoint:
        env = {"KB_INFERENCE_ROUTING": remote_routing(tmp_path, endpoint.openai_url),
               "KB_EMBED_API_KEY": "not-a-real-key",
               "KB_ENRICHMENT_CONFIG": str(tmp_path / "absent.toml"),
               "KB_INFERENCE_URL": dead}
        memories = Memories(Engine.open(pool=pool, policy=Policy(), env=env))
        embedder, query_embedder = embedders_from_env(env, kb)
        server = build_server(kb, embedder=embedder, query_embedder=query_embedder)

        levels = []
        for arguments, typed in QUERIES:
            keywords = {**{k: v for k, v in arguments.items() if k != "query"}, **typed}
            found = memories.search(arguments["query"], track_access=False, **keywords)
            told = _tool(server, arguments)
            _same(found, told)
            assert (found.embedder, told["embedder"]) == ("ok", "ok")
            levels.append(found.confidence.level)

        # The comparison was of something: hits by meaning, a cut snippet, each level.
        first = memories.search("harbour ferry", track_access=False)
        assert len(first.hits) >= 4 and first.hits[0].memory.id == made["ferry"].id
        assert any(hit.similarity is not None for hit in first.hits)
        assert any(len(hit.snippet) == 400 for hit in memories.search(
            "harbour", track_access=False).hits)
        assert {"scoped", "uncalibrated"} <= set(levels)

        # An embedder that fails: both search by words and both say so.
        endpoint.status = 500
        found = memories.search("harbour ferry", track_access=False)
        told = _tool(server, {"query": "harbour ferry"})
        _same(found, told)
        assert (found.embedder, told["embedder"]) == ("unavailable", "unavailable")
        assert found.confidence.level == "keyword"
        assert all(hit.similarity is None for hit in found.hits)

    # Embedding switched off: the same rows by words. The tool has one word for "no
    # vector"; the facade says which of the two reasons it was.
    off = {**env, "KB_EMBED_ENABLED": "0"}
    memories = Memories(Engine.open(pool=pool, policy=Policy(), env=off))
    server = build_server(kb, embedder=None, query_embedder=None)
    found = memories.search("harbour ferry", track_access=False)
    told = _tool(server, {"query": "harbour ferry"})
    _same(found, told)
    assert (found.embedder, told["embedder"]) == ("off", "unavailable")


def test_the_facade_search_leaves_the_ranking_as_it_found_it(kb, pool, tmp_path):
    """Why the facade goes first above: with tracking off it records no access, so the
    tool's answer after it is the answer the tool would have given alone."""
    _seed(kb)
    env = {"KB_EMBED_ENABLED": "0", "KB_ENRICHMENT_CONFIG": str(tmp_path / "absent.toml")}
    memories = Memories(Engine.open(pool=pool, policy=Policy(), env=env))
    for _ in range(3):
        memories.search("harbour ferry", track_access=False)
    with pool.connection() as conn:
        assert conn.execute("SELECT coalesce(sum(access_count), 0) AS n FROM nodes"
                            ).fetchone()["n"] == 0
    told = _tool(build_server(kb, embedder=None, query_embedder=None), {"query": "harbour ferry"})
    with pool.connection() as conn:
        assert conn.execute("SELECT coalesce(sum(access_count), 0) AS n FROM nodes"
                            ).fetchone()["n"] == len(told["results"]) > 0
