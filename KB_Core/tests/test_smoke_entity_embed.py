"""`scripts/smoke_entity_embed.py` stores entity vectors, so it is held to the write-path rule.

The script is run by hand against a live stack. What is pinned here is only what could do
damage there: it embeds with the engine's embedder for the database it opens, so a
database whose vectors another embedder made is left exactly as it was, and its probe
embed, which stores nothing, records nothing.

The embedder is the loopback fake. Every name is invented.
"""
import importlib.util
from pathlib import Path

import pytest

from kb_core.embedding import QUERY_INSTRUCTION, EmbeddingIdentity
from tests.conftest import TEST_DATABASE_URL
from tests.fake_embeddings import fake_embeddings

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke_entity_embed.py"
LOCAL = EmbeddingIdentity("local", "example-local-embed", 1024, QUERY_INSTRUCTION)
OTHER = EmbeddingIdentity("local", "example-other", 1024, QUERY_INSTRUCTION)


@pytest.fixture
def smoke(monkeypatch):
    """The script as a module, with no routing or config variable of the developer's own
    in its environment: it then reads the shipped routing file, as a default install does."""
    for name in ("KB_CONFIG", "KB_INFERENCE_ROUTING", "KB_INFERENCE_URL", "KB_DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    spec = importlib.util.spec_from_file_location("smoke_entity_embed", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(smoke, server) -> int:
    return smoke.main(["--database-url", TEST_DATABASE_URL, "--inference-url", server.url])


def _stats(pool) -> tuple:
    with pool.connection() as conn:
        row = conn.execute(
            "SELECT count(*) FILTER (WHERE embedding IS NOT NULL) AS embedded, "
            "count(*) FILTER (WHERE embed_dirty) AS dirty FROM entities").fetchone()
    return row["embedded"], row["dirty"]


def test_the_smoke_script_embeds_entities_as_the_databases_embedder(kb, pool, smoke, capsys):
    kb.upsert_entity("Lighthouse survey")
    with fake_embeddings(model="example-local-embed") as server:
        assert _run(smoke, server) == 0
    assert _stats(pool) == (1, 0)
    assert kb.embedding_identity() == LOCAL
    assert "PASS" in capsys.readouterr().out


def test_the_smoke_script_writes_nothing_under_another_databases_embedder(
        kb, pool, smoke, capsys):
    """A database that records another embedder: the test ends with the refusal, no entity
    vector is stored beside the recorded embedder's, and the record is untouched."""
    kb.upsert_entity("Lighthouse survey")
    kb.check_embedding_identity(OTHER, record=True)
    with fake_embeddings(model="example-local-embed") as server:
        assert _run(smoke, server) == 1
        # The local model names itself only in a reply, so the one probe is made. Nothing
        # follows it.
        assert [r["path"] for r in server.requests] == ["/embed"]
    assert _stats(pool) == (0, 1)
    assert kb.embedding_identity() == OTHER
    assert "is not supported" in capsys.readouterr().err


def test_the_smoke_scripts_probe_records_nothing(kb, pool, smoke):
    """With no entity there is nothing to store, so the run is a probe only, and a probe
    must not decide what the database's embedder is."""
    with fake_embeddings(model="example-local-embed") as server:
        assert _run(smoke, server) == 0
        assert len(server.requests) == 1
    assert kb.embedding_identity() is None
