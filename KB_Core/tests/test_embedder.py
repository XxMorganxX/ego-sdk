"""`Embedder` and `build_embedder`: the one object every embed call of a shipped process
goes through, and the one factory that builds it.

What is pinned here is what the wrapper adds around a routed client: a reply that is not
1024 wide is refused and stays refused, an embedder that is not the database's own sends
nothing once that is known, a read path never records anything and looks the record up
once per call, and one embedder serving several databases is checked against each.

Most tests hand `Embedder` a stand-in client and the suite's database. One test embeds
through the loopback fake endpoint. Every vector and model name is invented.
"""
import dataclasses

import pytest

import kb_core.embedder
from kb_core.domain import NodeRecord
from kb_core.embedder import EMBED_DIMENSIONS, Embedder, build_embedder
from kb_core.embedding import QUERY_INSTRUCTION, EmbeddingIdentity, instruct_query
from kb_core.inference_routing import InferenceRouter, local_embedder_config
from kb_core.ingest.inference import (
    EmbedderConfigError,
    EmbeddingClient,
    EmbeddingDimensionError,
    EmbeddingIdentityMismatch,
    HTTPInferenceClient,
    InferenceError,
)
from kb_core.ingest.openai_embeddings import OpenAICompatibleEmbeddingClient
from kb_core.knowledge_base import LOCAL_CONFIDENCE
from kb_core.tenancy import TenantContext, TenantKBProxy, tenant_scope
from kb_core.tenants import OWNER_SLUG, Tenant
from tests.embed_db import migrated_kb, scratch_engine_database
from tests.fake_embeddings import fake_embeddings, remote_routing, vector_for

KEY = "not-a-real-key"


class _Client:
    """A routed client's stand-in. Like the local client it learns its model's name from a
    reply, so `embed_model` is None until the first call. `calls` is every batch it was
    sent: an empty list is the proof that no text left the process."""

    def __init__(self, *, model="example-local-embed", width=1024, short=False):
        self.embed_model, self.calls = None, []
        self._model, self._width, self._short = model, width, short

    def embed(self, texts):
        self.calls.append(list(texts))
        self.embed_model = self._model
        return [[0.0] * self._width for _ in texts][: len(texts) - 1 if self._short else None]


LOCAL = local_embedder_config()
REMOTE = dataclasses.replace(LOCAL, provider="openai-compatible", model="example-embed",
                             query_instruction="", query_instruction_version=None,
                             thresholds=None, url="https://example.com/v1")

LOCAL_IDENTITY = EmbeddingIdentity("local", "example-local-embed", 1024, QUERY_INSTRUCTION)
REMOTE_IDENTITY = EmbeddingIdentity("openai-compatible", "example-embed", 1024, "")


def _counted(kb, monkeypatch) -> list:
    """Record each `check_embedding_identity` call on `kb` as its `record` flag, and still
    make it."""
    seen, real = [], kb.check_embedding_identity

    def check(identity, *, record):
        seen.append(record)
        return real(identity, record=record)

    monkeypatch.setattr(kb, "check_embedding_identity", check)
    return seen


# ---- what the wrapper exposes ------------------------------------------------------------

def test_the_width_is_the_one_the_routing_validates():
    assert EMBED_DIMENSIONS == 1024 == LOCAL.dimensions


def test_the_embedder_exposes_what_its_callers_read():
    client = _Client()
    embedder = Embedder(client, LOCAL)
    assert embedder.client is client and embedder.config is LOCAL
    assert embedder.provider == "local"
    assert embedder.embed_model is None and embedder.identity() is None
    embedder.embed(["a"])
    assert embedder.embed_model == "example-local-embed"
    assert embedder.identity() == LOCAL_IDENTITY
    assert embedder.thresholds == LOCAL_CONFIDENCE
    assert embedder.query_instruction_version == "instructed-v1"
    for q in ("x", "a {brace}", "  ", ""):
        assert embedder.instruct(q) == instruct_query(q)
    assert isinstance(embedder, EmbeddingClient)
    # `entity_resolve.run_once` picks its client with `embed_client or client`.
    assert bool(embedder) is True
    assert not hasattr(Embedder, "__len__") and "__bool__" not in vars(Embedder)


def test_a_client_with_no_identity_attributes_still_embeds():
    class Bare:
        def embed(self, texts):
            return [[1.0] * 1024 for _ in texts]

    embedder = Embedder(Bare(), LOCAL)
    assert embedder.embed(["a", "b"]) == [[1.0] * 1024] * 2
    assert embedder.embed_model is None and embedder.provider == "local"
    assert embedder.identity() is None


# ---- the width guard ---------------------------------------------------------------------

def test_without_a_database_only_the_width_is_checked():
    assert Embedder(_Client(), LOCAL).embed(["a"]) == [[0.0] * 1024]
    with pytest.raises(EmbeddingDimensionError):
        Embedder(_Client(width=3), LOCAL).embed(["a"])


def test_a_wrong_length_vector_is_refused_and_latches(kb, engine_log):
    client = _Client(width=3)
    embedder = Embedder(client, LOCAL, kb)
    for _ in range(2):
        with pytest.raises(EmbeddingDimensionError, match="1024") as caught:
            embedder.embed(["a note"])
    assert " 3 " in str(caught.value) and "OLLAMA_EMBED_DIMENSIONS" in str(caught.value)
    assert len(client.calls) == 1 and kb.embedding_identity() is None
    assert engine_log("kb_core.embedder") == [("ERROR", f"[kb] embedding: {caught.value}")]


def test_a_wrong_length_remote_reply_does_not_name_the_local_setting(engine_log):
    with pytest.raises(EmbeddingDimensionError, match="1024") as caught:
        Embedder(_Client(width=1536), REMOTE).embed(["a note"])
    assert "1536" in str(caught.value) and "OLLAMA_EMBED_DIMENSIONS" not in str(caught.value)
    assert "openai-compatible:example-embed" in str(caught.value)
    assert engine_log("kb_core.embedder") == [("ERROR", f"[kb] embedding: {caught.value}")]


def test_one_narrow_vector_among_good_ones_refuses_the_batch(kb):
    class Mixed:
        embed_model = "example-local-embed"

        def embed(self, texts):
            return [[0.0] * 1024, [0.0] * 1023]

    with pytest.raises(EmbeddingDimensionError, match="1023"):
        Embedder(Mixed(), LOCAL, kb).embed(["a", "b"])
    assert kb.embedding_identity() is None


def test_a_short_batch_is_an_inference_error(kb):
    client = _Client(short=True)
    embedder = Embedder(client, LOCAL, kb)
    with pytest.raises(InferenceError, match=r"1 vector\(s\) for 2 input\(s\)") as caught:
        embedder.embed(["a", "b"])
    assert not isinstance(caught.value, EmbedderConfigError)
    assert kb.embedding_identity() is None
    # Not a setting, so nothing latched: the next call reaches the provider again.
    with pytest.raises(InferenceError):
        embedder.embed(["a", "b"])
    assert len(client.calls) == 2


@pytest.mark.parametrize("reply", [None, "nope", [None], ["0.1"], [{"embedding": []}]])
def test_a_reply_that_is_not_vectors_is_an_inference_error(kb, reply):
    class Odd:
        embed_model = "example-local-embed"

        def embed(self, texts):
            return reply

    with pytest.raises(InferenceError) as caught:
        Embedder(Odd(), LOCAL, kb).embed(["a"])
    assert not isinstance(caught.value, EmbedderConfigError)
    assert kb.embedding_identity() is None


# ---- the identity guard ------------------------------------------------------------------

def test_the_first_write_records_the_local_identity(kb):
    client = _Client()
    assert Embedder(client, LOCAL, kb).embed(["a", "b"]) == [[0.0] * 1024] * 2
    assert client.calls == [["a", "b"]]
    assert kb.embedding_identity() == EmbeddingIdentity(
        "local", "example-local-embed", 1024, QUERY_INSTRUCTION)


def test_a_remote_identity_is_the_configured_model(kb):
    Embedder(_Client(model="an-alias"), REMOTE, kb).embed(["a"])
    assert kb.embedding_identity() == EmbeddingIdentity(
        "openai-compatible", "example-embed", 1024, "")


def test_a_known_mismatch_sends_no_text(kb):
    kb.check_embedding_identity(EmbeddingIdentity("local", "example-local-embed", 1024,
                                                  QUERY_INSTRUCTION), record=True)
    client = _Client()
    with pytest.raises(EmbeddingIdentityMismatch):
        Embedder(client, REMOTE, kb).embed(["a note"])
    assert client.calls == []


def test_a_local_mismatch_is_found_on_the_first_reply_and_then_sends_nothing(kb):
    kb.check_embedding_identity(EmbeddingIdentity("local", "example-other", 1024,
                                                  QUERY_INSTRUCTION), record=True)
    client = _Client()
    embedder = Embedder(client, LOCAL, kb)
    for _ in range(3):
        with pytest.raises(EmbeddingIdentityMismatch):
            embedder.embed(["a note"])
    assert len(client.calls) == 1


def test_a_remote_embedder_sends_nothing_to_a_populated_unrecorded_database(kb):
    node = kb.upsert(NodeRecord(source="agent", external_id="n1", type="note",
                                content="tide tables", slug="n1", title="T"))
    kb.set_embedding(node.id, [0.0] * 1024, embedded_hash="h")
    client = _Client()
    with pytest.raises(EmbeddingIdentityMismatch):
        Embedder(client, REMOTE, kb).embed(["a note"])
    with pytest.raises(EmbeddingIdentityMismatch):
        Embedder(client, REMOTE, kb, writes=False).embed(["a note"])
    assert client.calls == []
    assert kb.embedding_identity() is None
    # The embedder that made those vectors still adopts them.
    Embedder(_Client(), LOCAL, kb).embed(["a"])
    assert kb.embedding_identity() == LOCAL_IDENTITY


def test_a_reader_embeds_and_records_nothing(kb):
    for config in (LOCAL, REMOTE):
        assert len(Embedder(_Client(), config, kb, writes=False).embed(["a"])) == 1
    assert kb.embedding_identity() is None


def test_a_reader_looks_the_record_up_once_per_call(kb, monkeypatch):
    seen = _counted(kb, monkeypatch)
    reader = Embedder(_Client(), REMOTE, kb, writes=False)
    reader.embed(["a"])
    assert seen == [False]
    del seen[:]
    Embedder(_Client(), REMOTE, kb, writes=True).embed(["a"])
    # Before the call it only compares; the recording check comes after the reply.
    assert seen == [False, True]


def test_a_local_reader_looks_the_record_up_once_per_call_too(kb, monkeypatch):
    seen = _counted(kb, monkeypatch)
    reader = Embedder(_Client(), LOCAL, kb, writes=False)
    reader.embed(["a"])            # the model is unnamed until this reply: checked after it
    reader.embed(["b"])            # now known: checked before the call, and not again
    assert seen == [False, False]


def test_a_local_reply_that_names_no_model_is_not_recorded(kb, monkeypatch):
    seen = _counted(kb, monkeypatch)
    embedder = Embedder(_Client(model=None), LOCAL, kb)
    assert len(embedder.embed(["a"])) == 1
    assert embedder.identity() is None
    assert seen == [] and kb.embedding_identity() is None


def test_no_vectors_record_nothing(kb):
    class Empty:
        embed_model = "example-embed"

        def embed(self, texts):
            return []

    assert Embedder(Empty(), REMOTE, kb).embed([]) == []
    assert kb.embedding_identity() is None


def test_one_embedder_serving_two_databases_checks_each_one(kb, pool):
    mine = EmbeddingIdentity("local", "example-local-embed", 1024, QUERY_INSTRUCTION)
    with scratch_engine_database("proxy") as url, migrated_kb(url) as (other, other_pool):
        kb.check_embedding_identity(mine, record=True)
        other.check_embedding_identity(dataclasses.replace(mine, model="example-other"),
                                       record=True)
        embedder = Embedder(_Client(), LOCAL, TenantKBProxy(), writes=False)
        owner = Tenant(OWNER_SLUG, frozenset(), database="single")
        for target, target_pool, fine in ((kb, pool, True), (other, other_pool, False),
                                          (kb, pool, True)):
            with tenant_scope(TenantContext(tenant=owner, pool=target_pool, kb=target)):
                if fine:
                    assert len(embedder.embed(["a query"])) == 1
                else:
                    with pytest.raises(EmbeddingIdentityMismatch):
                        embedder.embed(["a query"])


# ---- the factory -------------------------------------------------------------------------

def test_the_factory_builds_the_local_embedder_by_default():
    embedder = build_embedder({}, None)
    assert isinstance(embedder, Embedder)
    assert isinstance(embedder.client, HTTPInferenceClient)
    assert embedder.config == local_embedder_config()


def test_the_factory_can_require_a_local_url(tmp_path):
    assert build_embedder({}, None, require_local_url=True) is None
    assert build_embedder({"KB_INFERENCE_URL": ""}, None, require_local_url=True) is None
    assert isinstance(
        build_embedder({"KB_INFERENCE_URL": "http://127.0.0.1:9"}, None, require_local_url=True),
        Embedder)
    # The rule is about the local provider only, and building an embedder sends nothing.
    env = {"KB_INFERENCE_ROUTING": remote_routing(tmp_path, "https://example.com/v1"),
           "KB_EMBED_API_KEY": KEY}
    remote = build_embedder(env, None, require_local_url=True)
    assert isinstance(remote, Embedder)
    assert isinstance(remote.client, OpenAICompatibleEmbeddingClient)
    assert remote.provider == "openai-compatible" and remote.thresholds is None


def test_the_factory_passes_the_timeout():
    embedder = build_embedder({"KB_INFERENCE_URL": "http://127.0.0.1:9"}, None, timeout=15.0)
    assert embedder.client._timeout == 15.0


def test_the_factory_reads_the_process_environment_when_given_none(monkeypatch, routing_toml):
    monkeypatch.setenv("KB_INFERENCE_ROUTING", routing_toml)
    monkeypatch.setenv("KB_INFERENCE_URL", "http://127.0.0.1:9")
    embedder = build_embedder(None, None)
    assert isinstance(embedder.client, HTTPInferenceClient)
    assert embedder.client._base == "http://127.0.0.1:9"


def test_the_factory_uses_a_router_it_is_handed(monkeypatch, routing_toml):
    router = InferenceRouter({}, path=routing_toml)

    def no_second_router(*args, **kwargs):
        raise AssertionError("a router was handed in; none may be built")

    monkeypatch.setattr(kb_core.embedder, "InferenceRouter", no_second_router)
    assert build_embedder({}, None, router=router).client is router.embedder()


def test_the_factory_binds_the_database_and_the_write_flag(kb):
    reader = build_embedder({}, kb, writes=False)
    reader.client.embed = lambda texts: [[0.0] * 1024 for _ in texts]
    reader.client.embed_model = "example-local-embed"
    reader.embed(["a"])
    assert kb.embedding_identity() is None
    writer = build_embedder({}, kb)
    writer.client.embed = reader.client.embed
    writer.client.embed_model = "example-local-embed"
    writer.embed(["a"])
    assert kb.embedding_identity() == LOCAL_IDENTITY


def test_a_remote_embedder_embeds_through_the_fake_endpoint(kb, tmp_path):
    with fake_embeddings() as server:
        env = {"KB_INFERENCE_ROUTING": remote_routing(tmp_path, server.openai_url),
               "KB_EMBED_API_KEY": KEY}
        assert build_embedder(env, kb).embed(["tide tables"]) == [vector_for("tide tables")]
    (request,) = server.requests
    assert request["path"] == "/v1/embeddings"
    assert request["body"]["input"] == ["tide tables"]
    assert kb.embedding_identity() == REMOTE_IDENTITY
