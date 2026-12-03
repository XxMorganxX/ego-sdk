"""The remote OpenAI-compatible embedding client, against a loopback fake (no database).

What is pinned here: the wire shape, the clip and the batches, the order of the vectors,
which failures are an outage of the provider and which are a failure of the call, and that
the API key reaches the endpoint and nothing else.
"""

import tomllib
from datetime import datetime, timezone

import pytest

from kb_core.ingest.inference import (EmbedderConfigError, EmbeddingClient,
                                      EmbeddingDimensionError, EmbeddingIdentityMismatch,
                                      InferenceError, ProviderUnavailable,
                                      build_inference_client)
from kb_core.ingest.openai_embeddings import (REMOTE_EMBED_BATCH, REMOTE_EMBED_MAX_CHARS,
                                              REMOTE_EMBED_TIMEOUT,
                                              OpenAICompatibleEmbeddingClient)
from tests.fake_embeddings import fake_embeddings, remote_routing, vector_for

KEY = "not-a-real-key"


def _client(server, **kw):
    return OpenAICompatibleEmbeddingClient(server.openai_url, "example-embed", api_key=KEY, **kw)


def test_one_request_carries_the_model_the_inputs_and_the_width():
    with fake_embeddings() as server:
        client = _client(server)
        vectors = client.embed(["alpha", "beta"])
    (request,) = server.requests
    assert request["path"] == "/v1/embeddings"
    assert request["headers"]["Authorization"] == f"Bearer {KEY}"
    assert request["body"] == {"model": "example-embed", "input": ["alpha", "beta"],
                               "dimensions": 1024}
    assert vectors == [vector_for("alpha"), vector_for("beta")]
    assert (client.provider, client.embed_model) == ("openai-compatible", "example-embed")
    assert isinstance(client, EmbeddingClient)


def test_the_fixed_limits_are_the_documented_ones():
    assert (REMOTE_EMBED_MAX_CHARS, REMOTE_EMBED_BATCH, REMOTE_EMBED_TIMEOUT) == (6000, 32, 60.0)


def test_a_trailing_slash_on_the_url_is_not_doubled():
    with fake_embeddings() as server:
        OpenAICompatibleEmbeddingClient(server.openai_url + "/", "example-embed").embed(["alpha"])
    assert server.requests[0]["path"] == "/v1/embeddings"


def test_vectors_come_back_in_input_order_whatever_order_the_server_used():
    with fake_embeddings(reverse=True) as server:
        assert _client(server).embed(["alpha", "beta", "gamma"]) == [
            vector_for("alpha"), vector_for("beta"), vector_for("gamma")]


def test_inputs_are_sent_in_batches_of_32():
    texts = [f"note {i}" for i in range(70)]
    with fake_embeddings() as server:
        vectors = _client(server).embed(texts)
    assert [len(r["body"]["input"]) for r in server.requests] == [32, 32, 6]
    assert vectors == [vector_for(t) for t in texts]


def test_each_input_is_clipped_to_6000_characters():
    with fake_embeddings() as server:
        _client(server).embed(["x" * 7000])
    assert server.requests[0]["body"]["input"] == ["x" * 6000]


def test_no_inputs_sends_no_request():
    with fake_embeddings() as server:
        assert _client(server).embed([]) == []
    assert server.requests == []


def test_no_key_sends_no_authorization_header():
    with fake_embeddings() as server:
        OpenAICompatibleEmbeddingClient(server.openai_url, "example-embed").embed(["alpha"])
    assert "Authorization" not in server.requests[0]["headers"]


def test_the_width_is_left_out_when_asked():
    with fake_embeddings() as server:
        _client(server, dimensions=None).embed(["alpha"])
    assert "dimensions" not in server.requests[0]["body"]


# --- the key never leaves ---------------------------------------------------------------

def test_the_api_key_never_appears_in_an_error():
    for status in (400, 401):
        with fake_embeddings(status=status, echo_auth=True) as server:
            with pytest.raises(InferenceError) as caught:
                _client(server).embed(["alpha"])
        assert KEY not in str(caught.value) and KEY not in repr(caught.value)
        assert "<secret>" in str(caught.value)
    with fake_embeddings() as server:
        assert KEY not in repr(_client(server))


def test_a_key_cut_by_the_excerpt_boundary_is_still_hidden():
    # 195 filler characters put the key across the 200-character cut of the reply excerpt.
    with fake_embeddings(status=400, raw_body=b"x" * 195 + KEY.encode()) as server:
        with pytest.raises(InferenceError) as caught:
            _client(server).embed(["alpha"])
    assert KEY not in str(caught.value) and KEY[:5] not in str(caught.value)


def test_the_key_is_in_no_dump_of_the_client():
    with fake_embeddings() as server:
        client = _client(server)
    assert KEY not in repr(vars(client)) and KEY not in str(client)


def test_an_error_does_not_chain_the_servers_own_words():
    # The traceback of a chained HTTPError would print the server's status line unredacted.
    with fake_embeddings(status=400, echo_auth=True) as server:
        with pytest.raises(InferenceError) as caught:
            _client(server).embed(["alpha"])
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


def test_a_redirect_is_refused_and_the_key_is_not_sent_on():
    # urllib would repeat the request, Authorization header included, at the new address.
    with fake_embeddings() as elsewhere:
        with fake_embeddings(status=302, location=elsewhere.openai_url + "/embeddings") as server:
            with pytest.raises(InferenceError) as caught:
                _client(server).embed(["alpha"])
        assert elsewhere.requests == []
    assert "302" in str(caught.value) and not isinstance(caught.value, ProviderUnavailable)


def test_a_key_that_cannot_be_a_header_is_refused_without_being_echoed():
    broken = "not-a-real\nkey"
    with fake_embeddings() as server:
        client = OpenAICompatibleEmbeddingClient(server.openai_url, "example-embed",
                                                 api_key=broken)
        with pytest.raises(InferenceError) as caught:
            client.embed(["alpha"])
    assert server.requests == []
    assert "not-a-real" not in str(caught.value) and not isinstance(
        caught.value, ProviderUnavailable)


# --- bad replies ------------------------------------------------------------------------

@pytest.mark.parametrize("settings", [
    {"raw_body": b"not json"},
    {"raw_body": b'{"data": "nope"}'},
    {"raw_body": b'{"data": [{"index": 0}]}'},
    {"raw_body": b'{"data": [{"index": 0, "embedding": ["a"]}]}'},
    {"raw_body": b'{"data": [{"index": 0, "embedding": [0.1]}, {"index": 0, "embedding": [0.2]}]}'},
    {"raw_body": b'{"data": [{"index": 0, "embedding": [0.1]}, {"index": 2, "embedding": [0.2]}]}'},
    {"raw_body": b'{"data": [{"index": 0, "embedding": [0.1]}, {"index": 1, "embedding": []}]}'},
    {"raw_body": b'{"data": [{"index": 0, "embedding": [0.1]}, {"index": 1, "embedding": [NaN]}]}'},
    {"raw_body": b'{"data": [{"index": 0, "embedding": [0.1]}, {"index": 1, "embedding": [true]}]}'},
    {"raw_body": b'[]'},
    {"drop_last": True},
], ids=["not-json", "data-not-a-list", "no-embedding", "not-numbers", "duplicate-index",
        "index-out-of-range", "empty-vector", "not-finite", "a-boolean", "not-an-object",
        "one-vector-short"])
def test_a_malformed_body_is_an_inference_error(settings):
    with fake_embeddings(**settings) as server:
        with pytest.raises(InferenceError) as caught:
            _client(server).embed(["alpha", "beta"])
    assert not isinstance(caught.value, ProviderUnavailable)


def test_a_bad_later_batch_returns_nothing():
    texts = [f"note {i}" for i in range(40)]
    with fake_embeddings() as server:
        client = _client(server)
        original = server._reply

        def second_batch_is_short(path, headers, body):
            server.drop_last = len(server.requests) > 1
            return original(path, headers, body)

        server._reply = second_batch_is_short
        with pytest.raises(InferenceError):
            client.embed(texts)
    assert len(server.requests) == 2


# --- outage or failure ------------------------------------------------------------------

def test_a_refused_connection_is_an_outage_of_the_remote_provider():
    with fake_embeddings() as server:
        pass                                      # closed: nothing listens on its port now
    now = datetime.now(timezone.utc)
    with pytest.raises(ProviderUnavailable) as caught:
        _client(server).embed(["alpha"])
    assert caught.value.provider == "openai-compatible"
    assert 55 <= (caught.value.until - now).total_seconds() <= 65


@pytest.mark.parametrize("status, retry_after, seconds", [
    (503, "120", 120), (429, None, 60), (401, None, 900), (403, None, 900)])
def test_overload_and_auth_statuses_pause_the_provider(status, retry_after, seconds):
    now = datetime.now(timezone.utc)
    with fake_embeddings(status=status, retry_after=retry_after) as server:
        with pytest.raises(ProviderUnavailable) as caught:
            _client(server).embed(["alpha"])
    assert caught.value.provider == "openai-compatible"
    assert abs((caught.value.until - now).total_seconds() - seconds) <= 5
    assert str(status) in str(caught.value)


@pytest.mark.parametrize("status", [400, 404, 500])
def test_other_statuses_fail_the_call(status):
    with fake_embeddings(status=status) as server:
        with pytest.raises(InferenceError) as caught:
            _client(server).embed(["alpha"])
    assert not isinstance(caught.value, ProviderUnavailable)
    assert str(status) in str(caught.value)


def test_a_slow_server_is_an_inference_error():
    with fake_embeddings(delay=0.5) as server:
        with pytest.raises(InferenceError) as caught:
            _client(server, timeout=0.1).embed(["alpha"])
    assert not isinstance(caught.value, ProviderUnavailable)


# --- the error classes and the completion factory ---------------------------------------

def test_the_embedder_errors_degrade_like_any_inference_error():
    assert issubclass(EmbeddingIdentityMismatch, EmbedderConfigError)
    assert issubclass(EmbeddingDimensionError, EmbedderConfigError)
    assert issubclass(EmbedderConfigError, InferenceError)
    assert not issubclass(EmbedderConfigError, ProviderUnavailable)
    assert not issubclass(ProviderUnavailable, EmbedderConfigError)


def test_the_completion_factory_refuses_the_embedding_provider():
    with pytest.raises(InferenceError, match="embedding"):
        build_inference_client({}, provider="openai-compatible")


# --- the helpers later tests build on ---------------------------------------------------

def test_the_fake_also_answers_the_local_shape():
    import json
    import urllib.request
    with fake_embeddings(model="example-local") as server:
        request = urllib.request.Request(
            server.url + "/embed", data=json.dumps({"input": ["alpha"]}).encode(),
            method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=5) as reply:
            data = json.loads(reply.read())
    assert data == {"model": "example-local", "dim": 1024, "count": 1,
                    "embeddings": [vector_for("alpha")]}


def test_related_texts_are_nearer_than_unrelated_ones():
    def cosine(a, b):
        return sum(x * y for x, y in zip(vector_for(a), vector_for(b)))
    assert cosine("tide tables", "tide tables for the north quay") > cosine(
        "tide tables", "lighthouse survey")
    assert vector_for("...") == [1.0] + [0.0] * 1023 and len(vector_for("alpha", 8)) == 8


def test_the_remote_routing_helper_writes_a_complete_file(tmp_path):
    from kb_core.inference_routing import TASKS
    path = remote_routing(tmp_path, "https://example.com/v1", extra="send_dimensions = false\n")
    with open(path, "rb") as handle:
        data = tomllib.load(handle)
    assert set(data["task"]) == set(TASKS)
    assert data["task"]["embed"] == {"provider": "openai-compatible"}
    assert {block["provider"] for name, block in data["task"].items() if name != "embed"} == {
        "local"}
    assert data["provider"]["openai-compatible"] == {
        "url": "https://example.com/v1", "model": "example-embed",
        "api_key": {"env": "KB_EMBED_API_KEY"}, "dimensions": 1024, "send_dimensions": False}
