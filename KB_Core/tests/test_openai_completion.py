"""The remote OpenAI-compatible completion client, against a loopback fake (no database).

What is pinned here: the wire shape, how a reply schema travels, which failures are an
outage of the provider and which are a failure of the call, that the API key reaches the
endpoint and nothing else, and that no error or repr holds a prompt. The last test is the
one-key proof: one `[provider.openai-compatible]` block and one variable serve every
completion task and the embedder, at one address.

Every server is a loopback one this file starts, and every key is a made-up string set by
the test: nothing is read from the environment and no hosted endpoint is contacted.
"""
import json
from datetime import datetime, timezone

import pytest

from kb_core.inference_routing import (EMBED, TASKS, InferenceRouter, OpenAIEndpoint,
                                       RoutingError, build_completion_client)
from kb_core.ingest.inference import (InferenceClient, InferenceError, ProviderUnavailable,
                                      client_identity)
from kb_core.ingest.openai_completion import (REMOTE_COMPLETION_TIMEOUT,
                                              OpenAICompatibleCompletionClient)
from kb_core.reply import MalformedReply
from tests.fake_embeddings import FakeEmbeddings, vector_for

KEY = "not-a-real-key"
SYSTEM = "You sort support tickets. SYSTEM-MARKER"
USER = "Ticket: the card reader will not pair. USER-MARKER"
SCHEMA = {"type": "object", "properties": {"kind": {"type": "string"}}, "required": ["kind"]}


class FakeEndpoint(FakeEmbeddings):
    """The embeddings fake with the chat route beside it, on the same port:

      POST /v1/chat/completions   {"choices": [{"index", "message": {"role", "content"},
                                                "finish_reason"}]}

    `content` and `finish_reason` are what a 200 reply carries, with the fake's `usage`
    object when one is set. Every other setting, and every failure, is the embeddings
    fake's own, so a test of a status or a redirect reads the same for either route."""

    def __init__(self, **settings) -> None:
        self.content: "str | None" = '{"kind": "ticket"}'
        self.finish_reason = "stop"
        super().__init__(**settings)

    def _reply(self, path: str, headers, body) -> "tuple[int, bytes]":
        if (path != "/v1/chat/completions" or self.raw_body is not None
                or self.status != 200 or not isinstance(body, dict)):
            return super()._reply(path, headers, body)
        choice = {"index": 0, "finish_reason": self.finish_reason,
                  "message": {"role": "assistant", "content": self.content}}
        reply = {"object": "chat.completion", "model": body.get("model"),
                 "choices": [choice]}
        if self.usage is not None:
            reply["usage"] = self.usage
        return 200, json.dumps(reply).encode()


class _Running:
    def __init__(self, **settings) -> None:
        self._server = FakeEndpoint(**settings)

    def __enter__(self) -> FakeEndpoint:
        return self._server.start()

    def __exit__(self, *exc) -> None:
        self._server.close()


def fake_endpoint(**settings) -> _Running:
    """A started `FakeEndpoint`, closed when the block ends."""
    return _Running(**settings)


def _client(server, **kw) -> OpenAICompatibleCompletionClient:
    return OpenAICompatibleCompletionClient(server.openai_url, "example-chat", api_key=KEY, **kw)


# --- the wire shape ---------------------------------------------------------------------

def test_the_client_is_a_completion_client_with_an_identity():
    client = OpenAICompatibleCompletionClient("https://example.com/v1", "example-chat")
    assert isinstance(client, InferenceClient)
    assert (client.provider, client.model) == ("openai-compatible", "example-chat")
    assert client_identity(client) == "openai-compatible:example-chat"
    assert client._endpoint == "https://example.com/v1/chat/completions"
    assert client._timeout == REMOTE_COMPLETION_TIMEOUT == 300.0


def test_one_request_carries_the_model_and_the_two_prompts_in_order():
    with fake_endpoint(content="  the reply\n") as server:
        reply = _client(server).complete(SYSTEM, USER)
    assert reply == "the reply"
    (request,) = server.requests
    assert request["path"] == "/v1/chat/completions"
    assert request["headers"]["Authorization"] == f"Bearer {KEY}"
    assert request["headers"]["Content-Type"] == "application/json"
    # The whole body: no key asks for structured output or caps the reply's length.
    assert request["body"] == {"model": "example-chat", "messages": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]}


def test_a_trailing_slash_on_the_url_is_not_doubled():
    with fake_endpoint() as server:
        OpenAICompatibleCompletionClient(server.openai_url + "/", "example-chat").complete("s", "u")
    assert server.requests[0]["path"] == "/v1/chat/completions"


def test_no_key_sends_no_authorization_header():
    with fake_endpoint() as server:
        OpenAICompatibleCompletionClient(server.openai_url, "example-chat").complete("s", "u")
    assert "Authorization" not in server.requests[0]["headers"]


def test_a_schema_is_appended_to_the_system_prompt_and_nowhere_else():
    with fake_endpoint() as server:
        assert _client(server).complete(SYSTEM, USER, schema=SCHEMA) == '{"kind": "ticket"}'
    body = server.requests[0]["body"]
    system, user = body["messages"]
    assert system["content"].startswith(SYSTEM + "\n\n")
    assert system["content"].endswith(json.dumps(SCHEMA))
    assert "JSON" in system["content"] and "schema" in system["content"]
    assert user == {"role": "user", "content": USER}
    assert set(body) == {"model", "messages"}


# --- a reply that cannot be used --------------------------------------------------------

def test_a_reply_cut_at_the_length_limit_is_refused_only_with_a_schema():
    with fake_endpoint(content='{"kind": "tick', finish_reason="length") as server:
        client = _client(server)
        # Without a schema the text is returned whatever the finish reason.
        assert client.complete(SYSTEM, USER) == '{"kind": "tick'
        with pytest.raises(MalformedReply) as cut:
            client.complete(SYSTEM, USER, schema=SCHEMA)
    assert cut.value.cut_off and not cut.value.retryable


def test_a_cut_reply_with_no_text_is_still_a_cut_reply():
    with fake_endpoint(content=None, finish_reason="length") as server:
        with pytest.raises(MalformedReply) as cut:
            _client(server).complete(SYSTEM, USER, schema=SCHEMA)
    assert cut.value.cut_off


@pytest.mark.parametrize("settings", [
    {"raw_body": b"not json"},
    {"raw_body": b"[]"},
    {"raw_body": b'{"choices": []}'},
    {"raw_body": b'{"choices": "nope"}'},
    {"raw_body": b'{"choices": ["nope"]}'},
    {"raw_body": b'{"choices": [{"finish_reason": "stop"}]}'},
    {"raw_body": b'{"choices": [{"message": {"content": ["a", "b"]}}]}'},
    {"content": None},
], ids=["not-json", "not-an-object", "no-choices", "choices-not-a-list", "choice-not-an-object",
        "no-message", "content-not-text", "null-content"])
def test_a_malformed_body_is_an_inference_error(settings):
    with fake_endpoint(**settings) as server:
        with pytest.raises(InferenceError) as caught:
            _client(server).complete(SYSTEM, USER)
    assert not isinstance(caught.value, (ProviderUnavailable, MalformedReply))
    assert "malformed reply" in str(caught.value)
    assert f"{server.openai_url}/chat/completions" in str(caught.value)


# --- outage or failure ------------------------------------------------------------------

def test_a_refused_connection_is_an_outage_of_the_remote_provider():
    with fake_endpoint() as server:
        pass                                      # closed: nothing listens on its port now
    now = datetime.now(timezone.utc)
    with pytest.raises(ProviderUnavailable) as caught:
        _client(server).complete(SYSTEM, USER)
    assert caught.value.provider == "openai-compatible"
    assert 55 <= (caught.value.until - now).total_seconds() <= 65


@pytest.mark.parametrize("status, retry_after, seconds", [
    (503, "120", 120), (429, "120", 120), (429, None, 60), (503, None, 60),
    (429, "1", 5),              # clamped up: a retry in a second would spin
    (503, "86400", 900),        # clamped down: a day would park the lane
    (401, None, 900), (403, None, 900),
    (401, "30", 900)])          # a refused key pauses 15 minutes whatever the header says
def test_overload_and_auth_statuses_pause_the_provider(status, retry_after, seconds):
    now = datetime.now(timezone.utc)
    with fake_endpoint(status=status, retry_after=retry_after) as server:
        with pytest.raises(ProviderUnavailable) as caught:
            _client(server).complete(SYSTEM, USER)
    assert caught.value.provider == "openai-compatible"
    assert abs((caught.value.until - now).total_seconds() - seconds) <= 5
    assert str(status) in str(caught.value) and caught.value.status == status


@pytest.mark.parametrize("status", [400, 404, 500])
def test_other_statuses_fail_the_call(status):
    with fake_endpoint(status=status) as server:
        with pytest.raises(InferenceError) as caught:
            _client(server).complete(SYSTEM, USER)
    assert not isinstance(caught.value, ProviderUnavailable)
    assert str(status) in str(caught.value) and caught.value.status == status


def test_a_slow_server_is_an_inference_error():
    with fake_endpoint(delay=0.5) as server:
        with pytest.raises(InferenceError) as caught:
            _client(server, timeout=0.1).complete(SYSTEM, USER)
    assert not isinstance(caught.value, ProviderUnavailable)


# --- the key and the prompts never leave ------------------------------------------------

def test_a_redirect_is_refused_and_nothing_is_sent_on():
    # urllib would repeat the request, Authorization header and prompts included, at the
    # new address.
    with fake_endpoint() as elsewhere:
        target = elsewhere.openai_url + "/chat/completions"
        with fake_endpoint(status=302, location=target) as server:
            with pytest.raises(InferenceError) as caught:
                _client(server).complete(SYSTEM, USER)
        assert elsewhere.requests == []
    assert "302" in str(caught.value) and not isinstance(caught.value, ProviderUnavailable)


def test_the_api_key_never_appears_in_an_error():
    for status in (400, 401, 429):
        with fake_endpoint(status=status, echo_auth=True) as server:
            with pytest.raises(InferenceError) as caught:
                _client(server).complete(SYSTEM, USER)
        assert KEY not in str(caught.value) and KEY not in repr(caught.value)
        assert "<secret>" in str(caught.value)
        # The server's own words are not chained: a traceback would print them unredacted.
        assert caught.value.__cause__ is None and caught.value.__suppress_context__


def test_a_key_cut_by_the_excerpt_boundary_is_still_hidden():
    with fake_endpoint(status=400, raw_body=b"x" * 195 + KEY.encode()) as server:
        with pytest.raises(InferenceError) as caught:
            _client(server).complete(SYSTEM, USER)
    assert KEY not in str(caught.value) and KEY[:5] not in str(caught.value)


def test_a_key_that_cannot_be_a_header_is_refused_without_being_echoed():
    with fake_endpoint() as server:
        client = OpenAICompatibleCompletionClient(server.openai_url, "example-chat",
                                                  api_key="not-a-real\nkey")
        with pytest.raises(InferenceError) as caught:
            client.complete(SYSTEM, USER)
    assert server.requests == []
    assert "not-a-real" not in str(caught.value)
    assert not isinstance(caught.value, ProviderUnavailable)


def test_the_key_is_in_no_dump_of_the_client():
    client = OpenAICompatibleCompletionClient("https://example.com/v1", "example-chat",
                                              api_key=KEY)
    assert KEY not in repr(client) and KEY not in str(client) and KEY not in repr(vars(client))
    assert "<secret>" in repr(client) and "example.com/v1/chat/completions" in repr(client)


def _failures():
    """One of each way a call fails, as (settings of the fake, client keywords)."""
    yield {"status": 400, "echo_auth": True}, {}
    yield {"status": 401}, {}
    yield {"status": 503, "retry_after": "5"}, {}
    yield {"status": 302, "location": "http://127.0.0.1:1/v1/chat/completions"}, {}
    yield {"raw_body": b"not json"}, {}
    yield {"content": None}, {}
    yield {"delay": 0.5}, {"timeout": 0.1}


@pytest.mark.parametrize("settings, keywords", list(_failures()))
def test_no_error_holds_a_prompt_or_the_key(settings, keywords):
    with fake_endpoint(**settings) as server:
        with pytest.raises(InferenceError) as caught:
            _client(server, **keywords).complete(SYSTEM, USER, schema=SCHEMA)
    for text in (str(caught.value), repr(caught.value)):
        assert "SYSTEM-MARKER" not in text and "USER-MARKER" not in text
        assert KEY not in text and '"kind"' not in text


def test_an_unreachable_endpoint_names_neither_prompt_nor_key():
    with fake_endpoint() as server:
        pass
    with pytest.raises(ProviderUnavailable) as caught:
        _client(server).complete(SYSTEM, USER)
    text = str(caught.value)
    assert "SYSTEM-MARKER" not in text and "USER-MARKER" not in text and KEY not in text


# --- built from the routing -------------------------------------------------------------

def test_the_client_is_built_from_the_endpoint_and_the_environment():
    endpoint = OpenAIEndpoint(url="https://example.com/v1",
                              api_key=None, completion_model="example-chat")
    plain = build_completion_client({}, endpoint, model="example-chat")
    assert isinstance(plain, OpenAICompatibleCompletionClient)
    assert (plain.model, plain._timeout) == ("example-chat", 300.0)
    # The time limit is the one the other completion clients read, unless the caller's.
    assert build_completion_client({"KB_INFERENCE_TIMEOUT": "45"}, endpoint,
                                   model="m")._timeout == 45.0
    assert build_completion_client({"KB_INFERENCE_TIMEOUT": ""}, endpoint,
                                   model="m")._timeout == 300.0
    assert build_completion_client({"KB_INFERENCE_TIMEOUT": "45"}, endpoint, model="m",
                                   timeout=7.0)._timeout == 7.0


def test_a_missing_key_variable_is_named_and_no_client_is_built():
    from kb_core.config import Secret
    endpoint = OpenAIEndpoint(url="https://example.com/v1",
                              api_key=Secret.env("KB_LLM_API_KEY"))
    for env in ({}, {"KB_LLM_API_KEY": "   "}):
        with pytest.raises(RoutingError, match="KB_LLM_API_KEY"):
            build_completion_client(env, endpoint, model="example-chat")
    assert KEY not in repr(endpoint) and "<secret:env KB_LLM_API_KEY>" in repr(endpoint)
    built = build_completion_client({"KB_LLM_API_KEY": KEY}, endpoint, model="example-chat")
    assert KEY not in repr(built)


# --- one block, one key, both kinds -----------------------------------------------------

def _one_key_routing(tmp_path, openai_url: str) -> str:
    """Every task, completion and embed, routed to the one endpoint at `openai_url`,
    whose key is read from KB_LLM_API_KEY. doc_kind names a model of its own."""
    tasks = "".join(f'[task.{name}]\nprovider = "openai-compatible"\n'
                    + ('model = "example-small"\n' if name == "doc_kind" else "")
                    for name in TASKS)
    path = tmp_path / "inference.toml"
    path.write_text(tasks + ('[provider.openai-compatible]\n'
                             f'url = "{openai_url}"\n'
                             'api_key = { env = "KB_LLM_API_KEY" }\n'
                             'completion_model = "example-chat"\n'
                             'model = "example-embed"\n'
                             'dimensions = 1024\n'))
    return str(path)


def test_one_block_and_one_key_serve_every_completion_task_and_the_embedder(tmp_path):
    with fake_endpoint() as server:
        router = InferenceRouter({"KB_LLM_API_KEY": KEY},
                                 path=_one_key_routing(tmp_path, server.openai_url))
        assert {route.provider for route in router.routes.values()} == {"openai-compatible"}
        assert router.limits == {"openai-compatible": None}

        kind = router.client_for("doc_kind")
        entities = router.client_for("extract_entities")
        assert (kind.provider, kind.model) == ("openai-compatible", "example-small")
        assert (entities.provider, entities.model) == ("openai-compatible", "example-chat")
        # One client per model, shared by the tasks that use it and built once.
        assert router.client_for("merge_judge") is entities
        assert router.client_for("doc_kind") is kind and kind is not entities

        assert kind.complete(SYSTEM, USER, schema=SCHEMA) == '{"kind": "ticket"}'
        assert entities.complete(SYSTEM, USER) == '{"kind": "ticket"}'
        assert router.embedder().embed(["tide tables"]) == [vector_for("tide tables")]

    # Three requests, at one address, each with the one key; nothing else was contacted.
    assert [r["path"] for r in server.requests] == [
        "/v1/chat/completions", "/v1/chat/completions", "/v1/embeddings"]
    assert {r["headers"]["Authorization"] for r in server.requests} == {f"Bearer {KEY}"}
    assert {r["headers"]["Host"] for r in server.requests} == {
        server.openai_url.removeprefix("http://").removesuffix("/v1")}
    assert [r["body"]["model"] for r in server.requests] == [
        "example-small", "example-chat", "example-embed"]
    # The startup line names each task's own model, and the embedding model for embed.
    described = router.describe()
    assert "doc_kind→openai-compatible:example-small" in described
    assert "extract_entities→openai-compatible:example-chat" in described
    assert "embed→openai-compatible:example-embed" in described
    assert all(spec.kind == EMBED or f"{name}→openai-compatible:" in described
               for name, spec in TASKS.items())
    assert KEY not in described and KEY not in repr(router.openai_endpoint)


def test_the_one_key_missing_stops_both_kinds_by_name(tmp_path):
    router = InferenceRouter({}, path=_one_key_routing(tmp_path, "https://example.com/v1"))
    with pytest.raises(RoutingError, match="KB_LLM_API_KEY"):
        router.client_for("doc_kind")
    with pytest.raises(RoutingError, match="KB_LLM_API_KEY"):
        router.embedder()
