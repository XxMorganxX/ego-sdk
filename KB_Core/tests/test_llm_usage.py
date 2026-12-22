"""Token counts per task and provider, and the daily ceiling built on them.

What is held here, in the order of the file:

- the three parsers read a provider's usage block strictly: a count is a whole number,
  zero or more, and anything else is unknown, never a guess;
- a completion is recorded under its routing task, never under a name somebody wrote;
- counting adds no failure mode: with a sink that raises, a database that is down, a
  database without the table and a pool with no connection to spare, every client
  returns the reply it would have returned, and nothing reaches stdout;
- a record that could not be written is said in the log, the first time and then at
  most once an hour with the number lost;
- rows add up per day, provider, task and model, from many threads, and a tenant's calls
  are recorded in that tenant's database;
- the router gives its clients the sink, the ceiling and the `claude -p` mode the routing
  file asks for, and shares clients as it always did;
- a ceiling pauses the provider through the pause every daemon already honours, a call a
  person waits for never writes that pause, and with no ceiling nothing is summed.

Every provider is a stand-in: a runner in place of `claude`, a fake of the Messages API
client, and loopback servers this file starts. Every model name and note is invented.
"""
import json
import logging
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import psycopg
import pytest

from kb_core import llm_usage, reply
from kb_core.db import open_pool
from kb_core.inference_limits import _GatedClient
from kb_core.inference_routing import (EMBED, TASKS, InferenceRouter, RoutingError,
                                       counts_cli_tokens, load_token_budgets)
from kb_core.ingest.agent_queue_client import AgentQueueClient
from kb_core.ingest.anthropic_client import AnthropicInferenceClient
from kb_core.ingest.claude_cli_client import ClaudeCliInferenceClient
from kb_core.ingest.inference import HTTPInferenceClient
from kb_core.ingest.openai_completion import OpenAICompatibleCompletionClient
from kb_core.ingest.openai_embeddings import OpenAICompatibleEmbeddingClient
from kb_core.llm_usage import Usage
from kb_core.reply import MalformedReply
from tests.conftest import TEST_DATABASE_URL
from tests.fake_embeddings import fake_embeddings
from tests.test_agent_queue_client import _agent
from tests.test_anthropic_client import FakeAnthropic
from tests.test_claude_cli_json_output import FakeRunner, _envelope, _Proc
from tests.test_openai_completion import fake_endpoint

LOGGER = "kb_core.llm_usage"
SCHEMA = {"type": "object", "properties": {"kind": {"type": "string"}}}
# An address no message may repeat: what a driver's error can hold.
ADDRESS = "postgresql://orchard:not-a-real-password@db.example.com:5432/orchard"


class Recorder:
    """A sink that keeps what it was handed."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def record_llm_usage(self, **record) -> None:
        self.calls.append(record)


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if r.name == LOGGER and r.levelno == logging.WARNING]


def _rows(pool) -> list[dict]:
    with pool.connection() as conn:
        return conn.execute("SELECT * FROM llm_usage ORDER BY day, provider, task, model"
                            ).fetchall()


def _pauses(pool) -> list[dict]:
    with pool.connection() as conn:
        return conn.execute("SELECT provider, until, reason FROM provider_pause "
                            "ORDER BY provider").fetchall()


@pytest.fixture
def clock(monkeypatch):
    """The module's clock, held still. It starts five minutes ahead of the real one, so
    the midnight a pause ends at is in the database's future whenever the test runs."""
    class Clock:
        now = datetime.now(timezone.utc) + timedelta(minutes=5)

        def advance(self, **by) -> None:
            self.now += timedelta(**by)

    held = Clock()
    monkeypatch.setattr(llm_usage, "_now", lambda: held.now)
    return held


# ---- the parsers --------------------------------------------------------------------------

FULL = {"input_tokens": 181, "output_tokens": 4, "cache_read_input_tokens": 900,
        "cache_creation_input_tokens": 12}


def test_the_claude_envelope_gives_its_four_scalar_counts():
    """The nested objects and the `iterations` list of a real envelope are not read."""
    envelope = json.loads(_envelope())
    envelope["usage"].update(cache_read_input_tokens=900, cache_creation_input_tokens=12)
    assert llm_usage.from_claude_envelope(envelope) == Usage(181, 4, 900, 12)
    assert Usage(181, 4, 900, 12).total == 1097


def test_the_anthropic_usage_is_read_from_an_object_or_from_json():
    class Block:
        input_tokens, output_tokens = 181, 4
        cache_read_input_tokens, cache_creation_input_tokens = 900, 12

    assert llm_usage.from_anthropic(Block()) == Usage(181, 4, 900, 12)
    assert llm_usage.from_anthropic(FULL) == Usage(181, 4, 900, 12)


def test_an_absent_or_null_cache_count_is_zero():
    """A provider says that nothing was cached by leaving the count out, or null."""
    assert llm_usage.from_anthropic({"input_tokens": 7, "output_tokens": 2}) == Usage(7, 2)
    assert llm_usage.from_anthropic({"input_tokens": 7, "output_tokens": 2,
                                     "cache_read_input_tokens": None,
                                     "cache_creation_input_tokens": None}) == Usage(7, 2)
    assert llm_usage.from_claude_envelope(
        {"usage": {"input_tokens": 7, "output_tokens": 2}}) == Usage(7, 2)


def test_an_openai_usage_is_its_prompt_and_completion_tokens():
    """What it nests (cached tokens, reasoning tokens) breaks those two down and is left
    inside them."""
    block = {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35,
             "prompt_tokens_details": {"cached_tokens": 20},
             "completion_tokens_details": {"reasoning_tokens": 3}}
    assert llm_usage.from_openai(block) == Usage(30, 5)


def test_an_embeddings_usage_has_no_output_tokens():
    assert llm_usage.from_openai({"prompt_tokens": 8, "total_tokens": 8},
                                 embedding=True) == Usage(8, 0)
    # The same block is no completion's: it names no output count.
    assert llm_usage.from_openai({"prompt_tokens": 8, "total_tokens": 8}) is None
    assert llm_usage.from_openai({"total_tokens": 8}, embedding=True) is None


@pytest.mark.parametrize("bad", [True, False, -1, 1.0, "12", None, [3], {"n": 3}])
@pytest.mark.parametrize("field", ["input_tokens", "output_tokens"])
def test_a_count_that_is_not_a_whole_number_is_unknown(field, bad):
    """A bool is an int to Python and is no count; nor is a negative, a float, text or a
    container. The whole block is then unknown: the other count is not kept alone."""
    block = dict(FULL, **{field: bad})
    assert llm_usage.from_anthropic(block) is None
    assert llm_usage.from_claude_envelope({"usage": block}) is None
    renamed = {"prompt_tokens": block["input_tokens"],
               "completion_tokens": block["output_tokens"]}
    assert llm_usage.from_openai(renamed) is None


@pytest.mark.parametrize("bad", [True, -1, 1.5, "12", [3]])
def test_a_cache_count_that_is_present_and_wrong_makes_the_block_unknown(bad):
    assert llm_usage.from_anthropic(dict(FULL, cache_read_input_tokens=bad)) is None
    assert llm_usage.from_claude_envelope(
        {"usage": dict(FULL, cache_creation_input_tokens=bad)}) is None


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens"])
def test_a_missing_count_is_unknown(field):
    block = {k: v for k, v in FULL.items() if k != field}
    assert llm_usage.from_anthropic(block) is None
    assert llm_usage.from_claude_envelope({"usage": block}) is None


def test_a_total_alone_is_never_split():
    assert llm_usage.from_openai({"total_tokens": 9}) is None
    assert llm_usage.from_openai({"prompt_tokens": True, "completion_tokens": 1}) is None


@pytest.mark.parametrize("nothing", [None, "", 0, [], "usage", {"usage": None},
                                     {"usage": "12 tokens"}, {"usage": [1, 2]}])
def test_no_usage_block_is_unknown_and_never_an_error(nothing):
    assert llm_usage.from_claude_envelope(nothing) is None
    assert llm_usage.from_anthropic(nothing if not isinstance(nothing, dict) else None) is None
    assert llm_usage.from_openai(nothing if not isinstance(nothing, dict) else None) is None


def test_a_block_that_raises_when_read_is_unknown():
    class Hostile:
        def __getattr__(self, name):
            raise RuntimeError("no such thing")

    assert llm_usage.from_anthropic(Hostile()) is None


# ---- the task -----------------------------------------------------------------------------

def test_every_call_name_in_the_source_is_recorded_as_a_routing_task():
    """The literal names `watch` is given across the engine, and the shipped enrichment
    passes (watched under their own names), each map to a completion task of TASKS."""
    from kb_core.ingest.llm import load_passes
    from tests.test_reply_call_sites import CALL_NAMES

    passes = {p.name for p in load_passes({})}
    assert passes, "the shipped enrichment file declares no pass"
    for call in sorted(CALL_NAMES | passes):
        task = llm_usage.task_of(call)
        assert task in TASKS and TASKS[task].kind != EMBED, call
    assert llm_usage.task_of("denoise_instances") == "meaning_gate"
    assert llm_usage.task_of("lobe_label") == "concept_label"
    assert llm_usage.task_of("merge_judge") == "merge_judge"
    # Every alias names a real task, and no alias hides one.
    assert set(llm_usage.TASK_ALIASES.values()) <= set(TASKS)
    assert not set(llm_usage.TASK_ALIASES) & set(TASKS)


@pytest.mark.parametrize("call", ["a pass a host named", "", "embed", None, 7])
def test_a_name_no_table_knows_is_other(call):
    """A host's own pass name is never written to the table, and a completion that
    somebody named `embed` is not an embedding."""
    assert llm_usage.task_of(call) == "other"


def test_a_completion_is_recorded_under_the_watched_call_and_an_embedding_as_embed():
    sink = Recorder()
    client = ClaudeCliInferenceClient(model="claude-example", runner=FakeRunner())
    client.usage_sink = sink
    with reply.watch(client, "lobe_label"):
        client.complete("s", "u")
    with reply.watch(client, "tickets_by_room"):          # a pass a host named
        client.complete("s", "u")
    client.complete("s", "u")                              # outside any watch
    with fake_embeddings(usage={"prompt_tokens": 6, "total_tokens": 6}) as server:
        embedder = OpenAICompatibleEmbeddingClient(server.openai_url, "example-embed")
        embedder.usage_sink = sink
        with reply.watch(client, "merge_judge"):           # an embed is `embed` anywhere
            embedder.embed(["the north quay"])
    assert [(c["provider"], c["task"], c["model"]) for c in sink.calls] == [
        ("claude-cli", "concept_label", "claude-example"),
        ("claude-cli", "other", "claude-example"),
        ("claude-cli", "other", "claude-example"),
        ("openai-compatible", "embed", "example-embed")]
    assert sink.calls[-1]["usage"] == Usage(6, 0)
    assert llm_usage.CURRENT_CALL.get() is None            # reset when the block ends


def test_watch_puts_the_call_back_when_the_block_raises():
    client = ClaudeCliInferenceClient(runner=FakeRunner())
    with reply.watch(client, "merge_judge"):
        assert llm_usage.CURRENT_CALL.get() == ("merge_judge", True)
        with pytest.raises(MalformedReply):
            with reply.watch(client, "curate_parse", brake=False):
                assert llm_usage.CURRENT_CALL.get() == ("curate_parse", False)
                raise MalformedReply("reply", "JSON")
        assert llm_usage.CURRENT_CALL.get() == ("merge_judge", True)
    assert llm_usage.CURRENT_CALL.get() is None


# ---- stand-ins for the six clients --------------------------------------------------------

class _LocalServer:
    """A loopback stand-in for the local inference server: /chat, /embed, the session
    purge and /health. `requests` holds the method and path of every request."""

    def __init__(self, *, truncated: bool = False) -> None:
        self.requests: list[tuple[str, str]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, body: dict) -> None:
                raw = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                outer.requests.append(("POST", self.path))
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/chat":
                    self._send({"session": body["session"], "reply": '{"kind": "ticket"}',
                                "truncated": truncated})
                else:
                    self._send({"model": "example-embed", "dim": 2, "count": 1,
                                "embeddings": [[0.5, 0.5] for _ in body["input"]]})

            def do_DELETE(self):
                outer.requests.append(("DELETE", self.path.split("?")[0].rsplit("/", 1)[0]))
                self._send({})

            def do_GET(self):
                outer.requests.append(("GET", self.path))
                self._send({"model": "example-chat"})

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever,
                         kwargs={"poll_interval": 0.02}, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@contextmanager
def _local_server(**settings):
    server = _LocalServer(**settings)
    try:
        yield server
    finally:
        server.close()


class _AnthropicUsage:
    def __init__(self, **counts) -> None:
        self.__dict__.update(counts)


class _FakeMessagesApi(FakeAnthropic):
    """The Messages API fake, with a `usage` and a `stop_reason` on what it returns."""

    def __init__(self, reply: str = '{"kind": "ticket"}', *, usage=None,
                 stop_reason: str = "end_turn") -> None:
        super().__init__(reply=reply)
        outer = self

        class Messages:
            def create(self, **kwargs):
                outer.calls.append(kwargs)
                response = FakeAnthropic(reply=reply).messages.create(**kwargs)
                response.stop_reason = stop_reason
                if usage is not None:
                    response.usage = usage
                return response

        self.messages = Messages()


CLIENTS = ("claude-cli text", "claude-cli json", "anthropic", "openai completion",
           "openai embedding", "local completion", "local embedding", "agent")


@contextmanager
def _calling(kind: str, pool=None):
    """`(client, call)` for one of the six clients over its stand-in: `call()` makes one
    request and returns the client's reply. Each stand-in reports usage where its
    provider would."""
    if kind.startswith("claude-cli"):
        json_mode = kind.endswith("json")
        client = ClaudeCliInferenceClient(
            model="claude-example", output_format="json" if json_mode else None,
            runner=FakeRunner(_Proc(stdout=_envelope(result='{"kind": "ticket"}')
                                    if json_mode else '{"kind": "ticket"}')))
        yield client, lambda: client.complete("s", "u", schema=SCHEMA)
    elif kind == "anthropic":
        client = AnthropicInferenceClient(model="claude-example", client=_FakeMessagesApi(
            usage=_AnthropicUsage(input_tokens=40, output_tokens=9,
                                  cache_read_input_tokens=100,
                                  cache_creation_input_tokens=None)))
        yield client, lambda: client.complete("s", "u", schema=SCHEMA)
    elif kind == "openai completion":
        with fake_endpoint(usage={"prompt_tokens": 30, "completion_tokens": 5}) as server:
            client = OpenAICompatibleCompletionClient(server.openai_url, "example-chat")
            yield client, lambda: client.complete("s", "u", schema=SCHEMA)
    elif kind == "openai embedding":
        with fake_embeddings(usage={"prompt_tokens": 6, "total_tokens": 6}) as server:
            client = OpenAICompatibleEmbeddingClient(server.openai_url, "example-embed")
            yield client, lambda: client.embed(["the north quay", "tide tables"])
    elif kind.startswith("local"):
        with _local_server() as server:
            client = HTTPInferenceClient(server.url, timeout=10)
            yield client, ((lambda: client.embed(["the north quay"]))
                           if kind.endswith("embedding")
                           else (lambda: client.complete("s", "u", schema=SCHEMA)))
    else:
        assert kind == "agent" and pool is not None
        with pool.connection() as conn:
            conn.execute("TRUNCATE llm_jobs")
        client = AgentQueueClient(pool, task="doc_kind", timeout_s=5, poll_s=0.05)

        def call():
            agent = _agent(pool, reply='{"kind": "ticket"}')
            try:
                return client.complete("s", "u", schema=SCHEMA)
            finally:
                agent.join(timeout=5)

        yield client, call


# What each stand-in's reply reports, as the client reads it: None is unknown.
REPORTED = {"claude-cli text": None, "claude-cli json": Usage(181, 4),
            "anthropic": Usage(40, 9, 100, 0), "openai completion": Usage(30, 5),
            "openai embedding": Usage(6, 0), "local completion": None,
            "local embedding": None, "agent": None}
IDENTITY = {"claude-cli text": ("claude-cli", "claude-example"),
            "claude-cli json": ("claude-cli", "claude-example"),
            "anthropic": ("anthropic", "claude-example"),
            "openai completion": ("openai-compatible", "example-chat"),
            "openai embedding": ("openai-compatible", "example-embed"),
            "local completion": ("local", ""),
            "local embedding": ("local", "example-embed"),
            "agent": ("agent", "tenant-claude")}


@pytest.mark.parametrize("kind", CLIENTS)
def test_each_client_reports_every_reply_once_with_what_the_provider_said(kind, pool):
    """One report per reply received, carrying the provider, the model and the usage the
    reply held; a client with no sink reports to nobody and answers the same."""
    with _calling(kind, pool) as (client, call):
        assert client.usage_sink is None
        bare = call()
        sink = Recorder()
        client.usage_sink = sink
        with reply.watch(client, "doc_kind"):
            assert call() == bare
    embeds = kind.endswith("embedding")
    assert len(sink.calls) == 1, sink.calls
    (record,) = sink.calls
    assert (record["provider"], record["model"]) == IDENTITY[kind]
    assert record["task"] == ("embed" if embeds else "doc_kind")
    assert record["usage"] == REPORTED[kind]
    assert record["ceiling"] is None


def test_the_local_client_asks_its_server_nothing_to_count_a_call():
    """Reading the local client's model can ask the server for it. Counting must not:
    the requests are the ones a client with no sink sends."""
    with _local_server() as server:
        client = HTTPInferenceClient(server.url, timeout=10)
        client.complete("s", "u")
        client.embed(["a"])
        plain = list(server.requests)
        server.requests.clear()
        client.usage_sink = Recorder()
        client.complete("s", "u")
        client.embed(["a"])
        assert server.requests == plain
        assert ("GET", "/health") not in server.requests
        # The model is recorded once the engine has learned it for its own reasons.
        assert client.model == "example-chat"
        client.complete("s", "u")
    assert [c["model"] for c in client.usage_sink.calls] == ["", "example-embed",
                                                              "example-chat"]


def test_one_embed_of_many_texts_is_one_call_per_request_it_sent():
    from kb_core.ingest.openai_embeddings import REMOTE_EMBED_BATCH

    sink = Recorder()
    with fake_embeddings(usage={"prompt_tokens": 6, "total_tokens": 6}) as server:
        client = OpenAICompatibleEmbeddingClient(server.openai_url, "example-embed")
        client.usage_sink = sink
        client.embed([f"sheet {n}" for n in range(REMOTE_EMBED_BATCH + 1)])
        assert len(server.requests) == 2
    assert [c["usage"] for c in sink.calls] == [Usage(6, 0), Usage(6, 0)]


def test_a_reply_with_no_usage_block_is_an_unknown_call_and_a_good_reply():
    sink = Recorder()
    with fake_endpoint() as server:                        # the fake sends no usage
        client = OpenAICompatibleCompletionClient(server.openai_url, "example-chat")
        client.usage_sink = sink
        assert client.complete("s", "u") == '{"kind": "ticket"}'
    client = AnthropicInferenceClient(client=_FakeMessagesApi(reply="fine"))
    client.usage_sink = sink
    assert client.complete("s", "u") == "fine"
    client = ClaudeCliInferenceClient(output_format="json", runner=FakeRunner(_Proc(
        stdout=json.dumps({"is_error": False, "result": "fine", "type": "result"}))))
    client.usage_sink = sink
    assert client.complete("s", "u") == "fine"
    assert [c["usage"] for c in sink.calls] == [None, None, None]


def test_a_cut_off_reply_is_recorded_before_it_is_refused():
    """It was billed. The usage reaches the sink and the reply is still MalformedReply."""
    sink = Recorder()
    client = AnthropicInferenceClient(client=_FakeMessagesApi(
        usage={"input_tokens": 50, "output_tokens": 4096}, stop_reason="max_tokens"))
    client.usage_sink = sink
    with pytest.raises(MalformedReply) as refused:
        client.complete("s", "u", schema=SCHEMA)
    assert refused.value.cut_off
    with fake_endpoint(finish_reason="length",
                       usage={"prompt_tokens": 30, "completion_tokens": 512}) as server:
        client = OpenAICompatibleCompletionClient(server.openai_url, "example-chat")
        client.usage_sink = sink
        with pytest.raises(MalformedReply) as refused:
            client.complete("s", "u", schema=SCHEMA)
    assert refused.value.cut_off
    with _local_server(truncated=True) as server:
        client = HTTPInferenceClient(server.url, timeout=10)
        client.usage_sink = sink
        with pytest.raises(MalformedReply):
            client.complete("s", "u", schema=SCHEMA)
    assert [c["usage"] for c in sink.calls] == [Usage(50, 4096), Usage(30, 512), None]


def test_a_call_that_got_no_reply_reports_nothing():
    """A refusal, an outage and a failed command are not replies: nothing was answered,
    so nothing is counted."""
    from kb_core.ingest.inference import InferenceError

    sink = Recorder()
    for proc in (_Proc(returncode=1, stdout="You've hit your session limit · resets 5pm "
                                            "(Europe/Berlin)"),
                 _Proc(returncode=1, stdout="boom")):
        for mode in (None, "json"):
            client = ClaudeCliInferenceClient(output_format=mode, runner=FakeRunner(proc))
            client.usage_sink = sink
            with pytest.raises(InferenceError):
                client.complete("s", "u")
    client = ClaudeCliInferenceClient(output_format="json", runner=FakeRunner(_Proc(
        stdout=_envelope(is_error=True, result="Failed to authenticate"))))
    client.usage_sink = sink
    with pytest.raises(InferenceError):
        client.complete("s", "u")
    with fake_endpoint(status=429) as server:
        client = OpenAICompatibleCompletionClient(server.openai_url, "example-chat")
        client.usage_sink = sink
        with pytest.raises(InferenceError):
            client.complete("s", "u")
        embedder = OpenAICompatibleEmbeddingClient(server.openai_url, "example-embed")
        embedder.usage_sink = sink
        with pytest.raises(InferenceError):
            embedder.embed(["a"])
    client = AnthropicInferenceClient(client=FakeAnthropic(raise_exc=RuntimeError("down")))
    client.usage_sink = sink
    with pytest.raises(InferenceError):
        client.complete("s", "u")
    assert sink.calls == []


# ---- counting adds no failure mode --------------------------------------------------------

class _RaisingSink:
    def record_llm_usage(self, **record) -> None:
        raise RuntimeError(f"the sink is broken ({ADDRESS})")


class _DownPool:
    """A pool whose database does not answer, as the driver reports it: with the address."""

    def connection(self, timeout=None):
        raise psycopg.OperationalError(f"connection to {ADDRESS} failed: refused")


@pytest.fixture(scope="module")
def empty_database():
    """A database that holds the extensions and no table of the engine: one for the
    module, since nothing is ever written to it."""
    from tests.embed_db import scratch_engine_database

    with scratch_engine_database("usage") as url:
        yield url


@pytest.fixture
def no_table_pool(empty_database):
    pool = open_pool(empty_database, max_size=2, min_size=1)
    try:
        yield pool
    finally:
        pool.close()


@pytest.fixture
def exhausted_pool(monkeypatch):
    """A pool of one connection, which the test holds for as long as the fixture lives,
    and a wait for it short enough for a test."""
    monkeypatch.setattr(llm_usage, "ACQUIRE_TIMEOUT", 0.05)
    pool = open_pool(TEST_DATABASE_URL, max_size=1, min_size=1)
    held = pool.connection()
    held.__enter__()
    try:
        yield pool
    finally:
        held.__exit__(None, None, None)
        pool.close()


SINKS = ("a sink that raises", "a database that is down", "no llm_usage table",
         "an exhausted pool")


@pytest.fixture
def broken_sink(request, kb):
    """One of the four ways a record can fail to be written, by name."""
    name = request.param
    if name == "a sink that raises":
        return _RaisingSink()
    if name == "a database that is down":
        return llm_usage.PoolSink(_DownPool())
    if name == "no llm_usage table":
        return llm_usage.PoolSink(request.getfixturevalue("no_table_pool"))
    assert name == "an exhausted pool"
    return llm_usage.PoolSink(request.getfixturevalue("exhausted_pool"))


@pytest.mark.parametrize("broken_sink", SINKS, indirect=True)
@pytest.mark.parametrize("kind", CLIENTS)
def test_a_record_that_cannot_be_written_never_changes_the_reply(kind, broken_sink, pool,
                                                                 caplog, capsys):
    """Every client, with every way of failing to record: the reply is the one a client
    with no sink returns, no exception leaves the call, nothing is printed, the loss is
    one WARNING, and no line holds the address of a database."""
    caplog.set_level(logging.DEBUG)
    with _calling(kind, pool) as (client, call):
        expected = call()
        client.usage_sink = broken_sink
        with reply.watch(client, "doc_kind"):
            assert call() == expected
            assert call() == expected
    said = capsys.readouterr()
    assert said.out == "" and said.err == ""
    lines = _warnings(caplog)
    assert len(lines) == 1, lines
    assert ADDRESS not in caplog.text and "not-a-real-password" not in caplog.text
    assert TEST_DATABASE_URL not in caplog.text
    assert not [r for r in caplog.records if r.name == LOGGER and r.levelno == logging.INFO]
    # Two records were lost. A database with no table is given up on at the first, so
    # the second was never tried.
    turned_off = isinstance(broken_sink, llm_usage.PoolSink) and llm_usage._is_off(
        broken_sink._pool)
    assert llm_usage.lost_records() == (1 if turned_off else 2)
    assert turned_off is ("UndefinedTable" in lines[0])
    assert _rows(pool) == []


def test_a_lost_record_on_an_exhausted_pool_is_said_at_once_then_counted_hourly(
        exhausted_pool, clock, kb, pool, caplog):
    """A pool with no connection to spare: the first loss is one line naming the cause's
    class; the next ones are counted; an hour on, one line carries the count; and a count
    still waiting is said by the next record that is written, so it never waits for
    another loss."""
    caplog.set_level(logging.DEBUG)
    sink = llm_usage.PoolSink(exhausted_pool)
    client = ClaudeCliInferenceClient(runner=FakeRunner())
    client.usage_sink = sink

    assert client.complete("s", "u") == "ok"
    assert _warnings(caplog) == [
        "[kb] llm usage: a record could not be written (PoolTimeout), so kb usage "
        "undercounts; further losses are said at most once an hour, with their number"]
    for _ in range(3):
        assert client.complete("s", "u") == "ok"
    clock.advance(minutes=59)
    assert client.complete("s", "u") == "ok"
    assert len(_warnings(caplog)) == 1                     # still inside the hour

    # The hour is up. The next record says the four that were waiting before it is
    # tried; it is lost too, and waits for the hour after.
    clock.advance(minutes=1)
    assert client.complete("s", "u") == "ok"
    assert _warnings(caplog)[1:] == [
        "[kb] llm usage: 4 records could not be written since the last report (latest "
        "cause: PoolTimeout), so kb usage undercounts"]

    clock.advance(hours=2)
    llm_usage.record(pool, provider="claude-cli", task="doc_kind", model="m",
                     usage=Usage(1, 1))                    # a record that is written
    assert _warnings(caplog)[2:] == [
        "[kb] llm usage: 1 record could not be written since the last report (latest "
        "cause: PoolTimeout), so kb usage undercounts"]
    assert llm_usage.lost_records() == 6
    assert [r["calls"] for r in _rows(pool)] == [1]


def test_a_database_without_the_table_is_said_once_and_then_left_alone(no_table_pool, caplog):
    """One line that names the migration, and from then on no statement is sent to that
    database by this process; another database is still recorded to."""
    caplog.set_level(logging.DEBUG)
    for _ in range(3):
        llm_usage.record(no_table_pool, provider="anthropic", task="doc_kind", model="m",
                         usage=Usage(1, 1))
    (line,) = _warnings(caplog)
    assert "0065_llm_usage" in line and "kb migrate" in line and "UndefinedTable" in line
    assert llm_usage.lost_records() == 1                   # the next two were not tried
    with no_table_pool.connection() as conn:
        assert conn.execute("SELECT to_regclass('llm_usage') AS t").fetchone()["t"] is None


def test_a_role_that_may_not_write_turns_recording_off_too(caplog):
    class Denied(Exception):
        sqlstate = "42501"

    class Pool:
        tried = 0

        def connection(self, timeout=None):
            self.tried += 1
            raise Denied(f"permission denied for table llm_usage ({ADDRESS})")

    pool = Pool()
    for _ in range(3):
        llm_usage.record(pool, provider="anthropic", task="doc_kind", model="m", usage=None)
    (line,) = _warnings(caplog)
    assert "0065_llm_usage" in line and ADDRESS not in line
    assert pool.tried == 1


# ---- the table ----------------------------------------------------------------------------

def test_rows_add_up_per_day_provider_task_and_model_from_eight_threads(kb, pool):
    def work(n: int) -> None:
        for i in range(25):
            llm_usage.record(pool, provider="anthropic", model="claude-example",
                             task="doc_kind" if i % 2 else "merge_judge",
                             usage=Usage(10, 2, 3, 1) if i % 5 else None)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert llm_usage.lost_records() == 0
    rows = {r["task"]: r for r in _rows(pool)}
    assert set(rows) == {"doc_kind", "merge_judge"}
    # Of 25 calls a thread makes, 12 are doc_kind and 13 merge_judge; every fifth call
    # (i = 0, 5, 10, 15, 20) carries no usage: two of them doc_kind, three merge_judge.
    assert (rows["doc_kind"]["calls"], rows["doc_kind"]["unknown_calls"]) == (96, 16)
    assert (rows["merge_judge"]["calls"], rows["merge_judge"]["unknown_calls"]) == (104, 24)
    for row in rows.values():
        known = row["calls"] - row["unknown_calls"]
        assert (row["input_tokens"], row["output_tokens"], row["cache_read_tokens"],
                row["cache_write_tokens"]) == (10 * known, 2 * known, 3 * known, known)
        assert (row["provider"], row["model"]) == ("anthropic", "claude-example")


def test_an_unknown_call_counts_as_a_call_and_adds_no_tokens(kb, pool):
    for usage in (None, Usage(7, 2), None):
        llm_usage.record(pool, provider="local", task="embed", model="", usage=usage)
    (row,) = _rows(pool)
    assert (row["calls"], row["unknown_calls"], row["input_tokens"], row["output_tokens"],
            row["cache_read_tokens"], row["cache_write_tokens"]) == (3, 2, 7, 2, 0, 0)
    assert row["model"] == ""


def test_a_call_is_counted_in_the_utc_day_it_was_made(kb, pool, clock):
    clock.now = datetime(2031, 3, 9, 23, 59, 59, tzinfo=timezone.utc)
    llm_usage.record(pool, provider="anthropic", task="doc_kind", model="m",
                     usage=Usage(5, 5), ceiling=1000)
    clock.advance(seconds=2)
    llm_usage.record(pool, provider="anthropic", task="doc_kind", model="m",
                     usage=Usage(1, 1), ceiling=1000)
    # A clock in another zone names the same instant, and so the same UTC day.
    clock.now = clock.now.astimezone(timezone(timedelta(hours=-8)))
    llm_usage.record(pool, provider="anthropic", task="doc_kind", model="m",
                     usage=Usage(1, 1), ceiling=1000)
    assert [(str(r["day"]), r["calls"], r["input_tokens"]) for r in _rows(pool)] == [
        ("2031-03-09", 1, 5), ("2031-03-10", 2, 2)]
    assert llm_usage.next_period_start(clock.now) == datetime(
        2031, 3, 11, tzinfo=timezone.utc)


def test_the_summary_is_the_last_days_newest_first_with_todays_totals(kb, pool, clock):
    clock.now = datetime(2031, 3, 10, 12, tzinfo=timezone.utc)
    for days_ago, provider, usage in ((0, "anthropic", Usage(10, 2, 30, 4)),
                                      (0, "anthropic", None),
                                      (0, "local", None),
                                      (1, "anthropic", Usage(1, 1)),
                                      (7, "anthropic", Usage(9, 9))):
        clock.now = datetime(2031, 3, 10, 12, tzinfo=timezone.utc) - timedelta(days=days_ago)
        llm_usage.record(pool, provider=provider, task="doc_kind", model="m", usage=usage)
    clock.now = datetime(2031, 3, 10, 12, tzinfo=timezone.utc)
    kb.pause_provider("local", until=datetime.now(timezone.utc) + timedelta(hours=1),
                      reason="unreachable")

    report = kb.llm_usage_summary(7)

    assert json.loads(json.dumps(report)) == report        # JSON as it stands
    assert (report["today"], report["days"]) == ("2031-03-10", 7)
    assert [(r["day"], r["provider"], r["calls"]) for r in report["rows"]] == [
        ("2031-03-10", "anthropic", 2), ("2031-03-10", "local", 1),
        ("2031-03-09", "anthropic", 1)]                    # the row of 7 days ago is out
    assert report["today_by_provider"] == [
        {"provider": "anthropic", "calls": 2, "unknown_calls": 1, "tokens": 46},
        {"provider": "local", "calls": 1, "unknown_calls": 1, "tokens": 0}]
    assert [(p["provider"], p["reason"]) for p in report["pauses"]] == [
        ("local", "unreachable")]
    assert [r["day"] for r in kb.llm_usage_summary(1)["rows"]] == ["2031-03-10"] * 2
    assert len(kb.llm_usage_summary(8)["rows"]) == 4


def test_the_summary_of_a_database_without_the_table_names_the_migration(no_table_pool):
    with pytest.raises(llm_usage.UsageTableMissing) as missing:
        llm_usage.summary(no_table_pool)
    assert "0065_llm_usage" in str(missing.value)


def test_a_tenant_proxy_records_in_the_database_of_the_bound_tenant(kb, pool):
    """One process serves several tenants through one proxy: each call is counted in the
    database of the tenant the calling thread is serving, and with no tenant bound the
    record is lost aloud, not written to somebody else's."""
    import os

    from kb_core.registry import default_registry
    from kb_core.knowledge_base import KnowledgeBase
    from kb_core.tenancy import TenantContext, TenantKBProxy, tenant_scope
    from kb_core.tenants import Tenant
    from tests.legacy_policy import LEGACY_POLICY

    url_b = os.environ.get("KB_TEST_DATABASE_URL_B")
    assert url_b, "this test needs KB_TEST_DATABASE_URL_B, a second test database"
    from kb_core.db import migrate_pool

    pool_b = open_pool(url_b, max_size=2, min_size=1)
    try:
        migrate_pool(pool_b)
        with pool_b.connection() as conn:
            conn.execute("TRUNCATE llm_usage")
        kb_b = KnowledgeBase(pool_b, default_registry(), policy=LEGACY_POLICY)
        owner = TenantContext(tenant=Tenant("owner", frozenset(), database="a"),
                              pool=pool, kb=kb)
        other = TenantContext(tenant=Tenant("b", frozenset(), database="b"),
                              pool=pool_b, kb=kb_b)
        client = ClaudeCliInferenceClient(model="claude-example", runner=FakeRunner())
        client.usage_sink = TenantKBProxy()

        with tenant_scope(owner), reply.watch(client, "doc_kind"):
            client.complete("s", "u")
        with tenant_scope(other), reply.watch(client, "merge_judge"):
            client.complete("s", "u")
            client.complete("s", "u")
        assert [(r["task"], r["calls"]) for r in _rows(pool)] == [("doc_kind", 1)]
        assert [(r["task"], r["calls"]) for r in _rows(pool_b)] == [("merge_judge", 2)]

        assert client.complete("s", "u") == "ok"           # no tenant bound
        assert llm_usage.lost_records() == 1
        assert sum(r["calls"] for r in _rows(pool) + _rows(pool_b)) == 3
    finally:
        with pool_b.connection() as conn:
            conn.execute("TRUNCATE llm_usage")
        pool_b.close()


# ---- the router ---------------------------------------------------------------------------

def _routing(tmp_path, *, provider: str = "claude-cli", blocks: str = "",
             embed: str = "local") -> str:
    """An inference.toml that routes every completion task to `provider` and `embed` to
    `embed`, with `blocks` (whole [provider.*] tables) in front."""
    tasks = "".join(
        f'[task.{name}]\nprovider = "{embed if spec.kind == EMBED else provider}"\n'
        for name, spec in TASKS.items())
    path = tmp_path / "inference.toml"
    path.write_text(blocks + tasks)
    return str(path)


def _env(path: str, **more) -> dict:
    return {"KB_INFERENCE_ROUTING": path, **more}


def _answers(client, monkeypatch, *, stdout: str) -> list:
    """Make a factory-built claude-cli client answer `stdout`; returns the list every
    argv it runs is appended to."""
    seen: list = []

    def run(args, stdin):
        seen.append(args)
        return _Proc(stdout=stdout)

    monkeypatch.setattr(client, "_run", run)
    return seen


def test_the_router_records_the_routing_task_the_provider_and_the_model(tmp_path, monkeypatch):
    path = _routing(tmp_path, blocks='[provider.claude-p]\nmodel = "claude-example"\n',
                    provider="claude-p")
    sink = Recorder()
    router = InferenceRouter(_env(path), usage=sink)
    client = router.client_for("meaning_gate")
    _answers(client, monkeypatch, stdout="ok")
    with reply.watch(client, "denoise_instances"):
        client.complete("s", "u")
    with reply.watch(client, "extract_entities"):
        client.complete("s", "u")
    # claude-p is counted as claude-cli, the name its concurrency budget is kept under.
    assert [(c["provider"], c["task"], c["model"], c["usage"]) for c in sink.calls] == [
        ("claude-cli", "meaning_gate", "claude-example", None),
        ("claude-cli", "extract_entities", "claude-example", None)]


def test_the_router_shares_its_clients_as_it_always_did(tmp_path, pool):
    """One client per (provider, model, timeout, effort) across tasks, the local embedder
    the same object as a local completion client, and a capped provider's client behind
    the limiter's proxy with the sink on the client inside it."""
    blocks = "[provider.claude-cli]\nconcurrency = 2\ndaily_tokens = 500\n"
    tasks = "".join(
        f'[task.{name}]\nprovider = "'
        f'{"local" if spec.kind == EMBED or name == "doc_kind" else "claude-cli"}"\n'
        for name, spec in TASKS.items())
    path = tmp_path / "inference.toml"
    path.write_text(blocks + tasks)
    router = InferenceRouter(_env(str(path)), pool=pool)

    gated = router.client_for("merge_judge")
    assert router.client_for("extract_entities") is gated
    assert isinstance(gated, _GatedClient)
    inner = gated._inner
    assert isinstance(inner.usage_sink, llm_usage.PoolSink)
    assert (inner.usage_ceiling, inner.usage_enforce) == (500, True)

    local = router.client_for("doc_kind")
    assert router.embedder() is local and isinstance(local, HTTPInferenceClient)
    assert isinstance(local.usage_sink, llm_usage.PoolSink) and local.usage_ceiling is None
    waited_for = router.embedder(timeout=5)
    assert waited_for is not local and router.embedder(timeout=5) is waited_for
    assert waited_for.usage_enforce is False and local.usage_enforce is True


def test_a_router_with_no_database_gives_its_clients_no_sink(tmp_path):
    router = InferenceRouter(_env(_routing(tmp_path)))
    assert router.client_for("doc_kind").usage_sink is None
    assert router.embedder().usage_sink is None
    assert router.token_budgets == {} and router.counts_cli_tokens is False


@pytest.mark.parametrize("block, json_mode", [
    ("", False),
    ("[provider.claude-cli]\nconcurrency = 8\n", False),
    ("[provider.claude-cli]\ncount_tokens = false\n", False),
    ("[provider.claude-cli]\ncount_tokens = true\n", True),
    ("[provider.claude-cli]\ndaily_tokens = 1000\n", True),
    ("[provider.claude-cli]\ndaily_tokens = 1000\ncount_tokens = true\n", True),
    ("[provider.claude-p]\ncount_tokens = true\n", True),
])
def test_claude_runs_in_json_mode_only_when_the_routing_file_asks(block, json_mode, tmp_path,
                                                                 monkeypatch):
    """By default the command line is the one a client built with no router sends, flag
    for flag. With the switch it gains `--output-format json` and nothing else, and the
    envelope's counts reach the sink."""
    sink = Recorder()
    router = InferenceRouter(_env(_routing(tmp_path, blocks=block)), usage=sink)
    assert router.counts_cli_tokens is json_mode
    client = router.client_for("doc_kind")
    inner = getattr(client, "_inner", client)
    seen = _answers(inner, monkeypatch,
                    stdout=_envelope(result="fine") if json_mode else "fine")
    with reply.watch(client, "doc_kind"):
        assert client.complete("sys", "user") == "fine"

    plain = ClaudeCliInferenceClient(model=inner.model)
    default = _answers(plain, monkeypatch, stdout="fine")
    plain.complete("sys", "user")
    (argv,), (expected,) = seen, default
    if json_mode:
        at = argv.index("--output-format")
        assert argv[at:at + 2] == ["--output-format", "json"]
        assert argv[:at] + argv[at + 2:] == expected
        assert sink.calls[0]["usage"] == Usage(181, 4)
    else:
        assert argv == expected and "--output-format" not in argv
        assert sink.calls[0]["usage"] is None


def test_the_shipped_routing_sets_no_ceiling_and_keeps_text_mode():
    """The file every install without its own starts with: nothing is capped and the
    `claude -p` calls run as they always have."""
    from kb_core.inference_routing import _shipped_routing

    path = _shipped_routing()
    assert load_token_budgets({}, path) == {}
    assert counts_cli_tokens({}, path) is False


@pytest.mark.parametrize("blocks, budgets", [
    ("[provider.claude-cli]\ndaily_tokens = 1\n", {"claude-cli": 1}),
    ("[provider.claude-p]\ndaily_tokens = 2000000\n", {"claude-cli": 2000000}),
    ("[provider.anthropic]\ndaily_tokens = 500\n", {"anthropic": 500}),
    ('[provider.openai-compatible]\nurl = "https://example.com/v1"\n'
     'completion_model = "example-chat"\ndaily_tokens = 750\n',
     {"openai-compatible": 750}),
    ("[provider.claude-cli]\ndaily_tokens = 10\n[provider.anthropic]\ndaily_tokens = 20\n",
     {"claude-cli": 10, "anthropic": 20}),
])
def test_a_ceiling_is_read_per_provider_and_keyed_as_the_budgets_are(blocks, budgets, tmp_path):
    path = _routing(tmp_path, blocks=blocks)
    assert load_token_budgets({}, path) == budgets
    assert InferenceRouter(_env(path)).token_budgets == budgets


@pytest.mark.parametrize("blocks, says", [
    ("[provider.claude-cli]\ndaily_tokens = true\n", "daily_tokens must be an integer >= 1"),
    ("[provider.claude-cli]\ndaily_tokens = 0\n", "daily_tokens must be an integer >= 1"),
    ("[provider.claude-cli]\ndaily_tokens = -5\n", "daily_tokens must be an integer >= 1"),
    ('[provider.claude-cli]\ndaily_tokens = "1000"\n', "daily_tokens must be an integer >= 1"),
    ("[provider.anthropic]\ndaily_tokens = 1.5\n", "daily_tokens must be an integer >= 1"),
    ('[provider.openai-compatible]\nurl = "https://example.com/v1"\ndaily_tokens = false\n',
     "daily_tokens must be an integer >= 1"),
    ("[provider.local]\ndaily_tokens = 1000\n", "[provider.local] in"),
    ("[provider.agent]\ndaily_tokens = 1000\n", "[provider.agent] in"),
    ("[provider.claude-cli]\ndaily_tokens = 5\n[provider.claude-p]\ndaily_tokens = 5\n",
     "one provider with one budget"),
    ("[provider.claude-cli]\ncount_tokens = false\ndaily_tokens = 5\n",
     "count_tokens = false cannot be combined with daily_tokens"),
    ("[provider.claude-p]\ncount_tokens = false\n[provider.claude-cli]\ndaily_tokens = 5\n",
     "count_tokens = false cannot be combined with daily_tokens"),
    ("[provider.claude-cli]\ncount_tokens = true\n[provider.claude-p]\ncount_tokens = false\n",
     "set it once"),
    ('[provider.claude-cli]\ncount_tokens = "yes"\n', "count_tokens must be true or false"),
    ("[provider.anthropic]\ncount_tokens = true\n",
     "count_tokens is only a [provider.claude-cli] key"),
    ("[provider.local]\ncount_tokens = true\n",
     "count_tokens is only a [provider.claude-cli] key"),
])
def test_a_ceiling_the_engine_could_not_keep_is_refused_at_load(blocks, says, tmp_path):
    path = _routing(tmp_path, blocks=blocks)
    for load in (load_token_budgets, counts_cli_tokens,
                 lambda env, p: InferenceRouter(_env(p))):
        with pytest.raises(RoutingError) as refused:
            load({}, path)
        assert says in str(refused.value)
    if "[provider.local]" in says or "[provider.agent]" in says:
        assert "takes no daily_tokens" in str(refused.value)
        assert "reports no token count" in str(refused.value)


def test_an_unknown_provider_key_lists_the_two_new_keys(tmp_path):
    """The refusal's list of allowed keys follows the keys: it names the two this change
    adds, for every provider block."""
    with pytest.raises(RoutingError) as refused:
        load_token_budgets({}, _routing(tmp_path, blocks="[provider.anthropic]\nmodle = 1\n"))
    assert str(refused.value).endswith(
        "unknown key(s) ['modle'] (allowed: ['concurrency', 'count_tokens', "
        "'daily_tokens', 'model', 'timeout'])")
    with pytest.raises(RoutingError) as refused:
        load_token_budgets({}, _routing(tmp_path, blocks=(
            '[provider.openai-compatible]\nurl = "https://example.com/v1"\nmodle = 1\n')))
    assert "'daily_tokens'" in str(refused.value) and "'count_tokens'" not in str(refused.value)


# ---- the ceiling --------------------------------------------------------------------------

class _SpyPool:
    """The suite's pool, with every statement that goes through it kept."""

    def __init__(self, pool) -> None:
        self._pool = pool
        self.statements: list[str] = []

    @contextmanager
    def connection(self, timeout=None):
        spy = self

        class Conn:
            def __init__(self, conn) -> None:
                self._conn = conn

            def execute(self, statement, *args):
                spy.statements.append(statement)
                return self._conn.execute(statement, *args)

        with self._pool.connection(timeout=timeout) as conn:
            yield Conn(conn)

    def summed(self) -> int:
        return self.statements.count(llm_usage.DAY_TOTAL_SQL)

    def paused(self) -> int:
        return self.statements.count(llm_usage.PROVIDER_PAUSE_SQL)


# One call of the stand-in `claude`: 181 input and 4 output tokens, 185 in all.
PER_CALL = 185


def _capped_cli(tmp_path, monkeypatch, pool, *, ceiling: "int | None" = 300):
    """`(client, spy)`: the claude-cli client of a router whose routing file caps the
    provider at `ceiling` tokens a day (None: counts them, with no ceiling), answering
    through a stand-in, and the pool every record goes through."""
    block = ("[provider.claude-cli]\n"
             + (f"daily_tokens = {ceiling}\n" if ceiling is not None else "count_tokens = true\n"))
    spy = _SpyPool(pool)
    router = InferenceRouter(_env(_routing(tmp_path, blocks=block)), pool=spy)
    client = router.client_for("extract_entities")
    _answers(client, monkeypatch, stdout=_envelope(result="fine"))
    return client, spy


def test_a_daemon_call_that_reaches_the_ceiling_pauses_the_provider(tmp_path, monkeypatch, kb,
                                                                    pool, clock, caplog):
    """Below the ceiling nothing is paused. The call that reaches it writes the pause the
    daemons honour, until the next 00:00 UTC, with a reason of numbers and a date, and
    one WARNING; later calls that day keep the pause and say nothing more."""
    caplog.set_level(logging.DEBUG)
    client, spy = _capped_cli(tmp_path, monkeypatch, pool)
    day = clock.now.date()
    midnight = llm_usage.next_period_start(clock.now)

    with reply.watch(client, "extract_entities"):
        assert client.complete("s", "u") == "fine"
    assert kb.provider_paused("claude-cli") is None and spy.summed() == 1
    assert _warnings(caplog) == []

    with reply.watch(client, "extract_entities"):
        assert client.complete("s", "u") == "fine"         # 370 of 300
    assert kb.provider_paused("claude-cli") == midnight
    (pause,) = kb.active_pauses()
    reason = f"token budget: {2 * PER_CALL} of 300 tokens on {day} UTC"
    assert (pause["provider"], pause["until"], pause["reason"]) == (
        "claude-cli", midnight, reason)
    assert _warnings(caplog) == [
        f"[kb] token budget: claude-cli paused until {midnight:%Y-%m-%d %H:%M%z}: "
        f"{2 * PER_CALL} of 300 tokens on {day} UTC"]

    with reply.watch(client, "merge_judge"):
        assert client.complete("s", "u") == "fine"         # a call already in flight
    assert kb.provider_paused("claude-cli") == midnight
    assert len(_warnings(caplog)) == 1                     # once per provider and day
    assert not [r for r in caplog.records if r.name == LOGGER and r.levelno == logging.INFO]
    assert sum(r["calls"] for r in _rows(pool)) == 3

    # The next day starts at nothing: its first call is under the ceiling again.
    clock.advance(days=1)
    with pool.connection() as conn:
        conn.execute("DELETE FROM provider_pause")
    with reply.watch(client, "extract_entities"):
        client.complete("s", "u")
    assert kb.active_pauses() == []


def test_every_place_that_shows_a_pause_shows_the_ceilings(tmp_path, monkeypatch, kb, pool,
                                                         clock):
    """No second gate: the ingest tick claims nothing and prints the line it always
    printed for a paused provider, and the health check and the dashboard's status carry
    the reason."""
    from fastapi.testclient import TestClient

    from dashboard.api.app import create_app
    from kb_core import healthcheck
    from kb_core.domain import NodeRecord
    from kb_core.ingest.daemon import build_jobs

    client, _spy = _capped_cli(tmp_path, monkeypatch, pool, ceiling=100)
    note = kb.upsert(NodeRecord(source="agent", external_id="q1", type="note",
                                content="tide tables for the north quay", slug="q1",
                                parent_path=""))
    kb.flag_stale_enrichment()
    with reply.watch(client, "extract_entities"):
        client.complete("s", "u")
    midnight = llm_usage.next_period_start(clock.now)
    reason = f"token budget: {PER_CALL} of 100 tokens on {clock.now.date()} UTC"

    lines: list[str] = []
    enrich = {j.name: j for j in build_jobs(kb, pool, [], log=lines.append)}["enrichment"]
    assert enrich.run() == 0
    assert lines == [f"[ingestd] enrichment paused: claude-cli until "
                     f"{midnight:%Y-%m-%d %H:%M%z}"]
    assert kb.get(note.id).enrichment_status == "pending"
    assert not enrich.more(0)

    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=TEST_DATABASE_URL)
    assert not any("paused" in p for p in problems)
    (warning,) = [text for key, text in warnings if key == "provider_paused_claude-cli"]
    assert reason in warning
    assert [p["reason"] for p in info["provider_pauses"]] == [reason]

    (shown,) = TestClient(create_app(kb)).get("/api/ingest/status").json()["pauses"]
    assert (shown["provider"], shown["reason"]) == ("claude-cli", reason)


def test_an_interactive_call_under_brake_false_is_counted_and_never_writes_the_pause(
        tmp_path, monkeypatch, kb, pool, clock):
    """Under watch(brake=False), the curation box and the consolidation preview: the
    tokens are recorded and go over the ceiling, no pause is written and the day is not
    even summed. The next call a daemon makes writes it."""
    client, spy = _capped_cli(tmp_path, monkeypatch, pool, ceiling=200)
    for _ in range(3):
        with reply.watch(client, "curate_parse", brake=False):
            assert client.complete("s", "u") == "fine"
    (row,) = _rows(pool)
    assert (row["task"], row["calls"], row["input_tokens"] + row["output_tokens"]) == (
        "curate_parse", 3, 3 * PER_CALL)
    assert kb.active_pauses() == [] and (spy.summed(), spy.paused()) == (0, 0)

    with reply.watch(client, "extract_entities"):
        assert client.complete("s", "u") == "fine"
    assert (spy.summed(), spy.paused()) == (1, 1)
    (pause,) = kb.active_pauses()
    assert pause["reason"] == (f"token budget: {4 * PER_CALL} of 200 tokens on "
                               f"{clock.now.date()} UTC")


def test_the_curation_box_is_counted_in_the_dashboards_database_and_pauses_nothing(
        tmp_path, monkeypatch, kb, pool):
    """The whole path of the one interactive completion: the dashboard builds its router
    with the database it serves, the call is recorded under `curate_parse`, and a ceiling
    it is far over is left for a daemon's next call to act on."""
    from fastapi.testclient import TestClient

    from dashboard.api.app import create_app

    monkeypatch.setenv("KB_INFERENCE_ROUTING", _routing(
        tmp_path, blocks='[provider.claude-cli]\nmodel = "claude-example"\n'
                         'daily_tokens = 1\n'))
    argvs: list = []

    def run(self, args, stdin):
        argvs.append(args)
        return _Proc(stdout=_envelope(result='{"ops": [], "warnings": []}'))

    monkeypatch.setattr(ClaudeCliInferenceClient, "_run", run)
    app = TestClient(create_app(kb))
    for _ in range(2):
        answer = app.post("/api/concepts/curate/parse", json={"text": "tidy up"})
        assert answer.status_code == 200, answer.text
    assert len(argvs) == 2 and all("--output-format" in argv for argv in argvs)
    (row,) = _rows(pool)
    assert (row["provider"], row["task"], row["model"], row["calls"], row["unknown_calls"],
            row["input_tokens"], row["output_tokens"]) == (
        "claude-cli", "curate_parse", "claude-example", 2, 0, 362, 8)
    assert kb.active_pauses() == []
    assert llm_usage.lost_records() == 0


def test_an_embed_with_a_callers_own_timeout_never_writes_the_pause(tmp_path, kb, pool, clock):
    """`embedder(timeout=...)` is a search somebody waits for. Its tokens count; the pause
    is written by the next embed a daemon makes, through the client with no timeout."""
    with fake_embeddings(usage={"prompt_tokens": 60, "total_tokens": 60}) as server:
        blocks = (f'[provider.openai-compatible]\nurl = "{server.openai_url}"\n'
                  'model = "example-embed"\ndimensions = 1024\ndaily_tokens = 100\n')
        spy = _SpyPool(pool)
        router = InferenceRouter(
            _env(_routing(tmp_path, provider="local", blocks=blocks,
                          embed="openai-compatible")), pool=spy)
        searching, daemon = router.embedder(timeout=5), router.embedder()
        assert (searching.usage_ceiling, daemon.usage_ceiling) == (100, 100)

        for _ in range(3):
            searching.embed(["where are the tide tables"])
        (row,) = _rows(pool)
        assert (row["provider"], row["task"], row["model"], row["calls"],
                row["input_tokens"]) == ("openai-compatible", "embed", "example-embed", 3, 180)
        assert kb.active_pauses() == [] and (spy.summed(), spy.paused()) == (0, 0)

        daemon.embed(["tide tables for the north quay"])
    (pause,) = kb.active_pauses()
    assert (pause["provider"], pause["until"]) == (
        "openai-compatible", llm_usage.next_period_start(clock.now))
    assert pause["reason"] == f"token budget: 240 of 100 tokens on {clock.now.date()} UTC"
    assert (spy.summed(), spy.paused()) == (1, 1)


def test_with_no_ceiling_nothing_is_summed_and_nothing_is_ever_paused(tmp_path, monkeypatch,
                                                                    kb, pool, caplog):
    """The default. Every call is one upsert and no other statement, however many tokens
    the day has seen."""
    caplog.set_level(logging.DEBUG)
    client, spy = _capped_cli(tmp_path, monkeypatch, pool, ceiling=None)
    for _ in range(40):
        with reply.watch(client, "extract_entities"):
            client.complete("s", "u")
    assert spy.statements == [llm_usage.UPSERT_SQL] * 40
    assert kb.active_pauses() == []
    (row,) = _rows(pool)
    assert row["input_tokens"] + row["output_tokens"] == 40 * PER_CALL
    assert [r for r in caplog.records if r.name == LOGGER] == []


def test_a_ceiling_never_shortens_a_longer_pause_or_takes_its_reason(tmp_path, monkeypatch, kb,
                                                                   pool, clock):
    client, _spy = _capped_cli(tmp_path, monkeypatch, pool, ceiling=100)
    week = llm_usage.next_period_start(clock.now) + timedelta(days=6)
    kb.pause_provider("claude-cli", until=week, reason="weekly limit")
    with reply.watch(client, "extract_entities"):
        client.complete("s", "u")
    (pause,) = kb.active_pauses()
    assert (pause["until"], pause["reason"]) == (week, "weekly limit")


def test_a_summary_of_more_days_than_the_calendar_holds_reads_everything(kb, pool):
    """`kb usage --days 1000000` is every row there is, not an OverflowError."""
    assert llm_usage.summary(pool, 10**6)["rows"] == llm_usage.summary(pool, 3650)["rows"]
    assert llm_usage.summary(pool, 10**12)["pauses"] == []
