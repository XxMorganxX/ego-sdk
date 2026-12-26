"""The reachability probe: which providers the routing needs, and whether each answers.

Every server here is a loopback one this file starts on a port the system chose, and a
"closed port" is one this file bound and released, so nothing the tests did not start is
ever asked. The probe is held to three things: it follows the routing (a provider no task
routes to is never asked), it sends no text (a GET with no body), and nothing it returns
holds a credential.
"""
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from kb_core import inference_probe
from kb_core.inference_routing import EMBED, TASKS, RoutingError, render_routing
from tests.fake_embeddings import remote_routing

ROOT = Path(__file__).resolve().parents[1]
KEY = "not-a-real-key"


class _Server:
    """A loopback HTTP server that answers every GET and POST with the status set for its
    path in `statuses` (404 for any other path) and records what it was asked, each request
    as {"method", "path", "headers", "length"}. `location` is sent as the Location header
    of every answer, which makes a 302 a redirect."""

    def __init__(self, statuses: "dict[str, int] | None" = None, *,
                 location: "str | None" = None) -> None:
        self.statuses = dict(statuses or {})
        self.location = location
        self.requests: "list[dict]" = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self):
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                server.requests.append({"method": self.command, "path": self.path,
                                        "headers": dict(self.headers.items()),
                                        "length": length})
                self.send_response(server.statuses.get(self.path, 404))
                if server.location is not None:
                    self.send_header("Location", server.location)
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_GET = do_POST = _answer

            def log_message(self, *args):
                pass

        return Handler

    def __enter__(self) -> "_Server":
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.02},
                         daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()


def _closed_port() -> int:
    """A loopback port nothing listens on: bound, read and released."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _shipped(tmp_path) -> str:
    """The routing every install starts with: completions on claude-cli, embed local."""
    return str(ROOT / "inference.toml")


def remote_only(tmp_path, openai_url: str) -> str:
    """Write the shipped routing with `embed` moved to the remote provider at `openai_url`
    and return its path. Every completion task of the shipped file routes to claude-cli, so
    in this file nothing routes to the local server at all."""
    shipped = (ROOT / "inference.toml").read_text(encoding="utf-8")
    was = '[task.embed]\nprovider = "local"'
    assert shipped.count(was) == 1, "the shipped routing no longer embeds locally"
    block = ('\n[provider.openai-compatible]\n'
             f'url = "{openai_url}"\n'
             'model = "example-embed"\n'
             'api_key = { env = "KB_EMBED_API_KEY" }\n'
             'dimensions = 1024\n')
    path = tmp_path / "remote-only-inference.toml"
    path.write_text(shipped.replace(was, '[task.embed]\nprovider = "openai-compatible"') + block,
                    encoding="utf-8")
    return str(path)


def _absent(tmp_path) -> dict:
    return {"KB_INFERENCE_ROUTING": str(tmp_path / "absent.toml")}


def test_local_is_in_use_exactly_when_a_task_routes_to_it(tmp_path):
    in_use = inference_probe.local_inference_in_use
    assert in_use({"KB_INFERENCE_ROUTING": _shipped(tmp_path)}) is True
    remote = remote_only(tmp_path, "https://example.com/v1")
    assert in_use({"KB_INFERENCE_ROUTING": remote}) is False
    # A routing file that cannot be read: unsure means keep watching the local server.
    assert in_use(_absent(tmp_path)) is True


def test_the_remote_embedder_is_named_only_when_embed_routes_to_it(tmp_path):
    named = inference_probe.remote_embedder
    assert named({"KB_INFERENCE_ROUTING": _shipped(tmp_path)}) is None
    openai_url = "https://example.com/v1"
    config = named({"KB_INFERENCE_ROUTING": remote_only(tmp_path, openai_url)})
    assert config is not None
    assert config.provider == "openai-compatible"
    assert config.url == openai_url
    assert named(_absent(tmp_path)) is None


def test_the_routing_view_is_the_environment_itself_when_no_config_is_named(tmp_path):
    env = {"KB_INFERENCE_ROUTING": _shipped(tmp_path)}
    assert inference_probe.routing_view(env) is env


def test_the_routing_view_follows_the_routing_file_a_config_names(tmp_path):
    routing = remote_only(tmp_path, "https://example.com/v1")
    config = tmp_path / "kb.toml"
    config.write_text('[database]\nurl = { env = "HOST_DATABASE_URL" }\n'
                      f'[files]\ninference = "{routing}"\n', encoding="utf-8")
    env = {"KB_CONFIG": str(config), "KB_INFERENCE_ROUTING": _shipped(tmp_path)}
    view = inference_probe.routing_view(env)
    assert view["KB_INFERENCE_ROUTING"] == routing
    assert inference_probe.local_inference_in_use(view) is False
    # The caller's own mapping is never written.
    assert env["KB_INFERENCE_ROUTING"] == _shipped(tmp_path)


def test_probe_local_tells_a_healthy_server_from_a_sick_or_absent_one():
    with _Server({"/health": 200}) as server:
        env = {"KB_INFERENCE_URL": server.url}
        assert inference_probe.probe_local(env) is None
        server.statuses["/health"] = 503
        sick = inference_probe.probe_local(env)
        assert sick is not None and "503" in sick
        assert sick.startswith(f"{server.url}/health ")
        assert [r["path"] for r in server.requests] == ["/health", "/health"]
    port = _closed_port()
    absent = inference_probe.probe_local({"KB_INFERENCE_URL": f"http://127.0.0.1:{port}"})
    assert absent is not None and f"http://127.0.0.1:{port}" in absent
    assert "unreachable" in absent


def test_probe_local_sends_the_inference_token_and_never_returns_it():
    with _Server({"/health": 503}) as server:
        line = inference_probe.probe_local({"KB_INFERENCE_URL": server.url,
                                            "KB_INFERENCE_TOKEN": KEY})
        assert server.requests[0]["headers"]["Authorization"] == f"Bearer {KEY}"
        assert KEY not in line


def test_probe_remote_counts_any_answer_but_a_refused_key_as_reachable(tmp_path):
    with _Server({"/v1/models": 200}) as server:
        env = {"KB_INFERENCE_ROUTING": remote_only(tmp_path, server.url + "/v1"),
               "KB_EMBED_API_KEY": KEY}
        config = inference_probe.remote_embedder(env)
        assert inference_probe.probe_remote(config, env) is None
        (request,) = server.requests
        assert request["method"] == "GET"
        assert request["path"] == "/v1/models"
        assert request["headers"]["Authorization"] == f"Bearer {KEY}"

        # No such route is still an answer: the address is reachable and the key was not
        # refused, which is all this asks.
        server.statuses["/v1/models"] = 404
        assert inference_probe.probe_remote(config, env) is None

        for status in (401, 403):
            server.statuses["/v1/models"] = status
            refused = inference_probe.probe_remote(config, env)
            assert refused is not None and str(status) in refused
            assert refused.startswith(f"{server.url}/v1/models ")
            assert KEY not in refused
    # The block has ended, so nothing listens at the configured address any more.
    gone = inference_probe.probe_remote(config, env, timeout=2.0)
    assert gone is not None and "unreachable" in gone
    assert KEY not in gone


def test_probe_remote_sends_no_key_header_when_the_variable_is_not_set(tmp_path):
    with _Server({"/v1/models": 200}) as server:
        env = {"KB_INFERENCE_ROUTING": remote_only(tmp_path, server.url + "/v1")}
        config = inference_probe.remote_embedder(env)
        assert inference_probe.probe_remote(config, env) is None
        assert "Authorization" not in server.requests[0]["headers"]


def test_probe_remote_does_not_follow_a_redirect(tmp_path):
    with _Server({"/v1/models": 200}) as elsewhere:
        with _Server({"/v1/models": 302}, location=elsewhere.url + "/v1/models") as server:
            env = {"KB_INFERENCE_ROUTING": remote_only(tmp_path, server.url + "/v1"),
                   "KB_EMBED_API_KEY": KEY}
            config = inference_probe.remote_embedder(env)
            # A redirect is an answer from the configured address, so it counts as
            # reachable; the key is for that address only and is not carried anywhere else.
            assert inference_probe.probe_remote(config, env) is None
            assert len(server.requests) == 1
        assert elsewhere.requests == []


def test_unreachable_providers_names_each_provider_with_its_tasks(tmp_path):
    with _Server({"/health": 200}) as local, _Server({"/v1/models": 200}) as remote:
        env = {"KB_INFERENCE_ROUTING": remote_routing(tmp_path, remote.url + "/v1"),
               "KB_INFERENCE_URL": local.url, "KB_EMBED_API_KEY": KEY}
        assert inference_probe.unreachable_providers(env) == []
    # Both blocks have ended: the same two addresses now have nothing behind them.
    found = inference_probe.unreachable_providers(env, timeout=2.0)
    assert [entry.provider for entry in found] == ["local", "openai-compatible"]
    by_provider = {entry.provider: entry for entry in found}
    assert by_provider["local"].tasks == tuple(
        sorted(name for name, spec in TASKS.items() if spec.kind != EMBED))
    assert by_provider["openai-compatible"].tasks == ("embed",)
    assert by_provider["local"].target == f"{local.url}/health"
    assert by_provider["openai-compatible"].target == f"{remote.url}/v1/models"
    for entry in found:
        assert "@" not in entry.target and "?" not in entry.target
        assert entry.detail.startswith("unreachable")
        assert entry.target not in entry.detail
        assert KEY not in entry.detail


def test_unreachable_providers_asks_only_the_providers_a_task_routes_to(tmp_path):
    with _Server({"/health": 200}) as local, _Server({"/v1/models": 401}) as remote:
        # The shipped routing embeds locally and routes nothing to a remote endpoint.
        env = {"KB_INFERENCE_ROUTING": _shipped(tmp_path), "KB_INFERENCE_URL": local.url}
        assert inference_probe.unreachable_providers(env) == []
        assert [r["path"] for r in local.requests] == ["/health"]

        # With embed moved to the remote endpoint, the local server is not asked at all.
        local.requests.clear()
        env = {"KB_INFERENCE_ROUTING": remote_only(tmp_path, remote.url + "/v1"),
               "KB_INFERENCE_URL": local.url, "KB_EMBED_API_KEY": KEY}
        (entry,) = inference_probe.unreachable_providers(env)
        assert entry.provider == "openai-compatible"
        assert entry.detail == "refused the key (HTTP 401)"
        assert local.requests == []


# ---- completion tasks on the OpenAI-compatible endpoint --------------------------------

_COMPLETION_TASKS = tuple(sorted(name for name, spec in TASKS.items() if spec.kind != EMBED))


def _completions_remote(tmp_path, url: str, *, embed: str = "local") -> str:
    """A routing that sends every completion task to the endpoint at `url`, its key read
    from `KB_LLM_API_KEY`, and `embed` to the local server or to the same endpoint."""
    path = tmp_path / f"completions-remote-{embed}.toml"
    path.write_text(render_routing(
        completion="openai-compatible", embed=embed, url=url, api_key_env="KB_LLM_API_KEY",
        completion_model="example-chat",
        embed_model="example-embed" if embed == "openai-compatible" else None),
        encoding="utf-8")
    return str(path)


def test_an_endpoint_that_only_completes_is_asked_at_its_own_block_and_named_for_its_tasks(
        tmp_path):
    """`embed` is local here, so the embedder's config describes the local server. The
    endpoint is asked at the address and with the key of its block all the same, with a
    GET that has no body, and is named for the completion tasks that route to it."""
    with _Server({"/health": 200}) as local, _Server({"/v1/models": 200}) as remote:
        env = {"KB_INFERENCE_ROUTING": _completions_remote(tmp_path, remote.url + "/v1"),
               "KB_INFERENCE_URL": local.url, "KB_LLM_API_KEY": KEY}
        assert inference_probe.remote_embedder(env) is None
        assert inference_probe.unreachable_providers(env) == []
        (request,) = remote.requests
        assert (request["method"], request["path"], request["length"]) == (
            "GET", "/v1/models", 0)
        assert request["headers"]["Authorization"] == f"Bearer {KEY}"
        assert [r["path"] for r in local.requests] == ["/health"]      # embed is local

        # A refused key is named without being repeated.
        remote.statuses["/v1/models"] = 401
        (entry,) = inference_probe.unreachable_providers(env)
        assert entry.provider == "openai-compatible"
        assert entry.tasks == _COMPLETION_TASKS and "embed" not in entry.tasks
        assert entry.target == f"{remote.url}/v1/models"
        assert entry.detail == "refused the key (HTTP 401)"
        assert KEY not in repr(entry)
    # Both servers are gone: each provider is named with the tasks that route to it.
    found = {entry.provider: entry for entry in
             inference_probe.unreachable_providers(env, timeout=2.0)}
    assert found["local"].tasks == ("embed",)
    assert found["openai-compatible"].tasks == _COMPLETION_TASKS
    assert found["openai-compatible"].detail.startswith("unreachable")
    assert KEY not in repr(found)


def test_one_endpoint_for_both_kinds_is_asked_once_and_named_for_every_task(tmp_path):
    with _Server({"/health": 200}) as local, _Server({"/v1/models": 403}) as remote:
        routing = _completions_remote(tmp_path, remote.url + "/v1", embed="openai-compatible")
        env = {"KB_INFERENCE_ROUTING": routing, "KB_INFERENCE_URL": local.url,
               "KB_LLM_API_KEY": KEY}
        (entry,) = inference_probe.unreachable_providers(env)
        assert entry.tasks == tuple(sorted(TASKS))
        assert len(remote.requests) == 1 and local.requests == []


def test_with_no_llm_pass_the_completion_tasks_are_not_in_use_and_their_provider_is_not_asked(
        tmp_path):
    """An install that runs no LLM pass still routes its completion tasks, because a
    routing file names every task. `completions=False` leaves them out: an endpoint only
    they route to gets no request and is not named, even when its key would be refused or
    nothing listens there."""
    with _Server({"/health": 200}) as local, _Server({"/v1/models": 401}) as remote:
        routing = _completions_remote(tmp_path, remote.url + "/v1")
        env = {"KB_INFERENCE_ROUTING": routing, "KB_INFERENCE_URL": local.url}
        assert inference_probe.unreachable_providers(env, completions=False) == []
        assert remote.requests == []
        assert [r["path"] for r in local.requests] == ["/health"]      # embed is in use

        # Said the other way round: with the passes on, the same file is asked and named.
        (entry,) = inference_probe.unreachable_providers(env)
        assert entry.provider == "openai-compatible" and len(remote.requests) == 1

        # An endpoint that also embeds is asked, and named for the embedder alone.
        remote.requests.clear()
        both = _completions_remote(tmp_path, remote.url + "/v1", embed="openai-compatible")
        (entry,) = inference_probe.unreachable_providers(
            {**env, "KB_INFERENCE_ROUTING": both}, completions=False)
        assert entry.tasks == ("embed",) and len(remote.requests) == 1
    gone = inference_probe.unreachable_providers(env, timeout=2.0, completions=False)
    assert [entry.provider for entry in gone] == ["local"]
    assert gone[0].tasks == ("embed",)


def test_with_no_llm_pass_a_local_server_that_only_completes_is_not_asked(tmp_path):
    """The same rule for the local server: with `embed` on the remote endpoint and every
    completion task local, nothing in use routes to the local server."""
    with _Server({"/health": 503}) as local, _Server({"/v1/models": 200}) as remote:
        path = tmp_path / "local-completions.toml"
        path.write_text(
            f'[provider.openai-compatible]\nurl = "{remote.url}/v1"\n'
            'model = "example-embed"\ndimensions = 1024\n'
            + "".join(f'[task.{name}]\nprovider = '
                      f'"{"openai-compatible" if spec.kind == EMBED else "local"}"\n'
                      for name, spec in TASKS.items()), encoding="utf-8")
        env = {"KB_INFERENCE_ROUTING": str(path), "KB_INFERENCE_URL": local.url}
        assert inference_probe.unreachable_providers(env, completions=False) == []
        assert local.requests == [] and len(remote.requests) == 1
        (entry,) = inference_probe.unreachable_providers(env)
        assert entry.provider == "local" and entry.tasks == _COMPLETION_TASKS


def test_with_embedding_off_embed_is_not_in_use_and_its_provider_is_not_asked(tmp_path):
    """An install with embedding off has no embedder, but its routing still names `embed`,
    because a routing file names every task. `embedding=False` leaves it out: the local
    server the shipped routing sends `embed` to gets no request and no line, whether it
    is there or not, and so does a remote embedder."""
    closed = f"http://127.0.0.1:{_closed_port()}"
    env = {"KB_INFERENCE_ROUTING": _shipped(tmp_path), "KB_INFERENCE_URL": closed}
    # The shipped routing: completions on claude-cli (never asked), embed on local.
    assert inference_probe.unreachable_providers(env, timeout=2.0, embedding=False) == []
    (entry,) = inference_probe.unreachable_providers(env, timeout=2.0)
    assert entry.provider == "local" and entry.tasks == ("embed",)

    with _Server({"/health": 200}) as local, _Server({"/v1/models": 401}) as remote:
        env = {"KB_INFERENCE_URL": local.url, "KB_EMBED_API_KEY": KEY}
        for routing in (_shipped(tmp_path), remote_only(tmp_path, remote.url + "/v1")):
            env["KB_INFERENCE_ROUTING"] = routing
            assert inference_probe.unreachable_providers(env, embedding=False) == []
        assert local.requests == [] and remote.requests == []

        # An endpoint that completes and embeds is asked for its completion tasks alone.
        both = _completions_remote(tmp_path, remote.url + "/v1", embed="openai-compatible")
        (entry,) = inference_probe.unreachable_providers(
            {**env, "KB_INFERENCE_ROUTING": both}, embedding=False)
        assert entry.provider == "openai-compatible" and entry.tasks == _COMPLETION_TASKS
        assert local.requests == [] and len(remote.requests) == 1

        # No pass and no embedder: nothing is in use, and nobody is asked.
        remote.requests.clear()
        assert inference_probe.unreachable_providers(
            {**env, "KB_INFERENCE_ROUTING": both}, completions=False, embedding=False) == []
        assert remote.requests == []


def test_unreachable_providers_refuses_a_routing_file_that_cannot_be_read(tmp_path):
    with pytest.raises(RoutingError):
        inference_probe.unreachable_providers(_absent(tmp_path))


def test_a_displayed_address_never_holds_a_credential():
    # Nothing checks KB_INFERENCE_URL, so a query typed into it must not be repeated. The
    # request goes to a closed loopback port; only what is shown of the address is read.
    port = _closed_port()
    env = {"KB_INFERENCE_URL": f"http://127.0.0.1:{port}/base?token={KEY}"}
    line = inference_probe.probe_local(env, timeout=2.0)
    assert line is not None and line.startswith(f"http://127.0.0.1:{port}/base/health ")
    assert KEY not in line
    # User-info is dropped the same way (read from the address alone, with no request: a
    # host name with user-info in front of it is not one to look up from a test).
    shown = inference_probe._printable(f"https://someone:{KEY}@example.com:8443/v1?k={KEY}#f")
    assert shown == "https://example.com:8443/v1"


def test_a_probe_sends_no_text(tmp_path):
    with _Server({"/health": 200}) as local, _Server({"/v1/models": 200}) as remote:
        env = {"KB_INFERENCE_ROUTING": remote_routing(tmp_path, remote.url + "/v1"),
               "KB_INFERENCE_URL": local.url, "KB_EMBED_API_KEY": KEY}
        assert inference_probe.unreachable_providers(env) == []
        asked = local.requests + remote.requests
        assert len(asked) == 2
        for request in asked:
            assert request["method"] == "GET"
            assert request["length"] == 0


# ---- the one real embed `kb serve` sends before it starts anything --------------------

def _remote(tmp_path, url: str) -> "tuple[dict, object]":
    from kb_core.inference_routing import load_embedder_config
    env = {"KB_INFERENCE_ROUTING": remote_routing(tmp_path, url), "KB_EMBED_API_KEY": KEY}
    return env, load_embedder_config(env)


def test_probe_remote_embed_passes_an_endpoint_that_embeds_one_text_at_the_stored_width(
        tmp_path):
    from tests.fake_embeddings import fake_embeddings

    with fake_embeddings() as fake:
        env, config = _remote(tmp_path, fake.openai_url)
        assert inference_probe.probe_remote_embed(config, env) is None
        (request,) = fake.requests
        assert request["path"] == "/v1/embeddings"
        assert request["headers"]["Authorization"] == f"Bearer {KEY}"
        assert len(request["body"]["input"]) == 1
        assert request["body"]["model"] == "example-embed"


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_probe_remote_embed_refuses_an_endpoint_that_rejects_the_embed(tmp_path, status):
    """One line naming the endpoint and the status, and nothing the endpoint said: its
    reply may repeat the key or the text it was sent."""
    from tests.fake_embeddings import fake_embeddings

    with fake_embeddings(status=status, echo_auth=True) as fake:
        env, config = _remote(tmp_path, fake.openai_url)
        line = inference_probe.probe_remote_embed(config, env)
        assert line is not None and "\n" not in line
        assert line.startswith(f"{fake.openai_url}/embeddings ")
        assert f"HTTP {status}" in line
        sent = fake.requests[0]["body"]["input"][0]
        assert KEY not in line and sent not in line
        assert "fake endpoint" not in line


def test_probe_remote_embed_refuses_a_vector_of_another_width(tmp_path):
    from tests.fake_embeddings import fake_embeddings

    with fake_embeddings(dimensions=768) as fake:
        env, config = _remote(tmp_path, fake.openai_url)
        line = inference_probe.probe_remote_embed(config, env)
        assert line is not None and line.startswith(f"{fake.openai_url}/embeddings ")
        assert "768" in line and "1024" in line and KEY not in line


@pytest.mark.parametrize("status", [429, 500, 503])
def test_probe_remote_embed_leaves_a_passing_failure_alone(tmp_path, status):
    """An overloaded or failing endpoint may answer in a minute: not a refusal."""
    from tests.fake_embeddings import fake_embeddings

    with fake_embeddings(status=status) as fake:
        env, config = _remote(tmp_path, fake.openai_url)
        assert inference_probe.probe_remote_embed(config, env) is None


def test_probe_remote_embed_leaves_an_absent_or_slow_endpoint_to_the_warning(tmp_path):
    """Nothing answering is today's warning, said by the reachability probe; and a slow
    endpoint is given up on at the probe's own limit, not the client's minute."""
    import time

    from tests.fake_embeddings import fake_embeddings

    env, config = _remote(tmp_path, f"http://127.0.0.1:{_closed_port()}/v1")
    assert inference_probe.probe_remote_embed(config, env, timeout=2.0) is None
    with fake_embeddings(delay=3.0) as fake:
        env, config = _remote(tmp_path, fake.openai_url)
        started = time.monotonic()
        assert inference_probe.probe_remote_embed(config, env, timeout=0.5) is None
        assert time.monotonic() - started < 2.5


def test_embed_probe_tells_a_verified_width_from_no_answer(tmp_path):
    """`probe_remote_embed` answers None both for a vector of the right width and for an
    endpoint that gave none. A caller that is about to say "the model's width was
    verified" needs them apart: `embed_probe` gives the refusal and whether a vector of
    the stored width came back, from the same one request."""
    from tests.fake_embeddings import fake_embeddings

    with fake_embeddings() as fake:
        env, config = _remote(tmp_path, fake.openai_url)
        assert inference_probe.embed_probe(config, env) == inference_probe.EmbedProbe(None, True)
        assert len(fake.requests) == 1
    # The port is closed now: nothing is refused, and nothing was verified.
    assert inference_probe.embed_probe(config, env, timeout=2.0) == (
        inference_probe.EmbedProbe(None, False))
    with fake_embeddings(status=503) as fake:
        env, config = _remote(tmp_path, fake.openai_url)
        assert inference_probe.embed_probe(config, env) == inference_probe.EmbedProbe(None, False)
    for settings in ({"status": 401}, {"dimensions": 768}):
        with fake_embeddings(**settings) as fake:
            env, config = _remote(tmp_path, fake.openai_url)
            result = inference_probe.embed_probe(config, env)
            assert result.verified is False
            assert result.refusal == inference_probe.probe_remote_embed(config, env)
            assert result.refusal is not None and KEY not in result.refusal
            # The status of a rejection is there to be read, apart from the line about it.
            assert result.status == settings.get("status")


def test_embed_probe_says_what_went_wrong_when_no_vector_came_back(tmp_path):
    """`failure` is the line for a caller that reports the embedder's state and does not
    only refuse a start: every way of getting no vector has one, `status` is there when
    something answered, and neither holds the key or the reply."""
    from tests.fake_embeddings import fake_embeddings

    with fake_embeddings() as fake:
        env, config = _remote(tmp_path, fake.openai_url)
        good = inference_probe.embed_probe(config, env)
        assert (good.verified, good.failure, good.status, good.model) == (
            True, None, None, config.model)
        assert good.target == f"{fake.openai_url}/embeddings"
    # The port is closed now.
    closed = inference_probe.embed_probe(config, env, timeout=2.0)
    assert (closed.answered, closed.status) == (False, None)
    assert closed.failure == f"nothing answers at {fake.openai_url}/embeddings"
    for settings, status, says in (
            ({"status": 404}, 404, "rejected a one-text embed (HTTP 404)"),
            ({"status": 503, "echo_auth": True}, 503, "gave no vector (HTTP 503)"),
            ({"dimensions": 768}, None, "a vector of 768 values"),
            ({"raw_body": b"<html>"}, None, "is not one vector"),
            ({"delay": 1.0}, None, "no answer within 0.4 seconds")):
        with fake_embeddings(**settings) as fake:
            env, config = _remote(tmp_path, fake.openai_url)
            found = inference_probe.embed_probe(config, env, timeout=0.4)
            assert (found.answered, found.verified, found.status) == (True, False, status)
            assert found.failure.startswith(f"{fake.openai_url}/embeddings ")
            assert says in found.failure and KEY not in found.failure


def test_embed_probe_asks_the_local_server_and_learns_its_model(tmp_path):
    """The local embedder's model is known only from a reply, which is what its identity
    needs. A password in KB_INFERENCE_URL, and the token, are in no line."""
    from kb_core.inference_routing import load_embedder_config
    from tests.fake_embeddings import fake_embeddings

    routing = {"KB_INFERENCE_ROUTING": _shipped(tmp_path), "KB_INFERENCE_TOKEN": KEY}
    config = load_embedder_config(routing)
    with fake_embeddings(model="example-local") as fake:
        env = {**routing, "KB_INFERENCE_URL": fake.url}
        good = inference_probe.embed_probe(config, env)
        assert (good.verified, good.model, good.target) == (
            True, "example-local", f"{fake.url}/embed")
        assert config.identity(good.model).model == "example-local"
        assert config.identity(None) is None
    closed = inference_probe.embed_probe(config, env, timeout=2.0)
    assert closed.failure == f"nothing answers at {fake.url}/embed" and not closed.answered
    for settings, status in (({"status": 503}, 503), ({"status": 401}, 401),
                             ({"drop_last": True}, None)):
        with fake_embeddings(**settings) as fake:
            env["KB_INFERENCE_URL"] = fake.url
            found = inference_probe.embed_probe(config, env)
            assert (found.answered, found.verified, found.status) == (True, False, status)
            assert KEY not in found.failure
    env["KB_INFERENCE_URL"] = f"http://someone:{KEY}@127.0.0.1:{_closed_port()}"
    assert KEY not in inference_probe.embed_probe(config, env, timeout=2.0).failure


@pytest.mark.parametrize("url", ["myhost", "myhost:8001", "http://[::1", "http://", "ftp://h",
                                 "http://host:port"])
def test_an_address_nothing_can_be_sent_to_is_a_failure_that_does_not_repeat_it(tmp_path, url):
    from kb_core.inference_routing import load_embedder_config

    routing = {"KB_INFERENCE_ROUTING": _shipped(tmp_path), "KB_INFERENCE_URL": url}
    found = inference_probe.embed_probe(load_embedder_config(routing), routing)
    assert (found.refusal, found.verified, found.answered) == (None, False, False)
    assert found.failure == ("KB_INFERENCE_URL is not an http:// or https:// address with a "
                             "host")


@pytest.mark.parametrize("body", [b"[1,2]", b'"x"', b"\xff\xfe", b"null", b'{"embeddings": 1}'])
def test_a_program_that_answers_something_else_is_a_failure(tmp_path, body):
    from kb_core.inference_routing import load_embedder_config
    from tests.fake_embeddings import fake_embeddings

    routing = {"KB_INFERENCE_ROUTING": _shipped(tmp_path)}
    with fake_embeddings(raw_body=body) as fake:
        routing["KB_INFERENCE_URL"] = fake.url
        found = inference_probe.embed_probe(load_embedder_config(routing), routing)
    assert (found.refusal, found.verified, found.answered) == (None, False, True)
    assert found.failure.startswith(f"{fake.url}/embed gave no vector (")
    assert "is not one vector" in found.failure


def test_an_endpoint_that_sends_a_little_for_ever_is_given_up_on(tmp_path):
    """The client's own limit is on each read, and every read here gives a byte."""
    from kb_core.inference_routing import load_embedder_config

    release = threading.Event()

    class Dripping(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(200)
            self.end_headers()
            try:
                while not release.wait(0.05):
                    self.wfile.write(b" ")
                    self.wfile.flush()
            except OSError:
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Dripping)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        env = {"KB_INFERENCE_ROUTING": _shipped(tmp_path),
               "KB_INFERENCE_URL": f"http://127.0.0.1:{server.server_address[1]}"}
        started = time.monotonic()
        found = inference_probe.embed_probe(load_embedder_config(env), env, timeout=0.5)
        assert time.monotonic() - started < 5
    finally:
        release.set()
        server.shutdown()
        server.server_close()
    assert "gave no vector (no answer within 0.5 seconds)" in found.failure


# ---- the claude CLI as a provider ---------------------------------------------------------
#
# It has no address to try. What can be asked is whether the command is there and signed
# in, with the stub of tests/conftest.py handed over in the environment mapping; the
# `claude` on the suite's own PATH is the tripwire and is never reached.

def _claude_env(tmp_path, stub=None, **more) -> dict:
    """The shipped routing (ten completion tasks on claude-cli, embed on local), and a
    PATH of the test's own: the stub's directory when one is given, else nothing with a
    `claude` in it."""
    path = "/usr/bin:/bin" if stub is None else f"{stub.directory}:/usr/bin:/bin"
    return {"KB_INFERENCE_ROUTING": _shipped(tmp_path), "PATH": path, **more}


_COMPLETION_TASKS = tuple(sorted(name for name, spec in TASKS.items() if spec.kind != EMBED))


def test_a_signed_in_claude_cli_is_no_finding(tmp_path, stub_claude):
    assert inference_probe.claude_cli_unready(_claude_env(tmp_path, stub_claude)) is None
    assert [call["mode"] for call in stub_claude.calls()] == ["auth status"]


def test_a_missing_claude_cli_is_named_with_every_task_routed_to_it(tmp_path):
    found = inference_probe.claude_cli_unready(_claude_env(tmp_path))
    assert found == inference_probe.Unreachable(
        "claude-cli", "claude", _COMPLETION_TASKS, "claude was not found on PATH")
    assert found.serving is False
    assert len(found.tasks) == 10 and "embed" not in found.tasks


def test_a_signed_out_or_unreadable_claude_cli_is_named(tmp_path, stub_claude):
    stub_claude.signed_out()
    found = inference_probe.claude_cli_unready(_claude_env(tmp_path, stub_claude))
    assert (found.provider, found.target, found.detail) == (
        "claude-cli", str(stub_claude.path), "claude is signed out")
    assert found.tasks == _COMPLETION_TASKS and found.serving is False

    stub_claude.auth("not json", exit_status=0)
    found = inference_probe.claude_cli_unready(_claude_env(tmp_path, stub_claude))
    assert found.detail == "its sign-in could not be read" and found.serving is False

    stub_claude.auth('{"loggedIn": true}', sleep=30.0)
    found = inference_probe.claude_cli_unready(_claude_env(tmp_path, stub_claude), timeout=0.5)
    assert found.detail == "its sign-in could not be read" and found.serving is False


def test_a_sign_in_that_ends_within_the_week_is_named_with_its_date(tmp_path, stub_claude):
    from datetime import datetime, timedelta, timezone

    def ends_in(days: float) -> str:
        return (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()

    env = _claude_env(tmp_path, stub_claude)
    stub_claude.signed_in(loginExpiresAt=ends_in(5.02))
    found = inference_probe.claude_cli_unready(env)
    day = (datetime.now(timezone.utc) + timedelta(days=5.02)).date().isoformat()
    assert found.detail == f"its sign-in ends in 5.0 days ({day})"
    assert found.tasks == _COMPLETION_TASKS
    # The CLI is signed in and the tasks run: the finding is a notice, not a failure.
    assert found.serving is True

    # Far enough ahead, or no date at all (a token install): no finding.
    stub_claude.signed_in(loginExpiresAt=ends_in(30))
    assert inference_probe.claude_cli_unready(env) is None
    stub_claude.signed_in(method="oauth_token")
    assert inference_probe.claude_cli_unready(env) is None


@pytest.mark.parametrize("days", [0.25, -0.1], ids=["six-hours-ahead", "past"])
def test_an_end_within_a_day_is_named_as_what_the_cli_gives(tmp_path, stub_claude, days):
    """Closer than the guard believes (`SHORT_EXPIRY_DAYS`), or past, while the CLI says
    it is signed in. A sign-in in its last day must not start without a word, so it is a
    finding; and the date may not be the sign-in's end, so the detail says who gives it
    and does not count days. The CLI is signed in either way, so the finding says that
    the tasks run (`serving`): a caller that told the operator they fail would be wrong,
    and would be wrong for ever if the date turned out to be the access token's."""
    from datetime import datetime, timedelta, timezone

    end = datetime.now(timezone.utc) + timedelta(days=days)
    stub_claude.signed_in(loginExpiresAt=end.isoformat())
    found = inference_probe.claude_cli_unready(_claude_env(tmp_path, stub_claude))
    assert found.detail == ("claude gives an end of sign-in less than a day ahead, or "
                            f"past ({end.date().isoformat()})")
    assert (found.provider, found.tasks) == ("claude-cli", _COMPLETION_TASKS)
    assert found.serving is True


def test_the_claude_cli_is_not_run_when_nothing_routes_to_it(tmp_path, stub_claude):
    routing = tmp_path / "local.toml"
    routing.write_text("".join(f'[task.{name}]\nprovider = "local"\n' for name in TASKS),
                       encoding="utf-8")
    env = _claude_env(tmp_path, stub_claude, KB_INFERENCE_ROUTING=str(routing))
    assert inference_probe.claude_cli_unready(env) is None
    assert stub_claude.calls() == []


def test_only_the_tasks_routed_to_the_claude_cli_are_named_under_either_name(tmp_path):
    routing = tmp_path / "mixed.toml"
    routing.write_text("".join(
        f'[task.{name}]\nprovider = "'
        + {"doc_kind": "claude-p", "merge_judge": "claude-cli"}.get(name, "local") + '"\n'
        for name in TASKS), encoding="utf-8")
    found = inference_probe.claude_cli_unready(
        {"KB_INFERENCE_ROUTING": str(routing), "PATH": "/usr/bin:/bin"})
    assert found.tasks == ("doc_kind", "merge_judge")


def test_nothing_the_claude_cli_finding_holds_is_a_credential_or_an_address(
        tmp_path, stub_claude):
    from tests.conftest import FAKE_API_KEY, FAKE_CLAUDE_TOKEN, STUB_CLAUDE_EMAIL

    env = _claude_env(tmp_path, stub_claude, CLAUDE_CODE_OAUTH_TOKEN=FAKE_CLAUDE_TOKEN,
                      ANTHROPIC_API_KEY=FAKE_API_KEY)
    stub_claude.auth('{"loggedIn": false, "authMethod": "none", "email": "%s", '
                     '"note": "{env:CLAUDE_CODE_OAUTH_TOKEN}"}' % STUB_CLAUDE_EMAIL,
                     exit_status=1)
    found = inference_probe.claude_cli_unready(env)
    assert found.detail == "claude is signed out"
    assert not any(secret in repr(found)
                   for secret in (FAKE_CLAUDE_TOKEN, FAKE_API_KEY, STUB_CLAUDE_EMAIL))
    # The key never reached the command; the token did, as it does for a completion.
    assert stub_claude.calls() == [
        {"mode": "auth status", "token": "expected", "bare": False, "anthropic": []}]


def test_the_claude_cli_question_refuses_a_routing_file_that_cannot_be_read(tmp_path):
    with pytest.raises(RoutingError):
        inference_probe.claude_cli_unready(
            {"KB_INFERENCE_ROUTING": str(tmp_path / "absent.toml"), "PATH": "/usr/bin:/bin"})
