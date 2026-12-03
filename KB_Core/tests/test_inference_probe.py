"""The reachability probe: which providers the routing needs, and whether each answers.

Every server here is a loopback one this file starts on a port the system chose, and a
"closed port" is one this file bound and released, so nothing the tests did not start is
ever asked. The probe is held to three things: it follows the routing (a provider no task
routes to is never asked), it sends no text (a GET with no body), and nothing it returns
holds a credential.
"""
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from kb_core import inference_probe
from kb_core.inference_routing import EMBED, TASKS, RoutingError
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
