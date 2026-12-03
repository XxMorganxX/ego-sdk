"""/healthz reports DB + inference readiness (200 when both up, 503 otherwise).

Part of the observability work: before this, the dashboard API had no health probe at
all — a broken backend looked identical to a healthy one to any external monitor.
"""
from fastapi.testclient import TestClient

from dashboard.api.app import create_app


def test_healthz_reports_db_ok(kb):
    client = TestClient(create_app(kb))
    r = client.get("/healthz")
    body = r.json()
    # The test DB is reachable via the kb fixture, so the DB check must pass.
    assert body["db"] == "ok"
    assert "inference" in body
    # Inference may or may not be running in the test env, so accept either overall verdict;
    # the point is the probe runs both checks and returns a structured breakdown.
    assert r.status_code in (200, 503)
    assert (r.status_code == 200) == (body["db"] == "ok" and body["inference"] == "ok")


def test_healthz_failures_are_generic_and_never_echo_the_exception(kb, monkeypatch):
    """Unauthenticated probe: a raw exception can carry a DSN, a host or a file path."""
    import urllib.request

    def db_down():
        raise RuntimeError("connection to postgresql://u:SECRET@db-host:5433/kb failed")

    def inference_down(*a, **kw):
        raise OSError("SECRET-inference-host refused")
    monkeypatch.setattr(kb, "healthcheck", db_down)
    monkeypatch.setattr(urllib.request, "urlopen", inference_down)
    r = TestClient(create_app(kb)).get("/healthz")
    assert r.status_code == 503
    assert r.json() == {"db": "error", "inference": "unreachable"}
    assert "SECRET" not in r.text


def test_healthz_skips_the_inference_check_when_nothing_routes_to_the_local_server(
        kb, monkeypatch, tmp_path):
    """An install that routes no task to the local server is ready without one. The remote
    embedder it routes to instead is never asked from here: this route is unauthenticated,
    and every poll would spend a keyed request on the provider."""
    import urllib.request

    import pytest

    from tests.fake_embeddings import fake_embeddings
    from tests.test_inference_probe import _Server, remote_only
    with _Server({"/v1/models": 200}) as remote:
        with fake_embeddings() as gone:
            closed = gone.url
        # Set before the app is created, as a real process has them from its start.
        monkeypatch.setenv("KB_INFERENCE_ROUTING", remote_only(tmp_path, remote.url + "/v1"))
        monkeypatch.setenv("KB_INFERENCE_URL", closed)
        monkeypatch.setenv("KB_EMBED_API_KEY", "not-a-real-key")
        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: pytest.fail(
            "asked the local inference server although nothing routes to it"))
        r = TestClient(create_app(kb)).get("/healthz")
        assert r.status_code == 200
        assert r.json() == {"db": "ok", "inference": "unused"}
        assert remote.requests == []


def test_healthz_still_requires_the_local_server_when_the_routing_cannot_be_read(
        kb, monkeypatch, tmp_path):
    import urllib.request

    asked = []

    def down(request, *a, **kw):
        asked.append(request.full_url)
        raise OSError("nothing listens here")
    monkeypatch.setenv("KB_INFERENCE_ROUTING", str(tmp_path / "absent.toml"))
    monkeypatch.setenv("KB_INFERENCE_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(urllib.request, "urlopen", down)
    r = TestClient(create_app(kb)).get("/healthz")
    assert r.status_code == 503
    assert r.json() == {"db": "ok", "inference": "unreachable"}
    assert asked == ["http://127.0.0.1:1/health"]


def test_dashboard_serves_no_api_docs_or_schema(kb):
    client = TestClient(create_app(kb))
    for path in ("/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"):
        assert client.get(path).status_code == 404, path
