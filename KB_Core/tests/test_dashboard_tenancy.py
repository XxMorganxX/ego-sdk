import os
import threading
import time
from types import SimpleNamespace

import jwt
import psycopg
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from dashboard.api.app import _dashboard_verifier, create_app
from kb_core.cf_access import AuthRejected
from kb_core.domain import NodeRecord
from kb_core.tenancy import TenantPools
from kb_core.tenants import Registry, Tenant
from tests.conftest import TEST_DATABASE_URL, tenant_login

URL_B = os.environ.get("KB_TEST_DATABASE_URL_B", TEST_DATABASE_URL + "2")


class _FakeVerifier:
    """token == the email it stands for; anything else is rejected."""
    def verify(self, token):
        if not token or "@" not in token:
            raise AuthRejected(401, "nope")
        return token


class _BrokenVerifier:
    def verify(self, token):
        raise RuntimeError("verifier exploded")


def _registry() -> Registry:
    db_a, db_b = TEST_DATABASE_URL.rsplit("/", 1)[1], URL_B.rsplit("/", 1)[1]
    owner = Tenant("owner", frozenset({"m@example.com"}), database=db_a)
    b = Tenant("b", frozenset({"b@example.com"}), database=db_b, agent_secret="b" * 64, **tenant_login())
    return Registry(owner, {"b": b}, env={"KB_DATABASE_URL": TEST_DATABASE_URL})


@pytest.fixture
def two(kb):
    try:
        psycopg.connect(URL_B, connect_timeout=3).close()
    except Exception:
        pytest.skip("KB_TEST_DATABASE_URL_B unreachable")
    pools = TenantPools(_registry(), max_size=2, env={"KB_DATABASE_URL": TEST_DATABASE_URL})
    b = pools.get_by_slug("b")
    with b.pool.connection() as c:
        c.execute("TRUNCATE nodes CASCADE")
        c.execute("TRUNCATE mcp_tool_state")
    kb.upsert(NodeRecord(source="agent", external_id="o1", type="note", content="o",
                         slug="owner_note", title="OwnerNote"))
    b.kb.upsert(NodeRecord(source="agent", external_id="b1", type="note", content="b",
                           slug="b_note", title="BNote"))
    client = TestClient(create_app(pools, registry=pools.registry, verifier=_FakeVerifier(),
                                   db_viewer_password="pw"))
    yield client, pools, kb, b.kb
    pools.close()


def H(email):
    return {"Cf-Access-Jwt-Assertion": email}


def test_single_kb_mode_is_unchanged(kb):
    client = TestClient(create_app(kb))
    assert client.get("/api/tree").status_code == 200
    assert client.get("/api/me").json() == {"email": "owner", "tenant": "owner", "is_owner": True}


def test_missing_or_bad_token_is_401_and_unknown_email_is_403(two):
    client, *_ = two
    assert client.get("/api/tree").status_code == 401
    assert client.get("/api/tree", headers=H("garbage")).status_code == 401
    assert client.get("/api/tree", headers=H("stranger@example.com")).status_code == 403
    assert client.get("/healthz").status_code in (200, 503)        # never gated


def test_a_raising_verifier_fails_closed_with_500(kb):
    pools = TenantPools(_registry(), max_size=2, env={"KB_DATABASE_URL": TEST_DATABASE_URL})
    try:
        client = TestClient(create_app(pools, verifier=_BrokenVerifier()))
        r = client.get("/api/tree", headers=H("m@example.com"))
        assert r.status_code == 500
        assert r.json() == {"detail": "auth check failed"}
    finally:
        pools.close()


def test_each_identity_sees_only_its_own_tree(two):
    client, *_ = two
    owner_paths = {r["path"] for r in client.get("/api/tree", headers=H("m@example.com")).json()}
    b_paths = {r["path"] for r in client.get("/api/tree", headers=H("b@example.com")).json()}
    assert "owner_note" in owner_paths and "b_note" not in owner_paths
    assert "b_note" in b_paths and "owner_note" not in b_paths


def test_writes_land_in_the_identitys_database(two):
    client, pools, owner_kb, b_kb = two
    # body per dashboard/api/schemas.py: CreateIn
    r = client.post("/api/node", json={"content": "hello", "title": "FromB", "parent_path": ""},
                    headers=H("b@example.com"))
    assert r.status_code in (200, 201), r.text
    assert b_kb.get_by_path("FromB") is not None and owner_kb.get_by_path("FromB") is None


def test_cookie_fallback_works_for_the_websocket_upgrade_and_plain_requests(two):
    client, *_ = two
    assert client.get("/api/tree",
                      headers={"Cookie": "CF_Authorization=b@example.com"}).status_code == 200


def test_websocket_upgrade_is_gated_and_relays_the_identitys_database(two):
    client, _pools, _owner_kb, b_kb = two
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/ws") as ws:
            ws.receive_text()
    with client.websocket_connect(
            "/api/ws", headers={"Cookie": "CF_Authorization=b@example.com"}) as ws:
        # Writes land ONLY in b's database, so a notification arriving proves this
        # identity's hub LISTENs on b's database. Keep writing until the listener is up.
        stop = threading.Event()

        def _writer():
            i = 0
            while not stop.wait(0.2) and i < 50:
                b_kb.upsert(NodeRecord(source="agent", external_id=f"ws{i}", type="note",
                                       content=f"w{i}", slug=f"ws_{i}", title=f"Ws{i}"))
                i += 1

        t = threading.Thread(target=_writer, daemon=True)
        t.start()
        try:
            assert ws.receive_text()
        finally:
            stop.set()
            t.join(timeout=5)


def test_owner_only_routes_are_403_for_tenants(two, monkeypatch):
    import dashboard.api.app as appmod

    # The owner's request at the end reaches the sign-in check, which runs `claude auth
    # status`. A canned answer stands in for it: no test runs the `claude` on PATH.
    monkeypatch.setattr(appmod, "claude_auth_status",
                        lambda: {"level": "ok", "logged_in": True, "days_left": 20.0,
                                 "expires_at": "2026-09-07T19:32:44+00:00",
                                 "email": "m@example.com"})
    client, *_ = two
    pw = {**H("b@example.com"), "X-DB-Password": "pw"}
    for method, path, kwargs in [
        ("post", "/api/mcp/tools/add_memory", {"json": {"enabled": False}, "headers": pw}),
        ("get", "/api/auth/claude", {"headers": H("b@example.com")}),
        ("post", "/api/auth/claude/relogin", {"headers": pw}),
        ("post", "/api/db/auth", {"headers": pw}),
        ("get", "/api/db/tables", {"headers": pw}),
        ("get", "/api/db/table/public/nodes", {"headers": pw}),
        ("get", "/api/retrieval/evals", {"headers": H("b@example.com")}),
        ("post", "/api/concepts/curate/parse", {"json": {"text": "x"}, "headers": H("b@example.com")}),
        ("post", "/api/concepts/curate/apply", {"json": {"ops": []}, "headers": H("b@example.com")}),
        ("post", "/api/curation/pin", {"json": {"name": "x"}, "headers": H("b@example.com")}),
        ("post", "/api/curation/pin/preview", {"json": {"name": "x"}, "headers": H("b@example.com")}),
    ]:
        assert getattr(client, method)(path, **kwargs).status_code == 403, path
    assert client.get("/api/auth/claude", headers=H("m@example.com")).status_code == 200


def test_acting_identity_is_the_principal_email(two):
    client, _pools, owner_kb, _b_kb = two
    owner_kb.publish_tool_inventory([("add_memory", "write")])
    r = client.post("/api/mcp/tools/add_memory", json={"enabled": False},
                    headers={**H("m@example.com"), "X-DB-Password": "pw"})
    assert r.status_code == 200, r.text
    assert r.json()["updated_by"] == "m@example.com"


def test_me_and_agent_last_seen(two):
    client, *_ = two
    assert client.get("/api/me", headers=H("b@example.com")).json() == {
        "email": "b@example.com", "tenant": "b", "is_owner": False}
    assert client.get("/api/me", headers=H("m@example.com")).json()["is_owner"] is True
    body = client.get("/api/ingest/status", headers=H("b@example.com")).json()
    assert "agent_last_seen_at" in body


_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _signed(email: str) -> str:
    now = int(time.time())
    return jwt.encode({"email": email, "aud": "aud-dash", "iat": now, "exp": now + 600,
                       "iss": "https://t.cloudflareaccess.com"},
                      _KEY, algorithm="RS256")


def test_production_verifier_lets_an_unmapped_email_reach_the_403(two):
    _client, pools, *_ = two
    env = {"KB_DASHBOARD_AUTH": "cf-access", "KB_CF_ACCESS_TEAM_DOMAIN": "t.cloudflareaccess.com",
           "KB_CF_ACCESS_AUD_DASHBOARD": "aud-dash"}
    verifier = _dashboard_verifier(env, key_for_token=lambda tok: _KEY.public_key())
    client = TestClient(create_app(pools, registry=pools.registry, verifier=verifier))
    assert client.get("/api/me", headers=H(_signed("stranger@example.com"))).status_code == 403
    r = client.get("/api/me", headers=H(_signed("b@example.com")))
    assert r.status_code == 200 and r.json()["tenant"] == "b"
    assert _dashboard_verifier({}) is None                      # auth off unless asked for


def test_repeated_cookie_headers_are_joined(two):
    client, *_ = two
    r = client.get("/api/me", headers=[("cookie", "CF_Authorization=b@example.com"),
                                       ("cookie", "theme=dark")])
    assert r.status_code == 200 and r.json()["tenant"] == "b"


class _TeapotVerifier:
    def verify(self, token):
        raise AuthRejected(418, "teapot")


def test_an_unknown_rejection_status_fails_closed_as_401(kb):
    pools = TenantPools(_registry(), max_size=2, env={"KB_DATABASE_URL": TEST_DATABASE_URL})
    try:
        client = TestClient(create_app(pools, verifier=_TeapotVerifier()))
        r = client.get("/api/tree", headers=H("m@example.com"))
        assert r.status_code == 401 and r.json() == {"detail": "unauthorized"}
    finally:
        pools.close()


def test_aging_flip_is_stamped_with_the_principal(two):
    client, _pools, owner_kb, _b = two
    try:
        r = client.post("/api/aging", json={"enabled": False}, headers=H("m@example.com"))
        assert r.status_code == 200 and r.json()["updated_by"] == "m@example.com"
    finally:
        owner_kb.set_age_decay(True)


# ---- no verifier + tenants in the registry = refuse, never "everyone is the owner" ----

def _owner_only_registry(*, disabled_b: bool = False) -> Registry:
    db_a = TEST_DATABASE_URL.rsplit("/", 1)[1]
    owner = Tenant("owner", frozenset({"m@example.com"}), database=db_a)
    tenants = {}
    if disabled_b:
        tenants["b"] = Tenant("b", frozenset({"b@example.com"}), database="kb_t_b",
                              agent_secret="b" * 64, **tenant_login(), enabled=False)
    return Registry(owner, tenants, env={"KB_DATABASE_URL": TEST_DATABASE_URL})


def test_create_app_refuses_enabled_tenants_without_a_verifier():
    from dashboard.api.app import DashboardAuthRequired
    pools = TenantPools(_registry(), max_size=2, env={"KB_DATABASE_URL": TEST_DATABASE_URL})
    try:
        with pytest.raises(DashboardAuthRequired, match="KB_DASHBOARD_AUTH"):
            create_app(pools, verifier=None)
        create_app(pools, verifier=_FakeVerifier())              # with a verifier: fine
    finally:
        pools.close()
    for reg in (_owner_only_registry(), _owner_only_registry(disabled_b=True)):
        pools = TenantPools(reg, max_size=2, env={"KB_DATABASE_URL": TEST_DATABASE_URL})
        try:
            create_app(pools, verifier=None)                     # owner only: unchanged
        finally:
            pools.close()


def test_a_tenant_added_by_reload_without_a_verifier_is_refused_per_request(kb):
    reg = _owner_only_registry()
    pools = TenantPools(reg, max_size=2, env={"KB_DATABASE_URL": TEST_DATABASE_URL})
    try:
        client = TestClient(create_app(pools, verifier=None))
        assert client.get("/api/me").status_code == 200           # owner-only: served
        reg._tenants["b"] = _registry().by_slug("b")               # what a hot reload does
        r = client.get("/api/me")
        assert r.status_code == 503 and "owner" not in r.text
    finally:
        pools.close()


def test_main_refuses_to_start_with_tenants_and_no_dashboard_auth(monkeypatch, capsys):
    import dashboard.api.app as A
    for key in ("KB_DASHBOARD_AUTH", *_EXPOSURE_KEYS):     # the tenant check, not exposure
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(A, "load_registry", _registry)
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: pytest.fail("dashboard started"))
    with pytest.raises(SystemExit) as exc:
        A.main()
    assert exc.value.code == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "has enabled tenants" in err[0]


_EXPOSURE_KEYS = ("KB_DASHBOARD_ORIGINS", "KB_FRONTEND_ALLOWED_HOSTS", "KB_API_ALLOWED_HOSTS")


def _main_env(monkeypatch, auth=None, host="kb.example.com"):
    """main() under a controlled env: no DB, no server. Returns the list uvicorn.run
    appends to if the API would have started."""
    import dashboard.api.app as A
    for key in (*_EXPOSURE_KEYS, "KB_DASHBOARD_AUTH"):
        monkeypatch.delenv(key, raising=False)
    if host:
        monkeypatch.setenv("KB_FRONTEND_ALLOWED_HOSTS", host)
    if auth is not None:
        monkeypatch.setenv("KB_DASHBOARD_AUTH", auth)
    started = []
    monkeypatch.setattr(A, "load_registry", _owner_only_registry)
    monkeypatch.setattr(A, "TenantPools", lambda reg: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(A, "create_app", lambda *a, **k: "app")
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: started.append(a))
    return A, started


def test_main_refuses_a_public_hostname_without_dashboard_auth(monkeypatch, capsys):
    A, started = _main_env(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        A.main()
    assert exc.value.code == 1 and started == []
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("refusing to start the dashboard API:")
    assert "kb.example.com" in err[0] and "KB_DASHBOARD_AUTH=cf-access" in err[0]


def test_main_starts_locally_without_dashboard_auth(monkeypatch, capsys):
    A, started = _main_env(monkeypatch, host="127.0.0.1:8091")
    A.main()
    assert len(started) == 1 and capsys.readouterr().err == ""


def test_main_only_warns_when_auth_none_declares_another_gate(monkeypatch, capsys):
    A, started = _main_env(monkeypatch, auth="none")
    A.main()
    assert len(started) == 1
    err = capsys.readouterr().err
    assert err.startswith("WARNING:") and "kb.example.com" in err


@pytest.mark.parametrize("bad", ["cf_access", "cloudflare", "off"])
def test_main_refuses_an_unknown_dashboard_auth_mode(monkeypatch, capsys, bad):
    A, started = _main_env(monkeypatch, auth=bad, host=None)
    with pytest.raises(SystemExit) as exc:
        A.main()
    assert exc.value.code == 1 and started == []
    assert f"unknown KB_DASHBOARD_AUTH '{bad}'" in capsys.readouterr().err


def test_skills_routes_serve_only_the_identitys_registry(two):
    client, _pools, kb_a, kb_b = two
    with kb_b._pool.connection() as c:
        c.execute("TRUNCATE skills CASCADE")
        c.execute("TRUNCATE mcp_trace CASCADE")
    md = "---\nname: {n}\ndescription: Example.\n---\n\nBody\n"
    kb_a.upsert_skill("alpha-skill", None, {"SKILL.md": md.format(n="alpha-skill")}, "create")
    kb_b.upsert_skill("beta-skill", None, {"SKILL.md": md.format(n="beta-skill")}, "create")
    kb_a.log_trace(tool="get_skill", args={"name": "alpha-skill"}, latency_ms=1)
    owner, b = H("m@example.com"), H("b@example.com")
    assert [s["name"] for s in client.get("/api/skills", headers=owner).json()["skills"]] \
        == ["alpha-skill"]
    assert [s["name"] for s in client.get("/api/skills", headers=b).json()["skills"]] \
        == ["beta-skill"]
    assert client.get("/api/skills/alpha-skill", headers=b).status_code == 404
    assert client.get("/api/skills/alpha-skill/files/SKILL.md",
                      params={"revision": 1}, headers=b).status_code == 404
    assert client.get("/api/skills/alpha-skill/usage", headers=b).json()["loads"] == 0
    assert client.get("/api/skill-usage", headers=b).json()["per_skill"] == {}
    assert client.get("/api/skill-usage", headers=owner).json()["per_skill"] \
        ["alpha-skill"]["loads"] == 1


# ---- a broken owner kb.toml refuses owner requests and still serves the tenants --------

_OWNER_REFUSAL = "the owner's kb.toml does not load: database.colour: unknown key"


def test_owner_requests_are_refused_with_the_reason_and_tenants_are_served(two, monkeypatch):
    """The owner's engine is never opened (and its kb.toml never read); every owner request
    is the one-line reason, websockets included, and each tenant is served as before."""
    _client, pools, _owner_kb, _b_kb = two
    pools.close()
    import kb_core.tenancy as T
    monkeypatch.setattr(T, "open_owner_engine",
                        lambda *a, **k: pytest.fail("the owner's engine was opened"))
    client = TestClient(create_app(pools, registry=pools.registry, verifier=_FakeVerifier(),
                                   owner_refusal=_OWNER_REFUSAL))
    for path in ("/api/tree", "/api/me"):
        r = client.get(path, headers=H("m@example.com"))
        assert r.status_code == 503 and r.json() == {"detail": _OWNER_REFUSAL}
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/ws", headers=H("m@example.com")) as ws:
            ws.receive_text()
    paths = {row["path"] for row in client.get("/api/tree", headers=H("b@example.com")).json()}
    assert "b_note" in paths
    assert client.get("/api/me", headers=H("b@example.com")).json()["tenant"] == "b"
    assert client.get("/healthz").json()["db"] == "error"
    assert "owner" not in pools.opened()


def _broken_owner_main(monkeypatch, tmp_path, registry):
    """main() with an owner kb.toml no engine opens with, Access auth on, and `registry`
    as the tenant registry. Returns the module and the list create_app's keywords and
    uvicorn's start go into."""
    import dashboard.api.app as A
    for key in ("KB_TENANT", *_EXPOSURE_KEYS):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("KB_DASHBOARD_AUTH", "cf-access")
    path = tmp_path / "kb.toml"
    path.write_text("[database]\ncolour = 1\n")
    monkeypatch.setenv("KB_CONFIG", str(path))
    seen: list = []
    monkeypatch.setattr(A, "load_registry", registry)
    monkeypatch.setattr(A, "_dashboard_verifier", lambda env: _FakeVerifier())
    monkeypatch.setattr(A, "TenantPools", lambda reg: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(A, "create_app", lambda *a, **k: seen.append(k) or "app")
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: seen.append("started"))
    return A, seen


def test_main_serves_the_tenants_when_the_owner_kb_toml_does_not_load(monkeypatch, capsys,
                                                                      tmp_path):
    A, seen = _broken_owner_main(monkeypatch, tmp_path, _registry)
    A.main()
    assert seen[-1] == "started"
    assert seen[0]["owner_refusal"].startswith("the owner's kb.toml does not load: ")
    assert "database.colour" in seen[0]["owner_refusal"]
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "database.colour" in err[0] and "tenants" in err[0]


def test_a_start_refused_after_all_says_only_its_refusal(monkeypatch, capsys, tmp_path):
    """A broken owner kb.toml with an enabled tenant, and then the app cannot be built (no
    verifier where one is required): one line, the refusal. It does not first announce
    that the tenants are being served."""
    A, seen = _broken_owner_main(monkeypatch, tmp_path, _registry)

    def refuse(*a, **k):
        raise A.DashboardAuthRequired("no verifier is configured")

    monkeypatch.setattr(A, "create_app", refuse)
    with pytest.raises(SystemExit) as exc:
        A.main()
    assert exc.value.code == 1 and seen == []
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("refusing to start the dashboard API: ")
    assert "tenants only" not in err[0]


def test_main_still_refuses_to_start_on_a_broken_owner_kb_toml_with_no_enabled_tenant(
        monkeypatch, capsys, tmp_path):
    for registry in (_owner_only_registry, lambda: _owner_only_registry(disabled_b=True)):
        A, seen = _broken_owner_main(monkeypatch, tmp_path, registry)
        with pytest.raises(SystemExit) as exc:
            A.main()
        assert exc.value.code == 1 and seen == []
        err = capsys.readouterr().err.strip().splitlines()
        assert len(err) == 1 and err[0].startswith("refusing to start the dashboard API: ")
        assert "database.colour" in err[0]


def test_main_refuses_with_the_config_reason_when_the_registry_does_not_load_either(
        monkeypatch, capsys, tmp_path):
    from kb_core.tenants import RegistryError

    def broken():
        raise RegistryError("tenants.toml: not valid TOML")
    A, seen = _broken_owner_main(monkeypatch, tmp_path, broken)
    with pytest.raises(SystemExit) as exc:
        A.main()
    assert exc.value.code == 1 and seen == []
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("refusing to start the dashboard API: ")
    assert "database.colour" in err[0]


# ---- [database] migrate = "manual": the owner's schema is checked once, at start ---------

def _manual_owner_main(monkeypatch, tmp_path, owner_url, *, tenant=False, setting="manual",
                       url_variable=None):
    """main() with an owner kb.toml that says `[database] migrate = <setting>` (no key at
    all for ""), the owner's database at `owner_url`, and a registry with or without an
    enabled tenant. Returns the module and the list create_app's keywords and uvicorn's
    start go into.

    With `url_variable` the kb.toml reads the URL from that variable, which holds
    `owner_url`, the engine's own variable is not set, and the registry reads the
    process environment as the real one does."""
    import dashboard.api.app as A
    for key in ("KB_TENANT", *_EXPOSURE_KEYS):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("KB_DASHBOARD_AUTH", "cf-access")
    path = tmp_path / "kb.toml"
    line = f'migrate = "{setting}"\n' if setting else ""
    if url_variable is None:
        monkeypatch.setenv("KB_DATABASE_URL", owner_url)
        registry_env = {"KB_DATABASE_URL": owner_url}
    else:
        monkeypatch.delenv("KB_DATABASE_URL", raising=False)
        monkeypatch.setenv(url_variable, owner_url)
        # The address the registry builds without a URL is on this port of the local
        # machine: a fallback to it fails here instead of reaching a developer's server.
        monkeypatch.setenv("DB_HOST_PORT", "1")
        line = f'url = {{ env = "{url_variable}" }}\n{line}'
        registry_env = None
    path.write_text(f'[database]\nschema = "public"\n{line}')
    monkeypatch.setenv("KB_CONFIG", str(path))

    def registry():
        owner = Tenant("owner", frozenset({"m@example.com"}),
                       database=owner_url.rsplit("/", 1)[1])
        tenants = {}
        if tenant:
            tenants["b"] = Tenant("b", frozenset({"b@example.com"}), database="kb_t_b",
                                  agent_secret="b" * 64, **tenant_login())
        return Registry(owner, tenants, env=registry_env)

    seen: list = []
    monkeypatch.setattr(A, "load_registry", registry)
    monkeypatch.setattr(A, "_dashboard_verifier", lambda env: _FakeVerifier())
    monkeypatch.setattr(A, "TenantPools", lambda reg: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(A, "create_app", lambda *a, **k: seen.append(k) or "app")
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: seen.append("started"))
    return A, seen


def _stale_url(stale_db) -> str:
    from tests.schema_db import database_name
    return TEST_DATABASE_URL.rsplit("/", 1)[0] + "/" + database_name(stale_db.url)


def _applied(url: str) -> set:
    from kb_core.db import applied_versions, connect
    with connect(url) as conn:
        return applied_versions(conn, "public")


def test_main_under_manual_refuses_a_stale_owner_schema_and_applies_nothing(
        monkeypatch, capsys, tmp_path, stale_db):
    """No enabled tenant: one line that names the missing migrations and the command,
    exit status 1, no app built, and `schema_migrations` as it was."""
    from kb_core.db import MigrationsPending
    url = _stale_url(stale_db)
    before = _applied(url)
    A, seen = _manual_owner_main(monkeypatch, tmp_path, url)
    with pytest.raises(SystemExit) as exc:
        A.main()
    assert exc.value.code == 1 and seen == []
    out, err = capsys.readouterr()
    assert err.splitlines() == ["refusing to start the dashboard API: "
                                + str(MigrationsPending(stale_db.missing, "public"))]
    assert url not in err and out == ""
    assert _applied(url) == before


def test_main_under_manual_checks_the_database_the_owners_kb_toml_names(
        monkeypatch, capsys, tmp_path, stale_db):
    """The owner's kb.toml reads the URL from a variable of the host's own and the
    engine's variable is not set. The start check opens that database and refuses its
    stale schema. It used to look at the address the registry builds on the local
    machine, find nothing it could open there, and start."""
    from kb_core.db import MigrationsPending
    url = _stale_url(stale_db)
    before = _applied(url)
    A, seen = _manual_owner_main(monkeypatch, tmp_path, url,
                                 url_variable="ORCHARD_KB_DATABASE_URL")
    with pytest.raises(SystemExit) as exc:
        A.main()
    assert exc.value.code == 1 and seen == []
    out, err = capsys.readouterr()
    assert err.splitlines() == ["refusing to start the dashboard API: "
                                + str(MigrationsPending(stale_db.missing, "public"))]
    assert url not in err and out == ""
    assert _applied(url) == before


@pytest.mark.parametrize("setting", ["manual", "auto", ""],
                         ids=["manual", "auto", "left-out"])
def test_main_refuses_to_start_when_nothing_sets_the_variable_the_kb_toml_names(
        monkeypatch, capsys, tmp_path, setting):
    """The owner's kb.toml reads the URL from a variable of the host's own, and neither
    that variable nor the engine's is set. With no enabled tenant the API does not start:
    one line that names the variable, exit status 1, no app built and no engine opened.
    It used to start, whatever `migrate` said, and fail every owner request."""
    A, seen = _manual_owner_main(monkeypatch, tmp_path, TEST_DATABASE_URL, setting=setting,
                                 url_variable="ORCHARD_KB_DATABASE_URL")
    monkeypatch.delenv("ORCHARD_KB_DATABASE_URL")
    monkeypatch.setattr(A.Engine, "open",
                        lambda *a, **k: pytest.fail("opened the owner's engine"))
    with pytest.raises(SystemExit) as exc:
        A.main()
    assert exc.value.code == 1 and seen == []
    out, err = capsys.readouterr()
    (line,) = err.splitlines()
    assert line.startswith("refusing to start the dashboard API: the kb.toml this process "
                           "reads takes the database URL from ORCHARD_KB_DATABASE_URL, "
                           "which is not set")
    assert "localhost" not in line and out == ""


def test_main_serves_the_tenants_when_nothing_sets_the_variable_the_kb_toml_names(
        monkeypatch, capsys, tmp_path):
    """The same fault with an enabled tenant: the API starts for the tenants, by the rule
    a kb.toml that does not load follows, and every owner request is answered with the
    line that names the variable. The owner's schema is not asked about: there is no
    database to ask."""
    A, seen = _manual_owner_main(monkeypatch, tmp_path, TEST_DATABASE_URL, tenant=True,
                                 url_variable="ORCHARD_KB_DATABASE_URL")
    monkeypatch.delenv("ORCHARD_KB_DATABASE_URL")
    monkeypatch.setattr(A, "_owner_migrations_pending",
                        lambda *a, **k: pytest.fail("checked the owner's schema"))
    A.main()
    assert seen[-1] == "started"
    refusal = seen[0]["owner_refusal"]
    assert refusal.startswith("the kb.toml this process reads takes the database URL from "
                              "ORCHARD_KB_DATABASE_URL, which is not set")
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "tenants only" in err[0] and err[0].endswith(refusal)


def test_main_with_the_kb_toml_s_variable_set_resolves_the_owner_s_address_and_starts(
        monkeypatch, capsys, tmp_path, kb):
    """The other side of the two tests above: with the variable set, on `auto`, the start
    is what it was. Nothing is opened and nothing is said."""
    A, seen = _manual_owner_main(monkeypatch, tmp_path, TEST_DATABASE_URL, setting="auto",
                                 url_variable="ORCHARD_KB_DATABASE_URL")
    monkeypatch.setattr(A.Engine, "open",
                        lambda *a, **k: pytest.fail("opened the owner's engine"))
    A.main()
    assert seen[-1] == "started" and seen[0]["owner_refusal"] is None
    assert capsys.readouterr().err == ""


def test_main_under_manual_serves_the_tenants_and_refuses_the_owner(
        monkeypatch, capsys, tmp_path, stale_db):
    """With an enabled tenant the API starts for the tenants, by the rule a kb.toml that
    does not load follows, and every owner request is answered with the line."""
    from kb_core.db import MigrationsPending
    url = _stale_url(stale_db)
    before = _applied(url)
    A, seen = _manual_owner_main(monkeypatch, tmp_path, url, tenant=True)
    A.main()
    line = str(MigrationsPending(stale_db.missing, "public"))
    assert seen[-1] == "started" and seen[0]["owner_refusal"] == line
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "tenants only" in err[0] and err[0].endswith(line)
    assert _applied(url) == before


def test_main_under_manual_starts_on_a_current_owner_schema(monkeypatch, capsys, tmp_path,
                                                            kb):
    A, seen = _manual_owner_main(monkeypatch, tmp_path, TEST_DATABASE_URL)
    A.main()
    assert seen[-1] == "started" and seen[0]["owner_refusal"] is None
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("setting", ["", "auto"], ids=["left-out", "auto"])
def test_main_without_manual_opens_nothing_at_start(monkeypatch, capsys, tmp_path, stale_db,
                                                    setting):
    """Under `auto`, and for a kb.toml that leaves the key out, the start is what it was:
    the owner's engine is not opened here and nothing is asked of its database."""
    url = _stale_url(stale_db)
    before = _applied(url)
    A, seen = _manual_owner_main(monkeypatch, tmp_path, url, setting=setting)
    monkeypatch.setattr(A, "_owner_migrations_pending",
                        lambda *a, **k: pytest.fail("checked the owner's schema"))
    monkeypatch.setattr(A.Engine, "open",
                        lambda *a, **k: pytest.fail("opened the owner's engine"))
    A.main()
    assert seen[-1] == "started" and seen[0]["owner_refusal"] is None
    assert capsys.readouterr().err == "" and _applied(url) == before


def test_main_under_manual_leaves_any_other_owner_fault_to_the_first_request(
        monkeypatch, capsys, tmp_path, stale_db):
    """The start check answers one question. An owner database that cannot be opened at
    all is not its to report: the API starts, and the owner's first request meets the
    fault as it did before the check existed."""
    A, seen = _manual_owner_main(monkeypatch, tmp_path, _stale_url(stale_db))

    def unreachable(*a, **k):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(A.Engine, "open", unreachable)
    A.main()
    assert seen[-1] == "started" and seen[0]["owner_refusal"] is None
    assert capsys.readouterr().err == ""
